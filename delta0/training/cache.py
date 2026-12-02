"""Direct H.264-to-JPEG memmap frame cache builder for RoboCasa365 LeRobot datasets."""

from collections.abc import Iterable
import concurrent.futures
import dataclasses
import io
import json
import pathlib
import time

import av
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import tyro

from delta0.shared import contract as _contract

DEFAULT_CHUNKS_SIZE: int = 1000  # LeRobot v2 default episodes per chunk directory


@dataclasses.dataclass(frozen=True)
class CacheConfig:
    """Configuration for building a packed JPEG memmap frame cache."""

    datasets_root: pathlib.Path  # root of RoboCasa datasets (v1.0/...)
    out: pathlib.Path  # output frame cache directory
    tasks: tuple[str, ...] = _contract.ATOMIC_SEEN_TASKS  # tasks to include in order
    split: str = "pretrain"  # RoboCasa split: pretrain or target
    source: str = "human"  # dataset source: human or mg
    quality: int = 95  # JPEG quality (1-100)
    workers: int = 6  # parallel video decode processes


def resolve_task_dir(
    datasets_root: pathlib.Path,
    task: str,
    *,
    split: str,
    source: str,
) -> pathlib.Path:
    """Find the unique LeRobot directory for a task under datasets_root."""
    flat = datasets_root / task / "lerobot"
    if flat.is_dir():
        return flat

    pattern = (
        f"v1.0/{split}/*/{task}/*/lerobot" if source == "human" else f"v1.0/{split}/*/{task}/*/{source}/**/lerobot"
    )
    matches = sorted(p for p in datasets_root.glob(pattern) if p.is_dir())
    if not matches:
        raise FileNotFoundError(f"no LeRobot dir for task={task} split={split} source={source} under {datasets_root}")
    if len(matches) > 1:
        raise ValueError(f"multiple LeRobot dirs for task={task}: {matches}")
    return matches[0]


def build_cache(cfg: CacheConfig) -> pathlib.Path:
    """Pack downloaded RoboCasa365 LeRobot tasks into one flat JPEG memmap cache."""
    if not cfg.tasks:
        raise ValueError("tasks must not be empty")
    if len(set(cfg.tasks)) != len(cfg.tasks):
        raise ValueError(f"duplicate task names in tasks: {cfg.tasks}")

    t0 = time.perf_counter()
    task_dirs = [resolve_task_dir(cfg.datasets_root, task, split=cfg.split, source=cfg.source) for task in cfg.tasks]
    for task_dir in task_dirs:
        modality = json.loads((task_dir / "meta" / "modality.json").read_text(encoding="utf-8"))
        _contract.validate_modality(modality)

    records, instructions, ep_jobs = _collect_tables(cfg.tasks, task_dirs)
    cfg.out.mkdir(parents=True, exist_ok=True)
    # Remove any prior completion marker before mutating cache files.
    (cfg.out / "meta.json").unlink(missing_ok=True)
    _write_arrays(cfg.out, cfg.tasks, instructions, records)

    total_rows = int(records["state"].shape[0])
    for cam, video_key in _contract.CAMERAS.items():
        _pack_camera(cfg.out, cam, video_key, ep_jobs, total_rows, quality=cfg.quality, workers=cfg.workers)

    meta = {
        "format": "delta0_jpeg_memmap_v1",
        "split": cfg.split,
        "source": cfg.source,
        "tasks": list(cfg.tasks),
        "cameras": list(_contract.CAMERAS.keys()),
        "image_size": _contract.IMAGE_SIZE,
        "state_dim": _contract.STATE_DIM,
        "action_dim": _contract.ACTION_DIM,
        "quality": cfg.quality,
        "num_rows": total_rows,
        "num_episodes": len(ep_jobs),
    }
    (cfg.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    dt = time.perf_counter() - t0
    print(f"CACHE out={cfg.out} tasks={len(cfg.tasks)} episodes={len(ep_jobs)} rows={total_rows} wall_s={dt:.1f}")
    return cfg.out


def _collect_tables(
    tasks: tuple[str, ...],
    task_dirs: list[pathlib.Path],
) -> tuple[dict[str, np.ndarray], list[str], list[tuple[pathlib.Path, int, int, int]]]:
    states: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    ep_ids: list[np.ndarray] = []
    task_ids: list[np.ndarray] = []
    inst_ids: list[np.ndarray] = []
    frame_ids: list[np.ndarray] = []

    instructions: list[str] = []
    inst_to_idx: dict[str, int] = {}
    ep_jobs: list[tuple[pathlib.Path, int, int, int]] = []
    global_ep = 0

    for task_idx, (_task, task_dir) in enumerate(zip(tasks, task_dirs, strict=True)):
        chunks_size = _read_chunks_size(task_dir)
        local_inst_map = _read_tasks_jsonl(task_dir / "meta" / "tasks.jsonl")
        table = _read_sorted_parquets(task_dir)

        s = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        a = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        local_ep = table["episode_index"].to_numpy(zero_copy_only=False).astype(np.int64)
        frames = table["frame_index"].to_numpy(zero_copy_only=False).astype(np.int64)
        local_inst = _extract_instruction_ids(table)

        unique_eps, ep_starts, ep_counts = np.unique(local_ep, return_index=True, return_counts=True)
        order = np.argsort(ep_starts)
        row_ep = np.empty_like(local_ep)
        for idx in order:
            src_ep = int(unique_eps[idx])
            start = int(ep_starts[idx])
            count = int(ep_counts[idx])
            row_ep[start : start + count] = global_ep
            ep_jobs.append((task_dir, chunks_size, src_ep, count))
            global_ep += 1

        row_inst = np.empty(len(local_inst), dtype=np.int64)
        for i, lid in enumerate(local_inst):
            text = local_inst_map[int(lid)]
            if text not in inst_to_idx:
                inst_to_idx[text] = len(instructions)
                instructions.append(text)
            row_inst[i] = inst_to_idx[text]

        states.append(s)
        actions.append(a)
        ep_ids.append(row_ep)
        task_ids.append(np.full(len(local_ep), task_idx, dtype=np.int64))
        inst_ids.append(row_inst)
        frame_ids.append(frames)

    records = {
        "state": np.concatenate(states, axis=0),
        "action": np.concatenate(actions, axis=0),
        "episode_index": np.concatenate(ep_ids, axis=0),
        "task_index": np.concatenate(task_ids, axis=0),
        "instruction_index": np.concatenate(inst_ids, axis=0),
        "frame_index": np.concatenate(frame_ids, axis=0),
    }
    return records, instructions, ep_jobs


def _read_chunks_size(task_dir: pathlib.Path) -> int:
    info_path = task_dir / "meta" / "info.json"
    if not info_path.is_file():
        return DEFAULT_CHUNKS_SIZE
    info = json.loads(info_path.read_text(encoding="utf-8"))
    return int(info.get("chunks_size", DEFAULT_CHUNKS_SIZE))


def _read_tasks_jsonl(path: pathlib.Path) -> dict[int, str]:
    mapping: dict[int, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        mapping[int(item["task_index"])] = str(item["task"])
    return mapping


def _read_sorted_parquets(task_dir: pathlib.Path) -> pa.Table:
    parquet_files = sorted(task_dir.glob("data/chunk-*/*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"no parquet files found under {task_dir / 'data'}")
    table = pa.concat_tables([pq.read_table(p) for p in parquet_files])
    return table.sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])


def _extract_instruction_ids(table: pa.Table) -> np.ndarray:
    col_name = (
        "annotation.human.task_description"
        if "annotation.human.task_description" in table.column_names
        else "task_index"
    )
    raw = table[col_name].to_pylist()
    return np.array([int(v[0]) if isinstance(v, list) else int(v) for v in raw], dtype=np.int64)


def _write_arrays(
    out: pathlib.Path,
    tasks: tuple[str, ...],
    instructions: list[str],
    records: dict[str, np.ndarray],
) -> None:
    for name, arr in records.items():
        np.save(out / f"{name}.npy", arr)
    (out / "tasks.json").write_text(json.dumps(list(tasks), indent=2) + "\n", encoding="utf-8")
    (out / "instructions.json").write_text(json.dumps(instructions, indent=2) + "\n", encoding="utf-8")


def _pack_camera(
    out: pathlib.Path,
    cam: str,
    video_key: str,
    ep_jobs: list[tuple[pathlib.Path, int, int, int]],
    total_rows: int,
    *,
    quality: int,
    workers: int,
) -> None:
    t0 = time.perf_counter()
    work = [
        (
            str(task_dir / "videos" / f"chunk-{src_ep // chunks_size:03d}" / video_key / f"episode_{src_ep:06d}.mp4"),
            count,
            quality,
        )
        for task_dir, chunks_size, src_ep, count in ep_jobs
    ]
    offsets = np.empty(total_rows + 1, dtype=np.int64)
    offsets[0] = 0
    row = 0
    cursor = 0

    with (out / f"{cam}.jpg.bin").open("wb") as fh:
        for ep_blobs in _iter_video_jobs(work, workers=workers):
            for blob in ep_blobs:
                fh.write(blob)
                cursor += len(blob)
                row += 1
                offsets[row] = cursor

    if row != total_rows:
        raise RuntimeError(f"{cam}: wrote {row} frames, expected {total_rows}")
    np.save(out / f"{cam}.jpg.offsets.npy", offsets)
    dt = time.perf_counter() - t0
    print(f"CACHE_CAM cam={cam} rows={row} size_mb={cursor / 1e6:.1f} wall_s={dt:.1f}", flush=True)


def _iter_video_jobs(work: list[tuple[str, int, int]], *, workers: int) -> Iterable[list[bytes]]:
    if workers <= 1:
        for item in work:
            yield _encode_episode_video(item)
        return
    # Bounded in-flight queue keeps RAM flat on 16 GB Windows while FFmpeg and libjpeg release the GIL.
    max_in_flight = workers * 2
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(_encode_episode_video, item) for item in work[:max_in_flight]]
        next_idx = max_in_flight
        while pending:
            yield pending.pop(0).result()
            if next_idx < len(work):
                pending.append(pool.submit(_encode_episode_video, work[next_idx]))
                next_idx += 1


def _encode_episode_video(job: tuple[str, int, int]) -> list[bytes]:
    video_path, expected_frames, quality = job
    blobs: list[bytes] = []
    with av.open(video_path) as container:
        for frame in container.decode(video=0):
            rgb = frame.to_ndarray(format="rgb24")
            if rgb.shape != (_contract.IMAGE_SIZE, _contract.IMAGE_SIZE, 3):
                raise RuntimeError(f"{video_path}: unexpected frame shape {rgb.shape}")
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
            blobs.append(buf.getvalue())
    if len(blobs) != expected_frames:
        raise RuntimeError(f"{video_path}: decoded {len(blobs)} frames, expected {expected_frames} frames")
    return blobs


if __name__ == "__main__":
    build_cache(tyro.cli(CacheConfig))

"""Tests for the direct H.264-to-JPEG RoboCasa365 frame cache builder."""

import copy
import json
import pathlib
import subprocess
import sys

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torchvision.io

from delta0.shared import contract as _contract
from delta0.training import cache as _cache

_MODALITY = {
    "state": {
        "base_position": {"original_key": "observation.state", "start": 0, "end": 3},
        "base_rotation": {"original_key": "observation.state", "start": 3, "end": 7},
        "end_effector_position_relative": {"original_key": "observation.state", "start": 7, "end": 10},
        "end_effector_rotation_relative": {"original_key": "observation.state", "start": 10, "end": 14},
        "gripper_qpos": {"original_key": "observation.state", "start": 14, "end": 16},
    },
    "action": {
        "base_motion": {"original_key": "action", "start": 0, "end": 4},
        "control_mode": {"original_key": "action", "start": 4, "end": 5},
        "end_effector_position": {"original_key": "action", "start": 5, "end": 8},
        "end_effector_rotation": {"original_key": "action", "start": 8, "end": 11},
        "gripper_close": {"original_key": "action", "start": 11, "end": 12},
    },
    "video": {
        "robot0_eye_in_hand": {"original_key": "observation.images.robot0_eye_in_hand"},
        "robot0_agentview_left": {"original_key": "observation.images.robot0_agentview_left"},
        "robot0_agentview_right": {"original_key": "observation.images.robot0_agentview_right"},
    },
}


def test_cache_build_streams_direct_to_jpeg(tmp_path: pathlib.Path) -> None:
    datasets_root = tmp_path / "datasets"
    _write_fake_task(datasets_root / "TaskA" / "lerobot", [3, 4], base_val=10, instruction="pick the red mug")
    _write_fake_task(datasets_root / "TaskB" / "lerobot", [2, 3], base_val=120, instruction="open the top cabinet")
    out = tmp_path / "cache"

    cfg = _cache.CacheConfig(datasets_root=datasets_root, out=out, tasks=("TaskA", "TaskB"), workers=2)
    result = _cache.build_cache(cfg)

    assert result == out
    assert (out / "meta.json").is_file()
    assert not list(out.glob("*.u8"))

    total_rows = 3 + 4 + 2 + 3
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["num_rows"] == total_rows
    assert meta["num_episodes"] == 4
    assert json.loads((out / "tasks.json").read_text(encoding="utf-8")) == ["TaskA", "TaskB"]
    assert json.loads((out / "instructions.json").read_text(encoding="utf-8")) == [
        "pick the red mug",
        "open the top cabinet",
    ]

    state = np.load(out / "state.npy")
    action = np.load(out / "action.npy")
    episodes = np.load(out / "episode_index.npy")
    tasks = np.load(out / "task_index.npy")
    assert state.shape == (total_rows, _contract.STATE_DIM)
    assert action.shape == (total_rows, _contract.ACTION_DIM)
    assert episodes.tolist() == [0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3]
    assert tasks.tolist() == [0] * 7 + [1] * 5

    # Verify decoded JPEG frame colors match the exact row ordering for each camera.
    for cam_idx, cam in enumerate(_contract.CAMERAS):
        blob = np.fromfile(out / f"{cam}.jpg.bin", dtype=np.uint8)
        offsets = np.load(out / f"{cam}.jpg.offsets.npy")
        assert offsets.shape == (total_rows + 1,)
        assert offsets[-1] == len(blob)

        frame0 = torchvision.io.decode_jpeg(torch.from_numpy(blob[offsets[0] : offsets[1]].copy()))
        frame7 = torchvision.io.decode_jpeg(torch.from_numpy(blob[offsets[7] : offsets[8]].copy()))
        assert frame0.shape == (3, _contract.IMAGE_SIZE, _contract.IMAGE_SIZE)
        # TaskA frame 0 has red channel near 10 + cam_idx * 20; TaskB frame 0 near 120 + cam_idx * 20.
        assert abs(float(frame0[0].float().mean()) - (10 + cam_idx * 20)) < 5.0
        assert abs(float(frame7[0].float().mean()) - (120 + cam_idx * 20)) < 5.0


def test_cache_rejects_modality_mismatch(tmp_path: pathlib.Path) -> None:
    datasets_root = tmp_path / "datasets"
    _write_fake_task(datasets_root / "TaskA" / "lerobot", [2], base_val=20, instruction="open", bad_modality=True)
    out = tmp_path / "cache"

    cfg = _cache.CacheConfig(datasets_root=datasets_root, out=out, tasks=("TaskA",), workers=1)
    with pytest.raises(ValueError, match="action"):
        _cache.build_cache(cfg)
    assert not (out / "meta.json").exists()


def test_cache_rejects_missing_frames(tmp_path: pathlib.Path) -> None:
    datasets_root = tmp_path / "datasets"
    _write_fake_task(datasets_root / "TaskA" / "lerobot", [4], base_val=20, instruction="open", truncate_video=True)
    out = tmp_path / "cache"

    cfg = _cache.CacheConfig(datasets_root=datasets_root, out=out, tasks=("TaskA",), workers=1)
    with pytest.raises(RuntimeError, match="expected 4 frames"):
        _cache.build_cache(cfg)
    assert not (out / "meta.json").exists()


def test_cache_resolves_standard_robocasa_tree_and_rejects_ambiguous(tmp_path: pathlib.Path) -> None:
    root = tmp_path / "datasets"
    nested = root / "v1.0" / "pretrain" / "atomic" / "OpenCabinet" / "20250819" / "lerobot"
    nested.mkdir(parents=True)
    assert _cache.resolve_task_dir(root, "OpenCabinet", split="pretrain", source="human") == nested

    flat_root = tmp_path / "flat"
    flat = flat_root / "OpenCabinet" / "lerobot"
    flat.mkdir(parents=True)
    assert _cache.resolve_task_dir(flat_root, "OpenCabinet", split="pretrain", source="human") == flat

    with pytest.raises(FileNotFoundError):
        _cache.resolve_task_dir(root, "MissingTask", split="pretrain", source="human")

    dup = root / "v1.0" / "pretrain" / "atomic" / "OpenCabinet" / "20250901" / "lerobot"
    dup.mkdir(parents=True)
    with pytest.raises(ValueError, match="multiple"):
        _cache.resolve_task_dir(root, "OpenCabinet", split="pretrain", source="human")

    # Verify in a fresh interpreter so earlier sim tests do not pollute sys.modules.
    check = "import sys, delta0.training.cache; assert not ({'robocasa', 'mujoco', 'lerobot'} & set(sys.modules))"
    subprocess.run([sys.executable, "-c", check], check=True)


def test_cache_rebuild_removes_stale_meta_on_failure(tmp_path: pathlib.Path) -> None:
    good_root = tmp_path / "good"
    _write_fake_task(good_root / "TaskA" / "lerobot", [3], base_val=10, instruction="open")
    out = tmp_path / "cache"
    _cache.build_cache(_cache.CacheConfig(datasets_root=good_root, out=out, tasks=("TaskA",), workers=1))
    assert (out / "meta.json").is_file()

    bad_root = tmp_path / "bad"
    _write_fake_task(bad_root / "TaskA" / "lerobot", [4], base_val=10, instruction="open", truncate_video=True)
    with pytest.raises(RuntimeError, match="expected 4 frames"):
        _cache.build_cache(_cache.CacheConfig(datasets_root=bad_root, out=out, tasks=("TaskA",), workers=1))
    assert not (out / "meta.json").exists()


def test_cache_rejects_empty_or_duplicate_tasks(tmp_path: pathlib.Path) -> None:
    out = tmp_path / "cache"
    with pytest.raises(ValueError, match="tasks"):
        _cache.build_cache(_cache.CacheConfig(datasets_root=tmp_path, out=out, tasks=(), workers=1))
    with pytest.raises(ValueError, match="duplicate"):
        _cache.build_cache(_cache.CacheConfig(datasets_root=tmp_path, out=out, tasks=("TaskA", "TaskA"), workers=1))


def _write_fake_task(
    task_dir: pathlib.Path,
    ep_lengths: list[int],
    *,
    base_val: int,
    instruction: str,
    bad_modality: bool = False,
    truncate_video: bool = False,
) -> None:
    meta_dir = task_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    modality = copy.deepcopy(_MODALITY)
    if bad_modality:
        modality["action"]["gripper_close"]["start"] = 10
    (meta_dir / "modality.json").write_text(json.dumps(modality), encoding="utf-8")
    (meta_dir / "info.json").write_text(json.dumps({"chunks_size": 1000}), encoding="utf-8")
    (meta_dir / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": instruction}) + "\n", encoding="utf-8")

    data_dir = task_dir / "data" / "chunk-000"
    data_dir.mkdir(parents=True, exist_ok=True)

    for ep_idx, ep_len in enumerate(ep_lengths):
        table = pa.table(
            {
                "observation.state": [[float(base_val + ep_idx + f)] * _contract.STATE_DIM for f in range(ep_len)],
                "action": [[float(ep_idx) * 0.1 + f * 0.01] * _contract.ACTION_DIM for f in range(ep_len)],
                "episode_index": pa.array([ep_idx] * ep_len, type=pa.int64()),
                "frame_index": pa.array(list(range(ep_len)), type=pa.int64()),
                "annotation.human.task_description": pa.array([0] * ep_len, type=pa.int64()),
            }
        )
        pq.write_table(table, data_dir / f"episode_{ep_idx:06d}.parquet")

        n_vid_frames = ep_len - 1 if (truncate_video and ep_idx == 0) else ep_len
        for cam_idx, video_key in enumerate(_contract.CAMERAS.values()):
            vid_path = task_dir / "videos" / "chunk-000" / video_key / f"episode_{ep_idx:06d}.mp4"
            vid_path.parent.mkdir(parents=True, exist_ok=True)
            _write_solid_mp4(vid_path, n_vid_frames, red_base=base_val + cam_idx * 20)


def _write_solid_mp4(path: pathlib.Path, num_frames: int, *, red_base: int) -> None:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=_contract.CONTROL_HZ)
        stream.width = _contract.IMAGE_SIZE
        stream.height = _contract.IMAGE_SIZE
        stream.pix_fmt = "yuv420p"
        for f in range(num_frames):
            rgb = np.zeros((_contract.IMAGE_SIZE, _contract.IMAGE_SIZE, 3), dtype=np.uint8)
            rgb[:, :, 0] = min(255, red_base + f * 5)
            rgb[:, :, 1] = 80
            rgb[:, :, 2] = 160
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

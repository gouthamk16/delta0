"""Episode-safe PyTorch dataset and loader for the delta0 JPEG memmap frame cache."""

import dataclasses
import json
import pathlib
from typing import Literal

import numpy as np
import torch
import torch.utils.data
import torchvision.io

from delta0.shared import contract as _contract
from delta0.shared import normalize as _normalize

NormMode = Literal["zscore", "quantile", "none"]
_VALID_NORM_MODES: tuple[str, ...] = ("zscore", "quantile", "none")  # accepted normalization modes


@dataclasses.dataclass
class Sample:
    """One row: (t, h, w, 3) uint8 images per camera, (t, 16) state, (horizon, 12) action, instruction."""

    agentview_left: torch.Tensor
    agentview_right: torch.Tensor
    eye_in_hand: torch.Tensor
    state: torch.Tensor
    action: torch.Tensor
    instruction: str
    task_name: str


@dataclasses.dataclass
class Batch:
    """Collated mini-batch of samples ready for training or validation."""

    agentview_left: torch.Tensor
    agentview_right: torch.Tensor
    eye_in_hand: torch.Tensor
    state: torch.Tensor
    action: torch.Tensor
    instructions: list[str]
    task_names: list[str]

    def to(self, device: torch.device) -> "Batch":
        """Move image, state, and action tensors to device."""
        return Batch(
            agentview_left=self.agentview_left.to(device, non_blocking=True),
            agentview_right=self.agentview_right.to(device, non_blocking=True),
            eye_in_hand=self.eye_in_hand.to(device, non_blocking=True),
            state=self.state.to(device, non_blocking=True),
            action=self.action.to(device, non_blocking=True),
            instructions=self.instructions,
            task_names=self.task_names,
        )


def collate(samples: list[Sample]) -> Batch:
    """List of Sample -> stacked Batch."""
    return Batch(
        agentview_left=torch.stack([s.agentview_left for s in samples]),
        agentview_right=torch.stack([s.agentview_right for s in samples]),
        eye_in_hand=torch.stack([s.eye_in_hand for s in samples]),
        state=torch.stack([s.state for s in samples]),
        action=torch.stack([s.action for s in samples]),
        instructions=[s.instruction for s in samples],
        task_names=[s.task_name for s in samples],
    )


def episode_bounds(episode: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Episode IDs (N,) -> inclusive (first, last) row index per row."""
    n = len(episode)
    if n == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    changes = np.flatnonzero(episode[1:] != episode[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes - 1, [n - 1]))
    counts = ends - starts + 1
    return np.repeat(starts, counts), np.repeat(ends, counts)


def split_by_task(
    episode: np.ndarray,
    task: np.ndarray,
    val_frac: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Reserve the last episodes of every task for validation; return (train_rows, val_rows)."""
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []

    for task_id in np.unique(task):
        mask = task == task_id
        rows = np.flatnonzero(mask)
        unique_eps = np.unique(episode[rows])
        n_val = max(1, round(len(unique_eps) * val_frac))
        if len(unique_eps) < 2:
            raise ValueError(f"task_id={task_id} has {len(unique_eps)} episode(s); need at least 2 for holdout split")
        n_val = min(n_val, len(unique_eps) - 1)

        val_eps = set(unique_eps[-n_val:].tolist())
        is_val = np.isin(episode[rows], list(val_eps))
        train_parts.append(rows[~is_val])
        val_parts.append(rows[is_val])

    return np.sort(np.concatenate(train_parts)), np.sort(np.concatenate(val_parts))


class CachedRoboCasa(torch.utils.data.Dataset[Sample]):
    """Random-access PyTorch dataset over a delta0 JPEG memmap frame cache."""

    def __init__(
        self,
        root: pathlib.Path,
        rows: np.ndarray,
        state: np.ndarray,
        action: np.ndarray,
        first: np.ndarray,
        last: np.ndarray,
        task_index: np.ndarray,
        instruction_index: np.ndarray,
        all_tasks: list[str],
        instructions: list[str],
        *,
        n_obs: int = 1,
        obs_stride: int = 1,
        horizon: int = _contract.HORIZON,
        stats: _normalize.NormStats | None = None,
        state_norm: NormMode = "zscore",
        action_norm: NormMode = "zscore",
    ) -> None:
        self.root = root
        self.rows = rows
        self.state = state
        self.action = action
        self.first = first
        self.last = last
        self.task_index = task_index
        self.instruction_index = instruction_index
        self.all_tasks = all_tasks
        self.instructions = instructions
        self.n_obs = n_obs
        self.obs_stride = obs_stride
        self.horizon = horizon
        self.stats = stats
        self.state_norm = state_norm
        self.action_norm = action_norm
        self._offsets = {cam: np.load(root / f"{cam}.jpg.offsets.npy") for cam in _contract.CAMERAS}
        self._memmaps: dict[str, np.memmap] | None = None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Sample:
        row = int(self.rows[idx])
        hist_idx = np.maximum(row + self.obs_stride * np.arange(-(self.n_obs - 1), 1), self.first[row])
        chunk_idx = np.minimum(np.arange(row, row + self.horizon), self.last[row])

        blobs = self._blobs()
        imgs = {cam: self._decode_frames(blobs[cam], self._offsets[cam], hist_idx) for cam in _contract.CAMERAS}

        state = torch.from_numpy(self.state[hist_idx].copy())
        action = torch.from_numpy(self.action[chunk_idx].copy())
        if self.stats is not None:
            state = _apply_state_norm(state, self.stats, self.state_norm)
            action = _apply_action_norm(action, self.stats, self.action_norm)

        return Sample(
            agentview_left=imgs["agentview_left"],
            agentview_right=imgs["agentview_right"],
            eye_in_hand=imgs["eye_in_hand"],
            state=state,
            action=action,
            instruction=self.instructions[int(self.instruction_index[row])],
            task_name=self.all_tasks[int(self.task_index[row])],
        )

    def _blobs(self) -> dict[str, np.memmap]:
        # Lazy per-worker memmap avoids pickling open file handles under Windows spawn.
        if self._memmaps is None:
            self._memmaps = {
                cam: np.memmap(self.root / f"{cam}.jpg.bin", dtype=np.uint8, mode="r") for cam in _contract.CAMERAS
            }
        return self._memmaps

    def _decode_frames(self, blob: np.memmap, offsets: np.ndarray, indices: np.ndarray) -> torch.Tensor:
        frames = []
        for row in indices:
            start = int(offsets[row])
            end = int(offsets[row + 1])
            buf = torch.from_numpy(np.array(blob[start:end], copy=True))
            # decode_jpeg returns (3, H, W) uint8; permute to (H, W, 3) uint8.
            frames.append(torchvision.io.decode_jpeg(buf).permute(1, 2, 0).contiguous())
        return torch.stack(frames, dim=0)


def load_cached(
    root: pathlib.Path,
    *,
    tasks: tuple[str, ...] | None = None,
    n_obs: int = 1,
    obs_stride: int = 1,
    horizon: int = _contract.HORIZON,
    holdout: bool = True,
    val_stride: int = 8,
    state_norm: NormMode = "zscore",
    action_norm: NormMode = "zscore",
) -> tuple[CachedRoboCasa, CachedRoboCasa | None, _normalize.NormStats, list[str]]:
    """Open a verified frame cache -> (train_ds, val_ds, train_stats, active_task_names)."""
    if state_norm not in _VALID_NORM_MODES or action_norm not in _VALID_NORM_MODES:
        raise ValueError(f"invalid norm mode: state_norm={state_norm!r}, action_norm={action_norm!r}")
    for name, val in (("n_obs", n_obs), ("obs_stride", obs_stride), ("horizon", horizon), ("val_stride", val_stride)):
        if val < 1:
            raise ValueError(f"{name} must be >= 1, got {val}")
    if not (root / "meta.json").is_file():
        raise FileNotFoundError(f"incomplete cache (missing meta.json): {root}")

    all_tasks: list[str] = json.loads((root / "tasks.json").read_text(encoding="utf-8"))
    instructions: list[str] = json.loads((root / "instructions.json").read_text(encoding="utf-8"))
    state = np.load(root / "state.npy")
    action = np.load(root / "action.npy")
    episode = np.load(root / "episode_index.npy")
    task_index = np.load(root / "task_index.npy")
    instruction_index = np.load(root / "instruction_index.npy")
    first, last = episode_bounds(episode)

    active_rows, active_tasks = _filter_tasks(all_tasks, task_index, tasks)
    if holdout:
        rel_train, rel_val = split_by_task(episode[active_rows], task_index[active_rows])
        train_rows = active_rows[rel_train]
        val_rows = active_rows[rel_val][::val_stride]
    else:
        train_rows = active_rows
        val_rows = None

    chunk_indices = np.minimum(train_rows[:, None] + np.arange(horizon)[None, :], last[train_rows, None])
    stats = _normalize.NormStats.from_tensors(
        torch.from_numpy(state[train_rows]),
        torch.from_numpy(action[chunk_indices]),
    )

    shared = {
        "root": root,
        "state": state,
        "action": action,
        "first": first,
        "last": last,
        "task_index": task_index,
        "instruction_index": instruction_index,
        "all_tasks": all_tasks,
        "instructions": instructions,
        "n_obs": n_obs,
        "obs_stride": obs_stride,
        "horizon": horizon,
        "stats": stats,
        "state_norm": state_norm,
        "action_norm": action_norm,
    }
    train_ds = CachedRoboCasa(rows=train_rows, **shared)
    val_ds = CachedRoboCasa(rows=val_rows, **shared) if val_rows is not None else None
    return train_ds, val_ds, stats, active_tasks


def _filter_tasks(
    all_tasks: list[str],
    task_index: np.ndarray,
    tasks: tuple[str, ...] | None,
) -> tuple[np.ndarray, list[str]]:
    if tasks is None:
        return np.arange(len(task_index), dtype=np.int64), list(all_tasks)
    if not tasks:
        raise ValueError("tasks must not be empty")
    if len(set(tasks)) != len(tasks):
        raise ValueError(f"duplicate task names in tasks: {tasks}")

    name_to_id = {name: i for i, name in enumerate(all_tasks)}
    missing = [name for name in tasks if name not in name_to_id]
    if missing:
        raise ValueError(f"requested tasks not in cache: {missing}")

    keep_ids = [name_to_id[name] for name in tasks]
    rows = np.flatnonzero(np.isin(task_index, keep_ids)).astype(np.int64)
    return rows, list(tasks)


def _apply_state_norm(state: torch.Tensor, stats: _normalize.NormStats, mode: NormMode) -> torch.Tensor:
    if mode == "zscore":
        return stats.normalize_state(state)
    if mode == "quantile":
        return stats.normalize_state_quantile(state)
    return state


def _apply_action_norm(action: torch.Tensor, stats: _normalize.NormStats, mode: NormMode) -> torch.Tensor:
    if mode == "zscore":
        return stats.normalize_action(action)
    if mode == "quantile":
        return stats.normalize_action_quantile(action)
    return action

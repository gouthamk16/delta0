"""Tests for the episode-safe RoboCasa365 frame cache data loader."""

import json
import pathlib

import numpy as np
import pytest
import torch
import torch.utils.data
import torchvision.io

from delta0.shared import contract as _contract
from delta0.training import data_loader as _data_loader


def test_split_by_task_isolates_episodes() -> None:
    episodes = np.repeat(np.arange(20, dtype=np.int64), 5)
    tasks = np.repeat(np.array([0] * 10 + [1] * 10, dtype=np.int64), 5)

    train_rows, val_rows = _data_loader.split_by_task(episodes, tasks, val_frac=0.2)

    train_eps = set(episodes[train_rows].tolist())
    val_eps = set(episodes[val_rows].tolist())
    assert train_eps.isdisjoint(val_eps)
    assert val_eps == {8, 9, 18, 19}
    assert set(tasks[val_rows].tolist()) == {0, 1}
    assert len(train_rows) + len(val_rows) == len(episodes)


def test_history_and_chunk_clamp_to_episode_bounds(tmp_path: pathlib.Path) -> None:
    _write_fake_cache(tmp_path, tasks=["TaskA"], eps_per_task=2, ep_len=4)

    train_ds, _, _, _ = _data_loader.load_cached(
        tmp_path,
        n_obs=3,
        obs_stride=2,
        horizon=4,
        holdout=False,
        state_norm="none",
        action_norm="none",
    )

    # Row 4 is frame 0 of episode 1: history must clamp to row 4 and never read episode 0.
    ep1_start = train_ds[4]
    assert torch.allclose(ep1_start.state[0], torch.full((_contract.STATE_DIM,), 4.0))
    assert torch.allclose(ep1_start.state[1], torch.full((_contract.STATE_DIM,), 4.0))
    assert torch.allclose(ep1_start.state[2], torch.full((_contract.STATE_DIM,), 4.0))

    # Row 2 is near end of episode 0 (rows 0..3): chunk [2, 3, 4, 5] must clamp to [2, 3, 3, 3].
    ep0_tail = train_ds[2]
    assert torch.allclose(ep0_tail.action[0], torch.full((_contract.ACTION_DIM,), 2.0))
    assert torch.allclose(ep0_tail.action[1], torch.full((_contract.ACTION_DIM,), 3.0))
    assert torch.allclose(ep0_tail.action[2], torch.full((_contract.ACTION_DIM,), 3.0))
    assert torch.allclose(ep0_tail.action[3], torch.full((_contract.ACTION_DIM,), 3.0))


def test_load_cached_excludes_val_from_stats(tmp_path: pathlib.Path) -> None:
    _write_fake_cache(tmp_path, tasks=["TaskA"], eps_per_task=4, ep_len=5)
    _, _, base_stats, _ = _data_loader.load_cached(tmp_path, horizon=4, holdout=True)

    # Corrupt the last episode (episode 3 -> rows 15..19, which is held out for val).
    state = np.load(tmp_path / "state.npy")
    action = np.load(tmp_path / "action.npy")
    state[15:] = 1e6
    action[15:] = -1e6
    np.save(tmp_path / "state.npy", state)
    np.save(tmp_path / "action.npy", action)

    _, _, after_stats, _ = _data_loader.load_cached(tmp_path, horizon=4, holdout=True)

    assert torch.equal(base_stats.state_mean, after_stats.state_mean)
    assert torch.equal(base_stats.action_mean, after_stats.action_mean)
    assert torch.equal(base_stats.action_q99, after_stats.action_q99)


def test_load_cached_applies_norm_modes(tmp_path: pathlib.Path) -> None:
    _write_fake_cache(tmp_path, tasks=["TaskA"], eps_per_task=4, ep_len=5)

    raw_ds, _, stats, _ = _data_loader.load_cached(
        tmp_path, horizon=4, holdout=True, state_norm="none", action_norm="none"
    )
    z_ds, _, _, _ = _data_loader.load_cached(
        tmp_path, horizon=4, holdout=True, state_norm="zscore", action_norm="zscore"
    )
    q_ds, _, _, _ = _data_loader.load_cached(
        tmp_path, horizon=4, holdout=True, state_norm="quantile", action_norm="quantile"
    )

    raw_s = raw_ds[0]
    assert torch.allclose(z_ds[0].state, stats.normalize_state(raw_s.state), atol=1e-5)
    assert torch.allclose(z_ds[0].action, stats.normalize_action(raw_s.action), atol=1e-5)
    assert torch.allclose(q_ds[0].state, stats.normalize_state_quantile(raw_s.state), atol=1e-5)
    assert torch.allclose(q_ds[0].action, stats.normalize_action_quantile(raw_s.action), atol=1e-5)

    with pytest.raises(ValueError, match="norm mode"):
        _data_loader.load_cached(tmp_path, action_norm="bogus")  # type: ignore[arg-type]

    (tmp_path / "meta.json").unlink()
    with pytest.raises(FileNotFoundError):
        _data_loader.load_cached(tmp_path)


def test_cached_dataset_shapes_and_collate(tmp_path: pathlib.Path) -> None:
    _write_fake_cache(tmp_path, tasks=["TaskA", "TaskB"], eps_per_task=3, ep_len=5)
    train_ds, val_ds, _, task_names = _data_loader.load_cached(tmp_path, n_obs=2, horizon=4, holdout=True, val_stride=2)

    assert val_ds is not None
    assert task_names == ["TaskA", "TaskB"]
    batch = _data_loader.collate([train_ds[0], train_ds[1]])

    assert batch.agentview_left.shape == (2, 2, _contract.IMAGE_SIZE, _contract.IMAGE_SIZE, 3)
    assert batch.agentview_left.dtype == torch.uint8
    assert batch.agentview_right.shape == (2, 2, _contract.IMAGE_SIZE, _contract.IMAGE_SIZE, 3)
    assert batch.eye_in_hand.shape == (2, 2, _contract.IMAGE_SIZE, _contract.IMAGE_SIZE, 3)
    assert batch.state.shape == (2, 2, _contract.STATE_DIM)
    assert batch.action.shape == (2, 4, _contract.ACTION_DIM)
    assert len(batch.instructions) == 2
    assert len(batch.task_names) == 2


def test_load_cached_subset_tasks_and_windows_workers(tmp_path: pathlib.Path) -> None:
    _write_fake_cache(tmp_path, tasks=["TaskA", "TaskB"], eps_per_task=4, ep_len=5)

    train_ds, val_ds, stats, task_names = _data_loader.load_cached(
        tmp_path, tasks=("TaskB",), n_obs=1, horizon=4, holdout=True
    )

    assert task_names == ["TaskB"]
    assert val_ds is not None
    # TaskB rows start at 20, so train state_mean must be >= 20 (TaskA rows 0..19 excluded).
    assert float(stats.state_mean[0]) >= 20.0

    loader = torch.utils.data.DataLoader(
        train_ds, batch_size=2, num_workers=2, collate_fn=_data_loader.collate, shuffle=False
    )
    batches = list(loader)
    assert len(batches) > 0
    assert all(name == "TaskB" for batch in batches for name in batch.task_names)
    assert batches[0].agentview_left.shape == (2, 1, _contract.IMAGE_SIZE, _contract.IMAGE_SIZE, 3)


def test_load_cached_rejects_invalid_tasks_and_non_positive_params(tmp_path: pathlib.Path) -> None:
    _write_fake_cache(tmp_path, tasks=["TaskA"], eps_per_task=2, ep_len=4)

    with pytest.raises(ValueError, match="tasks"):
        _data_loader.load_cached(tmp_path, tasks=())
    with pytest.raises(ValueError, match="duplicate"):
        _data_loader.load_cached(tmp_path, tasks=("TaskA", "TaskA"))
    with pytest.raises(ValueError, match="n_obs"):
        _data_loader.load_cached(tmp_path, n_obs=0)
    with pytest.raises(ValueError, match="obs_stride"):
        _data_loader.load_cached(tmp_path, obs_stride=0)
    with pytest.raises(ValueError, match="horizon"):
        _data_loader.load_cached(tmp_path, horizon=0)
    with pytest.raises(ValueError, match="val_stride"):
        _data_loader.load_cached(tmp_path, val_stride=0)


def _write_fake_cache(root: pathlib.Path, *, tasks: list[str], eps_per_task: int, ep_len: int) -> None:
    root.mkdir(parents=True, exist_ok=True)
    num_eps = len(tasks) * eps_per_task
    num_rows = num_eps * ep_len

    state = np.repeat(np.arange(num_rows, dtype=np.float32)[:, None], _contract.STATE_DIM, axis=1)
    action = np.repeat(np.arange(num_rows, dtype=np.float32)[:, None], _contract.ACTION_DIM, axis=1)
    episodes = np.repeat(np.arange(num_eps, dtype=np.int64), ep_len)
    task_idx = np.repeat(np.arange(len(tasks), dtype=np.int64), eps_per_task * ep_len)
    inst_idx = task_idx.copy()
    frames = np.tile(np.arange(ep_len, dtype=np.int64), num_eps)

    np.save(root / "state.npy", state)
    np.save(root / "action.npy", action)
    np.save(root / "episode_index.npy", episodes)
    np.save(root / "task_index.npy", task_idx)
    np.save(root / "instruction_index.npy", inst_idx)
    np.save(root / "frame_index.npy", frames)
    (root / "tasks.json").write_text(json.dumps(tasks), encoding="utf-8")
    (root / "instructions.json").write_text(json.dumps([f"do {t}" for t in tasks]), encoding="utf-8")

    # One shared tiny JPEG blob repeated for each row keeps synthetic cache creation instant.
    img = torch.full((3, _contract.IMAGE_SIZE, _contract.IMAGE_SIZE), 100, dtype=torch.uint8)
    blob = torchvision.io.encode_jpeg(img, quality=90).numpy().tobytes()
    offsets = np.arange(num_rows + 1, dtype=np.int64) * len(blob)
    for cam in _contract.CAMERAS:
        (root / f"{cam}.jpg.bin").write_bytes(blob * num_rows)
        np.save(root / f"{cam}.jpg.offsets.npy", offsets)

    meta = {"format": "delta0_jpeg_memmap_v1", "num_rows": num_rows, "num_episodes": num_eps}
    (root / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

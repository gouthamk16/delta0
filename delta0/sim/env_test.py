"""Tests for the RoboCasa365 MuJoCo environment wrapper."""

import os
import pathlib
from typing import Any

import av
import numpy as np
import pyarrow.parquet as pq
import pytest

from delta0.shared import contract as _contract
from delta0.sim import env as _env
from delta0.training import cache as _cache


def test_env_wrapper_flips_opengl_images_to_top_down() -> None:
    raw = _FakeRawEnv()
    wrapped = _env.RoboCasaEnv("OpenCabinet", _raw_env=raw)

    obs = wrapped.reset(seed=7)

    assert raw.reset_count == 1
    assert raw.rng is not None
    assert obs.instruction == "open the cabinet"
    assert obs.state.shape == (_contract.STATE_DIM,)
    assert np.array_equal(obs.state, np.arange(1.0, 17.0, dtype=np.float32))
    # Raw OpenGL image has row 0 = 10 and bottom row = 200; flipped top-down has row 0 = 200.
    assert int(obs.agentview_left[0, 0, 0]) == 200
    assert int(obs.agentview_left[-1, 0, 0]) == 10

    modality_action = np.array([2.0, -3.0, 0.5, 0.0, -1.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.5], dtype=np.float32)
    next_obs, success, done = wrapped.step(modality_action)

    expected_env = np.clip(_contract.modality_action_to_env(modality_action), -1.0, 1.0)
    assert raw.last_action is not None
    assert np.allclose(raw.last_action, expected_env)
    assert next_obs.instruction == "open the cabinet"
    assert success is True
    assert done is False

    wrapped.close()
    assert raw.closed is True


@pytest.mark.sim
def test_reset_seed_is_order_independent() -> None:
    with _env.RoboCasaEnv("PickPlaceCounterToCabinet", split="pretrain", obj_registries=("lightwheel",)) as env_a:
        env_a.reset(seed=1)
        obs_a5 = env_a.reset(seed=5)

    with _env.RoboCasaEnv("PickPlaceCounterToCabinet", split="pretrain", obj_registries=("lightwheel",)) as env_b:
        obs_b5 = env_b.reset(seed=5)

    assert obs_a5.instruction == obs_b5.instruction
    assert np.allclose(obs_a5.state, obs_b5.state, atol=1e-5)


@pytest.mark.sim
def test_live_demo_replay_matches_cached_episode() -> None:
    datasets_root = pathlib.Path(
        os.environ.get("DELTA0_DATASETS_ROOT", r"C:\Users\Goutham\Desktop\Goutham\robotics\robocasa\datasets")
    )
    task = "CloseToasterOvenDoor"
    try:
        task_dir = _cache.resolve_task_dir(datasets_root, task, split="pretrain", source="human")
    except FileNotFoundError:
        pytest.skip(f"downloaded dataset not found for {task} under {datasets_root}")

    ep_dir = task_dir / "extras" / "episode_000000"
    table = pq.read_table(task_dir / "data" / "chunk-000" / "episode_000000.parquet")
    states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)

    expected_imgs = {}
    for cam, video_key in _contract.CAMERAS.items():
        vid = task_dir / "videos" / "chunk-000" / video_key / "episode_000000.mp4"
        with av.open(str(vid)) as container:
            first_frame = next(container.decode(video=0))
            expected_imgs[cam] = first_frame.to_ndarray(format="rgb24")

    with _env.RoboCasaEnv(task, split="pretrain") as live_env:
        obs0 = live_env.reset_from_extras(ep_dir)
        assert np.allclose(obs0.state, states[0], atol=1e-4)
        for cam in _contract.CAMERAS:
            live_img = getattr(obs0, cam).astype(np.float32)
            diff = float(np.abs(live_img - expected_imgs[cam].astype(np.float32)).mean())
            assert diff < 15.0, f"{cam} frame 0 mean abs diff too high: {diff:.2f}"

        reached_success = False
        for action in actions:
            _, success, _ = live_env.step(action)
            if success:
                reached_success = True
                break
        assert reached_success, "replaying ground-truth Parquet actions did not reach task success"


class _FakeRawEnv:
    def __init__(self) -> None:
        self.rng: Any = None
        self.reset_count = 0
        self.last_action: np.ndarray | None = None
        self.closed = False

    def reset(self) -> dict[str, np.ndarray]:
        self.reset_count += 1
        return self._make_obs()

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, dict[str, Any]]:
        self.last_action = np.array(action, copy=True)
        return self._make_obs(), 1.0, False, {}

    def _check_success(self) -> bool:
        return True

    def get_ep_meta(self) -> dict[str, Any]:
        return {"lang": "open the cabinet"}

    def close(self) -> None:
        self.closed = True

    def _make_obs(self) -> dict[str, np.ndarray]:
        img = np.zeros((_contract.IMAGE_SIZE, _contract.IMAGE_SIZE, 3), dtype=np.uint8)
        img[0] = 10
        img[-1] = 200
        return {
            "robot0_base_pos": np.array([1.0, 2.0, 3.0]),
            "robot0_base_quat": np.array([4.0, 5.0, 6.0, 7.0]),
            "robot0_base_to_eef_pos": np.array([8.0, 9.0, 10.0]),
            "robot0_base_to_eef_quat": np.array([11.0, 12.0, 13.0, 14.0]),
            "robot0_gripper_qpos": np.array([15.0, 16.0]),
            "robot0_agentview_left_image": img,
            "robot0_agentview_right_image": img,
            "robot0_eye_in_hand_image": img,
        }

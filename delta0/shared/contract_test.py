"""Tests for the canonical PandaOmron RoboCasa365 state, image, and action contract."""

import copy

import numpy as np
import pytest

from delta0.shared import contract as _contract

_VALID_MODALITY = {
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


def test_action_round_trip_matches_modality_json() -> None:
    modality_action = np.arange(_contract.ACTION_DIM, dtype=np.float32)

    env_action = _contract.modality_action_to_env(modality_action)

    expected_env = np.array([5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4], dtype=np.float32)
    assert env_action.dtype == np.float32
    assert np.array_equal(env_action, expected_env)
    assert np.array_equal(_contract.env_action_to_modality(env_action), modality_action)


def test_action_conversion_supports_batched_arrays() -> None:
    rng = np.random.default_rng(0)
    batch = rng.uniform(-1.0, 1.0, size=(2, _contract.HORIZON, _contract.ACTION_DIM)).astype(np.float64)
    snapshot = batch.copy()

    env_batch = _contract.modality_action_to_env(batch)
    back = _contract.env_action_to_modality(env_batch)

    assert np.array_equal(batch, snapshot)
    assert env_batch.shape == (2, _contract.HORIZON, _contract.ACTION_DIM)
    assert env_batch.dtype == np.float32
    assert np.allclose(back, batch.astype(np.float32))

    with pytest.raises(ValueError, match="expected trailing dim 12"):
        _contract.modality_action_to_env(np.zeros((11,), dtype=np.float32))
    with pytest.raises(ValueError, match="expected trailing dim 12"):
        _contract.env_action_to_modality(np.zeros((2, 10), dtype=np.float32))


def test_extract_state_matches_modality_slices() -> None:
    raw_obs = {
        "robot0_base_pos": np.array([1.0, 2.0, 3.0], dtype=np.float64),
        "robot0_base_quat": np.array([4.0, 5.0, 6.0, 7.0], dtype=np.float64),
        "robot0_base_to_eef_pos": np.array([8.0, 9.0, 10.0], dtype=np.float64),
        "robot0_base_to_eef_quat": np.array([11.0, 12.0, 13.0, 14.0], dtype=np.float64),
        "robot0_gripper_qpos": np.array([15.0, 16.0], dtype=np.float64),
    }

    state = _contract.extract_state(raw_obs)

    assert state.shape == (_contract.STATE_DIM,)
    assert state.dtype == np.float32
    assert np.array_equal(state, np.arange(1.0, 17.0, dtype=np.float32))


def test_extract_images_flips_and_is_contiguous() -> None:
    raw_obs = {}
    for idx, env_key in enumerate(_contract.ENV_CAMERA_KEYS.values()):
        img = np.zeros((_contract.IMAGE_SIZE, _contract.IMAGE_SIZE, 3), dtype=np.uint8)
        img[0] = idx + 10
        img[-1] = idx + 100
        raw_obs[env_key] = img

    images = _contract.extract_images(raw_obs)

    assert set(images.keys()) == set(_contract.CAMERAS.keys())
    for idx, cam in enumerate(_contract.CAMERAS):
        out = images[cam]
        assert out.shape == (_contract.IMAGE_SIZE, _contract.IMAGE_SIZE, 3)
        assert out.dtype == np.uint8
        assert out.flags["C_CONTIGUOUS"]
        assert np.all(out[0] == idx + 100)
        assert np.all(out[-1] == idx + 10)


def test_validate_modality_rejects_drift() -> None:
    _contract.validate_modality(_VALID_MODALITY)

    bad_action = copy.deepcopy(_VALID_MODALITY)
    bad_action["action"]["gripper_close"]["start"] = 10
    with pytest.raises(ValueError, match="action"):
        _contract.validate_modality(bad_action)

    bad_state = copy.deepcopy(_VALID_MODALITY)
    bad_state["state"]["base_position"]["end"] = 4
    with pytest.raises(ValueError, match="state"):
        _contract.validate_modality(bad_state)

    bad_video = copy.deepcopy(_VALID_MODALITY)
    del bad_video["video"]["robot0_eye_in_hand"]
    with pytest.raises(ValueError, match="video"):
        _contract.validate_modality(bad_video)

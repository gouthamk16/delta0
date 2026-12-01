"""Canonical PandaOmron RoboCasa365 task list, cameras, state layout, and action permutation."""

from collections.abc import Mapping
from typing import Any

import numpy as np

ATOMIC_SEEN_TASKS: tuple[str, ...] = (
    "CloseBlenderLid",
    "CloseFridge",
    "CloseToasterOvenDoor",
    "CoffeeSetupMug",
    "NavigateKitchen",
    "OpenCabinet",
    "OpenDrawer",
    "OpenStandMixerHead",
    "PickPlaceCounterToCabinet",
    "PickPlaceCounterToStove",
    "PickPlaceDrawerToCounter",
    "PickPlaceSinkToCounter",
    "PickPlaceToasterToCounter",
    "SlideDishwasherRack",
    "TurnOffStove",
    "TurnOnElectricKettle",
    "TurnOnMicrowave",
    "TurnOnSinkFaucet",
)  # 18 official RoboCasa365 atomic_seen tasks

CAMERAS: dict[str, str] = {
    "agentview_left": "observation.images.robot0_agentview_left",
    "agentview_right": "observation.images.robot0_agentview_right",
    "eye_in_hand": "observation.images.robot0_eye_in_hand",
}  # short cache name -> LeRobot video key

ENV_CAMERA_KEYS: dict[str, str] = {
    "agentview_left": "robot0_agentview_left_image",
    "agentview_right": "robot0_agentview_right_image",
    "eye_in_hand": "robot0_eye_in_hand_image",
}  # short cache name -> robosuite obs key

IMAGE_SIZE: int = 256  # native RoboCasa365 RGB height and width
CONTROL_HZ: int = 20  # RoboCasa365 control frequency
STATE_DIM: int = 16  # PandaOmron modality state dimension
ACTION_DIM: int = 12  # PandaOmron action dimension
HORIZON: int = 16  # default action chunk length
CONTROL_MODE_SLICE: slice = slice(4, 5)  # binary base-mode dim in modality order
GRIPPER_SLICE: slice = slice(11, 12)  # binary gripper dim in modality order

STATE_SLICES: tuple[tuple[str, str, int, int], ...] = (
    ("base_position", "robot0_base_pos", 0, 3),
    ("base_rotation", "robot0_base_quat", 3, 7),
    ("end_effector_position_relative", "robot0_base_to_eef_pos", 7, 10),
    ("end_effector_rotation_relative", "robot0_base_to_eef_quat", 10, 14),
    ("gripper_qpos", "robot0_gripper_qpos", 14, 16),
)  # (modality_key, robosuite_key, start, end)

ACTION_MODALITY_SLICES: tuple[tuple[str, int, int], ...] = (
    ("base_motion", 0, 4),
    ("control_mode", 4, 5),
    ("end_effector_position", 5, 8),
    ("end_effector_rotation", 8, 11),
    ("gripper_close", 11, 12),
)  # (modality_key, start, end) in LeRobot Parquet order

# Modality [base(0:4), mode(4:5), eef_pos(5:8), eef_rot(8:11), gripper(11:12)]
# <-> Env  [eef_pos(0:3), eef_rot(3:6), gripper(6:7), base(7:11), mode(11:12)].
MODALITY_TO_ENV_IDX: tuple[int, ...] = (5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4)  # modality -> robosuite env.step
ENV_TO_MODALITY_IDX: tuple[int, ...] = (7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6)  # robosuite env.step -> modality


def extract_state(raw_obs: Mapping[str, np.ndarray]) -> np.ndarray:
    """Robosuite obs dict -> (16,) float32 state in PandaOmron modality order."""
    out = np.empty(STATE_DIM, dtype=np.float32)
    for _, env_key, start, end in STATE_SLICES:
        val = np.asarray(raw_obs[env_key], dtype=np.float32).reshape(-1)
        if val.shape[0] != end - start:
            raise ValueError(f"{env_key}: expected {end - start} values, got {val.shape[0]}")
        out[start:end] = val
    return out


def extract_images(raw_obs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Robosuite obs dict -> {cam: (256, 256, 3) uint8} top-down RGB images."""
    out: dict[str, np.ndarray] = {}
    for cam, env_key in ENV_CAMERA_KEYS.items():
        img = np.asarray(raw_obs[env_key], dtype=np.uint8)
        if img.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
            raise ValueError(f"{env_key}: expected ({IMAGE_SIZE}, {IMAGE_SIZE}, 3), got {img.shape}")
        # Robosuite OpenGL renders upside-down relative to RoboCasa365 MP4 frames.
        out[cam] = np.ascontiguousarray(img[::-1, :, :])
    return out


def modality_action_to_env(action: np.ndarray) -> np.ndarray:
    """Action (..., 12) in modality order -> (..., 12) float32 in robosuite env order."""
    arr = _check_action(action)
    return np.ascontiguousarray(arr[..., MODALITY_TO_ENV_IDX], dtype=np.float32)


def env_action_to_modality(action: np.ndarray) -> np.ndarray:
    """Action (..., 12) in robosuite env order -> (..., 12) float32 in modality order."""
    arr = _check_action(action)
    return np.ascontiguousarray(arr[..., ENV_TO_MODALITY_IDX], dtype=np.float32)


def validate_modality(modality: Mapping[str, Any]) -> None:
    """Verify a dataset meta/modality.json matches the PandaOmron state, action, and video contract."""
    state_spec = modality.get("state", {})
    for key, _, start, end in STATE_SLICES:
        entry = state_spec.get(key)
        if entry is None or entry.get("start") != start or entry.get("end") != end:
            raise ValueError(f"state modality mismatch for {key}: expected [{start}:{end}], got {entry}")

    action_spec = modality.get("action", {})
    for key, start, end in ACTION_MODALITY_SLICES:
        entry = action_spec.get(key)
        if entry is None or entry.get("start") != start or entry.get("end") != end:
            raise ValueError(f"action modality mismatch for {key}: expected [{start}:{end}], got {entry}")

    video_spec = modality.get("video", {})
    video_keys = {entry.get("original_key") for entry in video_spec.values() if isinstance(entry, Mapping)}
    missing = set(CAMERAS.values()) - video_keys
    if missing:
        raise ValueError(f"video modality missing required cameras: {sorted(missing)}")


def _check_action(action: np.ndarray) -> np.ndarray:
    arr = np.asarray(action, dtype=np.float32)
    if arr.ndim < 1 or arr.shape[-1] != ACTION_DIM:
        raise ValueError(f"action shape {arr.shape}: expected trailing dim {ACTION_DIM}")
    return arr

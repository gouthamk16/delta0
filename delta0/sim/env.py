"""RoboCasa365 MuJoCo environment wrapper aligned to the delta0 PandaOmron contract."""

import dataclasses
import gzip
import json
import pathlib
from typing import Any

import numpy as np

from delta0.shared import contract as _contract

CAMERA_NAMES: tuple[str, ...] = (
    "robot0_agentview_left",
    "robot0_agentview_right",
    "robot0_eye_in_hand",
)  # robosuite camera names matching contract.CAMERAS


@dataclasses.dataclass(frozen=True)
class Observation:
    """One closed-loop environment step: three (256, 256, 3) top-down RGB images, (16,) state, instruction."""

    agentview_left: np.ndarray
    agentview_right: np.ndarray
    eye_in_hand: np.ndarray
    state: np.ndarray
    instruction: str


def get_task_horizon(task: str) -> int:
    """Return the official RoboCasa365 maximum control step horizon for a task."""
    # Lazy import keeps unit tests free of MuJoCo / RoboCasa startup.
    from robocasa.utils import dataset_registry as _registry  # noqa: PLC0415

    if task in _registry.ATOMIC_TASK_DATASETS:
        return int(_registry.ATOMIC_TASK_DATASETS[task]["horizon"])
    if task in _registry.COMPOSITE_TASK_DATASETS:
        return int(_registry.COMPOSITE_TASK_DATASETS[task]["horizon"])
    raise ValueError(f"unknown RoboCasa365 task: {task}")


class RoboCasaEnv:
    """Closed-loop RoboCasa365 environment wrapper with order-independent seeding."""

    def __init__(
        self,
        task: str,
        *,
        split: str = "target",
        obj_registries: tuple[str, ...] = ("objaverse", "lightwheel"),
        seed: int = 0,
        _raw_env: Any = None,
    ) -> None:
        self.task = task
        self.split = split
        if _raw_env is not None:
            self._env = _raw_env
        else:
            from robocasa.utils import env_utils as _env_utils  # noqa: PLC0415

            self._env = _env_utils.create_env(
                env_name=task,
                robots="PandaOmron",
                camera_names=list(CAMERA_NAMES),
                camera_widths=_contract.IMAGE_SIZE,
                camera_heights=_contract.IMAGE_SIZE,
                seed=seed,
                render_onscreen=False,
                split=split,
                obj_registries=list(obj_registries),
            )

    def reset(self, *, seed: int | None = None) -> Observation:
        """Reset layout and robot state deterministically for the given seed -> Observation."""
        if seed is not None:
            self._env.rng = np.random.default_rng(seed)
        raw_obs = self._env.reset()
        return _to_observation(self._env, raw_obs)

    def step(self, modality_action: np.ndarray) -> tuple[Observation, bool, bool]:
        """Action (12,) in modality order -> (Observation, success, done)."""
        arr = np.asarray(modality_action, dtype=np.float32)
        if arr.shape != (_contract.ACTION_DIM,):
            raise ValueError(f"expected modality action shape ({_contract.ACTION_DIM},), got {arr.shape}")
        env_action = np.clip(_contract.modality_action_to_env(arr), -1.0, 1.0)
        raw_obs, _, done, _ = self._env.step(env_action)
        success = bool(self._env._check_success())  # noqa: SLF001
        return _to_observation(self._env, raw_obs), success, bool(done)

    def reset_from_extras(self, ep_dir: pathlib.Path) -> Observation:
        """Restore exact MuJoCo scene and frame-0 state from a RoboCasa LeRobot extras/episode_XXXXXX dir."""
        ep_meta = json.loads((ep_dir / "ep_meta.json").read_text(encoding="utf-8"))
        with gzip.open(ep_dir / "model.xml.gz", "rt", encoding="utf-8") as fh:
            xml_str = fh.read()
        states = np.load(ep_dir / "states.npz")["states"]

        self._env.set_ep_meta(ep_meta)
        self._env.reset()
        # reset_from_xml_string runs edit_model_xml via robosuite's xml_processors.
        self._env.reset_from_xml_string(xml_str)
        self._env.sim.reset()
        self._env.sim.set_state_from_flattened(states[0])
        self._env.sim.forward()
        if hasattr(self._env, "update_state"):
            self._env.update_state()

        raw_obs = self._env._get_observations(force_update=True)  # noqa: SLF001
        return _to_observation(self._env, raw_obs)

    def close(self) -> None:
        """Release the underlying MuJoCo simulator and offscreen renderer."""
        self._env.close()

    def __enter__(self) -> "RoboCasaEnv":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _to_observation(raw_env: Any, raw_obs: dict[str, np.ndarray]) -> Observation:
    images = _contract.extract_images(raw_obs)
    state = _contract.extract_state(raw_obs)
    instruction = str(raw_env.get_ep_meta().get("lang", ""))
    return Observation(
        agentview_left=images["agentview_left"],
        agentview_right=images["agentview_right"],
        eye_in_hand=images["eye_in_hand"],
        state=state,
        instruction=instruction,
    )

"""Paired-seed closed-loop RoboCasa365 evaluation runner."""

from collections.abc import Callable
import dataclasses
import time
from typing import Any, Protocol

import numpy as np
import tyro

from delta0.shared import contract as _contract
from delta0.sim import env as _env


class Policy(Protocol):
    """Per-step closed-loop policy interface; owns its own history buffer and chunk queue."""

    def reset(self, instruction: str) -> None: ...

    def act(self, obs: _env.Observation) -> np.ndarray: ...  # (12,) float32 modality order


class ZeroPolicy:
    """Trivial zero-action policy for end-to-end eval harness verification."""

    def reset(self, instruction: str) -> None:
        del instruction

    def act(self, obs: _env.Observation) -> np.ndarray:
        """Observation -> zero (12,) float32 action in modality order."""
        del obs
        return np.zeros(_contract.ACTION_DIM, dtype=np.float32)


@dataclasses.dataclass(frozen=True)
class EvalConfig:
    """Configuration for paired-seed closed-loop evaluation on RoboCasa365."""

    tasks: tuple[str, ...] = _contract.ATOMIC_SEEN_TASKS  # tasks to evaluate
    splits: tuple[str, ...] = ("pretrain", "target")  # RoboCasa splits (seen vs unseen)
    episodes_per_task: int = 10  # paired seeds per (split, task)
    seed_offset: int = 0  # starting seed for paired episodes
    max_steps: int | None = None  # override per-task horizon when set (for quick smoke runs)
    obj_registries: tuple[str, ...] = ("objaverse", "lightwheel")  # RoboCasa object registries
    policy: str = "zero"  # policy identifier ("zero" in phase 1; checkpoint path later)


def run_eval(
    cfg: EvalConfig,
    policy: Policy,
    *,
    env_factory: Callable[..., Any] | None = None,
) -> dict[str, float]:
    """Run paired-seed rollouts across all splits and tasks -> {split/task: rate, split: mean_rate}."""
    make_env = env_factory or _default_env_factory
    rates: dict[str, float] = {}

    for split in cfg.splits:
        split_rates: list[float] = []
        for task in cfg.tasks:
            horizon = cfg.max_steps if cfg.max_steps is not None else _env.get_task_horizon(task)
            rate = _eval_task(cfg, policy, make_env, split=split, task=task, horizon=horizon)
            rates[f"{split}/{task}"] = rate
            split_rates.append(rate)

        mean_rate = float(np.mean(split_rates)) if split_rates else 0.0
        rates[split] = mean_rate
        print(f"EVAL_SPLIT split={split} mean_rate={mean_rate:.3f}")

    return rates


def _eval_task(
    cfg: EvalConfig,
    policy: Policy,
    make_env: Callable[..., Any],
    *,
    split: str,
    task: str,
    horizon: int,
) -> float:
    t0 = time.perf_counter()
    wins = 0
    total_steps = 0
    sim_env = make_env(task, split=split, obj_registries=cfg.obj_registries)
    try:
        for seed in range(cfg.seed_offset, cfg.seed_offset + cfg.episodes_per_task):
            obs = sim_env.reset(seed=seed)
            policy.reset(obs.instruction)
            for _ in range(horizon):
                action = policy.act(obs)
                obs, success, done = sim_env.step(action)
                total_steps += 1
                if success:
                    wins += 1
                    break
                if done:
                    break
    finally:
        sim_env.close()

    rate = wins / cfg.episodes_per_task if cfg.episodes_per_task > 0 else 0.0
    dt = time.perf_counter() - t0
    print(
        f"EVAL split={split} task={task} success={wins}/{cfg.episodes_per_task} rate={rate:.3f} steps={total_steps} wall_s={dt:.1f}"
    )
    return rate


def _default_env_factory(
    task: str,
    *,
    split: str,
    obj_registries: tuple[str, ...],
) -> _env.RoboCasaEnv:
    return _env.RoboCasaEnv(task, split=split, obj_registries=obj_registries)


def _load_policy(name: str) -> Policy:
    if name == "zero":
        return ZeroPolicy()
    raise ValueError(f"unsupported policy {name!r}; only 'zero' is available in phase 1")


if __name__ == "__main__":
    cfg = tyro.cli(EvalConfig)
    run_eval(cfg, _load_policy(cfg.policy))

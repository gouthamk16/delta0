"""Tests for the paired-seed RoboCasa365 closed-loop evaluation runner."""

import numpy as np
import pytest

from delta0.shared import contract as _contract
from delta0.sim import env as _env
from delta0.sim import eval as _eval


def test_eval_runs_paired_seeds_and_reports_rates(capsys: pytest.CaptureFixture[str]) -> None:
    created: list[_FakeEnv] = []

    def factory(task: str, *, split: str, obj_registries: tuple[str, ...]) -> _FakeEnv:
        fake = _FakeEnv(task, split, win_seeds={10} if split == "pretrain" else set())
        created.append(fake)
        return fake

    policy = _CountingPolicy()
    cfg = _eval.EvalConfig(
        tasks=("TaskA",),
        splits=("pretrain", "target"),
        episodes_per_task=2,
        seed_offset=10,
        max_steps=4,
    )

    rates = _eval.run_eval(cfg, policy, env_factory=factory)

    # One env per (split, task), both closed cleanly.
    assert len(created) == 2
    assert all(e.closed for e in created)
    assert created[0].seeds == [10, 11]
    assert created[1].seeds == [10, 11]
    # Pretrain seed 10 succeeds on step 2 (early stop), seed 11 runs 4 steps; target runs 4 + 4 steps -> 14 act calls.
    assert policy.act_calls == 2 + 4 + 4 + 4
    assert policy.reset_calls == 4
    assert rates == {"pretrain/TaskA": 0.5, "pretrain": 0.5, "target/TaskA": 0.0, "target": 0.0}

    out = capsys.readouterr().out
    assert "EVAL split=pretrain task=TaskA success=1/2 rate=0.500" in out
    assert "EVAL_SPLIT split=pretrain mean_rate=0.500" in out
    assert "EVAL split=target task=TaskA success=0/2 rate=0.000" in out


def test_eval_closes_env_on_policy_exception() -> None:
    created: list[_FakeEnv] = []

    def factory(task: str, *, split: str, obj_registries: tuple[str, ...]) -> _FakeEnv:
        fake = _FakeEnv(task, split, win_seeds=set())
        created.append(fake)
        return fake

    cfg = _eval.EvalConfig(tasks=("TaskA",), splits=("pretrain",), episodes_per_task=1, max_steps=5)
    with pytest.raises(RuntimeError, match="boom"):
        _eval.run_eval(cfg, _ExplodingPolicy(), env_factory=factory)

    assert len(created) == 1
    assert created[0].closed is True


@pytest.mark.sim
def test_eval_live_smoke_zero_policy() -> None:
    cfg = _eval.EvalConfig(
        tasks=("PickPlaceCounterToCabinet",),
        splits=("pretrain", "target"),
        episodes_per_task=1,
        max_steps=5,
        obj_registries=("lightwheel",),
    )

    rates = _eval.run_eval(cfg, _eval.ZeroPolicy())

    assert rates["pretrain/PickPlaceCounterToCabinet"] == 0.0
    assert rates["target/PickPlaceCounterToCabinet"] == 0.0


class _FakeEnv:
    def __init__(self, task: str, split: str, *, win_seeds: set[int]) -> None:
        self.task = task
        self.split = split
        self.win_seeds = win_seeds
        self.seeds: list[int] = []
        self.closed = False
        self._step_num = 0
        self._cur_seed = -1

    def reset(self, *, seed: int | None = None) -> _env.Observation:
        assert seed is not None
        self.seeds.append(seed)
        self._cur_seed = seed
        self._step_num = 0
        return _dummy_obs(f"{self.task} seed {seed}")

    def step(self, modality_action: np.ndarray) -> tuple[_env.Observation, bool, bool]:
        assert modality_action.shape == (_contract.ACTION_DIM,)
        self._step_num += 1
        success = self._cur_seed in self.win_seeds and self._step_num >= 2
        return _dummy_obs(f"{self.task} seed {self._cur_seed}"), success, False

    def close(self) -> None:
        self.closed = True


class _CountingPolicy:
    def __init__(self) -> None:
        self.reset_calls = 0
        self.act_calls = 0

    def reset(self, instruction: str) -> None:
        self.reset_calls += 1

    def act(self, obs: _env.Observation) -> np.ndarray:
        self.act_calls += 1
        return np.zeros(_contract.ACTION_DIM, dtype=np.float32)


class _ExplodingPolicy:
    def __init__(self) -> None:
        self.steps = 0

    def reset(self, instruction: str) -> None:
        self.steps = 0

    def act(self, obs: _env.Observation) -> np.ndarray:
        self.steps += 1
        if self.steps >= 2:
            raise RuntimeError("boom")
        return np.zeros(_contract.ACTION_DIM, dtype=np.float32)


def _dummy_obs(instruction: str) -> _env.Observation:
    img = np.zeros((_contract.IMAGE_SIZE, _contract.IMAGE_SIZE, 3), dtype=np.uint8)
    return _env.Observation(
        agentview_left=img,
        agentview_right=img,
        eye_in_hand=img,
        state=np.zeros(_contract.STATE_DIM, dtype=np.float32),
        instruction=instruction,
    )

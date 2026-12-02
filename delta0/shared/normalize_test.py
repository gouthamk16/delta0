"""Tests for dual z-score and quantile normalization statistics."""

import pytest
import torch

from delta0.shared import contract as _contract
from delta0.shared import normalize as _normalize


def test_std_is_clamped_away_from_zero() -> None:
    state = torch.randn(32, _contract.STATE_DIM)
    state[:, 0] = 3.5
    action = torch.randn(32, _contract.HORIZON, _contract.ACTION_DIM)
    action[:, :, 4] = -1.0

    stats = _normalize.NormStats.from_tensors(state, action)

    min_f32 = torch.tensor(_normalize.MIN_SCALE, dtype=torch.float32)
    assert stats.state_std[0] >= min_f32
    assert stats.action_std[4] >= min_f32
    assert torch.isfinite(stats.normalize_state(state)).all()
    assert torch.isfinite(stats.normalize_action(action)).all()


def test_quantile_constant_dim_stays_finite() -> None:
    state = torch.randn(32, _contract.STATE_DIM)
    state[:, 2] = 5.0
    action = torch.randn(32, _contract.HORIZON, _contract.ACTION_DIM)
    action[:, :, 4] = -1.0

    stats = _normalize.NormStats.from_tensors(state, action)
    norm_state = stats.normalize_state_quantile(state)
    norm_action = stats.normalize_action_quantile(action)
    back_action = stats.unnormalize_action_quantile(norm_action)

    assert torch.isfinite(norm_state).all()
    assert torch.isfinite(norm_action).all()
    assert torch.allclose(norm_state[:, 2], torch.zeros(32))
    assert torch.allclose(norm_action[:, :, 4], torch.zeros(32, _contract.HORIZON))
    assert torch.allclose(back_action[:, :, 4], action[:, :, 4], atol=1e-5)


def test_zscore_and_quantile_round_trip() -> None:
    gen = torch.Generator().manual_seed(0)
    state = torch.randn(64, _contract.STATE_DIM, generator=gen) * 2.0 + 1.0
    action = torch.randn(64, _contract.HORIZON, _contract.ACTION_DIM, generator=gen) * 0.5 - 0.25

    stats = _normalize.NormStats.from_tensors(state, action)

    assert torch.allclose(stats.unnormalize_action(stats.normalize_action(action)), action, atol=1e-5)
    assert torch.allclose(stats.unnormalize_action_quantile(stats.normalize_action_quantile(action)), action, atol=1e-5)
    assert torch.allclose(stats.normalize_action_quantile(stats.action_q01), torch.full((_contract.ACTION_DIM,), -1.0))
    assert torch.allclose(stats.normalize_action_quantile(stats.action_q99), torch.full((_contract.ACTION_DIM,), 1.0))


def test_dict_round_trip_preserves_values() -> None:
    gen = torch.Generator().manual_seed(1)
    state = torch.randn(16, _contract.STATE_DIM, generator=gen)
    action = torch.randn(16, _contract.ACTION_DIM, generator=gen)
    stats = _normalize.NormStats.from_tensors(state, action)

    payload = stats.to_dict()
    restored = _normalize.NormStats.from_dict(payload)

    assert all(tensor.device.type == "cpu" for tensor in payload.values())
    for field_name in payload:
        assert torch.equal(getattr(restored, field_name), getattr(stats, field_name))


def test_from_tensors_rejects_wrong_trailing_dim() -> None:
    good_state = torch.zeros(4, _contract.STATE_DIM)
    good_action = torch.zeros(4, _contract.ACTION_DIM)

    with pytest.raises(ValueError, match="state"):
        _normalize.NormStats.from_tensors(torch.zeros(16, 15), good_action)
    with pytest.raises(ValueError, match="action"):
        _normalize.NormStats.from_tensors(good_state, torch.zeros(12, 11))


def test_quantiles_handles_more_than_2_pow_24_rows() -> None:
    # PyTorch torch.quantile raises RuntimeError above 2**24 = 16,777,216 rows; Option 3 exceeds this.
    big = torch.zeros((16_777_217, 1), dtype=torch.float32)

    q01, q99 = _normalize._quantiles(big)

    assert torch.equal(q01, torch.zeros(1))
    assert torch.equal(q99, torch.zeros(1))

"""Per-dimension z-score and quantile normalization statistics for robot state and actions."""

from collections.abc import Mapping
import dataclasses

import numpy as np
import torch

from delta0.shared import contract as _contract

MIN_SCALE: float = 1e-6  # floor for std and quantile half-range to prevent NaN on constant dims


@dataclasses.dataclass
class NormStats:
    """State (16,) and action (12,) z-score and [q01, q99] quantile statistics."""

    state_mean: torch.Tensor
    state_std: torch.Tensor
    state_q01: torch.Tensor
    state_q99: torch.Tensor
    action_mean: torch.Tensor
    action_std: torch.Tensor
    action_q01: torch.Tensor
    action_q99: torch.Tensor

    @classmethod
    def from_tensors(cls, state: torch.Tensor, action: torch.Tensor) -> "NormStats":
        """State (..., 16) and action (..., 12) -> NormStats computed over all leading dims."""
        if state.ndim < 1 or state.shape[-1] != _contract.STATE_DIM:
            raise ValueError(f"state shape {tuple(state.shape)}: expected trailing dim {_contract.STATE_DIM}")
        if action.ndim < 1 or action.shape[-1] != _contract.ACTION_DIM:
            raise ValueError(f"action shape {tuple(action.shape)}: expected trailing dim {_contract.ACTION_DIM}")
        s = state.reshape(-1, _contract.STATE_DIM).float()
        a = action.reshape(-1, _contract.ACTION_DIM).float()

        s_q01, s_q99 = _quantiles(s)
        a_q01, a_q99 = _quantiles(a)

        return cls(
            state_mean=s.mean(dim=0),
            state_std=s.std(dim=0, unbiased=False).clamp(min=MIN_SCALE),
            state_q01=s_q01,
            state_q99=s_q99,
            action_mean=a.mean(dim=0),
            action_std=a.std(dim=0, unbiased=False).clamp(min=MIN_SCALE),
            action_q01=a_q01,
            action_q99=a_q99,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, torch.Tensor]) -> "NormStats":
        """Checkpoint payload dict -> NormStats with float32 CPU tensors."""
        return cls(
            **{f.name: data[f.name].detach().to(device="cpu", dtype=torch.float32) for f in dataclasses.fields(cls)}
        )

    def to_dict(self) -> dict[str, torch.Tensor]:
        """NormStats -> detached float32 CPU tensor dict for checkpoint storage."""
        return {
            f.name: getattr(self, f.name).detach().to(device="cpu", dtype=torch.float32)
            for f in dataclasses.fields(self)
        }

    def to(self, device: torch.device) -> "NormStats":
        """Move all statistic tensors to target device."""
        return NormStats(**{f.name: getattr(self, f.name).to(device) for f in dataclasses.fields(self)})

    def normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        """State (..., 16) -> z-score normalized state (..., 16)."""
        return (state - self.state_mean) / self.state_std

    def normalize_state_quantile(self, state: torch.Tensor) -> torch.Tensor:
        """State (..., 16) -> quantile normalized state (..., 16) mapping [q01, q99] to [-1, 1]."""
        return _to_quantile(state, self.state_q01, self.state_q99)

    def normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        """Action (..., 12) -> z-score normalized action (..., 12)."""
        return (action - self.action_mean) / self.action_std

    def unnormalize_action(self, action: torch.Tensor) -> torch.Tensor:
        """Z-score normalized action (..., 12) -> action (..., 12) in modality order."""
        return action * self.action_std + self.action_mean

    def normalize_action_quantile(self, action: torch.Tensor) -> torch.Tensor:
        """Action (..., 12) -> quantile normalized action (..., 12) mapping [q01, q99] to [-1, 1]."""
        return _to_quantile(action, self.action_q01, self.action_q99)

    def unnormalize_action_quantile(self, action: torch.Tensor) -> torch.Tensor:
        """Quantile normalized action (..., 12) -> action (..., 12) in modality order."""
        return _from_quantile(action, self.action_q01, self.action_q99)


def _quantiles(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # NumPy avoids torch.quantile's 2**24-row cap, which Option 3 action chunks exceed.
    q = np.quantile(x.detach().cpu().numpy(), [0.01, 0.99], axis=0)
    return (
        torch.as_tensor(q[0], dtype=x.dtype, device=x.device),
        torch.as_tensor(q[1], dtype=x.dtype, device=x.device),
    )


def _to_quantile(x: torch.Tensor, q01: torch.Tensor, q99: torch.Tensor) -> torch.Tensor:
    mid = 0.5 * (q01 + q99)
    half = (0.5 * (q99 - q01)).clamp(min=MIN_SCALE)
    return (x - mid) / half


def _from_quantile(x: torch.Tensor, q01: torch.Tensor, q99: torch.Tensor) -> torch.Tensor:
    mid = 0.5 * (q01 + q99)
    half = (0.5 * (q99 - q01)).clamp(min=MIN_SCALE)
    return x * half + mid

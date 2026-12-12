"""Contracts for microbatch weight accumulation, clipping, and seeing-decayed updates."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class AccumulationPlan:
    """Hyperparameters governing effective-batch accumulation and seeing decay schedule."""

    target_effective_obs: int
    clip_norm: float
    base_lr: float
    seeing_decay: float
    l2_reg: float = 0.01


@dataclass(frozen=True)
class MicrobatchGradState:
    """Exact Decimal gradient accumulator across microbatches for one observing session."""

    session_id: str
    version_id: str
    accum_steps: int
    valid_obs_count: int
    feature_sums: tuple[Decimal, Decimal, Decimal, Decimal, Decimal]
    score_sum: Decimal
    seeing_sum: Decimal
    downweight_applied: float = 1.0


@dataclass(frozen=True)
class WeightUpdateResult:
    """Result of applying a clipped, seeing-decayed effective-batch weight update."""

    session_id: str
    version_id: str
    previous_weights: tuple[float, ...]
    new_weights: tuple[float, ...]
    raw_grad_norm: float
    clipped_grad_norm: float
    effective_lr: float
    valid_obs_count: int
    checkpoint_revision: int
    score_digest: str

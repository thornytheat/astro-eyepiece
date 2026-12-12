"""Exact Decimal microbatch accumulation, single-point L2 clipping, and seeing LR decay."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Sequence

from astro_eyepiece.guide_merger.contracts import MergedRankBoard
from astro_eyepiece.mount_ranker.contracts import AccumulationPlan, MicrobatchGradState

AXIS_SIGNS = (Decimal("1"), Decimal("1"), Decimal("1"), Decimal("1"), Decimal("-1"))
WEIGHT_FLOOR = Decimal("0.02")
WEIGHT_CEIL = Decimal("2.50")
MIN_LR = 1e-5


def empty_grad_state(session_id: str, version_id: str) -> MicrobatchGradState:
    """Create a zeroed exact accumulator bound to one session and active rule version."""
    zeros = (Decimal(0), Decimal(0), Decimal(0), Decimal(0), Decimal(0))
    return MicrobatchGradState(
        session_id=session_id,
        version_id=version_id,
        accum_steps=0,
        valid_obs_count=0,
        feature_sums=zeros,
        score_sum=Decimal(0),
        seeing_sum=Decimal(0),
        downweight_applied=1.0,
    )


def accumulate_board_exact(
    state: MicrobatchGradState,
    board: MergedRankBoard,
    downweight_factor: float = 1.0,
) -> MicrobatchGradState:
    """Add exact sufficient statistics from a microbatch board; masked slots never dilute count."""
    if board.session_id != state.session_id:
        raise ValueError(f"Session mismatch in accumulator: {board.session_id} != {state.session_id}")
    if board.version_id != state.version_id:
        raise ValueError(f"Version mismatch in accumulator: {board.version_id} != {state.version_id}")
    if board.total_valid_obs == 0 or downweight_factor <= 0.0:
        return state

    scale = Decimal(f"{min(1.0, max(0.0, downweight_factor)):.8f}")
    with localcontext() as ctx:
        ctx.prec = 34
        new_feats = tuple(
            state.feature_sums[i] + Decimal(board.exact_feature_sums[i]) * scale
            for i in range(5)
        )
        new_score = state.score_sum + Decimal(board.exact_score_sum) * scale
        new_seeing = state.seeing_sum + Decimal(board.exact_seeing_sum)
    return MicrobatchGradState(
        session_id=state.session_id,
        version_id=state.version_id,
        accum_steps=state.accum_steps + 1,
        valid_obs_count=state.valid_obs_count + board.total_valid_obs,
        feature_sums=new_feats,  # type: ignore[arg-type]
        score_sum=new_score,
        seeing_sum=new_seeing,
        downweight_applied=min(state.downweight_applied, downweight_factor),
    )


def compute_seeing_schedule_lr(
    base_lr: float,
    seeing_decay: float,
    mean_seeing_arcsec: float,
    step_count: int,
) -> float:
    """Compute deterministic seeing-aware learning rate schedule."""
    seeing_term = math.exp(-max(0.0, seeing_decay) * max(0.0, mean_seeing_arcsec))
    step_term = 1.0 / (1.0 + 0.05 * max(0, step_count))
    lr = base_lr * seeing_term * step_term
    return round(min(base_lr, max(MIN_LR, lr)), 10)


def compute_clipped_weight_step(
    current_weights: Sequence[float],
    state: MicrobatchGradState,
    plan: AccumulationPlan,
    step_count: int,
) -> tuple[tuple[float, ...], float, float, float]:
    """Normalize accumulated exact gradients by valid_obs_count, clip once, and step weights."""
    if len(current_weights) != 5:
        raise ValueError("Expected exactly 5 optical ranking weights")
    if state.valid_obs_count <= 0:
        return tuple(float(w) for w in current_weights), 0.0, 0.0, 0.0

    with localcontext() as ctx:
        ctx.prec = 34
        n_dec = Decimal(state.valid_obs_count)
        reg_d = Decimal(f"{plan.l2_reg:.10f}")
        w_dec = [Decimal(f"{w:.10f}") for w in current_weights]
        mean_score = state.score_sum / n_dec
        mean_seeing = float((state.seeing_sum / n_dec).quantize(Decimal("1e-8")))

        # Exact linear gradient per effective batch (invariant to microbatch split boundaries)
        grads = [
            AXIS_SIGNS[i] * ((state.feature_sums[i] / n_dec) + Decimal("0.25") * mean_score)
            - reg_d * w_dec[i]
            for i in range(5)
        ]
        norm_sq = sum(g * g for g in grads)
        raw_norm_d = norm_sq.sqrt() if norm_sq > Decimal(0) else Decimal(0)
        clip_d = Decimal(f"{max(1e-6, plan.clip_norm):.10f}")

        if raw_norm_d > clip_d and raw_norm_d > Decimal(0):
            clip_scale = clip_d / raw_norm_d
            clipped_grads = [g * clip_scale for g in grads]
            clipped_norm_d = clip_d
        else:
            clipped_grads = grads
            clipped_norm_d = raw_norm_d

        eff_lr = compute_seeing_schedule_lr(
            base_lr=plan.base_lr,
            seeing_decay=plan.seeing_decay,
            mean_seeing_arcsec=mean_seeing,
            step_count=step_count,
        )
        lr_d = Decimal(f"{eff_lr:.10f}")

        updated: list[float] = []
        for i in range(5):
            candidate_w = w_dec[i] + lr_d * clipped_grads[i]
            bounded = min(WEIGHT_CEIL, max(WEIGHT_FLOOR, candidate_w))
            updated.append(float(bounded.quantize(Decimal("1e-10"))))

    return (
        tuple(updated),
        float(raw_norm_d.quantize(Decimal("1e-10"))),
        float(clipped_norm_d.quantize(Decimal("1e-10"))),
        eff_lr,
    )

"""Arbitration kernel for sky brightness quarantine, score drift bounds, and late reviews."""

from __future__ import annotations

from astro_eyepiece.ephem_store.contracts import OpticRuleVersion
from astro_eyepiece.guide_merger.contracts import MergedRankBoard
from astro_eyepiece.seeing_guard.contracts import DriftVerdict, QuarantineDecision

SEVERE_SQM_MARGIN = 1.5
SOFT_SEEING_LIMIT = 4.2
HARD_SEEING_LIMIT = 6.0
DRIFT_DENOM_FLOOR = 1e-4


def evaluate_sky_quality(
    shard_id: str,
    board: MergedRankBoard,
    rule: OpticRuleVersion,
) -> QuarantineDecision:
    """Detect light-polluted or high-turbulence shards and assign downweight or quarantine."""
    if board.total_valid_obs == 0:
        return QuarantineDecision(
            shard_id=shard_id,
            session_id=board.session_id,
            version_id=board.version_id,
            sky_sqm_min=0.0,
            seeing_max=0.0,
            downweight_factor=0.0,
            quarantined=True,
            reason="empty_valid_observations",
        )

    sqm_min = board.min_sky_sqm
    seeing_max = board.max_seeing_arcsec
    severe_sqm_cut = rule.sky_sqm_floor - SEVERE_SQM_MARGIN

    if sqm_min < severe_sqm_cut:
        return QuarantineDecision(
            shard_id=shard_id,
            session_id=board.session_id,
            version_id=board.version_id,
            sky_sqm_min=sqm_min,
            seeing_max=seeing_max,
            downweight_factor=0.0,
            quarantined=True,
            reason=f"severe_light_pollution_sqm={sqm_min:.2f}<{severe_sqm_cut:.2f}",
        )

    if seeing_max > HARD_SEEING_LIMIT:
        return QuarantineDecision(
            shard_id=shard_id,
            session_id=board.session_id,
            version_id=board.version_id,
            sky_sqm_min=sqm_min,
            seeing_max=seeing_max,
            downweight_factor=0.0,
            quarantined=True,
            reason=f"extreme_seeing_turbulence={seeing_max:.2f}>{HARD_SEEING_LIMIT:.2f}",
        )

    factor = 1.0
    reasons: list[str] = []
    if sqm_min < rule.sky_sqm_floor:
        deficit = rule.sky_sqm_floor - sqm_min
        sqm_factor = max(0.15, 1.0 - (deficit / SEVERE_SQM_MARGIN) * 0.85)
        factor = min(factor, sqm_factor)
        reasons.append(f"moderate_light_pollution_sqm={sqm_min:.2f}")

    if seeing_max > SOFT_SEEING_LIMIT:
        excess = seeing_max - SOFT_SEEING_LIMIT
        see_factor = max(0.20, 1.0 - (excess / (HARD_SEEING_LIMIT - SOFT_SEEING_LIMIT)) * 0.80)
        factor = min(factor, see_factor)
        reasons.append(f"elevated_seeing={seeing_max:.2f}")

    return QuarantineDecision(
        shard_id=shard_id,
        session_id=board.session_id,
        version_id=board.version_id,
        sky_sqm_min=sqm_min,
        seeing_max=seeing_max,
        downweight_factor=round(factor, 6),
        quarantined=False,
        reason=";".join(reasons) if reasons else "clear_sky_nominal",
    )


def evaluate_cross_batch_drift(
    session_id: str,
    version_id: str,
    baseline_score: float | None,
    candidate_score: float,
    tolerance: float,
) -> DriftVerdict:
    """Compare candidate aggregate score against prior session baseline within tolerance."""
    if baseline_score is None:
        return DriftVerdict(
            session_id=session_id,
            version_id=version_id,
            baseline_score=candidate_score,
            candidate_score=candidate_score,
            abs_drift=0.0,
            rel_drift=0.0,
            tolerance=tolerance,
            exceeded=False,
            action="accept",
            reason="initial_session_baseline",
        )

    abs_drift = abs(candidate_score - baseline_score)
    denom = max(abs(baseline_score), DRIFT_DENOM_FLOOR)
    rel_drift = abs_drift / denom
    exceeded = rel_drift > tolerance and abs_drift > tolerance * 0.5
    if exceeded:
        action = "rollback_required" if rel_drift > tolerance * 3.0 else "quarantine"
        reason = f"score_drift_exceeded_rel={rel_drift:.4f}>tol={tolerance:.4f}"
    else:
        action = "accept"
        reason = "within_drift_tolerance"

    return DriftVerdict(
        session_id=session_id,
        version_id=version_id,
        baseline_score=round(baseline_score, 8),
        candidate_score=round(candidate_score, 8),
        abs_drift=round(abs_drift, 8),
        rel_drift=round(rel_drift, 8),
        tolerance=tolerance,
        exceeded=exceeded,
        action=action,
        reason=reason,
    )

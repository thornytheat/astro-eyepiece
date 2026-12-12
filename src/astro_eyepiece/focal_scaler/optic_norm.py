"""Precision optical normalization kernel with cloud sentinel and zero-variance guards."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Sequence

from astro_eyepiece.focal_scaler.contracts import (
    AXIS_NAMES,
    AxisMoments,
    OpticalReferenceStats,
    ScaledCandidateVector,
)
from astro_eyepiece.frame_catalog.contracts import EyepieceCandidate, PackedCandidateShard

ZERO_VAR_EPS = Decimal("1e-12")
SOFT_Z_LIMIT = 3.5
HARD_Z_CAP = 6.0
SENTINEL_MAG_FLOOR = -90.0


def is_usable_optical_record(cand: EyepieceCandidate, slot_valid: bool) -> bool:
    """Double-check slot mask plus cloud/optical sentinels before scaling."""
    if not slot_valid or cand.is_padding or cand.cloud_obscured:
        return False
    vals = (
        cand.focal_mm,
        cand.afov_deg,
        cand.exit_pupil_mm,
        cand.limiting_mag,
        cand.guide_rms,
        cand.seeing_arcsec,
        cand.sky_sqm,
    )
    if not all(math.isfinite(v) for v in vals):
        return False
    if cand.focal_mm <= 0.0 or cand.afov_deg <= 0.0 or cand.exit_pupil_mm <= 0.0:
        return False
    return cand.limiting_mag > SENTINEL_MAG_FLOOR and cand.guide_rms >= 0.0 and cand.seeing_arcsec > 0.0


def _extract_decimal_axes(cand: EyepieceCandidate) -> tuple[Decimal, Decimal, Decimal, Decimal, Decimal]:
    return (
        Decimal(f"{cand.focal_mm:.8f}"),
        Decimal(f"{cand.afov_deg:.8f}"),
        Decimal(f"{cand.exit_pupil_mm:.8f}"),
        Decimal(f"{cand.limiting_mag:.8f}"),
        Decimal(f"{cand.guide_rms:.8f}"),
    )


def compute_shard_moments(shard: PackedCandidateShard) -> tuple[AxisMoments, ...]:
    """Compute order-invariant exact Decimal sum and sum-of-squares per optical axis."""
    valid_cands = [
        cand
        for cand, flag in zip(shard.slots, shard.validity_mask)
        if is_usable_optical_record(cand, flag)
    ]
    valid_cands.sort(key=lambda c: c.canonical_key())
    totals = [Decimal(0)] * 5
    sum_sqs = [Decimal(0)] * 5
    with localcontext() as ctx:
        ctx.prec = 34
        for cand in valid_cands:
            axes = _extract_decimal_axes(cand)
            for idx in range(5):
                totals[idx] += axes[idx]
                sum_sqs[idx] += axes[idx] * axes[idx]
    n = len(valid_cands)
    return tuple(AxisMoments(count=n, total=totals[i], sum_sq=sum_sqs[i]) for i in range(5))


def merge_axis_moments(
    shard_moment_list: Sequence[tuple[AxisMoments, ...]],
    version_id: str,
) -> OpticalReferenceStats:
    """Combine exact shard moments into global mean and std with zero-variance protection."""
    with localcontext() as ctx:
        ctx.prec = 34
        agg_count = sum(m[0].count for m in shard_moment_list) if shard_moment_list else 0
        if agg_count == 0:
            zeros = (Decimal(0),) * 5
            return OpticalReferenceStats(
                version_id=version_id,
                valid_count=0,
                means=zeros,
                stds=zeros,
                zero_var_axes=AXIS_NAMES,
            )

        means: list[Decimal] = []
        stds: list[Decimal] = []
        zero_axes: list[str] = []
        n_dec = Decimal(agg_count)
        for idx in range(5):
            total = sum((m[idx].total for m in shard_moment_list), Decimal(0))
            sum_sq = sum((m[idx].sum_sq for m in shard_moment_list), Decimal(0))
            mean = total / n_dec
            variance = (sum_sq - (total * total) / n_dec) / n_dec
            if variance <= Decimal(0):
                std = Decimal(0)
            else:
                std = variance.sqrt()
            if std < ZERO_VAR_EPS:
                std = Decimal(0)
                zero_axes.append(AXIS_NAMES[idx])
            means.append(mean.quantize(Decimal("1e-12")))
            stds.append(std.quantize(Decimal("1e-12")))

    return OpticalReferenceStats(
        version_id=version_id,
        valid_count=agg_count,
        means=tuple(means),  # type: ignore[arg-type]
        stds=tuple(stds),  # type: ignore[arg-type]
        zero_var_axes=tuple(zero_axes),
    )


def _clamp_damped_z(z_val: float) -> float:
    """Apply smooth logarithmic damping above soft threshold and cap within [-6, 6]."""
    abs_z = abs(z_val)
    if abs_z <= SOFT_Z_LIMIT:
        return round(z_val, 10)
    damped = SOFT_Z_LIMIT + math.log1p(abs_z - SOFT_Z_LIMIT)
    capped = min(HARD_Z_CAP, damped)
    return round(math.copysign(capped, z_val), 10)


def scale_candidate_slot(
    cand: EyepieceCandidate,
    slot_valid: bool,
    stats: OpticalReferenceStats,
    version_id: str,
) -> ScaledCandidateVector:
    """Scale one slot; masked, padded, or cloud-obscured slots emit strict zero vector."""
    if not is_usable_optical_record(cand, slot_valid):
        return ScaledCandidateVector(
            eyepiece_sku=cand.eyepiece_sku,
            station_id=cand.station_id,
            session_id=cand.session_id,
            obs_epoch_s=cand.obs_epoch_s,
            version_id=version_id,
            active_mask=False,
            features=(0.0, 0.0, 0.0, 0.0, 0.0),
            seeing_arcsec=0.0,
            guide_rms=0.0,
            sky_sqm=0.0,
            is_late_review=cand.is_late_review,
        )

    axes = _extract_decimal_axes(cand)
    scaled: list[float] = []
    with localcontext() as ctx:
        ctx.prec = 34
        for idx in range(5):
            std = stats.stds[idx]
            if std < ZERO_VAR_EPS:
                scaled.append(0.0)
            else:
                z_dec = (axes[idx] - stats.means[idx]) / std
                scaled.append(_clamp_damped_z(float(z_dec)))
    return ScaledCandidateVector(
        eyepiece_sku=cand.eyepiece_sku,
        station_id=cand.station_id,
        session_id=cand.session_id,
        obs_epoch_s=cand.obs_epoch_s,
        version_id=version_id,
        active_mask=True,
        features=tuple(scaled),  # type: ignore[arg-type]
        seeing_arcsec=cand.seeing_arcsec,
        guide_rms=cand.guide_rms,
        sky_sqm=cand.sky_sqm,
        is_late_review=cand.is_late_review,
    )

"""Contracts for optical reference moments and scaled eyepiece candidate vectors."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

AXIS_NAMES = ("focal_mm", "afov_deg", "exit_pupil_mm", "limiting_mag", "guide_rms")


@dataclass(frozen=True)
class AxisMoments:
    """Exact Decimal summary moments for one optical axis across a shard."""

    count: int
    total: Decimal
    sum_sq: Decimal


@dataclass(frozen=True)
class OpticalReferenceStats:
    """Exact cross-shard optical standardization statistics."""

    version_id: str
    valid_count: int
    means: tuple[Decimal, Decimal, Decimal, Decimal, Decimal]
    stds: tuple[Decimal, Decimal, Decimal, Decimal, Decimal]
    zero_var_axes: tuple[str, ...]

    def as_float_means(self) -> tuple[float, ...]:
        return tuple(float(m) for m in self.means)

    def as_float_stds(self) -> tuple[float, ...]:
        return tuple(float(s) for s in self.stds)


@dataclass(frozen=True)
class ScaledCandidateVector:
    """Standardized optical feature vector with strict active mask."""

    eyepiece_sku: str
    station_id: str
    session_id: str
    obs_epoch_s: int
    version_id: str
    active_mask: bool
    features: tuple[float, float, float, float, float]
    seeing_arcsec: float
    guide_rms: float
    sky_sqm: float
    is_late_review: bool


@dataclass(frozen=True)
class ScaledShardBatch:
    """Scaled candidate shard paired with exact reference statistics."""

    shard_id: str
    session_id: str
    version_id: str
    vectors: tuple[ScaledCandidateVector, ...]
    stats: OpticalReferenceStats
    masked_out_count: int

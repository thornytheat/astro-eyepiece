"""Contracts for deterministic cross-station score folding and merged rank boards."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class GuideScoreWeights:
    """Version-tagged optical ranking weights consumed by the deterministic score folder."""

    version_id: str
    focal_weight: float
    afov_weight: float
    pupil_weight: float
    mag_weight: float
    rms_penalty: float
    seeing_decay: float


@dataclass(frozen=True)
class PartialScoreBucket:
    """Exact Decimal partial accumulator for one eyepiece SKU across a shard."""

    eyepiece_sku: str
    obs_count: int
    score_sum: Decimal
    rms_sum: Decimal
    seeing_sum: Decimal
    min_sky_sqm: float
    max_seeing_arcsec: float
    stations: frozenset[str]
    feature_sums: tuple[Decimal, Decimal, Decimal, Decimal, Decimal]


@dataclass(frozen=True)
class EyepieceRankItem:
    """Final canonical ranking entry for a candidate guiding eyepiece SKU."""

    eyepiece_sku: str
    station_count: int
    obs_count: int
    rank_score: float
    exact_score_str: str
    mean_guide_rms: float
    mean_seeing_arcsec: float
    min_sky_sqm: float
    version_id: str
    mean_features: tuple[float, float, float, float, float]


@dataclass(frozen=True)
class MergedRankBoard:
    """Order-invariant ranking board merged across stations, shards, or microbatches."""

    session_id: str
    version_id: str
    items: tuple[EyepieceRankItem, ...]
    total_valid_obs: int
    ignored_masked_obs: int
    board_checksum: str
    aggregate_score_str: str
    mean_seeing_arcsec: float
    min_sky_sqm: float
    max_seeing_arcsec: float
    exact_feature_sums: tuple[str, str, str, str, str] = ("0", "0", "0", "0", "0")
    exact_score_sum: str = "0"
    exact_seeing_sum: str = "0"

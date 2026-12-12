"""Contracts for guiding eyepiece candidates, night windows, and padded shards."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EyepieceCandidate:
    """Single guiding eyepiece observation reported by an observatory station."""

    eyepiece_sku: str
    station_id: str
    session_id: str
    obs_epoch_s: int
    focal_mm: float
    afov_deg: float
    exit_pupil_mm: float
    limiting_mag: float
    seeing_arcsec: float
    guide_rms: float
    sky_sqm: float
    is_padding: bool = False
    cloud_obscured: bool = False
    is_late_review: bool = False

    def canonical_key(self) -> tuple[str, str, int]:
        """Return deterministic ordering key independent of arrival order."""
        return (self.eyepiece_sku, self.station_id, self.obs_epoch_s)


@dataclass(frozen=True)
class NightWindowSpec:
    """Half-open observing night window [window_start_s, window_end_s) and slot rules."""

    window_start_s: int
    window_end_s: int
    max_shard_slots: int = 8
    min_valid_ratio: float = 0.25

    def contains(self, obs_epoch_s: int) -> bool:
        """Strictly evaluate half-open interval to avoid adjacent-night double counting."""
        return self.window_start_s <= obs_epoch_s < self.window_end_s


@dataclass(frozen=True)
class PartitionPlan:
    """Controls how accepted candidates are split and padded into shards."""

    mode: str
    microbatch_size: int = 4
    pad_to_slots: int = 0
    shuffle_seed: int = 0


@dataclass(frozen=True)
class PackedCandidateShard:
    """Fixed-width shard with explicit validity mask and canonical content digest."""

    shard_id: str
    session_id: str
    station_id: str
    version_id: str
    slots: tuple[EyepieceCandidate, ...]
    validity_mask: tuple[bool, ...]
    valid_count: int
    dropped_window_count: int
    shard_digest: str

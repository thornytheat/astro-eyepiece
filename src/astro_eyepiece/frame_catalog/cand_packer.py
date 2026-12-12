"""Kernel for night-window clipping, canonical digesting, and sentinel padding masks."""

from __future__ import annotations

import hashlib
import math
from typing import Sequence

from astro_eyepiece.frame_catalog.contracts import (
    EyepieceCandidate,
    NightWindowSpec,
    PackedCandidateShard,
)

CLOUD_SENTINEL_MAG = -90.0


def is_candidate_valid(cand: EyepieceCandidate) -> bool:
    """Return True iff candidate is non-padding, unclouded, and optically finite."""
    if cand.is_padding or cand.cloud_obscured:
        return False
    numeric_vals = (
        cand.focal_mm,
        cand.afov_deg,
        cand.exit_pupil_mm,
        cand.limiting_mag,
        cand.seeing_arcsec,
        cand.guide_rms,
        cand.sky_sqm,
    )
    if not all(math.isfinite(val) for val in numeric_vals):
        return False
    if cand.focal_mm <= 0.0 or cand.afov_deg <= 0.0 or cand.exit_pupil_mm <= 0.0:
        return False
    if cand.limiting_mag <= CLOUD_SENTINEL_MAG or cand.seeing_arcsec <= 0.0 or cand.guide_rms < 0.0:
        return False
    return True


def filter_night_window(
    candidates: Sequence[EyepieceCandidate],
    window: NightWindowSpec,
) -> tuple[list[EyepieceCandidate], int]:
    """Keep observations strictly inside [window_start_s, window_end_s)."""
    accepted: list[EyepieceCandidate] = []
    dropped = 0
    for cand in candidates:
        if cand.is_padding:
            continue
        if window.contains(cand.obs_epoch_s):
            accepted.append(cand)
        else:
            dropped += 1
    return accepted, dropped


def make_padding_sentinel(session_id: str, station_id: str, slot_idx: int) -> EyepieceCandidate:
    """Construct an explicit padding slot with extreme decoy values to test mask isolation."""
    return EyepieceCandidate(
        eyepiece_sku=f"__PAD_SLOT_{slot_idx:03d}__",
        station_id=station_id,
        session_id=session_id,
        obs_epoch_s=0,
        focal_mm=99999.0,
        afov_deg=99999.0,
        exit_pupil_mm=99999.0,
        limiting_mag=-9999.0,
        seeing_arcsec=999.0,
        guide_rms=999.0,
        sky_sqm=0.0,
        is_padding=True,
        cloud_obscured=False,
        is_late_review=False,
    )


def compute_canonical_digest(candidates: Sequence[EyepieceCandidate]) -> str:
    """Compute order-invariant SHA-256 digest over valid observations sorted canonically."""
    valid_sorted = sorted(
        (c for c in candidates if is_candidate_valid(c)),
        key=lambda c: c.canonical_key(),
    )
    hasher = hashlib.sha256()
    for c in valid_sorted:
        row = (
            f"{c.eyepiece_sku}|{c.station_id}|{c.obs_epoch_s}|"
            f"{c.focal_mm:.6f}|{c.afov_deg:.6f}|{c.exit_pupil_mm:.6f}|"
            f"{c.limiting_mag:.6f}|{c.seeing_arcsec:.6f}|{c.guide_rms:.6f}|{c.sky_sqm:.4f}\n"
        )
        hasher.update(row.encode("utf-8"))
    return hasher.hexdigest()[:24]


def pack_shard(
    shard_id: str,
    session_id: str,
    station_id: str,
    version_id: str,
    raw_slots: Sequence[EyepieceCandidate],
    pad_to_slots: int,
    dropped_window_count: int = 0,
) -> PackedCandidateShard:
    """Pack raw observations into a fixed-width shard with validity mask."""
    slots = list(raw_slots)
    if pad_to_slots > 0:
        while len(slots) < pad_to_slots:
            slots.append(make_padding_sentinel(session_id, station_id, len(slots)))
    mask = tuple(is_candidate_valid(c) for c in slots)
    valid_count = sum(1 for flag in mask if flag)
    digest = compute_canonical_digest(slots)
    return PackedCandidateShard(
        shard_id=shard_id,
        session_id=session_id,
        station_id=station_id,
        version_id=version_id,
        slots=tuple(slots),
        validity_mask=mask,
        valid_count=valid_count,
        dropped_window_count=dropped_window_count,
        shard_digest=digest,
    )

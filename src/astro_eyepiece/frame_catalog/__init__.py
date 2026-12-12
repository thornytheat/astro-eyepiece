"""Batch intake, night observing window filtering, sharding, and padding mask builder."""

from astro_eyepiece.frame_catalog.contracts import (
    EyepieceCandidate,
    NightWindowSpec,
    PackedCandidateShard,
    PartitionPlan,
)
from astro_eyepiece.frame_catalog.service import FrameCatalogService

__all__ = [
    "EyepieceCandidate",
    "FrameCatalogService",
    "NightWindowSpec",
    "PackedCandidateShard",
    "PartitionPlan",
]

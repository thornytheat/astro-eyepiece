"""Cross-batch optical feature scaling, cloud sentinel isolation, and zero-variance protection."""

from astro_eyepiece.focal_scaler.contracts import (
    AxisMoments,
    OpticalReferenceStats,
    ScaledCandidateVector,
    ScaledShardBatch,
)
from astro_eyepiece.focal_scaler.service import FocalScalerService

__all__ = [
    "AxisMoments",
    "FocalScalerService",
    "OpticalReferenceStats",
    "ScaledCandidateVector",
    "ScaledShardBatch",
]

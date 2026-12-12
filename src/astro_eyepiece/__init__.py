"""Deep-sky astrophotography guiding eyepiece focal-ratio ranking and alignment package."""

from astro_eyepiece.ephem_store import EphemLedgerService, OpticRuleVersion
from astro_eyepiece.focal_scaler import FocalScalerService
from astro_eyepiece.frame_catalog import EyepieceCandidate, FrameCatalogService, NightWindowSpec
from astro_eyepiece.guide_merger import GuideMergerService, MergedRankBoard
from astro_eyepiece.mount_ranker import MountRankerService
from astro_eyepiece.optic_replay import OpticReplayService
from astro_eyepiece.seeing_guard import SeeingGuardService

__version__ = "0.1.0"

__all__ = [
    "EphemLedgerService",
    "EyepieceCandidate",
    "FocalScalerService",
    "FrameCatalogService",
    "GuideMergerService",
    "MergedRankBoard",
    "MountRankerService",
    "NightWindowSpec",
    "OpticReplayService",
    "OpticRuleVersion",
    "SeeingGuardService",
    "__version__",
]

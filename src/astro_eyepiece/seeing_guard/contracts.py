"""Contracts for cross-batch drift arbitration, light-pollution quarantine, and retraction."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QuarantineDecision:
    """Light-pollution and extreme-seeing downweight/quarantine decision for a shard."""

    shard_id: str
    session_id: str
    version_id: str
    sky_sqm_min: float
    seeing_max: float
    downweight_factor: float
    quarantined: bool
    reason: str


@dataclass(frozen=True)
class DriftVerdict:
    """Cross-batch ranking score drift evaluation against active checkpoint baseline."""

    session_id: str
    version_id: str
    baseline_score: float
    candidate_score: float
    abs_drift: float
    rel_drift: float
    tolerance: float
    exceeded: bool
    action: str
    reason: str


@dataclass(frozen=True)
class RetractionOutcome:
    """Result of retracting a late-arriving star review batch from an observing session."""

    batch_id: str
    session_id: str
    version_id: str
    retracted: bool
    retracted_obs: int
    reason: str


@dataclass(frozen=True)
class GateOutcome:
    """Combined gating decision returned when a ranked batch passes through seeing_guard."""

    batch_id: str
    session_id: str
    version_id: str
    accepted: bool
    quarantine: QuarantineDecision
    drift: DriftVerdict
    commit_status: str
    checkpoint_revision: int | None

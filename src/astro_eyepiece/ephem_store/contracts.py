"""Data contracts and domain exceptions for the SQLite WAL rule and checkpoint store."""

from __future__ import annotations

from dataclasses import dataclass


class OptimisticLockError(RuntimeError):
    """Raised when a checkpoint update supplies a stale revision number."""


class VersionMismatchError(ValueError):
    """Raised when an incoming batch or accumulator targets an inactive rule version."""


class PayloadConflictError(ValueError):
    """Raised when an existing batch key is replayed with a different payload digest."""


@dataclass(frozen=True)
class OpticRuleVersion:
    """Versioned focal-ratio ranking weights and numerical guard thresholds."""

    version_id: str
    focal_weight: float
    afov_weight: float
    pupil_weight: float
    mag_weight: float
    rms_penalty: float
    clip_norm: float
    base_lr: float
    seeing_decay: float
    drift_tolerance: float
    sky_sqm_floor: float
    status: str = "active"
    created_seq: int = 1

    def weight_tuple(self) -> tuple[float, float, float, float, float]:
        return (self.focal_weight, self.afov_weight, self.pupil_weight, self.mag_weight, self.rms_penalty)


@dataclass(frozen=True)
class RankCheckpoint:
    """Optimistically locked checkpoint for an observing session's ranking state."""

    session_id: str
    version_id: str
    revision: int
    step_count: int
    valid_samples: int
    weight_vector: tuple[float, ...]
    score_digest: str
    baseline_score: float
    updated_at: float


@dataclass(frozen=True)
class BatchCommitRecord:
    """Idempotent batch ledger record stored in SQLite WAL."""

    batch_id: str
    session_id: str
    version_id: str
    payload_digest: str
    sample_count: int
    status: str
    quarantine_reason: str = ""
    is_replay: bool = False


@dataclass(frozen=True)
class QuarantineAuditEntry:
    """Audit record for a downweighted or quarantined light-polluted shard."""

    shard_id: str
    session_id: str
    version_id: str
    sky_sqm_min: float
    seeing_max: float
    downweight_factor: float
    reason: str


@dataclass(frozen=True)
class RollbackOutcome:
    """Result summary of an atomic rule version rollback and batch isolation."""

    session_id: str
    previous_version: str
    active_version: str
    retracted_batches: int
    checkpoint_revision: int


@dataclass(frozen=True)
class LedgerSnapshot:
    """Session-level summary of commits, quarantines, and active rule state."""

    session_id: str
    active_version: str
    committed_batches: int
    quarantined_batches: int
    retracted_batches: int
    checkpoint: RankCheckpoint | None

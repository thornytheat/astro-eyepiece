"""Public ledger service for rule versioning, idempotent commits, and optimistic checkpoints."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import time

from astro_eyepiece.ephem_store.contracts import (
    BatchCommitRecord,
    LedgerSnapshot,
    OpticRuleVersion,
    QuarantineAuditEntry,
    RankCheckpoint,
    RollbackOutcome,
    VersionMismatchError,
)
from astro_eyepiece.ephem_store.ephem_wal import EphemWalStorage

DEFAULT_RULE_V1 = OpticRuleVersion(
    "v1.0-f5", 0.28, 0.22, 0.18, 0.24, 0.35, 1.25, 0.06, 0.18, 0.15, 19.2, status="active", created_seq=1
)


class EphemLedgerService:
    """Facade managing persistent optical rule versions, checkpoints, and batch audits."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._storage = EphemWalStorage(db_path=db_path)
        if self._storage.fetch_rule_version() is None:
            self._storage.upsert_rule_version(DEFAULT_RULE_V1)

    @property
    def db_path(self) -> str:
        return self._storage.db_path

    def close(self) -> None:
        self._storage.close()

    def get_active_version(self) -> OpticRuleVersion:
        rule = self._storage.fetch_rule_version()
        if rule is None:
            raise RuntimeError("No active focal-ratio rule version found in ledger")
        return rule

    def get_version(self, version_id: str) -> OpticRuleVersion | None:
        return self._storage.fetch_rule_version(version_id=version_id)

    def register_version(self, rule: OpticRuleVersion) -> OpticRuleVersion:
        self._storage.upsert_rule_version(rule)
        return self._storage.fetch_rule_version(rule.version_id) or rule

    def activate_version(self, version_id: str) -> OpticRuleVersion:
        target = self._storage.fetch_rule_version(version_id)
        if target is None:
            raise VersionMismatchError(f"Unknown focal-ratio rule version: {version_id}")
        promoted = replace(target, status="active")
        self._storage.upsert_rule_version(promoted)
        return promoted

    def assert_active_version(self, version_id: str) -> OpticRuleVersion:
        active = self.get_active_version()
        if active.version_id != version_id:
            raise VersionMismatchError(f"Version mismatch: batch targets {version_id}, active is {active.version_id}")
        return active

    def commit_batch(
        self, batch_id: str, session_id: str, version_id: str, payload_digest: str,
        sample_count: int, status: str = "committed", quarantine_reason: str = "",
    ) -> BatchCommitRecord:
        self.assert_active_version(version_id)
        rec = BatchCommitRecord(batch_id, session_id, version_id, payload_digest, sample_count, status, quarantine_reason)
        return self._storage.commit_batch_idempotent(rec)

    def retract_batch(self, batch_id: str, session_id: str, reason: str) -> bool:
        return self._storage.update_batch_status(batch_id, session_id, "retracted", reason) > 0

    def get_checkpoint(self, session_id: str) -> RankCheckpoint | None:
        return self._storage.fetch_checkpoint(session_id)

    def save_checkpoint(
        self, session_id: str, version_id: str, step_count: int, valid_samples: int,
        weight_vector: tuple[float, ...], score_digest: str, baseline_score: float,
        expected_revision: int | None,
    ) -> RankCheckpoint:
        self.assert_active_version(version_id)
        draft = RankCheckpoint(
            session_id, version_id, expected_revision or 0, step_count, valid_samples,
            weight_vector, score_digest, baseline_score, time.time(),
        )
        return self._storage.save_checkpoint_optimistic(draft, expected_revision)

    def rollback_version(self, session_id: str, target_version_id: str) -> RollbackOutcome:
        previous = self.get_active_version()
        target = self.activate_version(target_version_id)
        if previous.version_id != target.version_id:
            self._storage.upsert_rule_version(replace(previous, status="rolled_back"))
        retracted = self._storage.retract_non_target_batches(session_id, target.version_id)
        ckpt = self._storage.fetch_checkpoint(session_id)
        reset_digest = hashlib.sha256(f"rollback:{session_id}:{target.version_id}".encode()).hexdigest()[:24]
        saved = self.save_checkpoint(
            session_id, target.version_id, 0, 0, target.weight_tuple(), reset_digest, 0.0,
            ckpt.revision if ckpt is not None else None,
        )
        return RollbackOutcome(session_id, previous.version_id, target.version_id, retracted, saved.revision)

    def record_quarantine(self, entry: QuarantineAuditEntry) -> None:
        self._storage.log_quarantine(entry)

    def list_quarantines(self, session_id: str) -> list[QuarantineAuditEntry]:
        return self._storage.list_quarantines(session_id)

    def snapshot(self, session_id: str) -> LedgerSnapshot:
        counts = self._storage.count_commits_by_status(session_id)
        active = self.get_active_version()
        return LedgerSnapshot(
            session_id, active.version_id, counts["committed"], counts["quarantined"],
            counts["retracted"], self._storage.fetch_checkpoint(session_id),
        )

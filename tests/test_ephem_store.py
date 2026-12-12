"""Unit tests for ephem_store SQLite WAL ledger, idempotency, locking, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from astro_eyepiece.ephem_store import (
    DEFAULT_RULE_V1,
    EphemLedgerService,
    OpticRuleVersion,
    OptimisticLockError,
    PayloadConflictError,
    QuarantineAuditEntry,
    VersionMismatchError,
)


class TestEphemStore(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = EphemLedgerService(":memory:")

    def tearDown(self) -> None:
        self.ledger.close()

    def test_default_active_rule_version_bootstrapped(self) -> None:
        active = self.ledger.get_active_version()
        self.assertEqual(active.version_id, DEFAULT_RULE_V1.version_id)
        self.assertEqual(active.status, "active")

    def test_idempotent_batch_commit_and_payload_conflict_detection(self) -> None:
        first = self.ledger.commit_batch("b-100", "s-1", "v1.0-f5", "sha-abc", 12)
        self.assertFalse(first.is_replay)
        replay = self.ledger.commit_batch("b-100", "s-1", "v1.0-f5", "sha-abc", 12)
        self.assertTrue(replay.is_replay)
        self.assertEqual(self.ledger.snapshot("s-1").committed_batches, 1)
        with self.assertRaises(PayloadConflictError):
            self.ledger.commit_batch("b-100", "s-1", "v1.0-f5", "sha-different", 12)

    def test_optimistic_lock_checkpoint_progression_and_stale_rejection(self) -> None:
        ck1 = self.ledger.save_checkpoint(
            "s-lock", "v1.0-f5", 1, 10, (0.28, 0.22, 0.18, 0.24, 0.35), "dig-1", 0.4, expected_revision=None
        )
        self.assertEqual(ck1.revision, 1)
        ck2 = self.ledger.save_checkpoint(
            "s-lock", "v1.0-f5", 2, 20, (0.29, 0.22, 0.18, 0.24, 0.34), "dig-2", 0.42, expected_revision=1
        )
        self.assertEqual(ck2.revision, 2)
        with self.assertRaises(OptimisticLockError):
            self.ledger.save_checkpoint(
                "s-lock", "v1.0-f5", 3, 30, (0.30, 0.22, 0.18, 0.24, 0.33), "dig-3", 0.43, expected_revision=1
            )

    def test_version_registration_rollback_and_batch_retraction(self) -> None:
        v2 = OpticRuleVersion(
            "v2.0-f4", 0.34, 0.21, 0.16, 0.25, 0.42, 1.1, 0.05, 0.20, 0.14, 19.3, status="active", created_seq=2
        )
        self.ledger.register_version(v2)
        self.assertEqual(self.ledger.get_active_version().version_id, "v2.0-f4")
        self.ledger.commit_batch("b-v2-1", "s-rb", "v2.0-f4", "dig-v2", 8)
        outcome = self.ledger.rollback_version("s-rb", "v1.0-f5")
        self.assertEqual(outcome.previous_version, "v2.0-f4")
        self.assertEqual(outcome.active_version, "v1.0-f5")
        self.assertEqual(outcome.retracted_batches, 1)
        snap = self.ledger.snapshot("s-rb")
        self.assertEqual(snap.retracted_batches, 1)
        self.assertEqual(snap.checkpoint.version_id, "v1.0-f5")  # type: ignore[union-attr]

    def test_inactive_version_commit_raises_version_mismatch(self) -> None:
        with self.assertRaises(VersionMismatchError):
            self.ledger.commit_batch("b-bad", "s-1", "v9.9-unknown", "dig-x", 4)

    def test_wal_file_persistence_across_reopen_and_quarantine_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = str(Path(tmp) / "ephem_test.db")
            svc1 = EphemLedgerService(db_file)
            svc1.commit_batch("b-wal-1", "s-wal", "v1.0-f5", "dig-wal", 6)
            svc1.record_quarantine(
                QuarantineAuditEntry("sh-1", "s-wal", "v1.0-f5", 16.2, 2.5, 0.0, "severe_light_pollution")
            )
            svc1.close()

            svc2 = EphemLedgerService(db_file)
            try:
                self.assertEqual(svc2.snapshot("s-wal").committed_batches, 1)
                entries = svc2.list_quarantines("s-wal")
                self.assertEqual(len(entries), 1)
                self.assertEqual(entries[0].shard_id, "sh-1")
            finally:
                svc2.close()


if __name__ == "__main__":
    unittest.main()

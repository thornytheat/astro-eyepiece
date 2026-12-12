"""Unit tests for optic_replay five-mode equivalence, reconciliation audit, and O(N) bench."""

from __future__ import annotations

import unittest

from astro_eyepiece.ephem_store import EphemLedgerService
from astro_eyepiece.optic_replay import OpticReplayService


class TestOpticReplay(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = EphemLedgerService(":memory:")
        self.replay = OpticReplayService(self.ledger)

    def tearDown(self) -> None:
        self.ledger.close()

    def test_five_mode_replay_reports_zero_cross_mode_delta(self) -> None:
        report = self.replay.run_five_mode_replay(session_id="replay-test-01")
        self.assertTrue(report.all_modes_match)
        self.assertEqual(report.max_cross_mode_delta, 0.0)
        self.assertEqual(len(report.modes), 5)
        checksums = {mode.board_checksum for mode in report.modes}
        self.assertEqual(len(checksums), 1)

    def test_five_mode_replay_verifies_version_swap_isolation_and_quarantine(self) -> None:
        report = self.replay.run_five_mode_replay(session_id="replay-iso-02")
        self.assertTrue(report.version_swap_isolated)
        self.assertGreaterEqual(report.quarantine_count, 1)
        self.assertEqual(self.ledger.get_active_version().version_id, report.version_id)

    def test_demo_pipeline_executes_and_reconciles_cleanly(self) -> None:
        report = self.replay.run_demo_pipeline(session_id="demo-m31")
        self.assertTrue(report.reconciled)
        self.assertGreaterEqual(report.ranked_count, 4)
        self.assertEqual(report.quarantine_count, 1)
        self.assertEqual(report.checkpoint_revision, 1)
        self.assertTrue(bool(report.top_eyepiece))

    def test_reconcile_session_detects_empty_uninitialized_session(self) -> None:
        recon = self.replay.reconcile_session("missing-session")
        self.assertFalse(recon.reconciled)
        self.assertEqual(recon.committed_batches, 0)
        self.assertEqual(recon.checkpoint_revision, 0)

    def test_benchmark_outputs_positive_throughput_and_bounded_memory(self) -> None:
        metrics = self.replay.run_benchmark(items=240, batch_size=24)
        self.assertEqual(metrics.item_count, 240)
        self.assertEqual(metrics.batch_count, 10)
        self.assertGreater(metrics.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(metrics.p95_batch_ms, 0.0)
        self.assertGreater(metrics.peak_memory_kb, 0.0)
        self.assertTrue(len(metrics.board_checksum) == 24)

    def test_benchmark_checksum_matches_full_batch_execution(self) -> None:
        m_mb = self.replay.run_benchmark(items=120, batch_size=15)
        m_full = self.replay.run_benchmark(items=120, batch_size=120)
        self.assertEqual(m_mb.board_checksum, m_full.board_checksum)


if __name__ == "__main__":
    unittest.main()

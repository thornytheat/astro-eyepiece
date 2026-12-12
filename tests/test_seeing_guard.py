"""Unit tests for seeing_guard drift gating, light-pollution quarantine, retraction, and rollback."""

from __future__ import annotations

import unittest

from astro_eyepiece.ephem_store import (
    DEFAULT_RULE_V1,
    EphemLedgerService,
    OpticRuleVersion,
    VersionMismatchError,
)
from astro_eyepiece.guide_merger import EyepieceRankItem, MergedRankBoard
from astro_eyepiece.mount_ranker import MountRankerService
from astro_eyepiece.seeing_guard import SeeingGuardService


def _mock_board(
    session_id: str = "guard-s1",
    version_id: str = "v1.0-f5",
    agg_score: str = "0.420000000000",
    min_sqm: float = 21.0,
    max_seeing: float = 1.6,
    valid_obs: int = 8,
    checksum: str = "chk-nominal-001",
) -> MergedRankBoard:
    item = EyepieceRankItem(
        eyepiece_sku="TELEVUE-DELOS-12",
        station_count=2,
        obs_count=valid_obs,
        rank_score=float(agg_score),
        exact_score_str=agg_score,
        mean_guide_rms=0.41,
        mean_seeing_arcsec=max_seeing,
        min_sky_sqm=min_sqm,
        version_id=version_id,
        mean_features=(0.3, 0.2, 0.1, 0.4, -0.2),
    )
    return MergedRankBoard(
        session_id=session_id,
        version_id=version_id,
        items=(item,),
        total_valid_obs=valid_obs,
        ignored_masked_obs=0,
        board_checksum=checksum,
        aggregate_score_str=agg_score,
        mean_seeing_arcsec=max_seeing,
        min_sky_sqm=min_sqm,
        max_seeing_arcsec=max_seeing,
        exact_feature_sums=("2.4", "1.6", "0.8", "3.2", "-1.6"),
        exact_score_sum=str(float(agg_score) * valid_obs),
        exact_seeing_sum=str(max_seeing * valid_obs),
    )


class TestSeeingGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = EphemLedgerService(":memory:")
        self.ranker = MountRankerService(self.ledger)
        self.guard = SeeingGuardService(self.ledger, self.ranker)

    def tearDown(self) -> None:
        self.ledger.close()

    def test_clear_sky_board_commits_and_advances_checkpoint(self) -> None:
        board = _mock_board(agg_score="0.420000000000", min_sqm=21.1, max_seeing=1.5)
        outcome = self.guard.gate_and_commit_board("b-01", board, "dig-01")
        self.assertTrue(outcome.accepted)
        self.assertEqual(outcome.commit_status, "committed")
        self.assertEqual(outcome.checkpoint_revision, 1)
        self.assertEqual(outcome.quarantine.downweight_factor, 1.0)

    def test_severe_light_pollution_shard_quarantined(self) -> None:
        board = _mock_board(agg_score="0.410000000000", min_sqm=16.5, max_seeing=2.0)
        outcome = self.guard.gate_and_commit_board("b-polluted", board, "dig-pol")
        self.assertFalse(outcome.accepted)
        self.assertTrue(outcome.quarantine.quarantined)
        self.assertEqual(outcome.commit_status, "quarantined")
        self.assertEqual(len(self.ledger.list_quarantines("guard-s1")), 1)
        self.assertIsNone(self.ledger.get_checkpoint("guard-s1"))

    def test_moderate_light_pollution_downweights_without_full_rejection(self) -> None:
        board = _mock_board(agg_score="0.420000000000", min_sqm=18.5, max_seeing=2.1)
        outcome = self.guard.gate_and_commit_board("b-haze", board, "dig-haze")
        self.assertTrue(outcome.accepted)
        self.assertFalse(outcome.quarantine.quarantined)
        self.assertLess(outcome.quarantine.downweight_factor, 1.0)
        self.assertGreater(outcome.quarantine.downweight_factor, 0.0)

    def test_cross_batch_score_drift_exceeding_tolerance_is_quarantined(self) -> None:
        b1 = _mock_board(agg_score="0.500000000000", min_sqm=21.2)
        out1 = self.guard.gate_and_commit_board("b-base", b1, "dig-base")
        self.assertTrue(out1.accepted)
        b2 = _mock_board(agg_score="1.950000000000", min_sqm=21.2, checksum="chk-drift")
        out2 = self.guard.gate_and_commit_board("b-drift", b2, "dig-drift")
        self.assertFalse(out2.accepted)
        self.assertTrue(out2.drift.exceeded)
        self.assertEqual(out2.commit_status, "quarantined")
        self.assertEqual(self.ledger.get_checkpoint("guard-s1").revision, 1)  # type: ignore[union-attr]

    def test_late_star_review_after_window_close_is_retracted(self) -> None:
        b_late = _mock_board(agg_score="0.440000000000", min_sqm=21.0)
        outcome = self.guard.gate_and_commit_board(
            "b-late-01", b_late, "dig-late", is_late_review=True, window_closed=True
        )
        self.assertFalse(outcome.accepted)
        self.assertEqual(outcome.commit_status, "retracted")
        self.assertEqual(self.ledger.snapshot("guard-s1").retracted_batches, 1)

    def test_rollback_isolates_newer_version_and_rejects_stale_batches(self) -> None:
        v2 = OpticRuleVersion(
            "v2.0-f4", 0.35, 0.2, 0.15, 0.25, 0.45, 1.0, 0.05, 0.2, 0.15, 19.2, status="active", created_seq=2
        )
        self.ledger.register_version(v2)
        b_v2 = _mock_board(version_id="v2.0-f4", agg_score="0.480000000000")
        out_v2 = self.guard.gate_and_commit_board("b-v2", b_v2, "dig-v2")
        self.assertTrue(out_v2.accepted)

        rb = self.guard.rollback_and_isolate("guard-s1", DEFAULT_RULE_V1.version_id)
        self.assertEqual(rb.active_version, DEFAULT_RULE_V1.version_id)
        self.assertEqual(rb.retracted_batches, 1)
        with self.assertRaises(VersionMismatchError):
            self.guard.gate_and_commit_board("b-v2-stale", b_v2, "dig-v2-stale")


if __name__ == "__main__":
    unittest.main()

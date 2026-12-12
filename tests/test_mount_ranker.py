"""Unit tests for mount_ranker microbatch accumulation, clipping, and seeing decay."""

from __future__ import annotations

import unittest

from astro_eyepiece.ephem_store import (
    DEFAULT_RULE_V1,
    EphemLedgerService,
    OpticRuleVersion,
    OptimisticLockError,
    VersionMismatchError,
)
from astro_eyepiece.focal_scaler import FocalScalerService
from astro_eyepiece.frame_catalog import (
    EyepieceCandidate,
    FrameCatalogService,
    NightWindowSpec,
    PartitionPlan,
)
from astro_eyepiece.guide_merger import GuideMergerService, GuideScoreWeights
from astro_eyepiece.mount_ranker import AccumulationPlan, MountRankerService


def _weights() -> GuideScoreWeights:
    r = DEFAULT_RULE_V1
    return GuideScoreWeights(
        version_id=r.version_id, focal_weight=r.focal_weight, afov_weight=r.afov_weight,
        pupil_weight=r.pupil_weight, mag_weight=r.mag_weight, rms_penalty=r.rms_penalty,
        seeing_decay=r.seeing_decay,
    )


def _sample_cands(session_id: str, seeing: float = 1.4) -> list[EyepieceCandidate]:
    return [
        EyepieceCandidate(
            eyepiece_sku=f"SKU-{i % 4}", station_id=f"St-{i % 2}", session_id=session_id,
            obs_epoch_s=1765401000 + i * 60, focal_mm=10.0 + (i % 4), afov_deg=70.0 + i * 0.5,
            exit_pupil_mm=2.0 + (i % 4) * 0.15, limiting_mag=14.4 + (i % 3) * 0.25,
            seeing_arcsec=seeing, guide_rms=0.35 + (i % 4) * 0.04, sky_sqm=21.0,
        )
        for i in range(12)
    ]


class TestMountRanker(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = FrameCatalogService()
        self.scaler = FocalScalerService()
        self.merger = GuideMergerService()
        self.window = NightWindowSpec(1765400000, 1765410000, max_shard_slots=8)

    def test_microbatch_accumulation_equals_full_batch_update(self) -> None:
        cands = _sample_cands("rank-eq")
        full_shards = self.catalog.ingest_and_shard(cands, "rank-eq", DEFAULT_RULE_V1.version_id, self.window)
        mb_shards = self.catalog.ingest_and_shard(
            cands, "rank-eq", DEFAULT_RULE_V1.version_id, self.window, PartitionPlan("microbatch", microbatch_size=3)
        )
        ref_stats = self.scaler.fit_reference_stats(full_shards, DEFAULT_RULE_V1)
        full_board = self.merger.merge_scaled_batches(
            self.scaler.scale_shards(full_shards, DEFAULT_RULE_V1, ref_stats), _weights(), "rank-eq"
        )
        mb_boards = [
            self.merger.merge_scaled_batches(
                self.scaler.scale_shards([sh], DEFAULT_RULE_V1, ref_stats), _weights(), "rank-eq"
            )
            for sh in mb_shards
        ]

        plan = AccumulationPlan(target_effective_obs=12, clip_norm=0.25, base_lr=0.08, seeing_decay=0.18)
        ledger_full = EphemLedgerService(":memory:")
        ledger_mb = EphemLedgerService(":memory:")
        try:
            res_full = MountRankerService(ledger_full).run_microbatch_sequence("rank-eq", [full_board], plan)
            res_mb = MountRankerService(ledger_mb).run_microbatch_sequence("rank-eq", mb_boards, plan)
            self.assertEqual(res_full.new_weights, res_mb.new_weights)
            self.assertEqual(res_full.raw_grad_norm, res_mb.raw_grad_norm)
            self.assertEqual(res_full.clipped_grad_norm, res_mb.clipped_grad_norm)
            self.assertEqual(res_full.effective_lr, res_mb.effective_lr)
        finally:
            ledger_full.close()
            ledger_mb.close()

    def test_gradient_clipping_caps_effective_batch_norm(self) -> None:
        ledger = EphemLedgerService(":memory:")
        try:
            cands = _sample_cands("rank-clip")
            shards = self.catalog.ingest_and_shard(cands, "rank-clip", DEFAULT_RULE_V1.version_id, self.window)
            board = self.merger.merge_scaled_batches(self.scaler.scale_shards(shards, DEFAULT_RULE_V1), _weights())
            plan = AccumulationPlan(target_effective_obs=12, clip_norm=0.005, base_lr=0.06, seeing_decay=0.18)
            res = MountRankerService(ledger).run_microbatch_sequence("rank-clip", [board], plan)
            self.assertLessEqual(res.clipped_grad_norm, 0.005 + 1e-9)
        finally:
            ledger.close()

    def test_seeing_decay_reduces_lr_under_worse_seeing(self) -> None:
        l_good, l_bad = EphemLedgerService(":memory:"), EphemLedgerService(":memory:")
        try:
            for ledger, sess, seeing in ((l_good, "good-see", 1.0), (l_bad, "bad-see", 4.5)):
                shards = self.catalog.ingest_and_shard(
                    _sample_cands(sess, seeing=seeing), sess, DEFAULT_RULE_V1.version_id, self.window
                )
                board = self.merger.merge_scaled_batches(self.scaler.scale_shards(shards, DEFAULT_RULE_V1), _weights())
                res = MountRankerService(ledger).run_microbatch_sequence(sess, [board])
                if sess == "good-see":
                    lr_good = res.effective_lr
                else:
                    lr_bad = res.effective_lr
            self.assertGreater(lr_good, lr_bad)
        finally:
            l_good.close()
            l_bad.close()

    def test_padding_slots_do_not_dilute_gradient_step(self) -> None:
        l_clean, l_pad = EphemLedgerService(":memory:"), EphemLedgerService(":memory:")
        try:
            cands = _sample_cands("rank-pad")
            s_clean = self.catalog.ingest_and_shard(cands, "rank-pad", DEFAULT_RULE_V1.version_id, self.window)
            s_pad = self.catalog.ingest_and_shard(
                cands, "rank-pad", DEFAULT_RULE_V1.version_id, self.window, PartitionPlan("full_batch", pad_to_slots=32)
            )
            b_clean = self.merger.merge_scaled_batches(self.scaler.scale_shards(s_clean, DEFAULT_RULE_V1), _weights())
            b_pad = self.merger.merge_scaled_batches(self.scaler.scale_shards(s_pad, DEFAULT_RULE_V1), _weights())
            r_clean = MountRankerService(l_clean).run_microbatch_sequence("rank-pad", [b_clean])
            r_pad = MountRankerService(l_pad).run_microbatch_sequence("rank-pad", [b_pad])
            self.assertEqual(r_clean.new_weights, r_pad.new_weights)
            self.assertEqual(r_clean.valid_obs_count, r_pad.valid_obs_count)
        finally:
            l_clean.close()
            l_pad.close()

    def test_stale_version_accumulator_rejected_after_version_change(self) -> None:
        ledger = EphemLedgerService(":memory:")
        try:
            ranker = MountRankerService(ledger)
            state = ranker.start_accumulator("rank-ver")
            ledger.register_version(
                OpticRuleVersion(
                    "v2.0-f4", 0.3, 0.2, 0.2, 0.2, 0.4, 1.0, 0.05, 0.2, 0.15, 19.2, status="active", created_seq=2
                )
            )
            shards = self.catalog.ingest_and_shard(_sample_cands("rank-ver"), "rank-ver", DEFAULT_RULE_V1.version_id, self.window)
            board = self.merger.merge_scaled_batches(self.scaler.scale_shards(shards, DEFAULT_RULE_V1), _weights())
            with self.assertRaises(VersionMismatchError):
                ranker.accumulate_microbatch(state, board)
        finally:
            ledger.close()

    def test_optimistic_lock_conflict_on_stale_checkpoint_revision(self) -> None:
        ledger = EphemLedgerService(":memory:")
        try:
            ranker = MountRankerService(ledger)
            shards = self.catalog.ingest_and_shard(_sample_cands("rank-lock"), "rank-lock", DEFAULT_RULE_V1.version_id, self.window)
            board = self.merger.merge_scaled_batches(self.scaler.scale_shards(shards, DEFAULT_RULE_V1), _weights())
            res1 = ranker.run_microbatch_sequence("rank-lock", [board])
            self.assertEqual(res1.checkpoint_revision, 1)
            state2 = ranker.accumulate_microbatch(ranker.start_accumulator("rank-lock"), board)
            with self.assertRaises(OptimisticLockError):
                ranker.apply_accumulated_update(state2, expected_revision=0)
        finally:
            ledger.close()


if __name__ == "__main__":
    unittest.main()

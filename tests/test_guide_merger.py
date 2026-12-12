"""Unit tests for guide_merger deterministic folding and five-mode score equivalence."""

from __future__ import annotations

import unittest

from astro_eyepiece.ephem_store import DEFAULT_RULE_V1
from astro_eyepiece.focal_scaler import FocalScalerService
from astro_eyepiece.frame_catalog import (
    EyepieceCandidate,
    FrameCatalogService,
    NightWindowSpec,
    PartitionPlan,
)
from astro_eyepiece.guide_merger import GuideMergerService, GuideScoreWeights


def _weights(version_id: str = "v1.0-f5") -> GuideScoreWeights:
    r = DEFAULT_RULE_V1
    return GuideScoreWeights(
        version_id=version_id,
        focal_weight=r.focal_weight,
        afov_weight=r.afov_weight,
        pupil_weight=r.pupil_weight,
        mag_weight=r.mag_weight,
        rms_penalty=r.rms_penalty,
        seeing_decay=r.seeing_decay,
    )


def _build_candidates() -> list[EyepieceCandidate]:
    specs = (
        ("TELEVUE-DELOS-12", "Lijiang-240", 12.0, 72.0, 2.4, 14.9, 1.4, 0.36),
        ("PENTAX-XW-10", "Lenghu-180", 10.0, 70.0, 2.0, 15.1, 1.5, 0.38),
        ("BAADER-MORPHEUS-9", "Xinglong-150", 9.0, 76.0, 1.8, 14.5, 1.7, 0.49),
        ("ES-82-11", "Delingha-200", 11.0, 82.0, 2.2, 14.4, 1.8, 0.54),
    )
    out: list[EyepieceCandidate] = []
    for idx in range(20):
        sku, station, focal, afov, pupil, mag, seeing, rms = specs[idx % len(specs)]
        out.append(
            EyepieceCandidate(
                eyepiece_sku=sku,
                station_id=station,
                session_id="merge-s1",
                obs_epoch_s=1765400500 + idx * 90,
                focal_mm=focal + (idx % 3) * 0.05,
                afov_deg=afov + (idx % 2) * 0.2,
                exit_pupil_mm=pupil + (idx % 3) * 0.01,
                limiting_mag=mag + (idx % 4) * 0.04,
                seeing_arcsec=seeing + (idx % 3) * 0.05,
                guide_rms=rms + (idx % 4) * 0.01,
                sky_sqm=21.1 - (idx % 3) * 0.2,
            )
        )
    return out


class TestGuideMerger(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = FrameCatalogService()
        self.scaler = FocalScalerService()
        self.merger = GuideMergerService()
        self.window = NightWindowSpec(1765400000, 1765410000, max_shard_slots=6)
        self.cands = _build_candidates()

    def _run_plan(self, plan: PartitionPlan):
        shards = self.catalog.ingest_and_shard(self.cands, "merge-s1", DEFAULT_RULE_V1.version_id, self.window, plan)
        scaled = self.scaler.scale_shards(shards, DEFAULT_RULE_V1)
        return self.merger.merge_scaled_batches(scaled, _weights(), session_id="merge-s1")

    def test_five_execution_modes_yield_identical_scores_and_checksum(self) -> None:
        b_single = self._run_plan(PartitionPlan("single"))
        b_micro = self._run_plan(PartitionPlan("microbatch", microbatch_size=3))
        b_full = self._run_plan(PartitionPlan("full_batch"))
        b_shuf = self._run_plan(PartitionPlan("shuffled", microbatch_size=5, shuffle_seed=99))
        b_pad = self._run_plan(PartitionPlan("padded_station_shards", pad_to_slots=8))

        for board in (b_single, b_micro, b_shuf, b_pad):
            self.assertEqual(board.board_checksum, b_full.board_checksum)
            self.assertEqual(board.aggregate_score_str, b_full.aggregate_score_str)
            self.assertEqual(self.merger.max_board_delta(b_full, board), 0.0)
            self.assertEqual(board.total_valid_obs, 20)

    def test_masked_padding_slots_ignored_without_score_drift(self) -> None:
        b_clean = self._run_plan(PartitionPlan("full_batch", pad_to_slots=0))
        b_padded = self._run_plan(PartitionPlan("full_batch", pad_to_slots=32))
        self.assertEqual(b_clean.board_checksum, b_padded.board_checksum)
        self.assertEqual(b_padded.ignored_masked_obs, 12)

    def test_deterministic_tie_break_orders_by_sku_ascending(self) -> None:
        tied = [
            EyepieceCandidate("SKU-Z", "St1", "merge-s1", 1765401000, 12.0, 72.0, 2.4, 14.8, 1.5, 0.4, 21.0),
            EyepieceCandidate("SKU-A", "St1", "merge-s1", 1765401100, 12.0, 72.0, 2.4, 14.8, 1.5, 0.4, 21.0),
        ]
        shards = self.catalog.ingest_and_shard(tied, "merge-s1", DEFAULT_RULE_V1.version_id, self.window)
        scaled = self.scaler.scale_shards(shards, DEFAULT_RULE_V1)
        board = self.merger.merge_scaled_batches(scaled, _weights())
        self.assertEqual([i.eyepiece_sku for i in board.items], ["SKU-A", "SKU-Z"])

    def test_cross_version_shard_contamination_raises(self) -> None:
        shards = self.catalog.ingest_and_shard(self.cands[:4], "merge-s1", DEFAULT_RULE_V1.version_id, self.window)
        scaled = self.scaler.scale_shards(shards, DEFAULT_RULE_V1)
        with self.assertRaises(ValueError):
            self.merger.merge_scaled_batches(scaled, _weights(version_id="v2.0-other"))

    def test_cross_session_shard_contamination_raises(self) -> None:
        s1 = self.catalog.ingest_and_shard(self.cands[:2], "sess-a", DEFAULT_RULE_V1.version_id, self.window)
        s2 = self.catalog.ingest_and_shard(self.cands[2:4], "sess-b", DEFAULT_RULE_V1.version_id, self.window)
        sc1 = self.scaler.scale_shards(s1, DEFAULT_RULE_V1)
        sc2 = self.scaler.scale_shards(s2, DEFAULT_RULE_V1)
        with self.assertRaises(ValueError):
            self.merger.merge_scaled_batches([sc1[0], sc2[0]], _weights())

    def test_empty_batch_list_returns_zeroed_board(self) -> None:
        board = self.merger.merge_scaled_batches([], _weights(), session_id="empty-1")
        self.assertEqual(board.total_valid_obs, 0)
        self.assertEqual(board.items, ())
        self.assertEqual(board.aggregate_score_str, "0.000000000000")


if __name__ == "__main__":
    unittest.main()

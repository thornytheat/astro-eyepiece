"""Unit tests for frame_catalog night windows, sharding, and padding mask invariants."""

from __future__ import annotations

import math
import unittest

from astro_eyepiece.frame_catalog import (
    EyepieceCandidate,
    FrameCatalogService,
    NightWindowSpec,
    PartitionPlan,
)


def _cand(
    sku: str = "TELEVUE-DELOS-12",
    station: str = "Lijiang-240",
    epoch: int = 1765401000,
    focal: float = 12.0,
    limiting_mag: float = 14.8,
    cloud_obscured: bool = False,
    is_padding: bool = False,
) -> EyepieceCandidate:
    return EyepieceCandidate(
        eyepiece_sku=sku,
        station_id=station,
        session_id="night-01",
        obs_epoch_s=epoch,
        focal_mm=focal,
        afov_deg=72.0,
        exit_pupil_mm=2.4,
        limiting_mag=limiting_mag,
        seeing_arcsec=1.45,
        guide_rms=0.41,
        sky_sqm=21.2,
        is_padding=is_padding,
        cloud_obscured=cloud_obscured,
    )


class TestFrameCatalog(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = FrameCatalogService()
        self.window = NightWindowSpec(window_start_s=1765400000, window_end_s=1765410000, max_shard_slots=4)

    def test_half_open_night_window_boundary(self) -> None:
        cands = [
            _cand(sku="BEFORE", epoch=1765399999),
            _cand(sku="EXACT-START", epoch=1765400000),
            _cand(sku="INSIDE", epoch=1765405000),
            _cand(sku="EXACT-END", epoch=1765410000),
        ]
        shards = self.svc.ingest_and_shard(cands, "night-01", "v1.0-f5", self.window)
        self.assertEqual(len(shards), 1)
        skus = [s.eyepiece_sku for s in shards[0].slots]
        self.assertEqual(skus, ["EXACT-START", "INSIDE"])
        self.assertEqual(shards[0].dropped_window_count, 2)

    def test_padding_slots_receive_false_validity_mask(self) -> None:
        cands = [_cand(sku="SKU-A", epoch=1765401000), _cand(sku="SKU-B", epoch=1765401200)]
        plan = PartitionPlan(mode="padded_station_shards", pad_to_slots=6)
        shards = self.svc.ingest_and_shard(cands, "night-01", "v1.0-f5", self.window, plan)
        self.assertEqual(len(shards), 1)
        self.assertEqual(len(shards[0].slots), 6)
        self.assertEqual(shards[0].valid_count, 2)
        self.assertEqual(shards[0].validity_mask, (True, True, False, False, False, False))
        self.assertTrue(all(slot.is_padding for slot in shards[0].slots[2:]))

    def test_cloud_obscured_and_nan_candidates_masked_invalid(self) -> None:
        cands = [
            _cand(sku="GOOD", epoch=1765401000),
            _cand(sku="CLOUDED", epoch=1765401100, cloud_obscured=True),
            _cand(sku="SENTINEL-MAG", epoch=1765401200, limiting_mag=-99.0),
            _cand(sku="NAN-FOCAL", epoch=1765401300, focal=math.nan),
        ]
        shards = self.svc.ingest_and_shard(cands, "night-01", "v1.0-f5", self.window)
        self.assertEqual(shards[0].valid_count, 1)
        self.assertEqual(shards[0].validity_mask, (True, False, False, False))

    def test_canonical_digest_invariant_to_arrival_order_and_padding(self) -> None:
        c1 = _cand(sku="PENTAX-XW-10", station="Lenghu-180", epoch=1765402000)
        c2 = _cand(sku="TELEVUE-DELOS-12", station="Lijiang-240", epoch=1765401000)
        c3 = _cand(sku="ES-82-11", station="Xinglong-150", epoch=1765403000)
        d_fwd = self.svc.batch_payload_digest([c1, c2, c3])
        d_rev = self.svc.batch_payload_digest([c3, c2, c1])
        d_with_pad = self.svc.batch_payload_digest([c2, _cand(sku="PAD", is_padding=True), c3, c1])
        self.assertEqual(d_fwd, d_rev)
        self.assertEqual(d_fwd, d_with_pad)

    def test_microbatch_and_single_partition_modes(self) -> None:
        cands = [_cand(sku=f"SKU-{i}", epoch=1765401000 + i * 60) for i in range(7)]
        single_shards = self.svc.ingest_and_shard(
            cands, "night-01", "v1.0-f5", self.window, PartitionPlan(mode="single")
        )
        mb_shards = self.svc.ingest_and_shard(
            cands, "night-01", "v1.0-f5", self.window, PartitionPlan(mode="microbatch", microbatch_size=3)
        )
        self.assertEqual(len(single_shards), 7)
        self.assertEqual([s.valid_count for s in mb_shards], [3, 3, 1])

    def test_invalid_window_spec_raises_value_error(self) -> None:
        bad_win = NightWindowSpec(window_start_s=2000, window_end_s=2000)
        with self.assertRaises(ValueError):
            self.svc.ingest_and_shard([_cand(epoch=2000)], "night-01", "v1.0-f5", bad_win)


if __name__ == "__main__":
    unittest.main()

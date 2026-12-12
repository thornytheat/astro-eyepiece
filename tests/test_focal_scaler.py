"""Unit tests for focal_scaler optical normalization, sentinel isolation, and zero-var guard."""

from __future__ import annotations

import math
import unittest

from astro_eyepiece.ephem_store import DEFAULT_RULE_V1, VersionMismatchError
from astro_eyepiece.focal_scaler import FocalScalerService
from astro_eyepiece.frame_catalog import (
    EyepieceCandidate,
    FrameCatalogService,
    NightWindowSpec,
    PartitionPlan,
)


def _obs(
    sku: str,
    station: str,
    epoch: int,
    focal: float,
    afov: float,
    pupil: float,
    mag: float,
    rms: float,
    cloud_obscured: bool = False,
) -> EyepieceCandidate:
    return EyepieceCandidate(
        eyepiece_sku=sku,
        station_id=station,
        session_id="scale-s1",
        obs_epoch_s=epoch,
        focal_mm=focal,
        afov_deg=afov,
        exit_pupil_mm=pupil,
        limiting_mag=mag,
        seeing_arcsec=1.5,
        guide_rms=rms,
        sky_sqm=21.0,
        cloud_obscured=cloud_obscured,
    )


class TestFocalScaler(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = FrameCatalogService()
        self.scaler = FocalScalerService()
        self.window = NightWindowSpec(1765400000, 1765410000, max_shard_slots=6)
        self.rule = DEFAULT_RULE_V1

    def test_padding_and_cloud_sentinels_produce_zero_vectors(self) -> None:
        cands = [
            _obs("A", "St1", 1765401000, 10.0, 70.0, 2.0, 14.5, 0.35),
            _obs("B", "St1", 1765401100, 14.0, 82.0, 2.8, 15.1, 0.55),
            _obs("C-CLOUD", "St1", 1765401200, 12.0, 72.0, 2.4, -99.0, 0.40, cloud_obscured=True),
        ]
        shards = self.catalog.ingest_and_shard(
            cands, "scale-s1", self.rule.version_id, self.window, PartitionPlan("padded_station_shards", pad_to_slots=6)
        )
        scaled = self.scaler.scale_shards(shards, self.rule)
        self.assertEqual(scaled[0].stats.valid_count, 2)
        self.assertEqual(scaled[0].masked_out_count, 4)
        for vec in scaled[0].vectors:
            if not vec.active_mask:
                self.assertEqual(vec.features, (0.0, 0.0, 0.0, 0.0, 0.0))

    def test_zero_variance_axis_protected_without_nan(self) -> None:
        cands = [
            _obs("SKU-1", "St1", 1765401000, 12.5, 70.0, 2.5, 14.8, 0.40),
            _obs("SKU-2", "St2", 1765401100, 12.5, 70.0, 2.5, 15.2, 0.50),
            _obs("SKU-3", "St3", 1765401200, 12.5, 70.0, 2.5, 14.6, 0.30),
        ]
        shards = self.catalog.ingest_and_shard(cands, "scale-s1", self.rule.version_id, self.window)
        scaled = self.scaler.scale_shards(shards, self.rule)
        self.assertIn("focal_mm", scaled[0].stats.zero_var_axes)
        self.assertIn("afov_deg", scaled[0].stats.zero_var_axes)
        self.assertIn("exit_pupil_mm", scaled[0].stats.zero_var_axes)
        for vec in scaled[0].vectors:
            self.assertTrue(all(math.isfinite(f) for f in vec.features))
            self.assertEqual(vec.features[0], 0.0)
            self.assertEqual(vec.features[1], 0.0)
            self.assertEqual(vec.features[2], 0.0)

    def test_cross_shard_reference_stats_identical_across_splits(self) -> None:
        cands = [
            _obs(f"SKU-{i % 3}", f"St-{i % 2}", 1765401000 + i * 60, 9.0 + i * 0.5, 68.0 + i, 1.8 + i * 0.1, 14.2 + i * 0.15, 0.3 + i * 0.02)
            for i in range(10)
        ]
        full_shards = self.catalog.ingest_and_shard(cands, "scale-s1", self.rule.version_id, self.window)
        mb_shards = self.catalog.ingest_and_shard(
            cands, "scale-s1", self.rule.version_id, self.window, PartitionPlan("microbatch", microbatch_size=3)
        )
        pad_shards = self.catalog.ingest_and_shard(
            cands, "scale-s1", self.rule.version_id, self.window, PartitionPlan("padded_station_shards", pad_to_slots=8)
        )
        st_full = self.scaler.fit_reference_stats(full_shards, self.rule)
        st_mb = self.scaler.fit_reference_stats(mb_shards, self.rule)
        st_pad = self.scaler.fit_reference_stats(pad_shards, self.rule)
        self.assertEqual(st_full, st_mb)
        self.assertEqual(st_full, st_pad)

    def test_extreme_optical_outlier_clamped_within_hard_cap(self) -> None:
        cands = [
            _obs(f"NOM-{i}", "St1", 1765401000 + i * 10, 12.0 + (i % 2) * 0.1, 72.0, 2.4, 14.8, 0.4)
            for i in range(40)
        ]
        cands.append(_obs("SPIKE", "St1", 1765405000, 950.0, 72.0, 2.4, 14.8, 0.4))
        shards = self.catalog.ingest_and_shard(cands, "scale-s1", self.rule.version_id, self.window)
        scaled = self.scaler.scale_shards(shards, self.rule)
        spike_vec = [v for v in scaled[0].vectors if v.eyepiece_sku == "SPIKE"][0]
        self.assertLessEqual(abs(spike_vec.features[0]), 6.0)
        self.assertGreater(spike_vec.features[0], 3.5)

    def test_version_mismatch_rejected_during_scaling(self) -> None:
        cands = [_obs("A", "St1", 1765401000, 12.0, 72.0, 2.4, 14.8, 0.4)]
        shards = self.catalog.ingest_and_shard(cands, "scale-s1", "v9.9-stale", self.window)
        with self.assertRaises(VersionMismatchError):
            self.scaler.scale_shards(shards, self.rule)

    def test_all_masked_shard_produces_empty_stats_cleanly(self) -> None:
        cands = [_obs("CLOUD", "St1", 1765401000, 12.0, 72.0, 2.4, -99.0, 0.4, cloud_obscured=True)]
        shards = self.catalog.ingest_and_shard(cands, "scale-s1", self.rule.version_id, self.window)
        scaled = self.scaler.scale_shards(shards, self.rule)
        self.assertEqual(scaled[0].stats.valid_count, 0)
        self.assertFalse(scaled[0].vectors[0].active_mask)


if __name__ == "__main__":
    unittest.main()

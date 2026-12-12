"""Public replay, reconciliation, demo pipeline, and O(N) benchmark orchestrator."""

from __future__ import annotations

import math
import time
import tracemalloc
from typing import Sequence

from astro_eyepiece.ephem_store.contracts import OpticRuleVersion, VersionMismatchError
from astro_eyepiece.ephem_store.service import EphemLedgerService
from astro_eyepiece.focal_scaler.service import FocalScalerService
from astro_eyepiece.frame_catalog.contracts import EyepieceCandidate, NightWindowSpec, PartitionPlan
from astro_eyepiece.frame_catalog.service import FrameCatalogService
from astro_eyepiece.guide_merger.contracts import GuideScoreWeights, MergedRankBoard
from astro_eyepiece.guide_merger.service import GuideMergerService
from astro_eyepiece.mount_ranker.service import MountRankerService
from astro_eyepiece.optic_replay.contracts import (
    BenchMetrics,
    DemoPipelineReport,
    EquivalenceReplayReport,
    ModeRunSummary,
    ReconciliationReport,
)
from astro_eyepiece.seeing_guard.service import SeeingGuardService

CATALOG_SPECS = (
    ("TELEVUE-DELOS-12", 12.0, 72.0, 2.40, 14.8, 1.45, 0.42),
    ("PENTAX-XW-10", 10.0, 70.0, 2.00, 15.1, 1.52, 0.39),
    ("BAADER-MORPHEUS-9", 9.0, 76.0, 1.80, 14.6, 1.68, 0.48),
    ("TAKAHASHI-LE-12.5", 12.5, 52.0, 2.50, 14.9, 1.38, 0.36),
    ("ES-82-11", 11.0, 82.0, 2.20, 14.4, 1.75, 0.52),
    ("TELEVUE-NAGLER-13", 13.0, 82.0, 2.60, 14.7, 1.60, 0.44),
)
STATIONS = ("Lijiang-240", "Lenghu-180", "Xinglong-150", "Delingha-200")
BASE_WINDOW_START = 1765400000
BASE_WINDOW_END = 1765428800


def rule_to_guide_weights(rule: OpticRuleVersion) -> GuideScoreWeights:
    """Project an OpticRuleVersion from ephem_store into GuideScoreWeights for guide_merger."""
    return GuideScoreWeights(
        rule.version_id, rule.focal_weight, rule.afov_weight, rule.pupil_weight,
        rule.mag_weight, rule.rms_penalty, rule.seeing_decay,
    )


class OpticReplayService:
    """Orchestrates end-to-end guiding eyepiece ranking, five-mode replay, audit, and bench."""

    def __init__(self, ledger: EphemLedgerService) -> None:
        self._ledger = ledger
        self._catalog = FrameCatalogService()
        self._scaler = FocalScalerService()
        self._merger = GuideMergerService()
        self._ranker = MountRankerService(ledger)
        self._guard = SeeingGuardService(ledger, self._ranker)

    def build_observing_dataset(
        self, session_id: str, count: int = 24, include_anomalies: bool = True
    ) -> list[EyepieceCandidate]:
        """Generate realistic multi-station guiding eyepiece observations with optional noise."""
        items: list[EyepieceCandidate] = []
        for idx in range(count):
            sku, focal, afov, pupil, mag, seeing, rms = CATALOG_SPECS[idx % len(CATALOG_SPECS)]
            phase = ((idx * 37) % 19) - 9
            items.append(
                EyepieceCandidate(
                    eyepiece_sku=sku, station_id=STATIONS[idx % len(STATIONS)], session_id=session_id,
                    obs_epoch_s=BASE_WINDOW_START + 120 + idx * 180, focal_mm=round(focal + phase * 0.02, 4),
                    afov_deg=round(afov + phase * 0.05, 4), exit_pupil_mm=round(pupil + phase * 0.004, 4),
                    limiting_mag=round(mag + phase * 0.03, 4), seeing_arcsec=round(max(0.85, seeing + phase * 0.025), 4),
                    guide_rms=round(max(0.18, rms + phase * 0.008), 4), sky_sqm=round(21.1 - (idx % 4) * 0.25, 3),
                )
            )
        if include_anomalies:
            items.extend([
                EyepieceCandidate("TELEVUE-DELOS-12", "Lijiang-240", session_id, BASE_WINDOW_START + 500, 12.0, 72.0, 2.4, -99.0, 1.9, 0.5, 20.4, cloud_obscured=True),
                EyepieceCandidate("PENTAX-XW-10", "Xinglong-150", session_id, BASE_WINDOW_END, 10.0, 70.0, 2.0, 15.0, 1.5, 0.4, 20.8),
            ])
        return items

    def execute_rank_mode(
        self, candidates: Sequence[EyepieceCandidate], session_id: str,
        rule: OpticRuleVersion, window: NightWindowSpec, plan: PartitionPlan,
    ) -> tuple[MergedRankBoard, int]:
        """Run catalog -> scaler -> merger under a specified partitioning plan."""
        shards = self._catalog.ingest_and_shard(candidates, session_id, rule.version_id, window, plan)
        scaled = self._scaler.scale_shards(shards, rule)
        return self._merger.merge_scaled_batches(scaled, rule_to_guide_weights(rule), session_id=session_id), len(shards)

    def run_five_mode_replay(self, session_id: str = "night-replay-01") -> EquivalenceReplayReport:
        """Replay single, microbatch, full-batch, shuffled, and padded multi-station shards."""
        rule = self._ledger.get_active_version()
        window = NightWindowSpec(BASE_WINDOW_START, BASE_WINDOW_END, max_shard_slots=8)
        dataset = self.build_observing_dataset(session_id=session_id, count=30, include_anomalies=True)
        plans = (
            ("single", PartitionPlan("single")),
            ("microbatch", PartitionPlan("microbatch", microbatch_size=4)),
            ("full_batch", PartitionPlan("full_batch")),
            ("shuffled", PartitionPlan("shuffled", microbatch_size=5, shuffle_seed=1717)),
            ("padded_station_shards", PartitionPlan("padded_station_shards", pad_to_slots=8)),
        )
        boards = [(name, *self.execute_rank_mode(dataset, session_id, rule, window, plan)) for name, plan in plans]
        baseline = boards[2][1]
        summaries: list[ModeRunSummary] = []
        max_delta, all_match = 0.0, True
        for name, board, shard_cnt in boards:
            delta = self._merger.max_board_delta(baseline, board)
            max_delta = max(max_delta, delta)
            if delta > 0.0 or board.board_checksum != baseline.board_checksum:
                all_match = False
            summaries.append(ModeRunSummary(
                name, shard_cnt, board.total_valid_obs, board.ignored_masked_obs,
                board.items[0].eyepiece_sku if board.items else "", board.aggregate_score_str, board.board_checksum, delta,
            ))

        self._ledger.register_version(OpticRuleVersion(
            "v2.0-f4-narrow", 0.35, 0.20, 0.15, 0.25, 0.45, 1.0, 0.05, 0.20, 0.15, 19.2, status="active", created_seq=2
        ))
        version_isolated = False
        try:
            self._guard.gate_and_commit_board(f"{session_id}-stale-v1", baseline, self._catalog.batch_payload_digest(dataset))
        except VersionMismatchError:
            version_isolated = True
        self._guard.rollback_and_isolate(session_id=session_id, target_version_id=rule.version_id)

        polluted = [EyepieceCandidate("ES-82-11", "Urban-Test", session_id, BASE_WINDOW_START + 900, 11.0, 82.0, 2.2, 12.1, 2.1, 0.65, 16.8)]
        p_board, _ = self.execute_rank_mode(polluted, session_id, rule, window, PartitionPlan("full_batch"))
        self._guard.gate_and_commit_board(f"{session_id}-polluted-01", p_board, self._catalog.batch_payload_digest(polluted))
        return EquivalenceReplayReport(
            session_id, rule.version_id, all_match, max_delta, tuple(summaries),
            version_isolated, len(self._ledger.list_quarantines(session_id)),
        )

    def run_demo_pipeline(self, session_id: str = "demo-ngc7000") -> DemoPipelineReport:
        """Execute full ingest -> scale -> merge -> guard -> checkpoint -> reconcile pipeline."""
        rule = self._ledger.get_active_version()
        window = NightWindowSpec(BASE_WINDOW_START, BASE_WINDOW_END, max_shard_slots=8)
        dataset = self.build_observing_dataset(session_id=session_id, count=24, include_anomalies=True)
        board, _ = self.execute_rank_mode(dataset, session_id, rule, window, PartitionPlan("padded_station_shards", pad_to_slots=8))
        gate_ok = self._guard.gate_and_commit_board(f"{session_id}-main-01", board, self._catalog.batch_payload_digest(dataset))
        polluted = [EyepieceCandidate("ES-82-11", "City-Dome", session_id, BASE_WINDOW_START + 600, 11.0, 82.0, 2.2, 11.8, 2.8, 0.72, 16.5)]
        p_board, _ = self.execute_rank_mode(polluted, session_id, rule, window, PartitionPlan("full_batch"))
        self._guard.gate_and_commit_board(f"{session_id}-polluted-02", p_board, self._catalog.batch_payload_digest(polluted))
        recon = self.reconcile_session(session_id)
        return DemoPipelineReport(
            session_id, rule.version_id, board.items[0].eyepiece_sku if board.items else "",
            len(board.items), gate_ok.drift.rel_drift, recon.quarantined_batches,
            board.board_checksum, recon.checkpoint_revision, recon.reconciled,
        )

    def reconcile_session(self, session_id: str) -> ReconciliationReport:
        """Audit ledger commits, quarantines, and checkpoint consistency for one session."""
        snap = self._ledger.snapshot(session_id)
        ckpt = snap.checkpoint
        reconciled = ckpt is not None and ckpt.version_id == snap.active_version
        return ReconciliationReport(
            session_id, snap.active_version, snap.committed_batches, snap.quarantined_batches,
            snap.retracted_batches, ckpt.revision if ckpt else 0, ckpt.valid_samples if ckpt else 0,
            ckpt.score_digest if ckpt else "", reconciled, 0.0 if reconciled else 1.0,
        )

    def run_benchmark(self, items: int = 1000, batch_size: int = 32) -> BenchMetrics:
        """Benchmark O(N) scaling throughput, per-batch P95 latency, and peak memory KB."""
        item_count, b_size = max(1, items), max(1, batch_size)
        rule = self._ledger.get_active_version()
        window = NightWindowSpec(BASE_WINDOW_START, BASE_WINDOW_START + item_count * 200 + 5000)
        dataset = self.build_observing_dataset("bench-session", count=item_count, include_anomalies=False)

        tracemalloc.start()
        t_start = time.perf_counter()
        shards = self._catalog.ingest_and_shard(dataset, "bench-session", rule.version_id, window, PartitionPlan("microbatch", microbatch_size=b_size))
        ref_stats = self._scaler.fit_reference_stats(shards, rule)
        weights = rule_to_guide_weights(rule)
        latencies_ms: list[float] = []
        scaled_batches = []
        for shard in shards:
            b0 = time.perf_counter()
            sb = self._scaler.scale_shards([shard], rule, reference_stats=ref_stats)[0]
            self._merger.fold_single_shard(sb, weights)
            latencies_ms.append((time.perf_counter() - b0) * 1000.0)
            scaled_batches.append(sb)
        final_board = self._merger.merge_scaled_batches(scaled_batches, weights, session_id="bench-session")
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        latencies_ms.sort()
        p95_idx = max(0, min(len(latencies_ms) - 1, int(math.ceil(0.95 * len(latencies_ms))) - 1))
        return BenchMetrics(
            item_count, b_size, len(shards), round(elapsed_ms, 3),
            round(item_count / max(elapsed_ms / 1000.0, 1e-6), 2),
            round(latencies_ms[p95_idx] if latencies_ms else 0.0, 4),
            round(peak_bytes / 1024.0, 2), final_board.board_checksum,
        )

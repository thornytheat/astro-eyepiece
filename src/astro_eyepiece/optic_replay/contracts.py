"""Contracts for five-mode equivalence replay, reconciliation audits, and O(N) benchmarks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModeRunSummary:
    """Summary output of one execution partitioning mode during equivalence replay."""

    mode_name: str
    shard_count: int
    total_valid_obs: int
    ignored_masked_obs: int
    top_eyepiece_sku: str
    aggregate_score_str: str
    board_checksum: str
    max_item_delta: float


@dataclass(frozen=True)
class EquivalenceReplayReport:
    """Full five-mode numerical alignment and version-isolation replay report."""

    session_id: str
    version_id: str
    all_modes_match: bool
    max_cross_mode_delta: float
    modes: tuple[ModeRunSummary, ...]
    version_swap_isolated: bool
    quarantine_count: int


@dataclass(frozen=True)
class ReconciliationReport:
    """Session-level reconciliation comparing ledger commits, quarantines, and checkpoint state."""

    session_id: str
    active_version: str
    committed_batches: int
    quarantined_batches: int
    retracted_batches: int
    checkpoint_revision: int
    checkpoint_valid_samples: int
    score_digest: str
    reconciled: bool
    discrepancy: float


@dataclass(frozen=True)
class DemoPipelineReport:
    """Structured diagnostic summary emitted by the end-to-end demo command."""

    session_id: str
    active_version: str
    top_eyepiece: str
    ranked_count: int
    batch_drift: float
    quarantine_count: int
    board_checksum: str
    checkpoint_revision: int
    reconciled: bool


@dataclass(frozen=True)
class BenchMetrics:
    """Linear scaling throughput, P95 batch latency, and tracemalloc peak memory metrics."""

    item_count: int
    batch_size: int
    batch_count: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kb: float
    board_checksum: str

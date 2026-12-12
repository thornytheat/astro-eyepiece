"""Public catalog service for ingesting, windowing, sharding, and padding eyepiece batches."""

from __future__ import annotations

from collections import defaultdict
import random
from typing import Sequence

from astro_eyepiece.frame_catalog.cand_packer import (
    compute_canonical_digest,
    filter_night_window,
    is_candidate_valid,
    pack_shard,
)
from astro_eyepiece.frame_catalog.contracts import (
    EyepieceCandidate,
    NightWindowSpec,
    PackedCandidateShard,
    PartitionPlan,
)


class FrameCatalogService:
    """Builds deterministic, masked candidate shards across observing stations and microbatches."""

    def ingest_and_shard(
        self,
        candidates: Sequence[EyepieceCandidate],
        session_id: str,
        version_id: str,
        window: NightWindowSpec,
        plan: PartitionPlan | None = None,
    ) -> list[PackedCandidateShard]:
        """Filter candidates by night window and partition according to the requested mode."""
        if window.window_end_s <= window.window_start_s:
            raise ValueError("NightWindowSpec requires window_end_s > window_start_s")
        active_plan = plan or PartitionPlan(mode="full_batch", pad_to_slots=0)
        accepted, dropped = filter_night_window(candidates, window)
        if not accepted:
            return []

        mode = active_plan.mode
        if mode == "single":
            return [
                pack_shard(
                    shard_id=f"{session_id}-single-{idx:04d}",
                    session_id=session_id,
                    station_id=cand.station_id,
                    version_id=version_id,
                    raw_slots=[cand],
                    pad_to_slots=active_plan.pad_to_slots,
                    dropped_window_count=dropped if idx == 0 else 0,
                )
                for idx, cand in enumerate(accepted)
            ]

        if mode == "microbatch":
            step = max(1, active_plan.microbatch_size)
            shards: list[PackedCandidateShard] = []
            for idx in range(0, len(accepted), step):
                chunk = accepted[idx : idx + step]
                shards.append(
                    pack_shard(
                        shard_id=f"{session_id}-mb-{idx // step:04d}",
                        session_id=session_id,
                        station_id=chunk[0].station_id,
                        version_id=version_id,
                        raw_slots=chunk,
                        pad_to_slots=active_plan.pad_to_slots,
                        dropped_window_count=dropped if idx == 0 else 0,
                    )
                )
            return shards

        if mode == "shuffled":
            rng = random.Random(active_plan.shuffle_seed or 202611)
            shuffled = list(accepted)
            rng.shuffle(shuffled)
            step = max(1, active_plan.microbatch_size)
            return [
                pack_shard(
                    shard_id=f"{session_id}-shuf-{idx // step:04d}",
                    session_id=session_id,
                    station_id="MULTI-STATION",
                    version_id=version_id,
                    raw_slots=shuffled[idx : idx + step],
                    pad_to_slots=active_plan.pad_to_slots,
                    dropped_window_count=dropped if idx == 0 else 0,
                )
                for idx in range(0, len(shuffled), step)
            ]

        if mode == "padded_station_shards":
            by_station: dict[str, list[EyepieceCandidate]] = defaultdict(list)
            for cand in accepted:
                by_station[cand.station_id].append(cand)
            pad_width = max(active_plan.pad_to_slots, window.max_shard_slots)
            result: list[PackedCandidateShard] = []
            for st_idx, station_id in enumerate(sorted(by_station.keys())):
                st_items = by_station[station_id]
                for chunk_idx in range(0, len(st_items), pad_width):
                    chunk = st_items[chunk_idx : chunk_idx + pad_width]
                    result.append(
                        pack_shard(
                            shard_id=f"{session_id}-{station_id}-s{chunk_idx // pad_width:02d}",
                            session_id=session_id,
                            station_id=station_id,
                            version_id=version_id,
                            raw_slots=chunk,
                            pad_to_slots=pad_width,
                            dropped_window_count=dropped if (st_idx == 0 and chunk_idx == 0) else 0,
                        )
                    )
            return result

        return [
            pack_shard(
                shard_id=f"{session_id}-full-0000",
                session_id=session_id,
                station_id="ALL-STATIONS",
                version_id=version_id,
                raw_slots=accepted,
                pad_to_slots=active_plan.pad_to_slots,
                dropped_window_count=dropped,
            )
        ]

    def batch_payload_digest(self, candidates: Sequence[EyepieceCandidate]) -> str:
        """Compute deterministic digest over valid candidates for idempotency checks."""
        return compute_canonical_digest(candidates)

    def count_valid(self, candidates: Sequence[EyepieceCandidate]) -> int:
        """Return count of valid non-padding, unclouded optical candidates."""
        return sum(1 for cand in candidates if is_candidate_valid(cand))

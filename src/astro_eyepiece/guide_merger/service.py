"""Public merger service folding scaled shards into canonical guiding rank boards."""

from __future__ import annotations

from typing import Sequence

from astro_eyepiece.focal_scaler.contracts import ScaledShardBatch
from astro_eyepiece.guide_merger.contracts import (
    GuideScoreWeights,
    MergedRankBoard,
    PartialScoreBucket,
)
from astro_eyepiece.guide_merger.score_fold import (
    finalize_rank_board,
    fold_vectors_to_buckets,
    merge_bucket_maps,
)


class GuideMergerService:
    """Deterministically reduces scaled candidate shards across stations and microbatches."""

    def fold_single_shard(
        self,
        batch: ScaledShardBatch,
        weights: GuideScoreWeights,
    ) -> tuple[dict[str, PartialScoreBucket], int]:
        """Fold one scaled shard into exact SKU partial buckets after version validation."""
        if batch.version_id != weights.version_id:
            raise ValueError(
                f"Scaled shard {batch.shard_id} version {batch.version_id} != weights version {weights.version_id}"
            )
        return fold_vectors_to_buckets(batch.vectors, weights)

    def merge_scaled_batches(
        self,
        batches: Sequence[ScaledShardBatch],
        weights: GuideScoreWeights,
        session_id: str | None = None,
    ) -> MergedRankBoard:
        """Fold and merge multiple scaled shards into an order-invariant rank board."""
        if not batches:
            sid = session_id or "empty-session"
            return finalize_rank_board(sid, weights.version_id, {}, ignored_masked_obs=0)

        target_session = session_id or batches[0].session_id
        partial_maps: list[dict[str, PartialScoreBucket]] = []
        total_ignored = 0

        for batch in batches:
            if batch.session_id != target_session:
                raise ValueError(
                    f"Cross-session shard contamination: {batch.session_id} != {target_session}"
                )
            if batch.version_id != weights.version_id:
                raise ValueError(
                    f"Cross-version shard contamination: {batch.version_id} != {weights.version_id}"
                )
            bucket_map, ignored = fold_vectors_to_buckets(batch.vectors, weights)
            partial_maps.append(bucket_map)
            total_ignored += ignored

        combined = merge_bucket_maps(partial_maps)
        return finalize_rank_board(target_session, weights.version_id, combined, total_ignored)

    def max_board_delta(self, left: MergedRankBoard, right: MergedRankBoard) -> float:
        """Compute max absolute rank_score discrepancy across two boards for equivalence checks."""
        left_map = {item.eyepiece_sku: item.rank_score for item in left.items}
        right_map = {item.eyepiece_sku: item.rank_score for item in right.items}
        all_skus = set(left_map.keys()) | set(right_map.keys())
        if not all_skus:
            return 0.0
        return max(abs(left_map.get(sku, 0.0) - right_map.get(sku, 0.0)) for sku in all_skus)

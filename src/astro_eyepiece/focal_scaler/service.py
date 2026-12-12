"""Public scaling service computing cross-shard optical stats and masked feature vectors."""

from __future__ import annotations

from typing import Sequence

from astro_eyepiece.ephem_store.contracts import OpticRuleVersion, VersionMismatchError
from astro_eyepiece.focal_scaler.contracts import OpticalReferenceStats, ScaledShardBatch
from astro_eyepiece.focal_scaler.optic_norm import (
    compute_shard_moments,
    merge_axis_moments,
    scale_candidate_slot,
)
from astro_eyepiece.frame_catalog.contracts import PackedCandidateShard


class FocalScalerService:
    """Standardizes multi-shard optical features under an explicit versioned rule."""

    def fit_reference_stats(
        self,
        shards: Sequence[PackedCandidateShard],
        rule: OpticRuleVersion,
    ) -> OpticalReferenceStats:
        """Fit exact cross-shard optical mean and std ignoring padding and cloud sentinels."""
        for shard in shards:
            if shard.version_id != rule.version_id:
                raise VersionMismatchError(
                    f"Shard {shard.shard_id} version {shard.version_id} != active rule {rule.version_id}"
                )
        moments = [compute_shard_moments(shard) for shard in shards]
        return merge_axis_moments(moments, version_id=rule.version_id)

    def scale_shards(
        self,
        shards: Sequence[PackedCandidateShard],
        rule: OpticRuleVersion,
        reference_stats: OpticalReferenceStats | None = None,
    ) -> list[ScaledShardBatch]:
        """Scale all shards using shared exact reference stats so split boundaries cause zero drift."""
        stats = reference_stats or self.fit_reference_stats(shards, rule)
        if stats.version_id != rule.version_id:
            raise VersionMismatchError(
                f"Reference stats version {stats.version_id} != rule version {rule.version_id}"
            )
        batches: list[ScaledShardBatch] = []
        for shard in shards:
            if shard.version_id != rule.version_id:
                raise VersionMismatchError(
                    f"Shard {shard.shard_id} version {shard.version_id} != rule version {rule.version_id}"
                )
            vectors = tuple(
                scale_candidate_slot(cand, flag, stats, rule.version_id)
                for cand, flag in zip(shard.slots, shard.validity_mask)
            )
            masked_out = sum(1 for vec in vectors if not vec.active_mask)
            batches.append(
                ScaledShardBatch(
                    shard_id=shard.shard_id,
                    session_id=shard.session_id,
                    version_id=rule.version_id,
                    vectors=vectors,
                    stats=stats,
                    masked_out_count=masked_out,
                )
            )
        return batches

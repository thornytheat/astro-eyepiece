"""Exact Decimal canonical folding kernel guaranteeing five-mode ranking equivalence."""

from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
from typing import Iterable, Mapping

from astro_eyepiece.focal_scaler.contracts import ScaledCandidateVector
from astro_eyepiece.guide_merger.contracts import (
    EyepieceRankItem,
    GuideScoreWeights,
    MergedRankBoard,
    PartialScoreBucket,
)

SCORE_QUANT = Decimal("1e-12")
ZERO_FIVE = (Decimal(0), Decimal(0), Decimal(0), Decimal(0), Decimal(0))


def score_observation_exact(vec: ScaledCandidateVector, weights: GuideScoreWeights) -> Decimal:
    """Compute quantized exact Decimal guiding suitability score for one active observation."""
    if not vec.active_mask:
        return Decimal(0)
    with localcontext() as ctx:
        ctx.prec = 34
        f_z, a_z, p_z, m_z, r_z = (Decimal(f"{val:.10f}") for val in vec.features)
        w_f = Decimal(f"{weights.focal_weight:.10f}")
        w_a = Decimal(f"{weights.afov_weight:.10f}")
        w_p = Decimal(f"{weights.pupil_weight:.10f}")
        w_m = Decimal(f"{weights.mag_weight:.10f}")
        w_r = Decimal(f"{weights.rms_penalty:.10f}")
        s_decay = Decimal(f"{weights.seeing_decay:.10f}")
        seeing_d = Decimal(f"{vec.seeing_arcsec:.8f}")

        linear_score = w_f * f_z + w_a * a_z + w_p * p_z + w_m * m_z - w_r * r_z
        seeing_factor = Decimal(1) / (Decimal(1) + s_decay * seeing_d)
        raw = linear_score * seeing_factor
        return raw.quantize(SCORE_QUANT)


def fold_vectors_to_buckets(
    vectors: Iterable[ScaledCandidateVector],
    weights: GuideScoreWeights,
) -> tuple[dict[str, PartialScoreBucket], int]:
    """Fold active vectors into exact SKU partial buckets while ignoring masked slots."""
    active_vecs: list[ScaledCandidateVector] = []
    ignored = 0
    for vec in vectors:
        if vec.active_mask:
            active_vecs.append(vec)
        else:
            ignored += 1

    active_vecs.sort(key=lambda v: (v.eyepiece_sku, v.station_id, v.obs_epoch_s))
    buckets: dict[str, PartialScoreBucket] = {}

    with localcontext() as ctx:
        ctx.prec = 34
        for vec in active_vecs:
            obs_score = score_observation_exact(vec, weights)
            rms_d = Decimal(f"{vec.guide_rms:.8f}")
            seeing_d = Decimal(f"{vec.seeing_arcsec:.8f}")
            feat_d = tuple(Decimal(f"{v:.10f}") for v in vec.features)
            prev = buckets.get(vec.eyepiece_sku)
            if prev is None:
                buckets[vec.eyepiece_sku] = PartialScoreBucket(
                    eyepiece_sku=vec.eyepiece_sku,
                    obs_count=1,
                    score_sum=obs_score,
                    rms_sum=rms_d,
                    seeing_sum=seeing_d,
                    min_sky_sqm=vec.sky_sqm,
                    max_seeing_arcsec=vec.seeing_arcsec,
                    stations=frozenset((vec.station_id,)),
                    feature_sums=feat_d,  # type: ignore[arg-type]
                )
            else:
                buckets[vec.eyepiece_sku] = PartialScoreBucket(
                    eyepiece_sku=vec.eyepiece_sku,
                    obs_count=prev.obs_count + 1,
                    score_sum=prev.score_sum + obs_score,
                    rms_sum=prev.rms_sum + rms_d,
                    seeing_sum=prev.seeing_sum + seeing_d,
                    min_sky_sqm=min(prev.min_sky_sqm, vec.sky_sqm),
                    max_seeing_arcsec=max(prev.max_seeing_arcsec, vec.seeing_arcsec),
                    stations=prev.stations | {vec.station_id},
                    feature_sums=tuple(prev.feature_sums[i] + feat_d[i] for i in range(5)),  # type: ignore[arg-type]
                )
    return buckets, ignored


def merge_bucket_maps(
    bucket_maps: Iterable[Mapping[str, PartialScoreBucket]],
) -> dict[str, PartialScoreBucket]:
    """Associatively combine partial SKU buckets from independent shards."""
    merged: dict[str, PartialScoreBucket] = {}
    with localcontext() as ctx:
        ctx.prec = 34
        for bmap in bucket_maps:
            for sku in sorted(bmap.keys()):
                part = bmap[sku]
                prev = merged.get(sku)
                if prev is None:
                    merged[sku] = part
                else:
                    merged[sku] = PartialScoreBucket(
                        eyepiece_sku=sku,
                        obs_count=prev.obs_count + part.obs_count,
                        score_sum=prev.score_sum + part.score_sum,
                        rms_sum=prev.rms_sum + part.rms_sum,
                        seeing_sum=prev.seeing_sum + part.seeing_sum,
                        min_sky_sqm=min(prev.min_sky_sqm, part.min_sky_sqm),
                        max_seeing_arcsec=max(prev.max_seeing_arcsec, part.max_seeing_arcsec),
                        stations=prev.stations | part.stations,
                        feature_sums=tuple(
                            prev.feature_sums[i] + part.feature_sums[i] for i in range(5)
                        ),  # type: ignore[arg-type]
                    )
    return merged


def finalize_rank_board(
    session_id: str,
    version_id: str,
    buckets: Mapping[str, PartialScoreBucket],
    ignored_masked_obs: int,
) -> MergedRankBoard:
    """Convert exact SKU buckets into a deterministically ranked board with SHA-256 checksum."""
    items_with_exact: list[tuple[Decimal, str, EyepieceRankItem]] = []
    total_obs = 0
    total_seeing = Decimal(0)
    total_score_sum = Decimal(0)
    total_feat_sums = [Decimal(0)] * 5
    agg_score = Decimal(0)
    min_sqm = float("inf")
    max_seeing = 0.0

    with localcontext() as ctx:
        ctx.prec = 34
        for sku in sorted(buckets.keys()):
            b = buckets[sku]
            n_dec = Decimal(b.obs_count)
            mean_score = (b.score_sum / n_dec).quantize(SCORE_QUANT)
            mean_rms = (b.rms_sum / n_dec).quantize(Decimal("1e-8"))
            mean_seeing = (b.seeing_sum / n_dec).quantize(Decimal("1e-8"))
            mean_feats = tuple(
                float((b.feature_sums[i] / n_dec).quantize(Decimal("1e-10"))) for i in range(5)
            )
            item = EyepieceRankItem(
                eyepiece_sku=sku,
                station_count=len(b.stations),
                obs_count=b.obs_count,
                rank_score=float(mean_score),
                exact_score_str=format(mean_score, "f"),
                mean_guide_rms=float(mean_rms),
                mean_seeing_arcsec=float(mean_seeing),
                min_sky_sqm=round(b.min_sky_sqm, 4),
                version_id=version_id,
                mean_features=mean_feats,  # type: ignore[arg-type]
            )
            items_with_exact.append((mean_score, sku, item))
            total_obs += b.obs_count
            total_seeing += b.seeing_sum
            total_score_sum += b.score_sum
            for idx in range(5):
                total_feat_sums[idx] += b.feature_sums[idx]
            agg_score += mean_score
            min_sqm = min(min_sqm, b.min_sky_sqm)
            max_seeing = max(max_seeing, b.max_seeing_arcsec)

    items_with_exact.sort(key=lambda entry: (-entry[0], entry[1]))
    ordered_items = tuple(entry[2] for entry in items_with_exact)

    hasher = hashlib.sha256()
    hasher.update(f"{session_id}|{version_id}|{total_obs}\n".encode("utf-8"))
    for item in ordered_items:
        hasher.update(
            f"{item.eyepiece_sku}|{item.obs_count}|{item.station_count}|{item.exact_score_str}\n".encode("utf-8")
        )
    checksum = hasher.hexdigest()[:24]

    if total_obs == 0:
        return MergedRankBoard(
            session_id=session_id,
            version_id=version_id,
            items=(),
            total_valid_obs=0,
            ignored_masked_obs=ignored_masked_obs,
            board_checksum=checksum,
            aggregate_score_str="0.000000000000",
            mean_seeing_arcsec=0.0,
            min_sky_sqm=0.0,
            max_seeing_arcsec=0.0,
        )

    with localcontext() as ctx:
        ctx.prec = 34
        overall_seeing = float((total_seeing / Decimal(total_obs)).quantize(Decimal("1e-8")))
        agg_str = format((agg_score / Decimal(len(ordered_items))).quantize(SCORE_QUANT), "f")

    return MergedRankBoard(
        session_id=session_id,
        version_id=version_id,
        items=ordered_items,
        total_valid_obs=total_obs,
        ignored_masked_obs=ignored_masked_obs,
        board_checksum=checksum,
        aggregate_score_str=agg_str,
        mean_seeing_arcsec=overall_seeing,
        min_sky_sqm=round(min_sqm, 4),
        max_seeing_arcsec=round(max_seeing, 4),
        exact_feature_sums=tuple(format(v, "f") for v in total_feat_sums),  # type: ignore[arg-type]
        exact_score_sum=format(total_score_sum, "f"),
        exact_seeing_sum=format(total_seeing, "f"),
    )

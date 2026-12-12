"""Public seeing guard service enforcing sky quarantine, drift bounds, and version isolation."""

from __future__ import annotations

from astro_eyepiece.ephem_store.contracts import (
    QuarantineAuditEntry,
    RollbackOutcome,
    VersionMismatchError,
)
from astro_eyepiece.ephem_store.service import EphemLedgerService
from astro_eyepiece.guide_merger.contracts import MergedRankBoard
from astro_eyepiece.mount_ranker.service import MountRankerService
from astro_eyepiece.seeing_guard.contracts import GateOutcome, RetractionOutcome
from astro_eyepiece.seeing_guard.sky_arbiter import evaluate_cross_batch_drift, evaluate_sky_quality


class SeeingGuardService:
    """Arbitrates incoming ranked boards before committing to the ledger and weight checkpoints."""

    def __init__(self, ledger: EphemLedgerService, ranker: MountRankerService) -> None:
        self._ledger = ledger
        self._ranker = ranker

    def gate_and_commit_board(
        self, batch_id: str, board: MergedRankBoard, payload_digest: str,
        is_late_review: bool = False, window_closed: bool = False,
    ) -> GateOutcome:
        """Validate active version, late review status, sky quality, and drift before commit."""
        rule = self._ledger.assert_active_version(board.version_id)
        q_dec = evaluate_sky_quality(batch_id, board, rule)
        ckpt = self._ledger.get_checkpoint(board.session_id)
        baseline = ckpt.baseline_score if (ckpt and ckpt.step_count > 0 and ckpt.version_id == rule.version_id) else None
        cand_score = float(board.aggregate_score_str)
        drift = evaluate_cross_batch_drift(board.session_id, board.version_id, baseline, cand_score, rule.drift_tolerance)

        if is_late_review and window_closed:
            self._ledger.commit_batch(
                batch_id, board.session_id, board.version_id, payload_digest,
                board.total_valid_obs, status="retracted", quarantine_reason="late_review_after_window_close",
            )
            return GateOutcome(batch_id, board.session_id, board.version_id, False, q_dec, drift, "retracted", None)

        if q_dec.quarantined or drift.exceeded:
            reason = q_dec.reason if q_dec.quarantined else drift.reason
            self._ledger.record_quarantine(
                QuarantineAuditEntry(batch_id, board.session_id, board.version_id, q_dec.sky_sqm_min, q_dec.seeing_max, 0.0, reason)
            )
            rec = self._ledger.commit_batch(
                batch_id, board.session_id, board.version_id, payload_digest,
                board.total_valid_obs, status="quarantined", quarantine_reason=reason,
            )
            return GateOutcome(batch_id, board.session_id, board.version_id, False, q_dec, drift, rec.status, ckpt.revision if ckpt else None)

        if q_dec.downweight_factor < 1.0:
            self._ledger.record_quarantine(
                QuarantineAuditEntry(batch_id, board.session_id, board.version_id, q_dec.sky_sqm_min, q_dec.seeing_max, q_dec.downweight_factor, q_dec.reason)
            )

        rec = self._ledger.commit_batch(batch_id, board.session_id, board.version_id, payload_digest, board.total_valid_obs)
        if rec.is_replay:
            cur = self._ledger.get_checkpoint(board.session_id)
            return GateOutcome(batch_id, board.session_id, board.version_id, True, q_dec, drift, "idempotent_replay", cur.revision if cur else None)

        upd = self._ranker.run_microbatch_sequence(board.session_id, [board], downweights=[q_dec.downweight_factor])
        return GateOutcome(batch_id, board.session_id, board.version_id, True, q_dec, drift, rec.status, upd.checkpoint_revision)

    def retract_late_review(
        self, batch_id: str, session_id: str, version_id: str, sample_count: int, reason: str = "late_star_review_retraction"
    ) -> RetractionOutcome:
        """Retract a previously committed late-review batch cleanly without leaking stale state."""
        active = self._ledger.get_active_version()
        tag = f"stale_version:{reason}" if version_id != active.version_id else reason
        updated = self._ledger.retract_batch(batch_id, session_id, tag)
        return RetractionOutcome(batch_id, session_id, version_id, updated, sample_count if updated else 0, tag if updated else "batch_not_found")

    def rollback_and_isolate(self, session_id: str, target_version_id: str) -> RollbackOutcome:
        """Atomically roll back active rule version so stale-version batches are rejected."""
        if self._ledger.get_version(target_version_id) is None:
            raise VersionMismatchError(f"Cannot rollback to unknown version {target_version_id}")
        return self._ledger.rollback_version(session_id=session_id, target_version_id=target_version_id)

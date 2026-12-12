"""Public ranking accumulation service coupling microbatch clipping with WAL checkpoints."""

from __future__ import annotations

import hashlib
from typing import Sequence

from astro_eyepiece.ephem_store.contracts import VersionMismatchError
from astro_eyepiece.ephem_store.service import EphemLedgerService
from astro_eyepiece.guide_merger.contracts import MergedRankBoard
from astro_eyepiece.mount_ranker.contracts import (
    AccumulationPlan,
    MicrobatchGradState,
    WeightUpdateResult,
)
from astro_eyepiece.mount_ranker.rank_accum import (
    accumulate_board_exact,
    compute_clipped_weight_step,
    empty_grad_state,
)


class MountRankerService:
    """Applies equivalent microbatch weight updates and persists optimistically locked checkpoints."""

    def __init__(self, ledger: EphemLedgerService) -> None:
        self._ledger = ledger

    def build_plan_from_active_rule(self, target_effective_obs: int = 8) -> AccumulationPlan:
        rule = self._ledger.get_active_version()
        return AccumulationPlan(
            target_effective_obs=max(1, target_effective_obs),
            clip_norm=rule.clip_norm,
            base_lr=rule.base_lr,
            seeing_decay=rule.seeing_decay,
        )

    def start_accumulator(self, session_id: str, version_id: str | None = None) -> MicrobatchGradState:
        active = self._ledger.get_active_version()
        target_ver = version_id or active.version_id
        self._ledger.assert_active_version(target_ver)
        return empty_grad_state(session_id=session_id, version_id=target_ver)

    def accumulate_microbatch(
        self,
        state: MicrobatchGradState,
        board: MergedRankBoard,
        downweight_factor: float = 1.0,
    ) -> MicrobatchGradState:
        """Fold one microbatch board into exact accumulator after checking active version."""
        self._ledger.assert_active_version(state.version_id)
        if board.version_id != state.version_id:
            raise VersionMismatchError(
                f"Stale microbatch version {board.version_id} cannot accumulate into {state.version_id}"
            )
        return accumulate_board_exact(state, board, downweight_factor=downweight_factor)

    def apply_accumulated_update(
        self,
        state: MicrobatchGradState,
        plan: AccumulationPlan | None = None,
        expected_revision: int | None = None,
        board_checksum: str = "",
        baseline_score: float = 0.0,
    ) -> WeightUpdateResult:
        """Clip effective-batch gradient once, update weights, and persist checkpoint."""
        active = self._ledger.assert_active_version(state.version_id)
        existing = self._ledger.get_checkpoint(state.session_id)
        if existing is not None and existing.version_id != active.version_id:
            raise VersionMismatchError(
                f"Checkpoint version {existing.version_id} conflicts with active {active.version_id}; rollback first"
            )

        prev_weights = existing.weight_vector if existing is not None else active.weight_tuple()
        step_count = existing.step_count if existing is not None else 0
        prior_valid = existing.valid_samples if existing is not None else 0
        use_rev = expected_revision if expected_revision is not None else (existing.revision if existing else None)
        eff_plan = plan or self.build_plan_from_active_rule()

        new_weights, raw_norm, clipped_norm, eff_lr = compute_clipped_weight_step(
            current_weights=prev_weights,
            state=state,
            plan=eff_plan,
            step_count=step_count,
        )
        digest_src = f"{state.session_id}|{state.version_id}|{board_checksum}|{new_weights}"
        score_digest = board_checksum or hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:24]

        saved = self._ledger.save_checkpoint(
            session_id=state.session_id,
            version_id=active.version_id,
            step_count=step_count + 1,
            valid_samples=prior_valid + state.valid_obs_count,
            weight_vector=new_weights,
            score_digest=score_digest,
            baseline_score=baseline_score,
            expected_revision=use_rev,
        )
        return WeightUpdateResult(
            session_id=state.session_id,
            version_id=active.version_id,
            previous_weights=prev_weights,
            new_weights=new_weights,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            effective_lr=eff_lr,
            valid_obs_count=state.valid_obs_count,
            checkpoint_revision=saved.revision,
            score_digest=saved.score_digest,
        )

    def run_microbatch_sequence(
        self,
        session_id: str,
        boards: Sequence[MergedRankBoard],
        plan: AccumulationPlan | None = None,
        downweights: Sequence[float] | None = None,
    ) -> WeightUpdateResult:
        """Accumulate a full sequence of microbatch boards and apply one equivalent update."""
        state = self.start_accumulator(session_id=session_id)
        factors = list(downweights) if downweights is not None else [1.0] * len(boards)
        last_checksum = ""
        agg_score = 0.0
        for board, factor in zip(boards, factors):
            state = self.accumulate_microbatch(state, board, downweight_factor=factor)
            last_checksum = board.board_checksum
            agg_score = float(board.aggregate_score_str)
        return self.apply_accumulated_update(
            state=state,
            plan=plan,
            board_checksum=last_checksum,
            baseline_score=agg_score,
        )

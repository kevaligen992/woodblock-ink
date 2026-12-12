from __future__ import annotations

from typing import Optional

from woodblock_ink.atelier_store.contracts import RankerCheckpoint
from woodblock_ink.atelier_store.service import AtelierStoreService
from woodblock_ink.brayer_fold.contracts import FoldSpec, ShardRankAccumulator
from woodblock_ink.brayer_fold.service import BrayerFoldService

from .contracts import MicrobatchGradState, StaleVersionError, UpdateScheduleSpec, WeightStepReport
from .rank_accum import (
    apply_weight_step,
    create_empty_buffer,
    merge_accumulator_into_buffer,
)


class PressUpdaterService:
    """Manages version-scoped microbatch gradient accumulation and optimistic-lock weight commits."""

    def __init__(
        self,
        store: AtelierStoreService,
        folder: Optional[BrayerFoldService] = None,
    ) -> None:
        self._store = store
        self._folder = folder or BrayerFoldService()
        self._buffer: Optional[MicrobatchGradState] = None

    def _active_schedule(self) -> tuple[str, UpdateScheduleSpec, RankerCheckpoint]:
        active = self._store.get_active_version()
        ckpt = self._store.get_checkpoint(active.rule_version)
        spec = UpdateScheduleSpec(
            base_lr=active.base_lr,
            grad_clip_norm=active.grad_clip_norm,
            humidity_decay=active.humidity_decay,
        )
        return active.rule_version, spec, ckpt

    def current_fold_spec(self, temperature: float = 1.0) -> FoldSpec:
        """Build a FoldSpec synchronized to the currently active rule version and checkpoint."""
        version, _, ckpt = self._active_schedule()
        return FoldSpec(
            rule_version=version,
            weights=ckpt.weights,
            bias=ckpt.bias,
            temperature=temperature,
        )

    def pending_valid_count(self) -> int:
        if self._buffer is None:
            return 0
        return self._buffer.valid_count

    def pending_version(self) -> Optional[str]:
        return self._buffer.rule_version if self._buffer is not None else None

    def purge_buffer(self) -> int:
        """Discard uncommitted microbatch gradients (invoked on version switch or rollback)."""
        dropped = self._buffer.valid_count if self._buffer is not None else 0
        self._buffer = None
        return dropped

    def accumulate_microbatch(
        self,
        accumulator: ShardRankAccumulator,
        weight_scale: float = 1.0,
    ) -> int:
        """Stage one microbatch accumulator into the active version buffer; reject stale versions."""
        active_version, _, ckpt = self._active_schedule()
        if accumulator.rule_version != active_version:
            raise StaleVersionError(
                f"Rejected stale microbatch {accumulator.batch_id}: "
                f"version {accumulator.rule_version} != active {active_version}"
            )
        if self._buffer is None or self._buffer.rule_version != active_version:
            self._buffer = create_empty_buffer(active_version, len(ckpt.weights))

        if self._store.has_batch_commit(accumulator.batch_id, active_version):
            return self._buffer.valid_count

        merge_accumulator_into_buffer(self._buffer, accumulator, weight_scale=weight_scale)
        return self._buffer.valid_count

    def flush_logical_step(
        self,
        expected_revision: Optional[int] = None,
        now_ts: Optional[int] = None,
    ) -> WeightStepReport:
        """Commit accumulated logical step with single global clip and optimistic-lock CAS."""
        active_version, spec, ckpt = self._active_schedule()
        target_rev = ckpt.revision if expected_revision is None else expected_revision

        if self._buffer is None or self._buffer.rule_version != active_version or self._buffer.valid_count == 0:
            self._buffer = None
            return WeightStepReport(
                rule_version=active_version,
                previous_revision=ckpt.revision,
                new_revision=ckpt.revision,
                applied_microbatches=(),
                valid_samples_applied=0,
                effective_lr=spec.base_lr,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                updated_weights=ckpt.weights,
                updated_bias=ckpt.bias,
                checkpoint_digest=ckpt.digest_sha256,
                skipped_empty=True,
            )

        buf = self._buffer
        new_weights, new_bias, eff_lr, raw_norm, clipped_norm, was_clipped, batch_mean_target = (
            apply_weight_step(ckpt.weights, ckpt.bias, buf, spec)
        )
        prev_n = ckpt.total_valid_samples
        next_n = prev_n + buf.valid_count
        blended_mean_score = (
            (ckpt.mean_transfer_score * prev_n + batch_mean_target * buf.valid_count) / next_n
            if next_n > 0
            else ckpt.mean_transfer_score
        )

        committed = self._store.commit_checkpoint_cas(
            rule_version=active_version,
            expected_revision=target_rev,
            new_weights=new_weights,
            new_bias=new_bias,
            added_valid_samples=buf.valid_count,
            new_mean_transfer_score=blended_mean_score,
            now_ts=now_ts,
        )
        for batch_id in buf.microbatch_ids:
            self._store.record_batch_commit(
                batch_id=batch_id,
                rule_version=active_version,
                edition_run=buf.edition_run or "ED-UNKNOWN",
                valid_count=buf.valid_count,
                padded_count=buf.padded_count,
                batch_digest=committed.digest_sha256,
                now_ts=now_ts,
            )
        applied_ids = tuple(buf.microbatch_ids)
        applied_count = buf.valid_count
        self._buffer = None

        return WeightStepReport(
            rule_version=active_version,
            previous_revision=target_rev,
            new_revision=committed.revision,
            applied_microbatches=applied_ids,
            valid_samples_applied=applied_count,
            effective_lr=eff_lr,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            updated_weights=committed.weights,
            updated_bias=committed.bias,
            checkpoint_digest=committed.digest_sha256,
            skipped_empty=False,
        )

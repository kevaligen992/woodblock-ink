from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

from woodblock_ink.block_batcher.contracts import PressSlotBatch
from woodblock_ink.pigment_scale.contracts import CalibrationProfile, ScaledPressBatch
from woodblock_ink.pigment_scale.service import PigmentScaleService

from .contracts import FoldSpec, FoldedBatchMetrics, ShardRankAccumulator
from .rank_fold import fold_shard_accumulators, score_vector_exact


class BrayerFoldService:
    """Evaluates scaled brayer batches and deterministically folds arbitrary press shards."""

    def __init__(self, scaler: Optional[PigmentScaleService] = None) -> None:
        self._scaler = scaler

    def accumulate_scaled_batch(
        self,
        scaled_batch: ScaledPressBatch,
        spec: FoldSpec,
    ) -> ShardRankAccumulator:
        """Reduce one ScaledPressBatch into an exact integer ShardRankAccumulator."""
        if scaled_batch.rule_version != spec.rule_version:
            raise ValueError(
                f"Batch version {scaled_batch.rule_version} != fold spec version {spec.rule_version}"
            )
        dim = len(spec.weights)
        grad_w_fp = [0] * dim
        grad_b_fp = 0
        sum_pred_fp = 0
        sum_target_fp = 0
        sum_loss_fp = 0
        sum_rh_fp = 0
        valid_count = 0
        scored_items = []

        # Sort valid rows by canonical key prior to accumulation for deterministic trace order.
        valid_vectors = sorted(
            (vec for vec in scaled_batch.vectors if vec.valid_mask == 1 and not vec.is_padded),
            key=lambda vec: vec.canonical_key,
        )
        for vec in valid_vectors:
            item, gw, gb, p_fp, t_fp, l_fp, rh_fp = score_vector_exact(vec, spec)
            scored_items.append(item)
            for idx in range(dim):
                grad_w_fp[idx] += gw[idx]
            grad_b_fp += gb
            sum_pred_fp += p_fp
            sum_target_fp += t_fp
            sum_loss_fp += l_fp
            sum_rh_fp += rh_fp
            valid_count += 1

        return ShardRankAccumulator(
            shard_id=scaled_batch.shard_id,
            batch_id=scaled_batch.batch_id,
            edition_run=scaled_batch.edition_run,
            rule_version=scaled_batch.rule_version,
            valid_count=valid_count,
            padded_count=scaled_batch.padded_count,
            sentinel_count=scaled_batch.sentinel_count,
            grad_w_fp=tuple(grad_w_fp),
            grad_b_fp=grad_b_fp,
            sum_pred_fp=sum_pred_fp,
            sum_target_fp=sum_target_fp,
            sum_loss_fp=sum_loss_fp,
            sum_rh_fp=sum_rh_fp,
            scored_items=tuple(scored_items),
        )

    def fold_scaled_batches(
        self,
        scaled_batches: Sequence[ScaledPressBatch],
        spec: FoldSpec,
    ) -> FoldedBatchMetrics:
        """Accumulate and deterministically merge multiple scaled batches or shards."""
        accumulators = [self.accumulate_scaled_batch(batch, spec) for batch in scaled_batches]
        return fold_shard_accumulators(accumulators, temperature=spec.temperature)

    def fold_accumulators(
        self,
        accumulators: Iterable[ShardRankAccumulator],
        temperature: float = 1.0,
    ) -> FoldedBatchMetrics:
        """Merge pre-computed shard accumulators regardless of arrival order."""
        return fold_shard_accumulators(accumulators, temperature=temperature)

    def score_raw_batches(
        self,
        raw_batches: Sequence[PressSlotBatch],
        spec: FoldSpec,
        profile: Optional[CalibrationProfile] = None,
    ) -> FoldedBatchMetrics:
        """Convenience facade to scale and deterministically fold raw PressSlotBatches."""
        scaler = self._scaler or PigmentScaleService()
        scaled: List[ScaledPressBatch] = [
            scaler.scale_batch(batch, profile=profile) for batch in raw_batches
        ]
        return self.fold_scaled_batches(scaled, spec)

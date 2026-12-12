from __future__ import annotations

import time
from typing import Optional

from woodblock_ink.atelier_store.contracts import QuarantineRecord
from woodblock_ink.atelier_store.service import AtelierStoreService
from woodblock_ink.brayer_fold.contracts import ShardRankAccumulator
from woodblock_ink.press_updater.contracts import StaleVersionError
from woodblock_ink.press_updater.service import PressUpdaterService

from .bleed_guard import compute_retracted_baseline, evaluate_shard_guard
from .contracts import (
    BleedGuardVerdict,
    DriftThresholds,
    LateRetractionReport,
    RollbackGuardReport,
)


class GrainFilterService:
    """Enforces transfer-score drift gates, ink-bleed quarantine, late retractions, and safe rollbacks."""

    def __init__(
        self,
        store: AtelierStoreService,
        updater: PressUpdaterService,
        thresholds: Optional[DriftThresholds] = None,
    ) -> None:
        self._store = store
        self._updater = updater
        self._thresholds = thresholds or DriftThresholds()

    def screen_and_stage_shard(
        self,
        acc: ShardRankAccumulator,
        now_ts: Optional[int] = None,
    ) -> BleedGuardVerdict:
        """Screen a shard against active baseline; quarantine outliers or stage valid shards."""
        active = self._store.get_active_version()
        if acc.rule_version != active.rule_version:
            raise StaleVersionError(
                f"Shard {acc.shard_id} rule_version {acc.rule_version} != active {active.rule_version}"
            )
        ckpt = self._store.get_checkpoint(active.rule_version)
        baseline = ckpt.mean_transfer_score if ckpt.total_valid_samples > 0 else 0.62
        verdict = evaluate_shard_guard(acc, baseline, self._thresholds)

        if verdict.action == "quarantine":
            ts = int(time.time()) if now_ts is None else int(now_ts)
            self._store.record_quarantine(
                QuarantineRecord(
                    shard_id=acc.shard_id,
                    batch_id=acc.batch_id,
                    rule_version=acc.rule_version,
                    reason=verdict.reason,
                    bleed_score=verdict.bleed_score,
                    mean_drift=verdict.mean_drift,
                    quarantined_at=ts,
                )
            )
            return verdict

        self._updater.accumulate_microbatch(acc, weight_scale=verdict.weight_scale)
        return verdict

    def apply_late_retraction(
        self,
        retraction_id: str,
        batch_id: str,
        sample_key: str,
        old_transfer_score: float,
        revised_transfer_score: float,
        rule_version: Optional[str] = None,
        now_ts: Optional[int] = None,
    ) -> LateRetractionReport:
        """Idempotently retract a late proof-sheet review and adjust checkpoint baseline."""
        active = self._store.get_active_version()
        target_version = rule_version or active.rule_version
        if target_version != active.rule_version:
            raise StaleVersionError(
                f"Retraction version {target_version} != active {active.rule_version}"
            )

        delta = float(revised_transfer_score) - float(old_transfer_score)
        entry = self._store.record_retraction(
            retraction_id=retraction_id,
            batch_id=batch_id,
            rule_version=target_version,
            sample_key=sample_key,
            score_delta=delta,
            metadata={
                "old_transfer_score": float(old_transfer_score),
                "revised_transfer_score": float(revised_transfer_score),
            },
            now_ts=now_ts,
        )
        ckpt = self._store.get_checkpoint(target_version)
        if entry.already_applied:
            return LateRetractionReport(
                retraction_id=retraction_id,
                rule_version=target_version,
                sample_key=sample_key,
                score_delta=entry.score_delta,
                applied=False,
                duplicate_ignored=True,
                updated_baseline_score=ckpt.mean_transfer_score,
                checkpoint_revision=ckpt.revision,
            )

        new_baseline = compute_retracted_baseline(
            ckpt.mean_transfer_score,
            ckpt.total_valid_samples,
            delta,
        )
        updated = self._store.commit_checkpoint_cas(
            rule_version=target_version,
            expected_revision=ckpt.revision,
            new_weights=ckpt.weights,
            new_bias=ckpt.bias,
            added_valid_samples=0,
            new_mean_transfer_score=new_baseline,
            now_ts=now_ts,
        )
        return LateRetractionReport(
            retraction_id=retraction_id,
            rule_version=target_version,
            sample_key=sample_key,
            score_delta=delta,
            applied=True,
            duplicate_ignored=False,
            updated_baseline_score=updated.mean_transfer_score,
            checkpoint_revision=updated.revision,
        )

    def safe_rollback_version(self, target_version: str) -> RollbackGuardReport:
        """Roll back active rule version and purge uncommitted microbatch buffer."""
        previous = self._store.get_active_version().rule_version
        purged = self._updater.purge_buffer()
        restored_rule = self._store.rollback_to_version(target_version)
        restored_ckpt = self._store.get_checkpoint(restored_rule.rule_version)
        return RollbackGuardReport(
            previous_version=previous,
            active_version=restored_rule.rule_version,
            purged_pending_samples=purged,
            restored_revision=restored_ckpt.revision,
            restored_weights=restored_ckpt.weights,
            restored_digest=restored_ckpt.digest_sha256,
        )

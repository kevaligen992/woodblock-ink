from __future__ import annotations

import hashlib
import json
import random
import time
import tracemalloc
from typing import Dict, List, Optional, Sequence

from woodblock_ink.atelier_store.service import AtelierStoreService
from woodblock_ink.block_batcher.contracts import BrayerImpressionSample, EditionWindowSpec
from woodblock_ink.block_batcher.service import BlockBatcherService
from woodblock_ink.brayer_fold.contracts import FoldSpec, ShardRankAccumulator
from woodblock_ink.brayer_fold.service import BrayerFoldService
from woodblock_ink.grain_filter.contracts import DriftThresholds
from woodblock_ink.grain_filter.service import GrainFilterService
from woodblock_ink.pigment_scale.service import PigmentScaleService
from woodblock_ink.press_updater.contracts import StaleVersionError
from woodblock_ink.press_updater.service import PressUpdaterService

from .contracts import (
    FiveModeReplayResult,
    LinearBenchReport,
    PipelineRunSummary,
    ReconcileDigest,
)


class PrintVerifyService:
    """Coordinates end-to-end brayer ranking runs, conservation audits, 5-mode replays, and O(N) benches."""

    def __init__(
        self,
        store: Optional[AtelierStoreService] = None,
        batcher: Optional[BlockBatcherService] = None,
        scaler: Optional[PigmentScaleService] = None,
        folder: Optional[BrayerFoldService] = None,
        updater: Optional[PressUpdaterService] = None,
        guard: Optional[GrainFilterService] = None,
    ) -> None:
        self.store = store or AtelierStoreService(":memory:")
        self.store.ensure_default_version()
        self.batcher = batcher or BlockBatcherService()
        self.scaler = scaler or PigmentScaleService()
        self.folder = folder or BrayerFoldService(self.scaler)
        self.updater = updater or PressUpdaterService(self.store, self.folder)
        self.guard = guard or GrainFilterService(self.store, self.updater, DriftThresholds())

    def run_ranking_pipeline(
        self,
        samples: Sequence[BrayerImpressionSample],
        edition_run: str = "ED-2026-04",
        batch_size: int = 8,
        num_shards: int = 2,
        pad_to_width: bool = True,
        window: Optional[EditionWindowSpec] = None,
        batch_prefix: str = "atelier",
    ) -> PipelineRunSummary:
        """Execute full woodblock brayer microbatch alignment pipeline with drift guard and audit."""
        active_rule = self.store.get_active_version()
        rule_version = active_rule.rule_version
        batches, partition = self.batcher.build_microbatches(
            samples, batch_size, edition_run, rule_version, window, num_shards, pad_to_width, batch_prefix,
        )
        profile = self.scaler.fit_calibration(samples, rule_version, rule_record=active_rule)
        fold_spec = self.updater.current_fold_spec()
        scaled_batches = [self.scaler.scale_batch(b, profile=profile) for b in batches]
        accumulators = [self.folder.accumulate_scaled_batch(sb, fold_spec) for sb in scaled_batches]

        verdicts_out: List[dict] = []
        counts = {"accept": 0, "downweight": 0, "quarantine": 0}
        max_drift = 0.0
        for acc in accumulators:
            verdict = self.guard.screen_and_stage_shard(acc)
            max_drift = max(max_drift, verdict.mean_drift)
            counts[verdict.action] += 1
            verdicts_out.append({
                "shard_id": verdict.shard_id, "batch_id": verdict.batch_id,
                "action": verdict.action, "weight_scale": verdict.weight_scale,
                "mean_drift": round(verdict.mean_drift, 6), "bleed_score": round(verdict.bleed_score, 4),
                "reason": verdict.reason,
            })

        step_report = self.updater.flush_logical_step()
        folded = self.folder.fold_accumulators(accumulators, temperature=fold_spec.temperature) if accumulators else None
        ckpt = self.store.get_checkpoint(rule_version)

        valid_total = sum(sb.valid_count for sb in scaled_batches)
        padded_total = sum(sb.padded_count for sb in scaled_batches)
        sentinel_total = sum(sb.sentinel_count for sb in scaled_batches)
        raw_unpadded = sum(1 for s in samples if not s.is_padded and s.valid_mask == 1)
        conservation_ok = (valid_total + sentinel_total + partition.late_count + partition.future_count) == raw_unpadded
        fold_digest = folded.fold_digest if folded is not None else hashlib.sha256(b"empty").hexdigest()
        rec_payload = {
            "edition_run": edition_run, "rule_version": rule_version, "valid": valid_total,
            "padded": padded_total, "sentinel": sentinel_total, "late": partition.late_count,
            "future": partition.future_count, "fold_digest": fold_digest, "checkpoint_digest": ckpt.digest_sha256,
        }
        rec_sha = hashlib.sha256(json.dumps(rec_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        reconcile = ReconcileDigest(
            edition_run, rule_version, len(samples), valid_total, padded_total, sentinel_total,
            partition.late_count, partition.future_count, counts["quarantine"], conservation_ok,
            fold_digest, ckpt.revision, ckpt.digest_sha256, rec_sha,
        )
        top_ranked = tuple(
            {
                "brayer_sku": it.brayer_sku, "plate_id": it.plate_id, "studio_id": it.studio_id,
                "predicted_transfer": round(it.predicted_transfer, 6), "softmax_prob": round(it.softmax_prob, 6),
            }
            for it in (folded.ranked_candidates[:5] if folded is not None else ())
        )
        return PipelineRunSummary(
            edition_run, rule_version, step_report.new_revision, counts["accept"], counts["downweight"],
            counts["quarantine"], step_report.valid_samples_applied, ckpt.mean_transfer_score,
            max_drift, top_ranked, reconcile, tuple(verdicts_out),
        )

    def run_five_mode_equivalence_replay(
        self,
        samples: Optional[Sequence[BrayerImpressionSample]] = None,
        edition_run: str = "ED-REPLAY-01",
    ) -> FiveModeReplayResult:
        """Replay single, microbatch, full, shuffled, and padded multi-shard modes + version isolation."""
        base_samples = list(samples) if samples is not None else self.batcher.generate_atelier_stream(24, edition_run)
        shuffled = list(base_samples)
        random.Random(1720).shuffle(shuffled)
        modes = {
            "single_item": (base_samples, 1, 1, False),
            "microbatch": (base_samples, 4, 1, False),
            "full_batch": (base_samples, max(1, len(base_samples)), 1, False),
            "shuffled": (shuffled, 5, 1, False),
            "padded_multi_shard": (base_samples, 6, 3, True),
        }
        shared_scaler = PigmentScaleService()
        shared_profile = shared_scaler.fit_calibration(sorted(base_samples, key=lambda s: s.canonical_key()), "v1.0.0")
        mode_digests: Dict[str, str] = {}
        mode_weight_digests: Dict[str, str] = {}
        mode_weights: Dict[str, tuple[float, ...]] = {}
        top_sku = ""

        for mode_name, (stream, bsize, nshards, pad) in modes.items():
            local_store = AtelierStoreService(":memory:")
            local_store.ensure_default_version("v1.0.0")
            local_updater = PressUpdaterService(local_store, self.folder)
            batches, _ = self.batcher.build_microbatches(stream, bsize, edition_run, "v1.0.0", None, nshards, pad, mode_name)
            fold_spec = local_updater.current_fold_spec()
            accs = [self.folder.accumulate_scaled_batch(shared_scaler.scale_batch(b, shared_profile), fold_spec) for b in batches]
            folded = self.folder.fold_accumulators(accs, temperature=fold_spec.temperature)
            for acc in accs:
                local_updater.accumulate_microbatch(acc)
            report = local_updater.flush_logical_step()
            mode_digests[mode_name] = folded.fold_digest
            mode_weight_digests[mode_name] = report.checkpoint_digest
            mode_weights[mode_name] = report.updated_weights
            if not top_sku and folded.ranked_candidates:
                top_sku = folded.ranked_candidates[0].brayer_sku
            local_store.close()

        ref_w = mode_weights["full_batch"]
        max_delta = max(abs(a - b) for w in mode_weights.values() for a, b in zip(ref_w, w))

        iso_store = AtelierStoreService(":memory:")
        iso_store.ensure_default_version("v1.0.0")
        iso_updater = PressUpdaterService(iso_store, self.folder)
        iso_guard = GrainFilterService(iso_store, iso_updater)
        iso_batches, _ = self.batcher.build_microbatches(base_samples[:8], 4, edition_run, "v1.0.0")
        acc_v1 = self.folder.accumulate_scaled_batch(
            shared_scaler.scale_batch(iso_batches[0], shared_profile), iso_updater.current_fold_spec(),
        )
        iso_updater.accumulate_microbatch(acc_v1)
        iso_store.register_rule_version("v2.0.0", base_lr=0.05, activate=True)
        stale_rejected = False
        try:
            iso_updater.accumulate_microbatch(acc_v1)
        except StaleVersionError:
            stale_rejected = True
        rb = iso_guard.safe_rollback_version("v1.0.0")
        version_swap_isolated = rb.active_version == "v1.0.0" and rb.purged_pending_samples == acc_v1.valid_count and iso_updater.pending_valid_count() == 0
        iso_store.close()

        return FiveModeReplayResult(
            len(base_samples), mode_digests, mode_weight_digests,
            len(set(mode_digests.values())) == 1, len(set(mode_weight_digests.values())) == 1,
            max_delta, version_swap_isolated, stale_rejected, rb.purged_pending_samples, top_sku,
        )

    def _time_linear_pass(self, items: int, batch_size: int) -> tuple[float, float, int]:
        stream = self.batcher.generate_atelier_stream(items, edition_run="ED-BENCH")
        batches, _ = self.batcher.build_microbatches(stream, batch_size, "ED-BENCH", "v1.0.0", pad_to_width=True)
        profile = self.scaler.fit_calibration(stream, "v1.0.0")
        spec = FoldSpec(rule_version="v1.0.0", weights=(0.32, -0.18, 0.24, 0.14, 0.16), bias=0.50)
        latencies: List[float] = []
        t0 = time.perf_counter()
        accs: List[ShardRankAccumulator] = []
        for batch in batches:
            tb0 = time.perf_counter()
            accs.append(self.folder.accumulate_scaled_batch(self.scaler.scale_batch(batch, profile), spec))
            latencies.append((time.perf_counter() - tb0) * 1000.0)
        if accs:
            self.folder.fold_accumulators(accs)
        total_ms = (time.perf_counter() - t0) * 1000.0
        latencies.sort()
        p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else 0.0
        return total_ms, p95, len(batches)

    def run_linear_benchmark(self, items: int = 1000, batch_size: int = 32) -> LinearBenchReport:
        """Measure O(N) throughput, P95 batch latency, and tracemalloc peak memory."""
        half_ms, _, _ = self._time_linear_pass(max(64, items // 2), batch_size)
        total_ms, p95_ms, batch_count = self._time_linear_pass(items, batch_size)
        tracemalloc.start()
        try:
            self._time_linear_pass(items, batch_size)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        throughput = (items / (total_ms / 1000.0)) if total_ms > 0 else 0.0
        ratio = (total_ms / half_ms) if half_ms > 0.05 else 2.0
        return LinearBenchReport(
            items, batch_size, batch_count, round(total_ms, 3), round(throughput, 1),
            round(p95_ms, 4), round(peak_bytes / 1024.0, 2), round(half_ms, 3), round(ratio, 3), ratio <= 3.5,
        )

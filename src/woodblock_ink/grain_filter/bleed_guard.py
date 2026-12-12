from __future__ import annotations

import statistics
from typing import Tuple

from woodblock_ink.brayer_fold.contracts import FIXED_POINT_SCALE, ShardRankAccumulator

from .contracts import BleedGuardVerdict, DriftThresholds


def compute_bleed_anomaly_score(acc: ShardRankAccumulator) -> Tuple[float, float]:
    """Compute robust MAD z-score and peak absolute residual for ink-bleed detection."""
    if not acc.scored_items:
        return 0.0, 0.0
    abs_res = [abs(item.residual) for item in acc.scored_items]
    peak_res = max(abs_res)
    if len(abs_res) < 3:
        return peak_res * 4.0, peak_res

    med = statistics.median(abs_res)
    deviations = [abs(val - med) for val in abs_res]
    mad = statistics.median(deviations)
    # Robust scale factor 1.4826 approximates Gaussian sigma; floor avoids div-by-zero.
    robust_sigma = max(1.4826 * mad, 0.025)
    z_peak = (peak_res - med) / robust_sigma
    return max(0.0, z_peak), peak_res


def evaluate_shard_guard(
    acc: ShardRankAccumulator,
    baseline_mean_score: float,
    thresholds: DriftThresholds,
) -> BleedGuardVerdict:
    """Decide whether a shard should be accepted, downweighted, or quarantined."""
    if acc.valid_count == 0:
        return BleedGuardVerdict(
            shard_id=acc.shard_id,
            batch_id=acc.batch_id,
            rule_version=acc.rule_version,
            action="accept",
            weight_scale=1.0,
            mean_drift=0.0,
            bleed_score=0.0,
            reason="empty_valid_shard",
        )

    shard_mean_target = acc.sum_target_fp / (acc.valid_count * FIXED_POINT_SCALE)
    mean_drift = abs(shard_mean_target - baseline_mean_score)
    bleed_z, peak_res = compute_bleed_anomaly_score(acc)

    if mean_drift > thresholds.max_mean_drift:
        return BleedGuardVerdict(
            shard_id=acc.shard_id,
            batch_id=acc.batch_id,
            rule_version=acc.rule_version,
            action="quarantine",
            weight_scale=0.0,
            mean_drift=mean_drift,
            bleed_score=bleed_z,
            reason=f"transfer_drift_exceeded:{mean_drift:.4f}>{thresholds.max_mean_drift:.4f}",
        )

    if peak_res > thresholds.max_single_residual and bleed_z > thresholds.bleed_mad_z_limit:
        return BleedGuardVerdict(
            shard_id=acc.shard_id,
            batch_id=acc.batch_id,
            rule_version=acc.rule_version,
            action="quarantine",
            weight_scale=0.0,
            mean_drift=mean_drift,
            bleed_score=bleed_z,
            reason=f"ink_bleed_outlier:peak={peak_res:.4f},z={bleed_z:.2f}",
        )

    if mean_drift > thresholds.downweight_drift_band or peak_res > thresholds.max_single_residual:
        return BleedGuardVerdict(
            shard_id=acc.shard_id,
            batch_id=acc.batch_id,
            rule_version=acc.rule_version,
            action="downweight",
            weight_scale=thresholds.downweight_factor,
            mean_drift=mean_drift,
            bleed_score=bleed_z,
            reason=f"moderate_bleed_or_drift:drift={mean_drift:.4f},peak={peak_res:.4f}",
        )

    return BleedGuardVerdict(
        shard_id=acc.shard_id,
        batch_id=acc.batch_id,
        rule_version=acc.rule_version,
        action="accept",
        weight_scale=1.0,
        mean_drift=mean_drift,
        bleed_score=bleed_z,
        reason="within_atelier_tolerance",
    )


def compute_retracted_baseline(
    current_mean: float,
    total_valid_samples: int,
    score_delta: float,
) -> float:
    """Adjust baseline transfer score smoothly after a late proof-sheet review retraction."""
    if total_valid_samples <= 0:
        return max(0.0, min(1.0, current_mean + score_delta))
    updated = current_mean + (score_delta / total_valid_samples)
    return max(0.0, min(1.0, updated))

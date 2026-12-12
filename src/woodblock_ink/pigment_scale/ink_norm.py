from __future__ import annotations

import math
from typing import Sequence, Tuple

from woodblock_ink.block_batcher.contracts import BrayerImpressionSample

from .contracts import CalibrationProfile, FEATURE_NAMES, PigmentFeatureBounds, ScaledBrayerVector


def _is_sentinel_or_nonfinite(val: float, sentinels: Tuple[float, ...]) -> bool:
    if not math.isfinite(val):
        return True
    for mark in sentinels:
        if abs(val - mark) <= 1e-9:
            return True
    return False


def inspect_sample_validity(
    sample: BrayerImpressionSample,
    bounds: PigmentFeatureBounds,
) -> Tuple[bool, str]:
    """Return (is_valid, reason) checking padding, sentinels, and physical woodblock bounds."""
    if sample.is_padded or sample.valid_mask == 0:
        return False, "padded_or_masked"
    checks = (
        ("ink_tack", sample.ink_tack, bounds.ink_tack_range),
        ("pearwood_rh", sample.pearwood_rh, bounds.pearwood_rh_range),
        ("shore_a", sample.shore_a, bounds.shore_a_range),
        ("paper_gsm", sample.paper_gsm, bounds.paper_gsm_range),
        ("grain_depth_um", sample.grain_depth_um, bounds.grain_depth_range),
        ("transfer_score", sample.transfer_score, bounds.score_range),
    )
    for name, value, (lo, hi) in checks:
        if _is_sentinel_or_nonfinite(value, bounds.sentinel_values):
            return False, f"sentinel_{name}"
        if value < lo or value > hi:
            return False, f"out_of_bounds_{name}"
    return True, ""


def extract_raw_features(sample: BrayerImpressionSample) -> Tuple[float, ...]:
    """Extract raw 5D numerical features with log-domain compression on ink tack."""
    safe_tack = math.log1p(max(sample.ink_tack, 0.0))
    return (
        safe_tack,
        float(sample.pearwood_rh),
        float(sample.shore_a),
        float(sample.paper_gsm),
        float(sample.grain_depth_um),
    )


def shifted_mean_and_std(values: Sequence[float], std_floor: float = 1e-6) -> Tuple[float, float]:
    """Compute mean and population std using anchor-shifted deviations to avoid cancellation."""
    n = len(values)
    if n == 0:
        return 0.0, 1.0
    anchor = values[0]
    shifted = [v - anchor for v in values]
    mean_shift = math.fsum(shifted) / n
    mean = anchor + mean_shift
    sq_sum = math.fsum((d - mean_shift) * (d - mean_shift) for d in shifted)
    variance = sq_sum / n
    if variance <= std_floor * std_floor:
        return mean, 0.0
    return mean, math.sqrt(variance)


def scale_single_sample(
    sample: BrayerImpressionSample,
    profile: CalibrationProfile,
    bounds: PigmentFeatureBounds,
) -> ScaledBrayerVector:
    """Scale one impression vector, strictly zeroing padded or sentinel-masked rows."""
    is_valid, reason = inspect_sample_validity(sample, bounds)
    if not is_valid:
        sentinel_flag = reason != "padded_or_masked"
        return ScaledBrayerVector(
            canonical_key=sample.canonical_key(),
            key_string=sample.key_string(),
            edition_run=sample.edition_run,
            studio_id=sample.studio_id,
            plate_id=sample.plate_id,
            brayer_sku=sample.brayer_sku,
            sample_seq=sample.sample_seq,
            features=(0.0, 0.0, 0.0, 0.0, 0.0),
            pearwood_rh=0.0,
            transfer_score=0.0,
            valid_mask=0,
            is_padded=sample.is_padded,
            sentinel_masked=sentinel_flag,
            mask_reason=reason,
        )

    raw = extract_raw_features(sample)
    scaled_vals = []
    for idx, val in enumerate(raw):
        mean = profile.means[idx]
        std = profile.stds[idx]
        if std <= bounds.std_floor:
            z_val = 0.0
        else:
            z_val = (val - mean) / std
            if z_val > bounds.clamp_limit:
                z_val = bounds.clamp_limit
            elif z_val < -bounds.clamp_limit:
                z_val = -bounds.clamp_limit
        scaled_vals.append(z_val)

    return ScaledBrayerVector(
        canonical_key=sample.canonical_key(),
        key_string=sample.key_string(),
        edition_run=sample.edition_run,
        studio_id=sample.studio_id,
        plate_id=sample.plate_id,
        brayer_sku=sample.brayer_sku,
        sample_seq=sample.sample_seq,
        features=tuple(scaled_vals),
        pearwood_rh=float(sample.pearwood_rh),
        transfer_score=float(sample.transfer_score),
        valid_mask=1,
        is_padded=False,
        sentinel_masked=False,
        mask_reason="",
    )


def default_profile(rule_version: str) -> CalibrationProfile:
    """Fallback physical prior profile when calibrating an empty stream."""
    return CalibrationProfile(
        rule_version=rule_version,
        feature_names=FEATURE_NAMES,
        means=(2.85, 12.0, 52.0, 120.0, 480.0),
        stds=(0.45, 2.5, 12.0, 45.0, 140.0),
        valid_sample_count=0,
        sentinel_rejected_count=0,
    )

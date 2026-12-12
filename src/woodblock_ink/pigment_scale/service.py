from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

from woodblock_ink.atelier_store.contracts import RuleVersionRecord
from woodblock_ink.block_batcher.contracts import BrayerImpressionSample, PressSlotBatch

from .contracts import (
    CalibrationProfile,
    FEATURE_NAMES,
    PigmentFeatureBounds,
    ScaledPressBatch,
)
from .ink_norm import (
    default_profile,
    extract_raw_features,
    inspect_sample_validity,
    scale_single_sample,
    shifted_mean_and_std,
)


class PigmentScaleService:
    """Calibrates and transforms pearwood ink-brayer features with strict version & mask isolation."""

    def __init__(self, bounds: Optional[PigmentFeatureBounds] = None) -> None:
        self._bounds = bounds or PigmentFeatureBounds()
        self._profiles: Dict[str, CalibrationProfile] = {}

    @property
    def bounds(self) -> PigmentFeatureBounds:
        return self._bounds

    def fit_calibration(
        self,
        samples: Sequence[BrayerImpressionSample],
        rule_version: str,
        rule_record: Optional[RuleVersionRecord] = None,
    ) -> CalibrationProfile:
        """Fit shifted-anchor calibration stats from valid non-padded non-sentinel samples only."""
        target_version = rule_record.rule_version if rule_record is not None else rule_version
        valid_rows = []
        sentinel_rejected = 0
        for item in samples:
            ok, reason = inspect_sample_validity(item, self._bounds)
            if ok:
                valid_rows.append(extract_raw_features(item))
            elif reason != "padded_or_masked":
                sentinel_rejected += 1

        if not valid_rows:
            profile = default_profile(target_version)
            self._profiles[target_version] = profile
            return profile

        dim = len(FEATURE_NAMES)
        means = []
        stds = []
        for idx in range(dim):
            col = [row[idx] for row in valid_rows]
            mean_val, std_val = shifted_mean_and_std(col, std_floor=self._bounds.std_floor)
            means.append(mean_val)
            stds.append(std_val)

        profile = CalibrationProfile(
            rule_version=target_version,
            feature_names=FEATURE_NAMES,
            means=tuple(means),
            stds=tuple(stds),
            valid_sample_count=len(valid_rows),
            sentinel_rejected_count=sentinel_rejected,
        )
        self._profiles[target_version] = profile
        return profile

    def get_profile(self, rule_version: str) -> CalibrationProfile:
        return self._profiles.get(rule_version) or default_profile(rule_version)

    def scale_batch(
        self,
        batch: PressSlotBatch,
        profile: Optional[CalibrationProfile] = None,
    ) -> ScaledPressBatch:
        """Scale every slot in a PressSlotBatch; reject mismatched rule_version profiles."""
        active_profile = profile or self.get_profile(batch.rule_version)
        if active_profile.rule_version != batch.rule_version:
            raise ValueError(
                f"Calibration profile version {active_profile.rule_version} "
                f"does not match batch version {batch.rule_version}"
            )

        scaled_vectors = []
        valid_count = 0
        padded_count = 0
        sentinel_count = 0
        rh_values = []
        reason_counts: Dict[str, int] = {}

        for sample in batch.samples:
            vec = scale_single_sample(sample, active_profile, self._bounds)
            scaled_vectors.append(vec)
            if vec.valid_mask == 1:
                valid_count += 1
                rh_values.append(vec.pearwood_rh)
            elif vec.is_padded:
                padded_count += 1
            else:
                sentinel_count += 1
                reason_counts[vec.mask_reason] = reason_counts.get(vec.mask_reason, 0) + 1

        mean_rh = (math.fsum(rh_values) / valid_count) if valid_count > 0 else 11.5
        return ScaledPressBatch(
            batch_id=batch.batch_id,
            shard_id=batch.shard_id,
            edition_run=batch.edition_run,
            rule_version=batch.rule_version,
            vectors=tuple(scaled_vectors),
            valid_count=valid_count,
            padded_count=padded_count,
            sentinel_count=sentinel_count,
            mean_valid_rh=mean_rh,
            diagnostics={
                "sentinel_reasons": reason_counts,
                "zero_var_dims": [
                    FEATURE_NAMES[i]
                    for i, s in enumerate(active_profile.stds)
                    if s <= self._bounds.std_floor
                ],
            },
        )

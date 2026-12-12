from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

FEATURE_NAMES: Tuple[str, ...] = (
    "ink_tack",
    "pearwood_rh",
    "shore_a",
    "paper_gsm",
    "grain_depth_um",
)


@dataclass(frozen=True)
class PigmentFeatureBounds:
    """Physical validity bounds and spectrophotometer sentinel values."""

    sentinel_values: Tuple[float, ...] = (-999.0, -9999.0)
    ink_tack_range: Tuple[float, float] = (0.5, 45.0)
    pearwood_rh_range: Tuple[float, float] = (4.0, 28.0)
    shore_a_range: Tuple[float, float] = (15.0, 90.0)
    paper_gsm_range: Tuple[float, float] = (25.0, 420.0)
    grain_depth_range: Tuple[float, float] = (40.0, 1800.0)
    score_range: Tuple[float, float] = (0.0, 1.0)
    std_floor: float = 1e-6
    clamp_limit: float = 6.0
    extra_channel_tags: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CalibrationProfile:
    """Version-scoped feature calibration statistics computed on valid impressions only."""

    rule_version: str
    feature_names: Tuple[str, ...]
    means: Tuple[float, ...]
    stds: Tuple[float, ...]
    valid_sample_count: int
    sentinel_rejected_count: int
    seasonal_prior_tag: str = "spring-atelier"


@dataclass(frozen=True)
class ScaledBrayerVector:
    """Scaled feature row carrying explicit validity mask and sentinel reason."""

    canonical_key: Tuple[str, str, str, str, int]
    key_string: str
    edition_run: str
    studio_id: str
    plate_id: str
    brayer_sku: str
    sample_seq: int
    features: Tuple[float, ...]
    pearwood_rh: float
    transfer_score: float
    valid_mask: int
    is_padded: bool
    sentinel_masked: bool = False
    mask_reason: str = ""


@dataclass(frozen=True)
class ScaledPressBatch:
    """Batch of scaled brayer feature vectors bound to a specific rule version."""

    batch_id: str
    shard_id: str
    edition_run: str
    rule_version: str
    vectors: Tuple[ScaledBrayerVector, ...]
    valid_count: int
    padded_count: int
    sentinel_count: int
    mean_valid_rh: float
    diagnostics: dict = field(default_factory=dict)

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

FIXED_POINT_SCALE = 10**12


@dataclass(frozen=True)
class FoldSpec:
    """Deterministic folding configuration and active weight vector."""

    rule_version: str
    weights: Tuple[float, ...]
    bias: float
    temperature: float = 1.0


@dataclass(frozen=True)
class BrayerRankScore:
    """Single scored woodblock brayer candidate with exact quantized logit & preference."""

    canonical_key: Tuple[str, str, str, str, int]
    key_string: str
    studio_id: str
    plate_id: str
    brayer_sku: str
    raw_logit: float
    predicted_transfer: float
    target_transfer: float
    residual: float
    pred_fp: int
    softmax_prob: float = 0.0


@dataclass(frozen=True)
class ShardRankAccumulator:
    """Order-invariant fixed-point integer accumulator for one press shard or microbatch."""

    shard_id: str
    batch_id: str
    edition_run: str
    rule_version: str
    valid_count: int
    padded_count: int
    sentinel_count: int
    grad_w_fp: Tuple[int, ...]
    grad_b_fp: int
    sum_pred_fp: int
    sum_target_fp: int
    sum_loss_fp: int
    sum_rh_fp: int
    scored_items: Tuple[BrayerRankScore, ...]


@dataclass(frozen=True)
class FoldedBatchMetrics:
    """Deterministic merged output across any number of shards or microbatches."""

    edition_run: str
    rule_version: str
    valid_count: int
    padded_count: int
    sentinel_count: int
    grad_w_fp: Tuple[int, ...]
    grad_b_fp: int
    mean_grad_w: Tuple[float, ...]
    mean_grad_b: float
    mean_predicted_transfer: float
    mean_target_transfer: float
    mean_squared_loss: float
    mean_pearwood_rh: float
    ranked_candidates: Tuple[BrayerRankScore, ...]
    fold_digest: str

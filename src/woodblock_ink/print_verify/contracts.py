from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True)
class ReconcileDigest:
    """Pre/post batch conservation and numerical alignment audit digest."""

    edition_run: str
    rule_version: str
    input_count: int
    valid_count: int
    padded_count: int
    sentinel_count: int
    late_count: int
    future_count: int
    quarantined_shards: int
    conservation_ok: bool
    fold_digest: str
    checkpoint_revision: int
    checkpoint_digest: str
    reconcile_sha256: str


@dataclass(frozen=True)
class FiveModeReplayResult:
    """Equivalence check across single, microbatch, full, shuffled, and padded multi-shard modes."""

    sample_count: int
    mode_digests: Dict[str, str]
    mode_weight_digests: Dict[str, str]
    all_folds_identical: bool
    all_weights_identical: bool
    max_weight_delta: float
    version_swap_isolated: bool
    stale_batch_rejected: bool
    purged_dirty_samples: int
    top_brayer_sku: str


@dataclass(frozen=True)
class LinearBenchReport:
    """O(N) throughput, P95 batch latency, and tracemalloc peak memory report."""

    items: int
    batch_size: int
    batch_count: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kb: float
    half_scale_ms: float
    scaling_ratio: float
    linear_scaling_ok: bool


@dataclass(frozen=True)
class PipelineRunSummary:
    """Complete diagnostic result of running one edition batch through the ranking pipeline."""

    edition_run: str
    rule_version: str
    active_revision: int
    accepted_shards: int
    downweighted_shards: int
    quarantined_shards: int
    valid_samples_applied: int
    mean_transfer_score: float
    max_shard_drift: float
    top_ranked_brayers: Tuple[dict, ...]
    reconcile: ReconcileDigest
    verdicts: Tuple[dict, ...] = field(default_factory=tuple)

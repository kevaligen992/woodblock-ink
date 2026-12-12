from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class DriftThresholds:
    """Decision bounds for transfer-score drift and pearwood ink-bleed quarantine."""

    max_mean_drift: float = 0.28
    bleed_mad_z_limit: float = 3.5
    max_single_residual: float = 0.62
    downweight_drift_band: float = 0.18
    downweight_factor: float = 0.25


@dataclass(frozen=True)
class BleedGuardVerdict:
    """Gate verdict deciding accept, downweight, or quarantine for one press shard."""

    shard_id: str
    batch_id: str
    rule_version: str
    action: str  # "accept" | "downweight" | "quarantine"
    weight_scale: float
    mean_drift: float
    bleed_score: float
    reason: str


@dataclass(frozen=True)
class LateRetractionReport:
    """Result of applying or replaying a late proof-sheet score retraction."""

    retraction_id: str
    rule_version: str
    sample_key: str
    score_delta: float
    applied: bool
    duplicate_ignored: bool
    updated_baseline_score: float
    checkpoint_revision: int


@dataclass(frozen=True)
class RollbackGuardReport:
    """Audit outcome of a safe version rollback with pending microbatch buffer purge."""

    previous_version: str
    active_version: str
    purged_pending_samples: int
    restored_revision: int
    restored_weights: Tuple[float, ...]
    restored_digest: str

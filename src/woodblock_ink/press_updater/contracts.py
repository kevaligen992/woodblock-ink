from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


class StaleVersionError(RuntimeError):
    """Raised when an incoming microbatch targets a non-active rule version."""


@dataclass(frozen=True)
class UpdateScheduleSpec:
    """Hyperparameters controlling microbatch clipping and pearwood humidity LR decay."""

    base_lr: float = 0.08
    grad_clip_norm: float = 1.5
    humidity_decay: float = 0.04
    optimal_pearwood_rh: float = 11.5
    min_lr_floor: float = 1e-4


@dataclass
class MicrobatchGradState:
    """Mutable fixed-point gradient accumulator scoped to one active rule version."""

    rule_version: str
    dim: int
    grad_w_fp: list[int]
    grad_b_fp: int = 0
    valid_count: int = 0
    padded_count: int = 0
    sum_target_fp: int = 0
    sum_rh_fp: int = 0
    microbatch_ids: list[str] = field(default_factory=list)
    edition_run: str = ""


@dataclass(frozen=True)
class WeightStepReport:
    """Result of committing an accumulated logical gradient step to the checkpoint store."""

    rule_version: str
    previous_revision: int
    new_revision: int
    applied_microbatches: Tuple[str, ...]
    valid_samples_applied: int
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    updated_weights: Tuple[float, ...]
    updated_bias: float
    checkpoint_digest: str
    skipped_empty: bool = False

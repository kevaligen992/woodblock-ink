from __future__ import annotations

import math
from typing import Sequence, Tuple

from woodblock_ink.brayer_fold.contracts import FIXED_POINT_SCALE, ShardRankAccumulator

from .contracts import MicrobatchGradState, UpdateScheduleSpec


def create_empty_buffer(rule_version: str, dim: int) -> MicrobatchGradState:
    """Initialize a clean zeroed fixed-point gradient buffer for a rule version."""
    return MicrobatchGradState(
        rule_version=rule_version,
        dim=dim,
        grad_w_fp=[0] * dim,
        grad_b_fp=0,
        valid_count=0,
        padded_count=0,
        sum_target_fp=0,
        sum_rh_fp=0,
        microbatch_ids=[],
        edition_run="",
    )


def merge_accumulator_into_buffer(
    buf: MicrobatchGradState,
    acc: ShardRankAccumulator,
    weight_scale: float = 1.0,
) -> None:
    """Add one shard accumulator's exact fixed-point gradients into the logical step buffer."""
    if acc.rule_version != buf.rule_version:
        raise ValueError(
            f"Buffer rule version {buf.rule_version} != accumulator version {acc.rule_version}"
        )
    if len(acc.grad_w_fp) != buf.dim:
        raise ValueError("Gradient dimension mismatch during microbatch accumulation")
    if acc.valid_count == 0 or weight_scale <= 0.0:
        buf.padded_count += acc.padded_count
        return

    if abs(weight_scale - 1.0) <= 1e-12:
        for idx in range(buf.dim):
            buf.grad_w_fp[idx] += acc.grad_w_fp[idx]
        buf.grad_b_fp += acc.grad_b_fp
    else:
        for idx in range(buf.dim):
            buf.grad_w_fp[idx] += int(round(acc.grad_w_fp[idx] * weight_scale))
        buf.grad_b_fp += int(round(acc.grad_b_fp * weight_scale))

    buf.valid_count += acc.valid_count
    buf.padded_count += acc.padded_count
    buf.sum_target_fp += acc.sum_target_fp
    buf.sum_rh_fp += acc.sum_rh_fp
    buf.microbatch_ids.append(acc.batch_id)
    if not buf.edition_run:
        buf.edition_run = acc.edition_run


def compute_humidity_adjusted_lr(mean_rh: float, spec: UpdateScheduleSpec) -> float:
    """Decay step size smoothly when pearwood moisture deviates from studio equilibrium."""
    deviation = abs(mean_rh - spec.optimal_pearwood_rh)
    decayed = spec.base_lr / (1.0 + spec.humidity_decay * deviation)
    return max(spec.min_lr_floor, decayed)


def clip_global_gradient(
    mean_grad_w: Sequence[float],
    mean_grad_b: float,
    max_norm: float,
) -> Tuple[Tuple[float, ...], float, float, float, bool]:
    """Apply global L2 norm clipping once across the complete logical gradient vector."""
    sq_terms = [g * g for g in mean_grad_w] + [mean_grad_b * mean_grad_b]
    raw_norm = math.sqrt(math.fsum(sq_terms))
    if max_norm <= 0.0 or raw_norm <= max_norm or raw_norm == 0.0:
        return tuple(float(g) for g in mean_grad_w), float(mean_grad_b), raw_norm, raw_norm, False
    scale = max_norm / raw_norm
    clipped_w = tuple(float(g) * scale for g in mean_grad_w)
    clipped_b = float(mean_grad_b) * scale
    clipped_norm = math.sqrt(math.fsum([g * g for g in clipped_w] + [clipped_b * clipped_b]))
    return clipped_w, clipped_b, raw_norm, clipped_norm, True


def apply_weight_step(
    weights: Sequence[float],
    bias: float,
    buf: MicrobatchGradState,
    spec: UpdateScheduleSpec,
) -> Tuple[Tuple[float, ...], float, float, float, float, bool, float]:
    """Finalize logical step from accumulated fixed-point buffer to updated weights."""
    denom = buf.valid_count * FIXED_POINT_SCALE
    mean_grad_w = tuple(val / denom for val in buf.grad_w_fp)
    mean_grad_b = buf.grad_b_fp / denom
    mean_rh = buf.sum_rh_fp / denom
    mean_target = buf.sum_target_fp / denom

    clipped_w, clipped_b, raw_norm, clipped_norm, was_clipped = clip_global_gradient(
        mean_grad_w,
        mean_grad_b,
        spec.grad_clip_norm,
    )
    eff_lr = compute_humidity_adjusted_lr(mean_rh, spec)
    new_weights = tuple(w - eff_lr * g for w, g in zip(weights, clipped_w))
    new_bias = bias - eff_lr * clipped_b
    return new_weights, new_bias, eff_lr, raw_norm, clipped_norm, was_clipped, mean_target

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, List, Sequence, Tuple

from woodblock_ink.pigment_scale.contracts import ScaledBrayerVector

from .contracts import (
    BrayerRankScore,
    FIXED_POINT_SCALE,
    FoldSpec,
    FoldedBatchMetrics,
    ShardRankAccumulator,
)


def quantize_fp(value: float) -> int:
    """Convert finite float into exact scaled integer at 10^12 precision."""
    if not math.isfinite(value):
        raise ValueError(f"Non-finite scalar cannot be quantized: {value}")
    return int(round(value * FIXED_POINT_SCALE))


def stable_sigmoid(logit: float) -> float:
    """Overflow-safe logistic transfer score activation."""
    if logit >= 0.0:
        z = math.exp(-min(logit, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(logit, -60.0))
    return z / (1.0 + z)


def log_domain_softmax(logits: Sequence[float], temperature: float = 1.0) -> Tuple[float, ...]:
    """Max-shifted log-domain softmax avoiding overflow/underflow on extreme logits."""
    if not logits:
        return ()
    inv_temp = 1.0 / max(temperature, 1e-6)
    scaled = [val * inv_temp for val in logits]
    max_val = max(scaled)
    shifted = [val - max_val for val in scaled]
    exp_sum = math.fsum(math.exp(max(s, -700.0)) for s in shifted)
    log_denom = math.log(max(exp_sum, 1e-300))
    return tuple(math.exp(max(s - log_denom, -700.0)) for s in shifted)


def score_vector_exact(
    vector: ScaledBrayerVector,
    spec: FoldSpec,
) -> Tuple[BrayerRankScore, Tuple[int, ...], int, int, int, int, int]:
    """Evaluate one valid scaled brayer vector and return exact fixed-point contributions."""
    if len(vector.features) != len(spec.weights):
        raise ValueError("Feature dimension does not match weight dimension")
    # Compute dot product in canonical index order using fsum for deterministic precision.
    logit = math.fsum([spec.bias] + [w * x for w, x in zip(spec.weights, vector.features)])
    pred = stable_sigmoid(logit)
    residual = pred - vector.transfer_score
    loss = 0.5 * residual * residual

    pred_fp = quantize_fp(pred)
    target_fp = quantize_fp(vector.transfer_score)
    loss_fp = quantize_fp(loss)
    rh_fp = quantize_fp(vector.pearwood_rh)
    grad_w_fp = tuple(quantize_fp(residual * x) for x in vector.features)
    grad_b_fp = quantize_fp(residual)

    item = BrayerRankScore(
        canonical_key=vector.canonical_key,
        key_string=vector.key_string,
        studio_id=vector.studio_id,
        plate_id=vector.plate_id,
        brayer_sku=vector.brayer_sku,
        raw_logit=logit,
        predicted_transfer=pred,
        target_transfer=vector.transfer_score,
        residual=residual,
        pred_fp=pred_fp,
    )
    return item, grad_w_fp, grad_b_fp, pred_fp, target_fp, loss_fp, rh_fp


def fold_shard_accumulators(
    accumulators: Iterable[ShardRankAccumulator],
    temperature: float = 1.0,
) -> FoldedBatchMetrics:
    """Deterministically merge arbitrary shard accumulators via exact integer summation."""
    acc_list: List[ShardRankAccumulator] = list(accumulators)
    if not acc_list:
        raise ValueError("Cannot fold an empty sequence of shard accumulators")

    rule_version = acc_list[0].rule_version
    edition_run = acc_list[0].edition_run
    dim = len(acc_list[0].grad_w_fp)

    grad_w_sum = [0] * dim
    grad_b_sum = 0
    sum_pred_fp = 0
    sum_target_fp = 0
    sum_loss_fp = 0
    sum_rh_fp = 0
    valid_count = 0
    padded_count = 0
    sentinel_count = 0
    all_scored: List[BrayerRankScore] = []

    for acc in acc_list:
        if acc.rule_version != rule_version:
            raise ValueError(
                f"Cannot fold mixed rule versions: {rule_version} vs {acc.rule_version}"
            )
        if len(acc.grad_w_fp) != dim:
            raise ValueError("Inconsistent gradient vector dimensions across shards")
        valid_count += acc.valid_count
        padded_count += acc.padded_count
        sentinel_count += acc.sentinel_count
        for idx in range(dim):
            grad_w_sum[idx] += acc.grad_w_fp[idx]
        grad_b_sum += acc.grad_b_fp
        sum_pred_fp += acc.sum_pred_fp
        sum_target_fp += acc.sum_target_fp
        sum_loss_fp += acc.sum_loss_fp
        sum_rh_fp += acc.sum_rh_fp
        all_scored.extend(acc.scored_items)

    # Canonical deterministic ordering: highest predicted transfer first, tie-broken by canonical key.
    all_scored.sort(key=lambda item: (-item.pred_fp, item.canonical_key))
    probs = log_domain_softmax([it.raw_logit for it in all_scored], temperature=temperature)
    ranked = tuple(
        BrayerRankScore(
            canonical_key=it.canonical_key,
            key_string=it.key_string,
            studio_id=it.studio_id,
            plate_id=it.plate_id,
            brayer_sku=it.brayer_sku,
            raw_logit=it.raw_logit,
            predicted_transfer=it.predicted_transfer,
            target_transfer=it.target_transfer,
            residual=it.residual,
            pred_fp=it.pred_fp,
            softmax_prob=prob,
        )
        for it, prob in zip(all_scored, probs)
    )

    if valid_count > 0:
        denom = valid_count * FIXED_POINT_SCALE
        mean_grad_w = tuple(val / denom for val in grad_w_sum)
        mean_grad_b = grad_b_sum / denom
        mean_pred = sum_pred_fp / denom
        mean_target = sum_target_fp / denom
        mean_loss = sum_loss_fp / denom
        mean_rh = sum_rh_fp / denom
    else:
        mean_grad_w = tuple(0.0 for _ in range(dim))
        mean_grad_b = 0.0
        mean_pred = 0.0
        mean_target = 0.0
        mean_loss = 0.0
        mean_rh = 11.5

    digest_payload = {
        "edition_run": edition_run,
        "rule_version": rule_version,
        "valid_count": valid_count,
        "grad_w_fp": grad_w_sum,
        "grad_b_fp": grad_b_sum,
        "sum_pred_fp": sum_pred_fp,
        "sum_target_fp": sum_target_fp,
        "sum_loss_fp": sum_loss_fp,
        "ranked_keys": [it.key_string for it in ranked],
    }
    raw_bytes = json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    fold_digest = hashlib.sha256(raw_bytes).hexdigest()

    return FoldedBatchMetrics(
        edition_run=edition_run,
        rule_version=rule_version,
        valid_count=valid_count,
        padded_count=padded_count,
        sentinel_count=sentinel_count,
        grad_w_fp=tuple(grad_w_sum),
        grad_b_fp=grad_b_sum,
        mean_grad_w=mean_grad_w,
        mean_grad_b=mean_grad_b,
        mean_predicted_transfer=mean_pred,
        mean_target_transfer=mean_target,
        mean_squared_loss=mean_loss,
        mean_pearwood_rh=mean_rh,
        ranked_candidates=ranked,
        fold_digest=fold_digest,
    )

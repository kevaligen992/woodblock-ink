from __future__ import annotations

import hashlib
from typing import Iterable, List, Sequence, Tuple

from .contracts import BrayerImpressionSample, EditionWindowSpec, PressSlotBatch


def make_padding_slot(edition_run: str, slot_index: int, start_ts: int) -> BrayerImpressionSample:
    """Create a strictly zero-masked padding slot for fixed-width press beds."""
    return BrayerImpressionSample(
        edition_run=edition_run,
        studio_id="__PAD__",
        plate_id="__PAD__",
        brayer_sku="__PAD__",
        sample_seq=-1 - slot_index,
        event_ts=start_ts,
        ink_tack=0.0,
        pearwood_rh=0.0,
        shore_a=0.0,
        paper_gsm=0.0,
        grain_depth_um=0.0,
        transfer_score=0.0,
        is_padded=True,
        valid_mask=0,
    )


def classify_by_window(
    samples: Iterable[BrayerImpressionSample],
    window: EditionWindowSpec,
) -> Tuple[List[BrayerImpressionSample], List[BrayerImpressionSample], List[BrayerImpressionSample]]:
    """Split candidate impressions into in-window [start, end), late (< start), and future (>= end)."""
    in_window: List[BrayerImpressionSample] = []
    late: List[BrayerImpressionSample] = []
    future: List[BrayerImpressionSample] = []
    for item in samples:
        if item.is_padded or item.valid_mask == 0:
            continue
        if window.contains(item.event_ts):
            in_window.append(item)
        elif window.is_late(item.event_ts):
            late.append(item)
        else:
            future.append(item)
    return in_window, late, future


def deterministic_shard_index(sample: BrayerImpressionSample, num_shards: int) -> int:
    """Route a brayer candidate stably to a press shard by canonical pairing key."""
    if num_shards <= 1:
        return 0
    digest = hashlib.blake2b(sample.key_string().encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % num_shards


def chunk_with_padding(
    samples: Sequence[BrayerImpressionSample],
    batch_size: int,
    edition_run: str,
    rule_version: str,
    shard_id: str,
    batch_prefix: str,
    pad_to_width: bool = True,
    pad_ts: int = 0,
    late_samples: Sequence[BrayerImpressionSample] = (),
    future_samples: Sequence[BrayerImpressionSample] = (),
) -> List[PressSlotBatch]:
    """Slice ordered or unordered samples into fixed-width press microbatches."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not samples:
        if not late_samples and not future_samples:
            return []
        pad_items = tuple(make_padding_slot(edition_run, i, pad_ts) for i in range(batch_size)) if pad_to_width else ()
        return [
            PressSlotBatch(
                batch_id=f"{batch_prefix}-{shard_id}-000",
                shard_id=shard_id,
                edition_run=edition_run,
                rule_version=rule_version,
                slot_width=len(pad_items),
                samples=pad_items,
                valid_count=0,
                padded_count=len(pad_items),
                late_samples=tuple(late_samples),
                future_samples=tuple(future_samples),
            )
        ]

    batches: List[PressSlotBatch] = []
    total = len(samples)
    for idx, start in enumerate(range(0, total, batch_size)):
        chunk = list(samples[start : start + batch_size])
        valid_count = sum(1 for s in chunk if not s.is_padded and s.valid_mask == 1)
        padded_count = 0
        if pad_to_width and len(chunk) < batch_size:
            need = batch_size - len(chunk)
            for pad_idx in range(need):
                chunk.append(make_padding_slot(edition_run, pad_idx, pad_ts))
            padded_count = need
        batches.append(
            PressSlotBatch(
                batch_id=f"{batch_prefix}-{shard_id}-{idx:03d}",
                shard_id=shard_id,
                edition_run=edition_run,
                rule_version=rule_version,
                slot_width=len(chunk),
                samples=tuple(chunk),
                valid_count=valid_count,
                padded_count=padded_count,
                late_samples=tuple(late_samples) if idx == 0 else (),
                future_samples=tuple(future_samples) if idx == 0 else (),
            )
        )
    return batches

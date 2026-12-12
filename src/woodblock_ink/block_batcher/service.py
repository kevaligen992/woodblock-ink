from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Tuple

from .contracts import (
    BatchPartitionDigest,
    BrayerImpressionSample,
    EditionWindowSpec,
    PressSlotBatch,
)
from .press_chunker import chunk_with_padding, classify_by_window, deterministic_shard_index

STUDIOS = ("ATELIER-SUZHOU", "ATELIER-HANGZHOU", "ATELIER-YANGZHOU", "ATELIER-SHAOXING")
PLATES = ("PEAR-011", "PEAR-017", "PEAR-023", "PEAR-031", "PEAR-044")
BRAYERS = ("BRY-S35-PINE", "BRY-S45-OIL", "BRY-S55-SOOT", "BRY-S65-MIX", "BRY-S72-FINE")


class BlockBatcherService:
    """Ingests woodblock brayer impressions, enforces edition windows, and builds padded press shards."""

    def build_microbatches(
        self,
        samples: Sequence[BrayerImpressionSample],
        batch_size: int,
        edition_run: str,
        rule_version: str,
        window: Optional[EditionWindowSpec] = None,
        num_shards: int = 1,
        pad_to_width: bool = True,
        batch_prefix: str = "press",
    ) -> Tuple[List[PressSlotBatch], BatchPartitionDigest]:
        if num_shards <= 0:
            raise ValueError("num_shards must be positive")
        if window is not None:
            in_win, late, future = classify_by_window(samples, window)
            pad_ts = window.start_ts
        else:
            in_win = [s for s in samples if not s.is_padded and s.valid_mask == 1]
            late = []
            future = []
            pad_ts = in_win[0].event_ts if in_win else 0

        shard_buckets: List[List[BrayerImpressionSample]] = [[] for _ in range(num_shards)]
        for item in in_win:
            shard_idx = deterministic_shard_index(item, num_shards)
            shard_buckets[shard_idx].append(item)

        all_batches: List[PressSlotBatch] = []
        for shard_idx, bucket in enumerate(shard_buckets):
            shard_id = f"press-shard-{shard_idx:02d}"
            attach_late = late if shard_idx == 0 else ()
            attach_future = future if shard_idx == 0 else ()
            shard_batches = chunk_with_padding(
                samples=bucket,
                batch_size=batch_size,
                edition_run=edition_run,
                rule_version=rule_version,
                shard_id=shard_id,
                batch_prefix=batch_prefix,
                pad_to_width=pad_to_width,
                pad_ts=pad_ts,
                late_samples=attach_late,
                future_samples=attach_future,
            )
            all_batches.extend(shard_batches)

        padded_added = sum(b.padded_count for b in all_batches)
        digest = BatchPartitionDigest(
            edition_run=edition_run,
            total_input=len(samples),
            in_window_count=len(in_win),
            late_count=len(late),
            future_count=len(future),
            padded_slots_added=padded_added,
            batch_count=len(all_batches),
        )
        return all_batches, digest

    def generate_atelier_stream(
        self,
        count: int,
        edition_run: str = "ED-2026-04",
        base_ts: int = 1760000000,
    ) -> List[BrayerImpressionSample]:
        """Generate deterministic synthetic pearwood woodblock brayer candidate impressions."""
        items: List[BrayerImpressionSample] = []
        for seq in range(count):
            studio = STUDIOS[seq % len(STUDIOS)]
            plate = PLATES[(seq * 3) % len(PLATES)]
            brayer = BRAYERS[(seq * 7 + seq // 5) % len(BRAYERS)]
            ink_tack = round(10.5 + (seq % 11) * 1.45 + 0.35 * math.sin(seq * 0.4), 6)
            pearwood_rh = round(10.2 + (seq % 7) * 0.85, 6)
            shore_a = round(38.0 + (seq % 5) * 8.5, 6)
            paper_gsm = round(65.0 + (seq % 9) * 18.0, 6)
            grain_depth_um = round(260.0 + (seq % 13) * 42.0, 6)
            ideal_tack = 16.5 + (shore_a - 50.0) * 0.12
            rh_penalty = abs(pearwood_rh - 11.8) * 0.035
            tack_fit = max(0.0, 1.0 - abs(ink_tack - ideal_tack) / 18.0)
            depth_fit = min(1.0, grain_depth_um / 720.0)
            score = max(0.05, min(0.98, round(0.36 * tack_fit + 0.28 * depth_fit + 0.18 - rh_penalty, 6)))
            items.append(
                BrayerImpressionSample(
                    edition_run=edition_run,
                    studio_id=studio,
                    plate_id=plate,
                    brayer_sku=brayer,
                    sample_seq=seq,
                    event_ts=base_ts + seq * 15,
                    ink_tack=ink_tack,
                    pearwood_rh=pearwood_rh,
                    shore_a=shore_a,
                    paper_gsm=paper_gsm,
                    grain_depth_um=grain_depth_um,
                    transfer_score=score,
                    is_padded=False,
                    valid_mask=1,
                )
            )
        return items

    def parse_payload_samples(
        self,
        records: Iterable[dict],
        default_edition: str = "ED-2026-04",
    ) -> List[BrayerImpressionSample]:
        """Parse JSON dictionaries into typed BrayerImpressionSample contracts."""
        parsed: List[BrayerImpressionSample] = []
        for idx, rec in enumerate(records):
            is_padded = bool(rec.get("is_padded", False))
            raw_mask = int(rec.get("valid_mask", 0 if is_padded else 1))
            valid_mask = 0 if is_padded else (1 if raw_mask else 0)
            parsed.append(
                BrayerImpressionSample(
                    edition_run=str(rec.get("edition_run", default_edition)),
                    studio_id=str(rec.get("studio_id", "ATELIER-SUZHOU")),
                    plate_id=str(rec.get("plate_id", "PEAR-017")),
                    brayer_sku=str(rec.get("brayer_sku", "BRY-S45-OIL")),
                    sample_seq=int(rec.get("sample_seq", idx)),
                    event_ts=int(rec.get("event_ts", 1760000000 + idx)),
                    ink_tack=float(rec["ink_tack"]),
                    pearwood_rh=float(rec["pearwood_rh"]),
                    shore_a=float(rec["shore_a"]),
                    paper_gsm=float(rec["paper_gsm"]),
                    grain_depth_um=float(rec.get("grain_depth_um", 420.0)),
                    transfer_score=float(rec.get("transfer_score", 0.5)),
                    is_padded=is_padded,
                    valid_mask=valid_mask,
                )
            )
        return parsed

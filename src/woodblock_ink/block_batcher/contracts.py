from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class EditionWindowSpec:
    """Strict half-open edition printing window [start_ts, end_ts)."""

    edition_run: str
    start_ts: int
    end_ts: int

    def contains(self, event_ts: int) -> bool:
        return self.start_ts <= event_ts < self.end_ts

    def is_late(self, event_ts: int) -> bool:
        return event_ts < self.start_ts

    def is_future(self, event_ts: int) -> bool:
        return event_ts >= self.end_ts


@dataclass(frozen=True)
class BrayerImpressionSample:
    """Single pearwood plate & ink brayer pairing candidate impression."""

    edition_run: str
    studio_id: str
    plate_id: str
    brayer_sku: str
    sample_seq: int
    event_ts: int
    ink_tack: float
    pearwood_rh: float
    shore_a: float
    paper_gsm: float
    grain_depth_um: float
    transfer_score: float
    is_padded: bool = False
    valid_mask: int = 1

    def canonical_key(self) -> Tuple[str, str, str, str, int]:
        return (
            self.edition_run,
            self.studio_id,
            self.plate_id,
            self.brayer_sku,
            self.sample_seq,
        )

    def key_string(self) -> str:
        return (
            f"{self.edition_run}|{self.studio_id}|{self.plate_id}|"
            f"{self.brayer_sku}|{self.sample_seq}"
        )


@dataclass(frozen=True)
class PressSlotBatch:
    """Fixed-width press-bed microbatch with explicit padding mask metadata."""

    batch_id: str
    shard_id: str
    edition_run: str
    rule_version: str
    slot_width: int
    samples: Tuple[BrayerImpressionSample, ...]
    valid_count: int
    padded_count: int
    late_samples: Tuple[BrayerImpressionSample, ...] = ()
    future_samples: Tuple[BrayerImpressionSample, ...] = ()

    @property
    def total_slots(self) -> int:
        return len(self.samples)


@dataclass(frozen=True)
class BatchPartitionDigest:
    """Summary counters produced when chunking a candidate stream."""

    edition_run: str
    total_input: int
    in_window_count: int
    late_count: int
    future_count: int
    padded_slots_added: int
    batch_count: int

import unittest

from woodblock_ink.block_batcher.contracts import BrayerImpressionSample, EditionWindowSpec
from woodblock_ink.block_batcher.service import BlockBatcherService


class TestBlockBatcher(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = BlockBatcherService()

    def test_padding_slots_carry_zero_mask_and_values(self) -> None:
        stream = self.svc.generate_atelier_stream(5, edition_run="ED-PAD")
        batches, digest = self.svc.build_microbatches(
            stream,
            batch_size=4,
            edition_run="ED-PAD",
            rule_version="v1.0.0",
            pad_to_width=True,
        )
        self.assertEqual(len(batches), 2)
        self.assertEqual(digest.padded_slots_added, 3)
        tail = batches[1]
        self.assertEqual(tail.valid_count, 1)
        self.assertEqual(tail.padded_count, 3)
        padded_items = [s for s in tail.samples if s.is_padded]
        self.assertEqual(len(padded_items), 3)
        for slot in padded_items:
            self.assertEqual(slot.valid_mask, 0)
            self.assertEqual(slot.ink_tack, 0.0)
            self.assertEqual(slot.transfer_score, 0.0)

    def test_half_open_edition_window_boundary(self) -> None:
        window = EditionWindowSpec(edition_run="ED-WIN", start_ts=1000, end_ts=2000)
        samples = [
            BrayerImpressionSample("ED-WIN", "S1", "P1", "B1", 1, 999, 14.0, 11.5, 45.0, 90.0, 400.0, 0.7),
            BrayerImpressionSample("ED-WIN", "S1", "P1", "B1", 2, 1000, 14.0, 11.5, 45.0, 90.0, 400.0, 0.7),
            BrayerImpressionSample("ED-WIN", "S1", "P1", "B1", 3, 1999, 14.0, 11.5, 45.0, 90.0, 400.0, 0.7),
            BrayerImpressionSample("ED-WIN", "S1", "P1", "B1", 4, 2000, 14.0, 11.5, 45.0, 90.0, 400.0, 0.7),
        ]
        batches, digest = self.svc.build_microbatches(
            samples,
            batch_size=4,
            edition_run="ED-WIN",
            rule_version="v1.0.0",
            window=window,
            pad_to_width=False,
        )
        self.assertEqual(digest.in_window_count, 2)
        self.assertEqual(digest.late_count, 1)
        self.assertEqual(digest.future_count, 1)
        self.assertEqual([s.sample_seq for s in batches[0].samples], [2, 3])
        self.assertEqual(batches[0].late_samples[0].sample_seq, 1)
        self.assertEqual(batches[0].future_samples[0].sample_seq, 4)

    def test_deterministic_multi_shard_partitioning(self) -> None:
        stream = self.svc.generate_atelier_stream(18, edition_run="ED-SHARD")
        b1, _ = self.svc.build_microbatches(stream, 4, "ED-SHARD", "v1.0.0", num_shards=3, pad_to_width=False)
        b2, _ = self.svc.build_microbatches(list(reversed(stream)), 4, "ED-SHARD", "v1.0.0", num_shards=3, pad_to_width=False)
        keys_1 = {b.shard_id: sorted(s.key_string() for s in b.samples) for b in b1}
        keys_2 = {b.shard_id: sorted(s.key_string() for s in b.samples) for b in b2}
        # Merge batches belonging to same shard.
        merged_1: dict[str, list[str]] = {}
        for b in b1:
            merged_1.setdefault(b.shard_id, []).extend(s.key_string() for s in b.samples)
        merged_2: dict[str, list[str]] = {}
        for b in b2:
            merged_2.setdefault(b.shard_id, []).extend(s.key_string() for s in b.samples)
        for sid in merged_1:
            self.assertEqual(sorted(merged_1[sid]), sorted(merged_2[sid]))
        self.assertTrue(len(keys_1) >= 1 and len(keys_2) >= 1)

    def test_parse_payload_samples_enforces_padding_mask(self) -> None:
        parsed = self.svc.parse_payload_samples(
            [
                {
                    "brayer_sku": "BRY-S45-OIL",
                    "ink_tack": 15.2,
                    "pearwood_rh": 11.4,
                    "shore_a": 45.0,
                    "paper_gsm": 110.0,
                    "is_padded": True,
                    "valid_mask": 1,
                }
            ]
        )
        self.assertEqual(len(parsed), 1)
        self.assertTrue(parsed[0].is_padded)
        self.assertEqual(parsed[0].valid_mask, 0)

    def test_invalid_batch_size_or_shards_raises(self) -> None:
        stream = self.svc.generate_atelier_stream(4)
        with self.assertRaises(ValueError):
            self.svc.build_microbatches(stream, batch_size=0, edition_run="ED-ERR", rule_version="v1.0.0")
        with self.assertRaises(ValueError):
            self.svc.build_microbatches(stream, batch_size=2, edition_run="ED-ERR", rule_version="v1.0.0", num_shards=0)

    def test_all_late_stream_emits_zero_valid_batch_with_late_attachment(self) -> None:
        window = EditionWindowSpec("ED-LATE", start_ts=5000, end_ts=6000)
        sample = BrayerImpressionSample("ED-LATE", "S1", "P1", "B1", 7, 4500, 14.0, 12.0, 48.0, 95.0, 410.0, 0.6)
        batches, digest = self.svc.build_microbatches([sample], 3, "ED-LATE", "v1.0.0", window=window, pad_to_width=True)
        self.assertEqual(digest.in_window_count, 0)
        self.assertEqual(digest.late_count, 1)
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0].valid_count, 0)
        self.assertEqual(batches[0].padded_count, 3)
        self.assertEqual(len(batches[0].late_samples), 1)


if __name__ == "__main__":
    unittest.main()

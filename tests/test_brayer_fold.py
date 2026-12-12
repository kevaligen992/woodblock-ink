import math
import random
import unittest

from woodblock_ink.block_batcher.service import BlockBatcherService
from woodblock_ink.brayer_fold.contracts import FoldSpec
from woodblock_ink.brayer_fold.service import BrayerFoldService
from woodblock_ink.pigment_scale.service import PigmentScaleService


class TestBrayerFold(unittest.TestCase):
    def setUp(self) -> None:
        self.batcher = BlockBatcherService()
        self.scaler = PigmentScaleService()
        self.folder = BrayerFoldService(self.scaler)
        self.spec = FoldSpec(
            rule_version="v1.0.0",
            weights=(0.32, -0.18, 0.24, 0.14, 0.16),
            bias=0.50,
            temperature=1.0,
        )

    def test_single_microbatch_and_full_batch_folds_are_bit_identical(self) -> None:
        stream = self.batcher.generate_atelier_stream(16, edition_run="ED-EQ")
        profile = self.scaler.fit_calibration(stream, "v1.0.0")

        b_single, _ = self.batcher.build_microbatches(stream, 1, "ED-EQ", "v1.0.0", pad_to_width=False)
        b_micro, _ = self.batcher.build_microbatches(stream, 4, "ED-EQ", "v1.0.0", pad_to_width=False)
        b_full, _ = self.batcher.build_microbatches(stream, 16, "ED-EQ", "v1.0.0", pad_to_width=False)

        f_single = self.folder.score_raw_batches(b_single, self.spec, profile=profile)
        f_micro = self.folder.score_raw_batches(b_micro, self.spec, profile=profile)
        f_full = self.folder.score_raw_batches(b_full, self.spec, profile=profile)

        self.assertEqual(f_single.fold_digest, f_full.fold_digest)
        self.assertEqual(f_micro.fold_digest, f_full.fold_digest)
        self.assertEqual(f_single.grad_w_fp, f_full.grad_w_fp)
        self.assertEqual(f_micro.grad_b_fp, f_full.grad_b_fp)

    def test_shuffled_and_padded_multi_shard_equivalence(self) -> None:
        stream = self.batcher.generate_atelier_stream(20, edition_run="ED-SHUF")
        profile = self.scaler.fit_calibration(sorted(stream, key=lambda s: s.canonical_key()), "v1.0.0")

        shuffled = list(stream)
        random.Random(99).shuffle(shuffled)
        b_ref, _ = self.batcher.build_microbatches(stream, 20, "ED-SHUF", "v1.0.0", num_shards=1, pad_to_width=False)
        b_shuf, _ = self.batcher.build_microbatches(shuffled, 7, "ED-SHUF", "v1.0.0", num_shards=3, pad_to_width=True)

        f_ref = self.folder.score_raw_batches(b_ref, self.spec, profile=profile)
        f_shuf = self.folder.score_raw_batches(b_shuf, self.spec, profile=profile)

        self.assertEqual(f_ref.fold_digest, f_shuf.fold_digest)
        self.assertEqual(f_ref.mean_grad_w, f_shuf.mean_grad_w)
        self.assertEqual(
            [c.key_string for c in f_ref.ranked_candidates],
            [c.key_string for c in f_shuf.ranked_candidates],
        )

    def test_accumulator_merge_order_invariance(self) -> None:
        stream = self.batcher.generate_atelier_stream(15, edition_run="ED-ORD")
        profile = self.scaler.fit_calibration(stream, "v1.0.0")
        batches, _ = self.batcher.build_microbatches(stream, 3, "ED-ORD", "v1.0.0", pad_to_width=True)
        scaled = [self.scaler.scale_batch(b, profile=profile) for b in batches]
        accs = [self.folder.accumulate_scaled_batch(sb, self.spec) for sb in scaled]

        forward = self.folder.fold_accumulators(accs)
        reverse = self.folder.fold_accumulators(list(reversed(accs)))
        self.assertEqual(forward.fold_digest, reverse.fold_digest)
        self.assertEqual(forward.grad_w_fp, reverse.grad_w_fp)

    def test_softmax_probabilities_sum_to_one_under_extreme_logits(self) -> None:
        stream = self.batcher.generate_atelier_stream(8, edition_run="ED-LOG")
        profile = self.scaler.fit_calibration(stream, "v1.0.0")
        batches, _ = self.batcher.build_microbatches(stream, 8, "ED-LOG", "v1.0.0", pad_to_width=False)
        extreme_spec = FoldSpec(
            rule_version="v1.0.0",
            weights=(150.0, -120.0, 90.0, 80.0, 110.0),
            bias=500.0,
            temperature=0.5,
        )
        folded = self.folder.score_raw_batches(batches, extreme_spec, profile=profile)
        total_prob = math.fsum(item.softmax_prob for item in folded.ranked_candidates)
        self.assertAlmostEqual(total_prob, 1.0, places=9)
        self.assertTrue(all(math.isfinite(item.predicted_transfer) for item in folded.ranked_candidates))

    def test_mixed_rule_version_accumulators_rejected(self) -> None:
        stream = self.batcher.generate_atelier_stream(6, edition_run="ED-MIX")
        p1 = self.scaler.fit_calibration(stream, "v1.0.0")
        p2 = self.scaler.fit_calibration(stream, "v2.0.0")
        b1, _ = self.batcher.build_microbatches(stream[:3], 3, "ED-MIX", "v1.0.0", pad_to_width=False)
        b2, _ = self.batcher.build_microbatches(stream[3:], 3, "ED-MIX", "v2.0.0", pad_to_width=False)

        acc1 = self.folder.accumulate_scaled_batch(self.scaler.scale_batch(b1[0], p1), self.spec)
        spec_v2 = FoldSpec(rule_version="v2.0.0", weights=self.spec.weights, bias=self.spec.bias)
        acc2 = self.folder.accumulate_scaled_batch(self.scaler.scale_batch(b2[0], p2), spec_v2)

        with self.assertRaises(ValueError):
            self.folder.fold_accumulators([acc1, acc2])

    def test_all_padded_batch_folds_to_zero_gradient(self) -> None:
        batches, _ = self.batcher.build_microbatches([], 4, "ED-EMPTY", "v1.0.0", pad_to_width=True)
        self.assertEqual(batches, [])
        stream = self.batcher.generate_atelier_stream(1, edition_run="ED-EMPTY")
        b_pad, _ = self.batcher.build_microbatches(stream, 5, "ED-EMPTY", "v1.0.0", pad_to_width=True)
        b_unpad, _ = self.batcher.build_microbatches(stream, 1, "ED-EMPTY", "v1.0.0", pad_to_width=False)
        prof = self.scaler.fit_calibration(stream, "v1.0.0")
        f_pad = self.folder.score_raw_batches(b_pad, self.spec, profile=prof)
        f_unpad = self.folder.score_raw_batches(b_unpad, self.spec, profile=prof)
        self.assertEqual(f_pad.grad_w_fp, f_unpad.grad_w_fp)
        self.assertEqual(f_pad.valid_count, 1)
        self.assertEqual(f_pad.padded_count, 4)


if __name__ == "__main__":
    unittest.main()

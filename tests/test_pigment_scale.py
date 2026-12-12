import math
import unittest

from woodblock_ink.block_batcher.contracts import BrayerImpressionSample
from woodblock_ink.block_batcher.service import BlockBatcherService
from woodblock_ink.pigment_scale.contracts import PigmentFeatureBounds
from woodblock_ink.pigment_scale.service import PigmentScaleService


class TestPigmentScale(unittest.TestCase):
    def setUp(self) -> None:
        self.batcher = BlockBatcherService()
        self.scaler = PigmentScaleService()

    def test_sentinel_and_nonfinite_rows_strictly_zeroed(self) -> None:
        valid = BrayerImpressionSample("ED-1", "S1", "P1", "B1", 1, 100, 14.0, 11.5, 45.0, 90.0, 420.0, 0.7)
        bad_sentinel = BrayerImpressionSample("ED-1", "S1", "P1", "B2", 2, 101, -999.0, 11.5, 45.0, 90.0, 420.0, 0.7)
        bad_nan = BrayerImpressionSample("ED-1", "S1", "P1", "B3", 3, 102, 14.0, float("nan"), 45.0, 90.0, 420.0, 0.7)
        bad_oob = BrayerImpressionSample("ED-1", "S1", "P1", "B4", 4, 103, 14.0, 11.5, 120.0, 90.0, 420.0, 0.7)

        profile = self.scaler.fit_calibration([valid, bad_sentinel, bad_nan, bad_oob], "v1.0.0")
        self.assertEqual(profile.valid_sample_count, 1)
        self.assertEqual(profile.sentinel_rejected_count, 3)

        batches, _ = self.batcher.build_microbatches(
            [valid, bad_sentinel, bad_nan, bad_oob],
            batch_size=4,
            edition_run="ED-1",
            rule_version="v1.0.0",
            pad_to_width=False,
        )
        scaled = self.scaler.scale_batch(batches[0], profile=profile)
        self.assertEqual(scaled.valid_count, 1)
        self.assertEqual(scaled.sentinel_count, 3)
        for vec in scaled.vectors[1:]:
            self.assertEqual(vec.valid_mask, 0)
            self.assertTrue(vec.sentinel_masked)
            self.assertEqual(vec.features, (0.0, 0.0, 0.0, 0.0, 0.0))

    def test_padding_slots_have_zero_contribution_to_calibration(self) -> None:
        stream = self.batcher.generate_atelier_stream(6, edition_run="ED-P")
        batches_unpadded, _ = self.batcher.build_microbatches(stream, 6, "ED-P", "v1.0.0", pad_to_width=False)
        batches_padded, _ = self.batcher.build_microbatches(stream, 10, "ED-P", "v1.0.0", pad_to_width=True)

        prof_a = self.scaler.fit_calibration(batches_unpadded[0].samples, "v1.0.0")
        prof_b = self.scaler.fit_calibration(batches_padded[0].samples, "v1.0.0")
        self.assertEqual(prof_a.means, prof_b.means)
        self.assertEqual(prof_a.stds, prof_b.stds)
        scaled_padded = self.scaler.scale_batch(batches_padded[0], profile=prof_b)
        self.assertEqual(scaled_padded.padded_count, 4)
        self.assertEqual(scaled_padded.valid_count, 6)
        for vec in scaled_padded.vectors[6:]:
            self.assertTrue(vec.is_padded)
            self.assertEqual(vec.features, (0.0, 0.0, 0.0, 0.0, 0.0))

    def test_zero_variance_feature_guarded_without_nan(self) -> None:
        samples = [
            BrayerImpressionSample("ED-Z", "S1", "P1", f"B{i}", i, 100 + i, 15.0, 12.0, 50.0, 100.0, 400.0, 0.65)
            for i in range(5)
        ]
        profile = self.scaler.fit_calibration(samples, "v1.0.0")
        self.assertTrue(all(std == 0.0 for std in profile.stds))
        batches, _ = self.batcher.build_microbatches(samples, 5, "ED-Z", "v1.0.0", pad_to_width=False)
        scaled = self.scaler.scale_batch(batches[0], profile=profile)
        self.assertEqual(len(scaled.diagnostics["zero_var_dims"]), 5)
        for vec in scaled.vectors:
            self.assertEqual(vec.features, (0.0, 0.0, 0.0, 0.0, 0.0))
            self.assertTrue(all(math.isfinite(x) for x in vec.features))

    def test_shifted_variance_prevents_catastrophic_cancellation(self) -> None:
        # Wide grain-depth baseline (1e8 + tiny spread) would collapse under naive E[X^2] - E[X]^2.
        wide_bounds = PigmentFeatureBounds(grain_depth_range=(0.0, 2e9))
        scaler = PigmentScaleService(bounds=wide_bounds)
        base = 100_000_000.0
        deltas = (-2.0, -1.0, 0.0, 1.0, 2.0)
        samples = [
            BrayerImpressionSample("ED-C", "S1", "P1", f"B{i}", i, 100 + i, 14.0, 11.5, 45.0, 95.0, base + d, 0.7)
            for i, d in enumerate(deltas)
        ]
        profile = scaler.fit_calibration(samples, "v1.0.0")
        expected_std = math.sqrt(2.0)
        self.assertAlmostEqual(profile.stds[4], expected_std, places=9)
        batches, _ = self.batcher.build_microbatches(samples, 5, "ED-C", "v1.0.0", pad_to_width=False)
        scaled = scaler.scale_batch(batches[0], profile=profile)
        self.assertAlmostEqual(scaled.vectors[0].features[4], -2.0 / expected_std, places=6)
        self.assertAlmostEqual(scaled.vectors[4].features[4], 2.0 / expected_std, places=6)

    def test_profile_version_mismatch_rejected(self) -> None:
        stream = self.batcher.generate_atelier_stream(4, edition_run="ED-V")
        profile_v1 = self.scaler.fit_calibration(stream, "v1.0.0")
        batches_v2, _ = self.batcher.build_microbatches(stream, 4, "ED-V", "v2.0.0", pad_to_width=False)
        with self.assertRaises(ValueError):
            self.scaler.scale_batch(batches_v2[0], profile=profile_v1)

    def test_extreme_feature_clamped_within_bounds(self) -> None:
        base_samples = [
            BrayerImpressionSample("ED-CL", "S1", "P1", f"B{i}", i, 100 + i, 14.0 + i * 0.01, 11.5, 45.0, 90.0, 400.0, 0.7)
            for i in range(6)
        ]
        profile = self.scaler.fit_calibration(base_samples, "v1.0.0")
        extreme = BrayerImpressionSample("ED-CL", "S1", "P1", "B99", 99, 200, 44.5, 11.5, 45.0, 90.0, 400.0, 0.7)
        batches, _ = self.batcher.build_microbatches([extreme], 1, "ED-CL", "v1.0.0", pad_to_width=False)
        scaled = self.scaler.scale_batch(batches[0], profile=profile)
        self.assertLessEqual(abs(scaled.vectors[0].features[0]), self.scaler.bounds.clamp_limit)


if __name__ == "__main__":
    unittest.main()

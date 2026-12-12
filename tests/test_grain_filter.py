import unittest

from woodblock_ink.atelier_store.service import AtelierStoreService
from woodblock_ink.block_batcher.contracts import BrayerImpressionSample
from woodblock_ink.block_batcher.service import BlockBatcherService
from woodblock_ink.brayer_fold.service import BrayerFoldService
from woodblock_ink.grain_filter.contracts import DriftThresholds
from woodblock_ink.grain_filter.service import GrainFilterService
from woodblock_ink.pigment_scale.service import PigmentScaleService
from woodblock_ink.press_updater.contracts import StaleVersionError
from woodblock_ink.press_updater.service import PressUpdaterService


class TestGrainFilter(unittest.TestCase):
    def setUp(self) -> None:
        self.store = AtelierStoreService(":memory:")
        self.store.ensure_default_version("v1.0.0")
        self.batcher = BlockBatcherService()
        self.scaler = PigmentScaleService()
        self.folder = BrayerFoldService(self.scaler)
        self.updater = PressUpdaterService(self.store, self.folder)
        self.guard = GrainFilterService(self.store, self.updater, DriftThresholds())

    def tearDown(self) -> None:
        self.store.close()

    def test_normal_atelier_shard_accepted_and_staged(self) -> None:
        stream = self.batcher.generate_atelier_stream(6, edition_run="ED-OK")
        prof = self.scaler.fit_calibration(stream, "v1.0.0")
        batches, _ = self.batcher.build_microbatches(stream, 6, "ED-OK", "v1.0.0", pad_to_width=False)
        acc = self.folder.accumulate_scaled_batch(
            self.scaler.scale_batch(batches[0], prof),
            self.updater.current_fold_spec(),
        )
        verdict = self.guard.screen_and_stage_shard(acc)
        self.assertEqual(verdict.action, "accept")
        self.assertEqual(verdict.weight_scale, 1.0)
        self.assertEqual(self.updater.pending_valid_count(), 6)

    def test_high_drift_bleed_shard_quarantined_without_polluting_updater(self) -> None:
        bleed_stream = [
            BrayerImpressionSample("ED-BL", "S2", "P9", "B1", i, 100 + i, 14.0 + i, 12.0, 45.0, 90.0, 410.0, 0.03)
            for i in range(4)
        ]
        prof = self.scaler.fit_calibration(bleed_stream, "v1.0.0")
        batches, _ = self.batcher.build_microbatches(bleed_stream, 4, "ED-BL", "v1.0.0", pad_to_width=False)
        acc = self.folder.accumulate_scaled_batch(
            self.scaler.scale_batch(batches[0], prof),
            self.updater.current_fold_spec(),
        )
        verdict = self.guard.screen_and_stage_shard(acc)
        self.assertEqual(verdict.action, "quarantine")
        self.assertEqual(verdict.weight_scale, 0.0)
        self.assertEqual(self.updater.pending_valid_count(), 0)
        self.assertEqual(len(self.store.list_quarantines("v1.0.0")), 1)

    def test_single_extreme_bleed_outlier_triggers_mad_quarantine(self) -> None:
        # 5 well-matched samples near predicted ~0.62 + 1 extreme bleed outlier at 0.001.
        samples = [
            BrayerImpressionSample("ED-MAD", "S1", "P1", f"B{i}", i, 100 + i, 14.0 + i * 0.2, 11.5, 45.0, 90.0, 400.0, 0.62)
            for i in range(5)
        ]
        samples.append(
            BrayerImpressionSample("ED-MAD", "S1", "P1", "B9", 9, 109, 14.5, 11.5, 45.0, 90.0, 400.0, 0.001)
        )
        prof = self.scaler.fit_calibration(samples, "v1.0.0")
        batches, _ = self.batcher.build_microbatches(samples, 6, "ED-MAD", "v1.0.0", pad_to_width=False)
        acc = self.folder.accumulate_scaled_batch(
            self.scaler.scale_batch(batches[0], prof),
            self.updater.current_fold_spec(),
        )
        tight_guard = GrainFilterService(
            self.store,
            self.updater,
            DriftThresholds(max_mean_drift=0.40, bleed_mad_z_limit=3.0, max_single_residual=0.55),
        )
        verdict = tight_guard.screen_and_stage_shard(acc)
        self.assertEqual(verdict.action, "quarantine")
        self.assertIn("ink_bleed_outlier", verdict.reason)

    def test_late_retraction_is_idempotent_and_adjusts_baseline_once(self) -> None:
        stream = self.batcher.generate_atelier_stream(4, edition_run="ED-RET")
        prof = self.scaler.fit_calibration(stream, "v1.0.0")
        batches, _ = self.batcher.build_microbatches(stream, 4, "ED-RET", "v1.0.0")
        acc = self.folder.accumulate_scaled_batch(
            self.scaler.scale_batch(batches[0], prof),
            self.updater.current_fold_spec(),
        )
        self.guard.screen_and_stage_shard(acc)
        self.updater.flush_logical_step()
        before = self.store.get_checkpoint("v1.0.0").mean_transfer_score

        first = self.guard.apply_late_retraction(
            retraction_id="ret-001",
            batch_id=batches[0].batch_id,
            sample_key=stream[0].key_string(),
            old_transfer_score=0.70,
            revised_transfer_score=0.50,
        )
        self.assertTrue(first.applied)
        self.assertFalse(first.duplicate_ignored)
        self.assertAlmostEqual(first.updated_baseline_score, before - 0.20 / 4, places=9)

        replay = self.guard.apply_late_retraction(
            retraction_id="ret-001",
            batch_id=batches[0].batch_id,
            sample_key=stream[0].key_string(),
            old_transfer_score=0.70,
            revised_transfer_score=0.50,
        )
        self.assertFalse(replay.applied)
        self.assertTrue(replay.duplicate_ignored)
        self.assertEqual(replay.updated_baseline_score, first.updated_baseline_score)

    def test_safe_rollback_purges_uncommitted_buffer_and_restores_version(self) -> None:
        self.store.register_rule_version("v2.0.0", base_lr=0.05, activate=True)
        stream = self.batcher.generate_atelier_stream(4, edition_run="ED-RB")
        prof = self.scaler.fit_calibration(stream, "v2.0.0")
        batches, _ = self.batcher.build_microbatches(stream, 4, "ED-RB", "v2.0.0")
        acc_v2 = self.folder.accumulate_scaled_batch(
            self.scaler.scale_batch(batches[0], prof),
            self.updater.current_fold_spec(),
        )
        self.guard.screen_and_stage_shard(acc_v2)
        self.assertEqual(self.updater.pending_valid_count(), 4)

        rb = self.guard.safe_rollback_version("v1.0.0")
        self.assertEqual(rb.previous_version, "v2.0.0")
        self.assertEqual(rb.active_version, "v1.0.0")
        self.assertEqual(rb.purged_pending_samples, 4)
        self.assertEqual(self.updater.pending_valid_count(), 0)

    def test_stale_version_shard_rejected_by_guard(self) -> None:
        stream = self.batcher.generate_atelier_stream(4, edition_run="ED-SV")
        prof = self.scaler.fit_calibration(stream, "v1.0.0")
        batches, _ = self.batcher.build_microbatches(stream, 4, "ED-SV", "v1.0.0")
        acc_v1 = self.folder.accumulate_scaled_batch(
            self.scaler.scale_batch(batches[0], prof),
            self.updater.current_fold_spec(),
        )
        self.store.register_rule_version("v2.0.0", activate=True)
        with self.assertRaises(StaleVersionError):
            self.guard.screen_and_stage_shard(acc_v1)


if __name__ == "__main__":
    unittest.main()

import unittest

from woodblock_ink.atelier_store.contracts import OptimisticLockError
from woodblock_ink.atelier_store.service import AtelierStoreService
from woodblock_ink.block_batcher.service import BlockBatcherService
from woodblock_ink.brayer_fold.service import BrayerFoldService
from woodblock_ink.pigment_scale.service import PigmentScaleService
from woodblock_ink.press_updater.contracts import StaleVersionError
from woodblock_ink.press_updater.service import PressUpdaterService


class TestPressUpdater(unittest.TestCase):
    def setUp(self) -> None:
        self.batcher = BlockBatcherService()
        self.scaler = PigmentScaleService()
        self.folder = BrayerFoldService(self.scaler)

    def _run_step_with_batch_size(self, batch_size: int, clip_norm: float = 0.05):
        store = AtelierStoreService(":memory:")
        store.ensure_default_version("v1.0.0", base_lr=0.1, grad_clip_norm=clip_norm, humidity_decay=0.05)
        updater = PressUpdaterService(store, self.folder)
        stream = self.batcher.generate_atelier_stream(12, edition_run="ED-STEP")
        profile = self.scaler.fit_calibration(stream, "v1.0.0")
        batches, _ = self.batcher.build_microbatches(stream, batch_size, "ED-STEP", "v1.0.0", pad_to_width=True)
        spec = updater.current_fold_spec()
        for batch in batches:
            sb = self.scaler.scale_batch(batch, profile=profile)
            acc = self.folder.accumulate_scaled_batch(sb, spec)
            updater.accumulate_microbatch(acc)
        report = updater.flush_logical_step()
        store.close()
        return report

    def test_microbatch_accumulation_and_clipping_invariant_across_splits(self) -> None:
        r1 = self._run_step_with_batch_size(1, clip_norm=0.05)
        r3 = self._run_step_with_batch_size(3, clip_norm=0.05)
        r6 = self._run_step_with_batch_size(6, clip_norm=0.05)
        r12 = self._run_step_with_batch_size(12, clip_norm=0.05)

        self.assertTrue(r1.was_clipped)
        self.assertEqual(r1.updated_weights, r12.updated_weights)
        self.assertEqual(r3.updated_weights, r12.updated_weights)
        self.assertEqual(r6.updated_weights, r12.updated_weights)
        self.assertEqual(r1.updated_bias, r12.updated_bias)
        self.assertEqual(r1.checkpoint_digest, r12.checkpoint_digest)

    def test_stale_rule_version_microbatch_rejected(self) -> None:
        store = AtelierStoreService(":memory:")
        store.ensure_default_version("v1.0.0")
        updater = PressUpdaterService(store, self.folder)
        stream = self.batcher.generate_atelier_stream(4, edition_run="ED-STALE")
        profile = self.scaler.fit_calibration(stream, "v1.0.0")
        batches, _ = self.batcher.build_microbatches(stream, 4, "ED-STALE", "v1.0.0")
        acc_v1 = self.folder.accumulate_scaled_batch(
            self.scaler.scale_batch(batches[0], profile),
            updater.current_fold_spec(),
        )
        store.register_rule_version("v2.0.0", activate=True)
        with self.assertRaises(StaleVersionError):
            updater.accumulate_microbatch(acc_v1)
        store.close()

    def test_optimistic_lock_conflict_on_stale_revision(self) -> None:
        store = AtelierStoreService(":memory:")
        store.ensure_default_version("v1.0.0")
        updater = PressUpdaterService(store, self.folder)
        stream = self.batcher.generate_atelier_stream(4, edition_run="ED-CAS")
        profile = self.scaler.fit_calibration(stream, "v1.0.0")
        batches, _ = self.batcher.build_microbatches(stream, 4, "ED-CAS", "v1.0.0")
        acc = self.folder.accumulate_scaled_batch(
            self.scaler.scale_batch(batches[0], profile),
            updater.current_fold_spec(),
        )
        updater.accumulate_microbatch(acc)
        # Simulate another worker advancing revision from 0 to 1.
        ckpt = store.get_checkpoint("v1.0.0")
        store.commit_checkpoint_cas("v1.0.0", 0, ckpt.weights, ckpt.bias, 0, ckpt.mean_transfer_score)
        with self.assertRaises(OptimisticLockError):
            updater.flush_logical_step(expected_revision=0)
        store.close()

    def test_duplicate_batch_id_replay_ignored_idempotently(self) -> None:
        store = AtelierStoreService(":memory:")
        store.ensure_default_version("v1.0.0")
        updater = PressUpdaterService(store, self.folder)
        stream = self.batcher.generate_atelier_stream(4, edition_run="ED-IDEM")
        profile = self.scaler.fit_calibration(stream, "v1.0.0")
        batches, _ = self.batcher.build_microbatches(stream, 4, "ED-IDEM", "v1.0.0")
        acc = self.folder.accumulate_scaled_batch(
            self.scaler.scale_batch(batches[0], profile),
            updater.current_fold_spec(),
        )
        updater.accumulate_microbatch(acc)
        first = updater.flush_logical_step()
        self.assertEqual(first.new_revision, 1)

        # Replaying the exact same batch_id must not stage duplicate gradients.
        staged = updater.accumulate_microbatch(acc)
        self.assertEqual(staged, 0)
        second = updater.flush_logical_step()
        self.assertTrue(second.skipped_empty)
        self.assertEqual(second.new_revision, 1)
        store.close()

    def test_humidity_decay_lowers_effective_lr_for_damp_pearwood(self) -> None:
        store_dry = AtelierStoreService(":memory:")
        store_dry.ensure_default_version("v1.0.0", base_lr=0.1, humidity_decay=0.15)
        upd_dry = PressUpdaterService(store_dry, self.folder)

        store_damp = AtelierStoreService(":memory:")
        store_damp.ensure_default_version("v1.0.0", base_lr=0.1, humidity_decay=0.15)
        upd_damp = PressUpdaterService(store_damp, self.folder)

        dry_stream = self.batcher.generate_atelier_stream(4, edition_run="ED-RH")
        damp_stream = [
            type(s)(
                s.edition_run, s.studio_id, s.plate_id, s.brayer_sku, s.sample_seq, s.event_ts,
                s.ink_tack, 24.5, s.shore_a, s.paper_gsm, s.grain_depth_um, s.transfer_score,
            )
            for s in dry_stream
        ]
        p_dry = self.scaler.fit_calibration(dry_stream, "v1.0.0")
        p_damp = self.scaler.fit_calibration(damp_stream, "v1.0.0")
        b_dry, _ = self.batcher.build_microbatches(dry_stream, 4, "ED-RH", "v1.0.0")
        b_damp, _ = self.batcher.build_microbatches(damp_stream, 4, "ED-RH", "v1.0.0")

        upd_dry.accumulate_microbatch(
            self.folder.accumulate_scaled_batch(self.scaler.scale_batch(b_dry[0], p_dry), upd_dry.current_fold_spec())
        )
        upd_damp.accumulate_microbatch(
            self.folder.accumulate_scaled_batch(self.scaler.scale_batch(b_damp[0], p_damp), upd_damp.current_fold_spec())
        )
        rep_dry = upd_dry.flush_logical_step()
        rep_damp = upd_damp.flush_logical_step()
        self.assertLess(rep_damp.effective_lr, rep_dry.effective_lr)
        store_dry.close()
        store_damp.close()

    def test_purge_buffer_clears_uncommitted_gradients(self) -> None:
        store = AtelierStoreService(":memory:")
        store.ensure_default_version("v1.0.0")
        updater = PressUpdaterService(store, self.folder)
        stream = self.batcher.generate_atelier_stream(4, edition_run="ED-PURGE")
        profile = self.scaler.fit_calibration(stream, "v1.0.0")
        batches, _ = self.batcher.build_microbatches(stream, 4, "ED-PURGE", "v1.0.0")
        acc = self.folder.accumulate_scaled_batch(
            self.scaler.scale_batch(batches[0], profile),
            updater.current_fold_spec(),
        )
        updater.accumulate_microbatch(acc)
        self.assertEqual(updater.pending_valid_count(), 4)
        dropped = updater.purge_buffer()
        self.assertEqual(dropped, 4)
        self.assertEqual(updater.pending_valid_count(), 0)
        store.close()


if __name__ == "__main__":
    unittest.main()

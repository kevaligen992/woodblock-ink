import tempfile
from pathlib import Path
import unittest

from woodblock_ink.atelier_store.contracts import (
    OptimisticLockError,
    QuarantineRecord,
    RuleVersionNotFoundError,
)
from woodblock_ink.atelier_store.service import AtelierStoreService


class TestAtelierStore(unittest.TestCase):
    def test_file_backed_sqlite_enables_wal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "atelier.db")
            store = AtelierStoreService(db_path=db_file)
            try:
                self.assertEqual(store.journal_mode(), "wal")
                v1 = store.ensure_default_version("v1.0.0")
                self.assertEqual(v1.status, "active")
            finally:
                store.close()

    def test_idempotent_batch_commit_prevents_duplicate_insert(self) -> None:
        store = AtelierStoreService(":memory:")
        try:
            store.ensure_default_version("v1.0.0")
            first = store.record_batch_commit("batch-01", "v1.0.0", "ED-1", 8, 2, "abc123")
            second = store.record_batch_commit("batch-01", "v1.0.0", "ED-1", 8, 2, "abc123")
            self.assertFalse(first.is_replay)
            self.assertTrue(second.is_replay)
            self.assertTrue(store.has_batch_commit("batch-01", "v1.0.0"))
        finally:
            store.close()

    def test_optimistic_lock_cas_increments_and_rejects_stale_revision(self) -> None:
        store = AtelierStoreService(":memory:")
        try:
            store.ensure_default_version("v1.0.0")
            ckpt0 = store.get_checkpoint("v1.0.0")
            self.assertEqual(ckpt0.revision, 0)
            ckpt1 = store.commit_checkpoint_cas(
                "v1.0.0",
                expected_revision=0,
                new_weights=(0.35, -0.15, 0.25, 0.12, 0.18),
                new_bias=0.52,
                added_valid_samples=12,
                new_mean_transfer_score=0.64,
            )
            self.assertEqual(ckpt1.revision, 1)
            self.assertEqual(ckpt1.total_valid_samples, 12)
            with self.assertRaises(OptimisticLockError):
                store.commit_checkpoint_cas(
                    "v1.0.0",
                    expected_revision=0,
                    new_weights=ckpt1.weights,
                    new_bias=0.53,
                    added_valid_samples=4,
                    new_mean_transfer_score=0.66,
                )
        finally:
            store.close()

    def test_version_registration_and_rollback_state_transitions(self) -> None:
        store = AtelierStoreService(":memory:")
        try:
            store.ensure_default_version("v1.0.0")
            store.register_rule_version("v2.0.0", base_lr=0.04, activate=True)
            self.assertEqual(store.get_active_version().rule_version, "v2.0.0")
            self.assertEqual(store.get_rule_version("v1.0.0").status, "superseded")

            restored = store.rollback_to_version("v1.0.0")
            self.assertEqual(restored.rule_version, "v1.0.0")
            self.assertEqual(store.get_rule_version("v2.0.0").status, "rolled_back")
            with self.assertRaises(RuleVersionNotFoundError):
                store.rollback_to_version("v9.9.9")
        finally:
            store.close()

    def test_quarantine_ledger_persists_per_version(self) -> None:
        store = AtelierStoreService(":memory:")
        try:
            store.ensure_default_version("v1.0.0")
            rec = QuarantineRecord("shard-01", "batch-99", "v1.0.0", "ink_bleed", 4.2, 0.35, 1760001000)
            store.record_quarantine(rec)
            rows = store.list_quarantines("v1.0.0")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].shard_id, "shard-01")
            self.assertEqual(len(store.list_quarantines("v2.0.0")), 0)
        finally:
            store.close()

    def test_retraction_ledger_is_idempotent(self) -> None:
        store = AtelierStoreService(":memory:")
        try:
            store.ensure_default_version("v1.0.0")
            r1 = store.record_retraction("ret-77", "b-1", "v1.0.0", "k-1", -0.15)
            r2 = store.record_retraction("ret-77", "b-1", "v1.0.0", "k-1", -0.15)
            self.assertFalse(r1.already_applied)
            self.assertTrue(r2.already_applied)
            self.assertEqual(len(store.list_retractions("v1.0.0")), 1)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()

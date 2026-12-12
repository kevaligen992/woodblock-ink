import unittest

from woodblock_ink.block_batcher.contracts import BrayerImpressionSample, EditionWindowSpec
from woodblock_ink.print_verify.service import PrintVerifyService


class TestPrintVerify(unittest.TestCase):
    def setUp(self) -> None:
        self.verifier = PrintVerifyService()

    def tearDown(self) -> None:
        self.verifier.store.close()

    def test_five_mode_equivalence_replay_is_exact(self) -> None:
        result = self.verifier.run_five_mode_equivalence_replay()
        self.assertTrue(result.all_folds_identical)
        self.assertTrue(result.all_weights_identical)
        self.assertEqual(result.max_weight_delta, 0.0)
        self.assertEqual(len(result.mode_digests), 5)

    def test_version_swap_dirty_batch_isolation_verified(self) -> None:
        result = self.verifier.run_five_mode_equivalence_replay()
        self.assertTrue(result.version_swap_isolated)
        self.assertTrue(result.stale_batch_rejected)
        self.assertGreater(result.purged_dirty_samples, 0)

    def test_pipeline_reconcile_conservation_with_sentinel_and_window(self) -> None:
        stream = self.verifier.batcher.generate_atelier_stream(12, edition_run="ED-CONS", base_ts=1000)
        # Add 1 late sample, 1 future sample, and 1 sentinel sample.
        stream.append(
            BrayerImpressionSample("ED-CONS", "S1", "P1", "B1", 901, 900, 14.0, 11.5, 45.0, 90.0, 410.0, 0.7)
        )
        stream.append(
            BrayerImpressionSample("ED-CONS", "S1", "P1", "B1", 902, 5000, 14.0, 11.5, 45.0, 90.0, 410.0, 0.7)
        )
        stream.append(
            BrayerImpressionSample("ED-CONS", "S1", "P1", "B1", 903, 1050, -999.0, 11.5, 45.0, 90.0, 410.0, 0.7)
        )
        window = EditionWindowSpec("ED-CONS", start_ts=1000, end_ts=2000)
        summary = self.verifier.run_ranking_pipeline(
            samples=stream,
            edition_run="ED-CONS",
            batch_size=5,
            num_shards=2,
            pad_to_width=True,
            window=window,
        )
        self.assertTrue(summary.reconcile.conservation_ok)
        self.assertEqual(summary.reconcile.late_count, 1)
        self.assertEqual(summary.reconcile.future_count, 1)
        self.assertEqual(summary.reconcile.sentinel_count, 1)
        self.assertEqual(summary.reconcile.valid_count, 12)

    def test_pipeline_quarantines_extreme_bleed_batch(self) -> None:
        bleed = [
            BrayerImpressionSample("ED-QB", "S2", "P4", "B3", i, 100 + i, 15.0, 12.0, 45.0, 90.0, 410.0, 0.02)
            for i in range(4)
        ]
        summary = self.verifier.run_ranking_pipeline(
            samples=bleed,
            edition_run="ED-QB",
            batch_size=4,
            num_shards=1,
            pad_to_width=False,
        )
        self.assertEqual(summary.quarantined_shards, 1)
        self.assertEqual(summary.valid_samples_applied, 0)
        self.assertEqual(summary.active_revision, 0)

    def test_linear_benchmark_reports_throughput_and_memory(self) -> None:
        bench = self.verifier.run_linear_benchmark(items=256, batch_size=32)
        self.assertEqual(bench.items, 256)
        self.assertGreater(bench.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(bench.p95_batch_ms, 0.0)
        self.assertGreater(bench.peak_memory_kb, 0.0)
        self.assertTrue(bench.linear_scaling_ok)

    def test_top_ranked_brayers_sorted_descending(self) -> None:
        stream = self.verifier.batcher.generate_atelier_stream(16, edition_run="ED-RANK")
        summary = self.verifier.run_ranking_pipeline(stream, edition_run="ED-RANK", batch_size=8, num_shards=2)
        preds = [item["predicted_transfer"] for item in summary.top_ranked_brayers]
        self.assertEqual(preds, sorted(preds, reverse=True))
        self.assertEqual(len(summary.reconcile.reconcile_sha256), 64)


if __name__ == "__main__":
    unittest.main()

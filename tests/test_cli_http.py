import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.request import Request, urlopen

from woodblock_ink.cli import main as cli_main
from woodblock_ink.http_api import AtelierHttpApp, create_http_server


class TestCliAndHttp(unittest.TestCase):
    def test_cli_demo_outputs_valid_json_diagnostics(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["demo"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "demo")
        self.assertEqual(payload["active_version"], "v1.0.0")
        self.assertGreaterEqual(payload["quarantine_count"], 1)
        self.assertEqual(payload["sentinel_excluded_count"], 1)
        self.assertTrue(payload["conservation_ok"])

    def test_cli_bench_outputs_linear_metrics(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["bench", "--items", "200", "--batch-size", "32"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "bench")
        self.assertEqual(payload["items"], 200)
        self.assertGreater(payload["throughput_items_per_sec"], 0.0)
        self.assertGreater(payload["peak_memory_kb"], 0.0)

    def test_cli_fault_replay_confirms_five_mode_equivalence(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["fault-replay"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "fault-replay")
        self.assertTrue(payload["all_folds_identical"])
        self.assertTrue(payload["all_weights_identical"])
        self.assertTrue(payload["version_swap_isolated"])
        self.assertTrue(payload["stale_batch_rejected"])

    def test_http_direct_dispatch_business_endpoints(self) -> None:
        app = AtelierHttpApp(db_path=":memory:")
        try:
            code, routes = app.dispatch("GET", "/routes")
            self.assertEqual(code, 200)
            self.assertGreaterEqual(len(routes["routes"]), 6)

            code, ranked = app.dispatch(
                "POST",
                "/api/brayers/rank-batches",
                json.dumps({"edition_run": "ED-HTTP", "sample_count": 12, "batch_size": 4}).encode("utf-8"),
            )
            self.assertEqual(code, 200)
            self.assertTrue(ranked["reconcile"]["conservation_ok"])

            code, ckpts = app.dispatch("GET", "/api/brayers/checkpoints")
            self.assertEqual(code, 200)
            self.assertEqual(ckpts["active_rule_version"], "v1.0.0")
            self.assertEqual(ckpts["checkpoints"][0]["revision"], 1)

            app.store.register_rule_version("v2.0.0", activate=True)
            code, rb = app.dispatch(
                "POST",
                "/api/brayers/versions/rollback",
                json.dumps({"target_version": "v1.0.0"}).encode("utf-8"),
            )
            self.assertEqual(code, 200)
            self.assertEqual(rb["active_version"], "v1.0.0")

            code, rec = app.dispatch(
                "POST",
                "/api/brayers/reconcile",
                json.dumps({"edition_run": "ED-HTTP-REC", "sample_count": 16}).encode("utf-8"),
            )
            self.assertEqual(code, 200)
            self.assertTrue(rec["all_folds_identical"])
        finally:
            app.close()

    def test_http_dispatch_error_statuses(self) -> None:
        app = AtelierHttpApp(db_path=":memory:")
        try:
            code, _ = app.dispatch("GET", "/nonexistent")
            self.assertEqual(code, 404)
            code, _ = app.dispatch("POST", "/api/brayers/versions/rollback", b"{}")
            self.assertEqual(code, 400)
            code, _ = app.dispatch(
                "POST",
                "/api/brayers/versions/rollback",
                json.dumps({"target_version": "v9.9.9"}).encode("utf-8"),
            )
            self.assertEqual(code, 404)
        finally:
            app.close()

    def test_real_port_http_server_smoke(self) -> None:
        server, app = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["active_rule_version"], "v1.0.0")

            req = Request(
                f"http://127.0.0.1:{port}/api/brayers/reconcile",
                data=json.dumps({"sample_count": 12}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(body["all_folds_identical"])
        finally:
            server.shutdown()
            server.server_close()
            app.close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()

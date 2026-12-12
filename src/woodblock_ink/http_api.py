from __future__ import annotations

from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

from woodblock_ink.atelier_store.contracts import OptimisticLockError, RuleVersionNotFoundError
from woodblock_ink.atelier_store.service import AtelierStoreService
from woodblock_ink.press_updater.contracts import StaleVersionError
from woodblock_ink.print_verify.service import PrintVerifyService

REGISTERED_ROUTES = (
    {"method": "GET", "path": "/healthz", "summary": "Atelier engine health and active rule version"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP API routes"},
    {"method": "POST", "path": "/api/brayers/rank-batches", "summary": "Score and commit pearwood brayer microbatches"},
    {"method": "GET", "path": "/api/brayers/checkpoints", "summary": "Inspect rule version checkpoints and quarantines"},
    {"method": "POST", "path": "/api/brayers/versions/rollback", "summary": "Roll back active rule version and purge dirty buffer"},
    {"method": "POST", "path": "/api/brayers/reconcile", "summary": "Run conservation audit and 5-mode equivalence replay"},
)


class AtelierHttpApp:
    """Stateless-interface JSON router backed by PrintVerifyService and SQLite WAL store."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.store = AtelierStoreService(db_path=db_path)
        self.store.ensure_default_version("v1.0.0")
        self.verifier = PrintVerifyService(store=self.store)

    def close(self) -> None:
        self.store.close()

    def _parse_json_body(self, body_bytes: bytes) -> Dict[str, Any]:
        if not body_bytes:
            return {}
        parsed = json.loads(body_bytes.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON request payload must be an object")
        return parsed

    def dispatch(self, method: str, raw_path: str, body_bytes: bytes = b"") -> Tuple[int, Dict[str, Any]]:
        """Dispatch an HTTP method/path/body tuple and return (status_code, json_dict)."""
        path = urlparse(raw_path).path
        verb = method.upper()
        try:
            if verb == "GET" and path == "/healthz":
                active = self.store.get_active_version()
                return 200, {
                    "status": "ok",
                    "active_rule_version": active.rule_version,
                    "journal_mode": self.store.journal_mode(),
                }

            if verb == "GET" and path == "/routes":
                return 200, {"routes": list(REGISTERED_ROUTES)}

            if verb == "GET" and path == "/api/brayers/checkpoints":
                active = self.store.get_active_version()
                checkpoints = [c.to_dict() for c in self.store.list_checkpoints()]
                quarantines = [asdict(q) for q in self.store.list_quarantines()]
                return 200, {
                    "active_rule_version": active.rule_version,
                    "checkpoints": checkpoints,
                    "quarantine_count": len(quarantines),
                    "quarantines": quarantines,
                }

            if verb == "POST" and path == "/api/brayers/rank-batches":
                payload = self._parse_json_body(body_bytes)
                edition_run = str(payload.get("edition_run", "ED-2026-04"))
                batch_size = int(payload.get("batch_size", 8))
                num_shards = int(payload.get("num_shards", 2))
                pad_to_width = bool(payload.get("pad_to_width", True))
                raw_samples = payload.get("samples")
                if raw_samples is None:
                    count = int(payload.get("sample_count", 16))
                    samples = self.verifier.batcher.generate_atelier_stream(count, edition_run=edition_run)
                else:
                    if not isinstance(raw_samples, list):
                        raise ValueError("samples must be a JSON array")
                    samples = self.verifier.batcher.parse_payload_samples(raw_samples, default_edition=edition_run)

                summary = self.verifier.run_ranking_pipeline(
                    samples=samples,
                    edition_run=edition_run,
                    batch_size=batch_size,
                    num_shards=num_shards,
                    pad_to_width=pad_to_width,
                    batch_prefix=str(payload.get("batch_prefix", "api")),
                )
                return 200, asdict(summary)

            if verb == "POST" and path == "/api/brayers/versions/rollback":
                payload = self._parse_json_body(body_bytes)
                target = payload.get("target_version")
                if not target or not isinstance(target, str):
                    raise ValueError("target_version string is required")
                report = self.verifier.guard.safe_rollback_version(target)
                return 200, asdict(report)

            if verb == "POST" and path == "/api/brayers/reconcile":
                payload = self._parse_json_body(body_bytes)
                edition_run = str(payload.get("edition_run", "ED-RECONCILE"))
                sample_count = int(payload.get("sample_count", 24))
                samples = self.verifier.batcher.generate_atelier_stream(sample_count, edition_run=edition_run)
                replay = self.verifier.run_five_mode_equivalence_replay(samples=samples, edition_run=edition_run)
                return 200, asdict(replay)

            return 404, {"error": "route_not_found", "path": path}
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            if isinstance(exc, RuleVersionNotFoundError):
                return 404, {"error": "rule_version_not_found", "detail": str(exc)}
            return 400, {"error": "invalid_request", "detail": str(exc)}
        except (OptimisticLockError, StaleVersionError) as exc:
            return 409, {"error": "state_conflict", "detail": str(exc)}


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 18619,
    db_path: Optional[str] = None,
) -> Tuple[ThreadingHTTPServer, AtelierHttpApp]:
    """Create a ThreadingHTTPServer bound to the given host/port (port 0 for ephemeral)."""
    resolved_db = db_path if db_path is not None else os.environ.get("WOODBLOCK_DB_PATH", ":memory:")
    app = AtelierHttpApp(db_path=resolved_db)

    class _Handler(BaseHTTPRequestHandler):
        def _handle(self) -> None:
            content_length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(content_length) if content_length > 0 else b""
            status, data = app.dispatch(self.command, self.path, body)
            encoded = json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            self._handle()

        def do_POST(self) -> None:
            self._handle()

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), _Handler)
    return server, app

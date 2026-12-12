from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Optional

SCHEMA_TABLES = (
    "CREATE TABLE IF NOT EXISTS rule_versions ("
    "rule_version TEXT PRIMARY KEY, status TEXT NOT NULL, base_lr REAL NOT NULL, "
    "grad_clip_norm REAL NOT NULL, humidity_decay REAL NOT NULL, created_at INTEGER NOT NULL, "
    "notes TEXT NOT NULL DEFAULT '');",
    "CREATE TABLE IF NOT EXISTS ranker_checkpoints ("
    "rule_version TEXT PRIMARY KEY, revision INTEGER NOT NULL, weights_json TEXT NOT NULL, "
    "bias REAL NOT NULL, total_valid_samples INTEGER NOT NULL, mean_transfer_score REAL NOT NULL, "
    "updated_at INTEGER NOT NULL, digest_sha256 TEXT NOT NULL, "
    "FOREIGN KEY (rule_version) REFERENCES rule_versions(rule_version));",
    "CREATE TABLE IF NOT EXISTS batch_commits ("
    "batch_id TEXT NOT NULL, rule_version TEXT NOT NULL, edition_run TEXT NOT NULL, "
    "valid_count INTEGER NOT NULL, padded_count INTEGER NOT NULL, batch_digest TEXT NOT NULL, "
    "committed_at INTEGER NOT NULL, PRIMARY KEY (batch_id, rule_version));",
    "CREATE TABLE IF NOT EXISTS quarantined_shards ("
    "shard_id TEXT NOT NULL, batch_id TEXT NOT NULL, rule_version TEXT NOT NULL, "
    "reason TEXT NOT NULL, bleed_score REAL NOT NULL, mean_drift REAL NOT NULL, "
    "quarantined_at INTEGER NOT NULL, PRIMARY KEY (shard_id, rule_version));",
    "CREATE TABLE IF NOT EXISTS late_retractions ("
    "retraction_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL, rule_version TEXT NOT NULL, "
    "sample_key TEXT NOT NULL, score_delta REAL NOT NULL, retracted_at INTEGER NOT NULL, "
    "metadata_json TEXT NOT NULL DEFAULT '{}');",
)


class AtelierWalDatabase:
    """SQLite WAL connection wrapper supporting both file-backed and :memory: ledgers."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.execute("PRAGMA synchronous = NORMAL;")
        self._conn.execute("PRAGMA busy_timeout = 5000;")
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL;")
        with self._conn:
            self._conn.executescript("\n".join(SCHEMA_TABLES))

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else "unknown"

    def fetch_one(self, query: str, params: tuple = ()) -> Optional[sqlite3.Row]:
        return self._conn.execute(query, params).fetchone()

    def fetch_all(self, query: str, params: tuple = ()) -> list[sqlite3.Row]:
        return list(self._conn.execute(query, params).fetchall())

    def execute_in_tx(self, query: str, params: tuple = ()) -> int:
        with self._conn:
            return self._conn.execute(query, params).rowcount

    def serialize_weights(self, weights: tuple[float, ...]) -> str:
        return json.dumps([float(val) for val in weights], separators=(",", ":"))

    def deserialize_weights(self, raw: str) -> tuple[float, ...]:
        return tuple(float(val) for val in json.loads(raw))

    def close(self) -> None:
        self._conn.close()

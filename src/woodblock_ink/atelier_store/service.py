from __future__ import annotations

import json
import sqlite3
import time
from typing import Optional

from .atelier_wal import AtelierWalDatabase
from .contracts import (
    BatchCommitEntry,
    OptimisticLockError,
    QuarantineRecord,
    RankerCheckpoint,
    RetractionEntry,
    RuleVersionNotFoundError,
    RuleVersionRecord,
)

DEFAULT_WEIGHTS = (0.32, -0.18, 0.24, 0.14, 0.16)


class AtelierStoreService:
    """SQLite WAL state ledger for rule versions, checkpoints, idempotency, and quarantines."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db = AtelierWalDatabase(db_path=db_path)

    def close(self) -> None:
        self._db.close()

    def journal_mode(self) -> str:
        return self._db.journal_mode()

    def _row_to_rule(self, row: sqlite3.Row) -> RuleVersionRecord:
        return RuleVersionRecord(
            row["rule_version"], row["status"], float(row["base_lr"]),
            float(row["grad_clip_norm"]), float(row["humidity_decay"]),
            int(row["created_at"]), row["notes"],
        )

    def _row_to_ckpt(self, row: sqlite3.Row) -> RankerCheckpoint:
        return RankerCheckpoint(
            row["rule_version"], int(row["revision"]),
            self._db.deserialize_weights(row["weights_json"]), float(row["bias"]),
            int(row["total_valid_samples"]), float(row["mean_transfer_score"]),
            int(row["updated_at"]), row["digest_sha256"],
        )

    def ensure_default_version(
        self, rule_version: str = "v1.0.0", base_lr: float = 0.08,
        grad_clip_norm: float = 1.5, humidity_decay: float = 0.04,
    ) -> RuleVersionRecord:
        existing = self.get_rule_version(rule_version)
        if existing is not None:
            return existing
        return self.register_rule_version(
            rule_version, base_lr, grad_clip_norm, humidity_decay,
            DEFAULT_WEIGHTS, 0.50, True, "initial pearwood atelier rule baseline",
        )

    def register_rule_version(
        self, rule_version: str, base_lr: float = 0.08, grad_clip_norm: float = 1.5,
        humidity_decay: float = 0.04, initial_weights: tuple[float, ...] = DEFAULT_WEIGHTS,
        initial_bias: float = 0.50, activate: bool = True, notes: str = "",
        now_ts: Optional[int] = None,
    ) -> RuleVersionRecord:
        ts = int(time.time()) if now_ts is None else int(now_ts)
        status = "active" if activate else "superseded"
        ckpt = RankerCheckpoint(
            rule_version, 0, tuple(float(v) for v in initial_weights),
            float(initial_bias), 0, 0.50, ts,
        )
        digest = ckpt.compute_digest()
        with self._db.connection:
            if activate:
                self._db.connection.execute(
                    "UPDATE rule_versions SET status = 'superseded' WHERE status = 'active';"
                )
            self._db.connection.execute(
                "INSERT INTO rule_versions VALUES (?, ?, ?, ?, ?, ?, ?);",
                (rule_version, status, float(base_lr), float(grad_clip_norm), float(humidity_decay), ts, notes),
            )
            self._db.connection.execute(
                "INSERT INTO ranker_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
                (rule_version, 0, self._db.serialize_weights(ckpt.weights), ckpt.bias, 0, ckpt.mean_transfer_score, ts, digest),
            )
        return RuleVersionRecord(rule_version, status, float(base_lr), float(grad_clip_norm), float(humidity_decay), ts, notes)

    def get_rule_version(self, rule_version: str) -> Optional[RuleVersionRecord]:
        row = self._db.fetch_one("SELECT * FROM rule_versions WHERE rule_version = ?;", (rule_version,))
        return None if row is None else self._row_to_rule(row)

    def get_active_version(self) -> RuleVersionRecord:
        row = self._db.fetch_one("SELECT * FROM rule_versions WHERE status = 'active' LIMIT 1;")
        return self.ensure_default_version() if row is None else self._row_to_rule(row)

    def rollback_to_version(self, target_version: str) -> RuleVersionRecord:
        if self.get_rule_version(target_version) is None:
            raise RuleVersionNotFoundError(f"Unknown rule version: {target_version}")
        with self._db.connection:
            self._db.connection.execute(
                "UPDATE rule_versions SET status = 'rolled_back' WHERE status = 'active' AND rule_version != ?;",
                (target_version,),
            )
            self._db.connection.execute(
                "UPDATE rule_versions SET status = 'active' WHERE rule_version = ?;",
                (target_version,),
            )
        return self.get_active_version()

    def get_checkpoint(self, rule_version: Optional[str] = None) -> RankerCheckpoint:
        version = rule_version or self.get_active_version().rule_version
        row = self._db.fetch_one("SELECT * FROM ranker_checkpoints WHERE rule_version = ?;", (version,))
        if row is None:
            raise RuleVersionNotFoundError(f"Checkpoint missing for version: {version}")
        return self._row_to_ckpt(row)

    def list_checkpoints(self) -> list[RankerCheckpoint]:
        rows = self._db.fetch_all("SELECT * FROM ranker_checkpoints ORDER BY rule_version ASC;")
        return [self._row_to_ckpt(r) for r in rows]

    def commit_checkpoint_cas(
        self, rule_version: str, expected_revision: int, new_weights: tuple[float, ...],
        new_bias: float, added_valid_samples: int, new_mean_transfer_score: float,
        now_ts: Optional[int] = None,
    ) -> RankerCheckpoint:
        ts = int(time.time()) if now_ts is None else int(now_ts)
        current = self.get_checkpoint(rule_version)
        next_rev = expected_revision + 1
        total_valid = current.total_valid_samples + int(added_valid_samples)
        candidate = RankerCheckpoint(
            rule_version, next_rev, tuple(float(v) for v in new_weights),
            float(new_bias), total_valid, float(new_mean_transfer_score), ts,
        )
        digest = candidate.compute_digest()
        updated_rows = self._db.execute_in_tx(
            "UPDATE ranker_checkpoints SET revision=?, weights_json=?, bias=?, total_valid_samples=?, "
            "mean_transfer_score=?, updated_at=?, digest_sha256=? WHERE rule_version=? AND revision=?;",
            (next_rev, self._db.serialize_weights(candidate.weights), candidate.bias, total_valid,
             candidate.mean_transfer_score, ts, digest, rule_version, expected_revision),
        )
        if updated_rows == 0:
            latest = self.get_checkpoint(rule_version)
            raise OptimisticLockError(
                f"Stale checkpoint revision for {rule_version}: expected {expected_revision}, actual {latest.revision}"
            )
        return self.get_checkpoint(rule_version)

    def record_batch_commit(
        self, batch_id: str, rule_version: str, edition_run: str,
        valid_count: int, padded_count: int, batch_digest: str, now_ts: Optional[int] = None,
    ) -> BatchCommitEntry:
        ts = int(time.time()) if now_ts is None else int(now_ts)
        try:
            with self._db.connection:
                self._db.connection.execute(
                    "INSERT INTO batch_commits VALUES (?, ?, ?, ?, ?, ?, ?);",
                    (batch_id, rule_version, edition_run, int(valid_count), int(padded_count), batch_digest, ts),
                )
            return BatchCommitEntry(batch_id, rule_version, edition_run, int(valid_count), int(padded_count), batch_digest, ts, False)
        except sqlite3.IntegrityError:
            row = self._db.fetch_one("SELECT * FROM batch_commits WHERE batch_id=? AND rule_version=?;", (batch_id, rule_version))
            assert row is not None
            return BatchCommitEntry(row["batch_id"], row["rule_version"], row["edition_run"], int(row["valid_count"]), int(row["padded_count"]), row["batch_digest"], int(row["committed_at"]), True)

    def has_batch_commit(self, batch_id: str, rule_version: str) -> bool:
        return self._db.fetch_one("SELECT 1 FROM batch_commits WHERE batch_id=? AND rule_version=?;", (batch_id, rule_version)) is not None

    def record_quarantine(self, record: QuarantineRecord) -> QuarantineRecord:
        with self._db.connection:
            self._db.connection.execute(
                "INSERT OR REPLACE INTO quarantined_shards VALUES (?, ?, ?, ?, ?, ?, ?);",
                (record.shard_id, record.batch_id, record.rule_version, record.reason,
                 float(record.bleed_score), float(record.mean_drift), int(record.quarantined_at)),
            )
        return record

    def list_quarantines(self, rule_version: Optional[str] = None) -> list[QuarantineRecord]:
        sql = "SELECT * FROM quarantined_shards ORDER BY quarantined_at ASC;" if rule_version is None else "SELECT * FROM quarantined_shards WHERE rule_version=? ORDER BY quarantined_at ASC;"
        rows = self._db.fetch_all(sql, () if rule_version is None else (rule_version,))
        return [QuarantineRecord(r["shard_id"], r["batch_id"], r["rule_version"], r["reason"], float(r["bleed_score"]), float(r["mean_drift"]), int(r["quarantined_at"])) for r in rows]

    def record_retraction(
        self, retraction_id: str, batch_id: str, rule_version: str, sample_key: str,
        score_delta: float, metadata: Optional[dict] = None, now_ts: Optional[int] = None,
    ) -> RetractionEntry:
        ts = int(time.time()) if now_ts is None else int(now_ts)
        meta_json = json.dumps(metadata or {}, sort_keys=True, separators=(",", ":"))
        try:
            with self._db.connection:
                self._db.connection.execute(
                    "INSERT INTO late_retractions VALUES (?, ?, ?, ?, ?, ?, ?);",
                    (retraction_id, batch_id, rule_version, sample_key, float(score_delta), ts, meta_json),
                )
            return RetractionEntry(retraction_id, batch_id, rule_version, sample_key, float(score_delta), ts, False, metadata or {})
        except sqlite3.IntegrityError:
            row = self._db.fetch_one("SELECT * FROM late_retractions WHERE retraction_id=?;", (retraction_id,))
            assert row is not None
            return RetractionEntry(row["retraction_id"], row["batch_id"], row["rule_version"], row["sample_key"], float(row["score_delta"]), int(row["retracted_at"]), True, json.loads(row["metadata_json"]))

    def list_retractions(self, rule_version: Optional[str] = None) -> list[RetractionEntry]:
        sql = "SELECT * FROM late_retractions ORDER BY retracted_at ASC;" if rule_version is None else "SELECT * FROM late_retractions WHERE rule_version=? ORDER BY retracted_at ASC;"
        rows = self._db.fetch_all(sql, () if rule_version is None else (rule_version,))
        return [RetractionEntry(r["retraction_id"], r["batch_id"], r["rule_version"], r["sample_key"], float(r["score_delta"]), int(r["retracted_at"]), False, json.loads(r["metadata_json"])) for r in rows]

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from typing import Tuple


class OptimisticLockError(RuntimeError):
    """Raised when a checkpoint CAS update encounters a stale revision."""


class RuleVersionNotFoundError(KeyError):
    """Raised when a referenced printmaking ranking rule version does not exist."""


@dataclass(frozen=True)
class RuleVersionRecord:
    """Immutable metadata for a brayer-ranking rule version."""

    rule_version: str
    status: str
    base_lr: float
    grad_clip_norm: float
    humidity_decay: float
    created_at: int
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class RankerCheckpoint:
    """Versioned pearwood brayer ranking weights with optimistic-lock revision."""

    rule_version: str
    revision: int
    weights: Tuple[float, ...]
    bias: float
    total_valid_samples: int
    mean_transfer_score: float
    updated_at: int
    digest_sha256: str = ""

    def compute_digest(self) -> str:
        payload = {
            "rule_version": self.rule_version,
            "revision": self.revision,
            "weights": [round(val, 10) for val in self.weights],
            "bias": round(self.bias, 10),
            "total_valid_samples": self.total_valid_samples,
            "mean_transfer_score": round(self.mean_transfer_score, 10),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def to_dict(self) -> dict:
        data = asdict(self)
        data["weights"] = list(self.weights)
        data["digest_sha256"] = self.digest_sha256 or self.compute_digest()
        return data


@dataclass(frozen=True)
class BatchCommitEntry:
    """Idempotent ledger entry recording a committed microbatch or logical batch."""

    batch_id: str
    rule_version: str
    edition_run: str
    valid_count: int
    padded_count: int
    batch_digest: str
    committed_at: int
    is_replay: bool = False


@dataclass(frozen=True)
class QuarantineRecord:
    """Ledger entry for an ink-bleed or high-drift shard isolated from training."""

    shard_id: str
    batch_id: str
    rule_version: str
    reason: str
    bleed_score: float
    mean_drift: float
    quarantined_at: int


@dataclass(frozen=True)
class RetractionEntry:
    """Idempotent ledger entry for a late-arriving proof-sheet review retraction."""

    retraction_id: str
    batch_id: str
    rule_version: str
    sample_key: str
    score_delta: float
    retracted_at: int
    already_applied: bool = False
    metadata: dict = field(default_factory=dict)

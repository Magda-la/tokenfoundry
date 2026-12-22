"""Reviewed strategy reuse with held-out gain gating and immediate rollback.

Retains only versioned Core method descriptors and bounded scalar parameters.
Never stores customer inputs, prompts, raw observations, credentials or arbitrary code.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from local_agent import unique
from tf_action_gate import FORBIDDEN_PRINCIPALS, PRINCIPAL_RE
from tf_eval import EvalComparison, EvalSummary, compare_evaluations

STRATEGY_ID_RE = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")
VALID_FAMILIES = frozenset({"forecast_candidates"})
APPROVED_FORECAST_METHODS = frozenset(
    {
        "persistence",
        "linear_trend",
        "damped_trend",
        "drift",
        "moving_average_3",
        "median_last_3",
    }
)
ALLOWED_PARAM_KEYS = frozenset({"damping", "min_train_origins"})
FORBIDDEN_DESC_SNIPPETS = ("http://", "https://", "sk-", "bearer ", "select ", "import ")


class StrategyGateError(ValueError):
    """Raised when a strategy lacks human review, held-out gain, or valid rollback state."""


def _validate_operator(principal: Any, field: str) -> str:
    if type(principal) is not str or not PRINCIPAL_RE.fullmatch(principal):
        raise ValueError(f"{field} must be a valid operator identifier")
    if principal.lower() in FORBIDDEN_PRINCIPALS:
        raise ValueError(f"Model/agent principal cannot perform {field}: {principal}")
    return principal


def _validate_description(desc: Any) -> str:
    if type(desc) is not str:
        raise ValueError("description must be a string")
    s = desc.strip()
    if not 1 <= len(s) <= 200:
        raise ValueError("description must be 1 to 200 characters")
    if any(ord(ch) < 32 and ch not in "\n\r\t" for ch in desc):
        raise ValueError("description contains control characters")
    low = s.lower()
    if any(bad in low for bad in FORBIDDEN_DESC_SNIPPETS):
        raise ValueError("description contains forbidden operational/data snippet")
    return s


def _validate_parameters(params: Any) -> tuple[tuple[str, Any], ...]:
    if params is None:
        return ()
    if not isinstance(params, Mapping):
        raise TypeError("parameters must be a mapping")
    unknown = set(params) - ALLOWED_PARAM_KEYS
    if unknown:
        raise ValueError(
            "Unsupported or customer-data strategy parameter(s): "
            + ", ".join(sorted(str(k) for k in unknown))
        )
    normalized: list[tuple[str, Any]] = []
    if "damping" in params:
        raw_d = params["damping"]
        if type(raw_d) is not str:
            raise ValueError("damping parameter must be a decimal string in (0, 1)")
        try:
            d = Decimal(raw_d.strip())
        except InvalidOperation:
            raise ValueError("damping parameter must be a valid decimal") from None
        if not d.is_finite() or not (Decimal("0.05") <= d <= Decimal("0.99")):
            raise ValueError("damping parameter must be between 0.05 and 0.99")
        normalized.append(("damping", format(d.normalize(), "f")))
    if "min_train_origins" in params:
        m = params["min_train_origins"]
        if type(m) is not int or not 4 <= m <= 12:
            raise ValueError("min_train_origins must be an integer between 4 and 12")
        normalized.append(("min_train_origins", m))
    normalized.sort(key=lambda item: item[0])
    return tuple(normalized)


@dataclass(frozen=True)
class StrategySpec:
    strategy_id: str
    version: str
    family: str
    candidates: tuple[str, ...]
    parameters: Mapping[str, Any]
    description: str

    def __post_init__(self) -> None:
        if type(self.strategy_id) is not str or not STRATEGY_ID_RE.fullmatch(self.strategy_id):
            raise ValueError(f"Invalid strategy_id: {self.strategy_id!r}")
        if type(self.version) is not str or not VERSION_RE.fullmatch(self.version):
            raise ValueError(f"Invalid version: {self.version!r}")
        if self.family not in VALID_FAMILIES:
            raise ValueError(f"Unsupported strategy family: {self.family!r}")
        if (
            not isinstance(self.candidates, tuple)
            or not 1 <= len(self.candidates) <= len(APPROVED_FORECAST_METHODS)
            or any(type(c) is not str or c not in APPROVED_FORECAST_METHODS for c in self.candidates)
            or len(set(self.candidates)) != len(self.candidates)
        ):
            raise ValueError("candidates must be a tuple of unique approved Core method IDs")
        if self.candidates[0] != "persistence":
            raise ValueError("candidates must include 'persistence' first as mandatory baseline")
        norm_params = _validate_parameters(self.parameters)
        clean_desc = _validate_description(self.description)
        object.__setattr__(self, "parameters", dict(norm_params))
        object.__setattr__(self, "description", clean_desc)

    @property
    def parameter_items(self) -> tuple[tuple[str, Any], ...]:
        return tuple(sorted(self.parameters.items()))

    @property
    def ref(self) -> str:
        return f"{self.strategy_id}@{self.version}"

    @property
    def spec_json(self) -> str:
        return json.dumps(
            {
                "strategy_id": self.strategy_id,
                "version": self.version,
                "family": self.family,
                "candidates": list(self.candidates),
                "parameters": dict(self.parameter_items),
                "description": self.description,
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    @property
    def spec_sha256(self) -> str:
        return hashlib.sha256(self.spec_json.encode("utf-8")).hexdigest()

    @classmethod
    def from_json(cls, raw: str) -> StrategySpec:
        doc = json.loads(raw, object_pairs_hook=unique)
        allowed = {"strategy_id", "version", "family", "candidates", "parameters", "description"}
        if type(doc) is not dict or set(doc) != allowed:
            raise ValueError("Invalid stored StrategySpec JSON")
        return cls(
            strategy_id=doc["strategy_id"],
            version=doc["version"],
            family=doc["family"],
            candidates=tuple(doc["candidates"]),
            parameters=doc["parameters"],
            description=doc["description"],
        )


DEFAULT_STRATEGY = StrategySpec(
    strategy_id="forecast_baseline",
    version="1.0.0",
    family="forecast_candidates",
    candidates=("persistence", "linear_trend"),
    parameters={"min_train_origins": 4},
    description="Built-in rolling-origin baseline comparing persistence and linear trend.",
)


@dataclass(frozen=True)
class PromotionResult:
    previous: StrategySpec
    active: StrategySpec
    comparison: EvalComparison
    promoted_by: str


@dataclass(frozen=True)
class RollbackResult:
    previous: StrategySpec
    active: StrategySpec
    rolled_back_by: str
    reason: str


class StrategyRegistry:
    """Durable SQLite registry enforcing review, held-out gains and immediate rollback."""

    def __init__(self, db_path: str) -> None:
        if type(db_path) is not str or not db_path.strip() or db_path == ":memory:":
            raise ValueError("db_path must be a durable SQLite file path, never ':memory:'")
        self._path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path, timeout=10.0)

    def _init_db(self) -> None:
        # Fast read-only probe so concurrent readers (e.g. adaptive.py) avoid write locks.
        try:
            with closing(self._connect()) as db:
                has_anchor = db.execute(
                    "SELECT 1 FROM strategies WHERE strategy_id=? AND version=?",
                    (DEFAULT_STRATEGY.strategy_id, DEFAULT_STRATEGY.version),
                ).fetchone()
                has_active = db.execute(
                    "SELECT 1 FROM active_strategies WHERE family=?",
                    (DEFAULT_STRATEGY.family,),
                ).fetchone()
            if has_anchor is not None and has_active is not None:
                return
        except sqlite3.OperationalError:
            pass

        with closing(self._connect()) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS strategies("
                "strategy_id TEXT NOT NULL, version TEXT NOT NULL, family TEXT NOT NULL, "
                "spec_json TEXT NOT NULL, spec_sha256 TEXT NOT NULL, status TEXT NOT NULL, "
                "created_at INTEGER NOT NULL, PRIMARY KEY(strategy_id, version))"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS strategy_reviews("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, strategy_id TEXT NOT NULL, version TEXT NOT NULL, "
                "spec_sha256 TEXT NOT NULL, reviewed_by TEXT NOT NULL, decision TEXT NOT NULL, "
                "notes TEXT NOT NULL, reviewed_at INTEGER NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS active_strategies("
                "family TEXT PRIMARY KEY, strategy_id TEXT NOT NULL, version TEXT NOT NULL, "
                "prev_strategy_id TEXT, prev_version TEXT, updated_at INTEGER NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS strategy_events("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, family TEXT NOT NULL, event TEXT NOT NULL, "
                "from_ref TEXT NOT NULL, to_ref TEXT NOT NULL, actor TEXT NOT NULL, "
                "manifest_sha256 TEXT, reason TEXT NOT NULL, created_at INTEGER NOT NULL)"
            )
            # Ensure built-in baseline is always present as an immutable anchor
            db.execute(
                "INSERT OR IGNORE INTO strategies VALUES(?,?,?,?,?,?,?)",
                (
                    DEFAULT_STRATEGY.strategy_id,
                    DEFAULT_STRATEGY.version,
                    DEFAULT_STRATEGY.family,
                    DEFAULT_STRATEGY.spec_json,
                    DEFAULT_STRATEGY.spec_sha256,
                    "active",
                    int(time.time()),
                ),
            )
            db.execute(
                "INSERT OR IGNORE INTO active_strategies VALUES(?,?,?,?,?,?)",
                (
                    DEFAULT_STRATEGY.family,
                    DEFAULT_STRATEGY.strategy_id,
                    DEFAULT_STRATEGY.version,
                    None,
                    None,
                    int(time.time()),
                ),
            )

    def register(self, spec: StrategySpec) -> str:
        if not isinstance(spec, StrategySpec):
            raise TypeError("spec must be a StrategySpec")
        with self._lock, closing(self._connect()) as db, db:
            row = db.execute(
                "SELECT spec_sha256 FROM strategies WHERE strategy_id=? AND version=?",
                (spec.strategy_id, spec.version),
            ).fetchone()
            if row is not None:
                if row[0] != spec.spec_sha256:
                    raise ValueError(
                        f"Immutable strategy version conflict for {spec.ref}"
                    )
                return spec.spec_sha256
            db.execute(
                "INSERT INTO strategies VALUES(?,?,?,?,?,?,?)",
                (
                    spec.strategy_id,
                    spec.version,
                    spec.family,
                    spec.spec_json,
                    spec.spec_sha256,
                    "draft",
                    int(time.time()),
                ),
            )
            return spec.spec_sha256

    def get(self, strategy_id: str, version: str) -> StrategySpec:
        with self._lock, closing(self._connect()) as db:
            row = db.execute(
                "SELECT spec_json FROM strategies WHERE strategy_id=? AND version=?",
                (strategy_id, version),
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown strategy: {strategy_id}@{version}")
        return StrategySpec.from_json(row[0])

    def active_strategy(self, family: str = "forecast_candidates") -> StrategySpec:
        if family not in VALID_FAMILIES:
            raise ValueError(f"Unsupported strategy family: {family!r}")
        with self._lock, closing(self._connect()) as db:
            row = db.execute(
                "SELECT s.spec_json FROM active_strategies a "
                "JOIN strategies s ON a.strategy_id = s.strategy_id AND a.version = s.version "
                "WHERE a.family=?",
                (family,),
            ).fetchone()
        if row is None:
            return DEFAULT_STRATEGY
        return StrategySpec.from_json(row[0])

    def record_review(
        self,
        strategy_id: str,
        version: str,
        *,
        reviewed_by: str,
        decision: str,
        notes: str = "",
    ) -> None:
        reviewer = _validate_operator(reviewed_by, "reviewed_by")
        if decision not in ("approved", "rejected"):
            raise ValueError("decision must be 'approved' or 'rejected'")
        clean_notes = _validate_description(notes or f"Review {decision}")
        with self._lock, closing(self._connect()) as db, db:
            row = db.execute(
                "SELECT spec_sha256 FROM strategies WHERE strategy_id=? AND version=?",
                (strategy_id, version),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown strategy: {strategy_id}@{version}")
            db.execute(
                "INSERT INTO strategy_reviews(strategy_id, version, spec_sha256, reviewed_by, decision, notes, reviewed_at) "
                "VALUES(?,?,?,?,?,?,?)",
                (strategy_id, version, row[0], reviewer, decision, clean_notes, int(time.time())),
            )
            new_status = "reviewed" if decision == "approved" else "rejected"
            db.execute(
                "UPDATE strategies SET status=? WHERE strategy_id=? AND version=?",
                (new_status, strategy_id, version),
            )

    def promote(
        self,
        strategy_id: str,
        version: str,
        *,
        baseline_eval: EvalSummary,
        candidate_eval: EvalSummary,
        promoted_by: str,
    ) -> PromotionResult:
        actor = _validate_operator(promoted_by, "promoted_by")
        comparison = compare_evaluations(baseline_eval, candidate_eval)
        if not comparison.promotable:
            raise StrategyGateError(f"Held-out promotion gate blocked: {comparison.reason}")

        with self._lock, closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT family, spec_json, spec_sha256, status FROM strategies WHERE strategy_id=? AND version=?",
                (strategy_id, version),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown strategy: {strategy_id}@{version}")
            family, spec_json, spec_sha256, status = row
            if status == "rolled_back":
                raise StrategyGateError(
                    "Rolled-back strategy requires a fresh human review before promotion"
                )
            review_row = db.execute(
                "SELECT decision, spec_sha256 FROM strategy_reviews "
                "WHERE strategy_id=? AND version=? ORDER BY id DESC LIMIT 1",
                (strategy_id, version),
            ).fetchone()
            if review_row is None or review_row[0] != "approved" or review_row[1] != spec_sha256:
                raise StrategyGateError(
                    f"Strategy {strategy_id}@{version} lacks an active approved human review"
                )

            cur_row = db.execute(
                "SELECT a.strategy_id, a.version, s.spec_json FROM active_strategies a "
                "JOIN strategies s ON a.strategy_id = s.strategy_id AND a.version = s.version "
                "WHERE a.family=?",
                (family,),
            ).fetchone()
            prev_spec = StrategySpec.from_json(cur_row[2]) if cur_row else DEFAULT_STRATEGY
            cand_spec = StrategySpec.from_json(spec_json)
            if prev_spec.ref == cand_spec.ref:
                raise StrategyGateError(f"Strategy {cand_spec.ref} is already active")

            now = int(time.time())
            db.execute(
                "UPDATE strategies SET status='superseded' WHERE strategy_id=? AND version=?",
                (prev_spec.strategy_id, prev_spec.version),
            )
            db.execute(
                "UPDATE strategies SET status='active' WHERE strategy_id=? AND version=?",
                (cand_spec.strategy_id, cand_spec.version),
            )
            db.execute(
                "INSERT OR REPLACE INTO active_strategies VALUES(?,?,?,?,?,?)",
                (
                    family,
                    cand_spec.strategy_id,
                    cand_spec.version,
                    prev_spec.strategy_id,
                    prev_spec.version,
                    now,
                ),
            )
            db.execute(
                "INSERT INTO strategy_events(family, event, from_ref, to_ref, actor, manifest_sha256, reason, created_at) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (
                    family,
                    "promote",
                    prev_spec.ref,
                    cand_spec.ref,
                    actor,
                    comparison.manifest_sha256,
                    comparison.reason,
                    now,
                ),
            )

        return PromotionResult(
            previous=prev_spec,
            active=cand_spec,
            comparison=comparison,
            promoted_by=actor,
        )

    def rollback(
        self,
        *,
        family: str = "forecast_candidates",
        rolled_back_by: str,
        target: tuple[str, str] | None = None,
        reason: str = "Operator rollback",
    ) -> RollbackResult:
        if family not in VALID_FAMILIES:
            raise ValueError(f"Unsupported strategy family: {family!r}")
        actor = _validate_operator(rolled_back_by, "rolled_back_by")
        clean_reason = _validate_description(reason)

        with self._lock, closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            cur_row = db.execute(
                "SELECT a.strategy_id, a.version, a.prev_strategy_id, a.prev_version, s.spec_json "
                "FROM active_strategies a "
                "JOIN strategies s ON a.strategy_id = s.strategy_id AND a.version = s.version "
                "WHERE a.family=?",
                (family,),
            ).fetchone()
            if cur_row is None:
                raise StrategyGateError(f"No active strategy found for family {family}")
            cur_id, cur_ver, prev_id, prev_ver, cur_json = cur_row
            cur_spec = StrategySpec.from_json(cur_json)

            if target is not None:
                tgt_id, tgt_ver = target
            elif prev_id and prev_ver:
                tgt_id, tgt_ver = prev_id, prev_ver
            else:
                tgt_id, tgt_ver = DEFAULT_STRATEGY.strategy_id, DEFAULT_STRATEGY.version

            if (tgt_id, tgt_ver) == (cur_id, cur_ver):
                raise StrategyGateError(f"Active strategy is already {cur_spec.ref}; nothing to roll back")

            tgt_row = db.execute(
                "SELECT spec_json, family, status FROM strategies WHERE strategy_id=? AND version=?",
                (tgt_id, tgt_ver),
            ).fetchone()
            if tgt_row is None or tgt_row[1] != family:
                raise KeyError(f"Rollback target not found in family {family}: {tgt_id}@{tgt_ver}")
            is_default = (tgt_id, tgt_ver) == (
                DEFAULT_STRATEGY.strategy_id,
                DEFAULT_STRATEGY.version,
            )
            if not is_default and tgt_row[2] != "superseded":
                raise StrategyGateError(
                    f"Rollback target {tgt_id}@{tgt_ver} must be the built-in baseline or a previously active strategy"
                )
            tgt_spec = StrategySpec.from_json(tgt_row[0])

            now = int(time.time())
            db.execute(
                "UPDATE strategies SET status='rolled_back' WHERE strategy_id=? AND version=?",
                (cur_spec.strategy_id, cur_spec.version),
            )
            db.execute(
                "UPDATE strategies SET status='active' WHERE strategy_id=? AND version=?",
                (tgt_spec.strategy_id, tgt_spec.version),
            )
            db.execute(
                "INSERT OR REPLACE INTO active_strategies VALUES(?,?,?,?,?,?)",
                (
                    family,
                    tgt_spec.strategy_id,
                    tgt_spec.version,
                    DEFAULT_STRATEGY.strategy_id if tgt_spec.ref != DEFAULT_STRATEGY.ref else None,
                    DEFAULT_STRATEGY.version if tgt_spec.ref != DEFAULT_STRATEGY.ref else None,
                    now,
                ),
            )
            db.execute(
                "INSERT INTO strategy_events(family, event, from_ref, to_ref, actor, manifest_sha256, reason, created_at) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (
                    family,
                    "rollback",
                    cur_spec.ref,
                    tgt_spec.ref,
                    actor,
                    None,
                    clean_reason,
                    now,
                ),
            )

        return RollbackResult(
            previous=cur_spec,
            active=tgt_spec,
            rolled_back_by=actor,
            reason=clean_reason,
        )

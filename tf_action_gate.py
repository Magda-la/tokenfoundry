"""Supervised action gate separating advisory model proposals from host authority.

Keeps decision models, approval grants, spending limits, stop controls and durable
single-dispatch execution strictly outside the model. Read-only discovery tools and
research sources can never escalate into write actions.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from typing import Any

from local_agent import unique
from tf_actions import run as run_journaled_action
from tf_planner import AuditLog, AuditRecord
from tf_router import (
    OutputValidationError,
    ToolProposal,
    ToolSpec,
    parse_and_validate_json,
    validate_json_schema,
)

INTENT_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
ACTION_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
CURRENCY_RE = re.compile(r"^[A-Z]{3}$")
PRINCIPAL_RE = re.compile(r"^[A-Za-z0-9._:@-]{1,64}$")
MAX_AMOUNT_MINOR = 10**12 - 1
FORBIDDEN_PRINCIPALS = frozenset(
    {
        "model",
        "tokenfoundry",
        "tokenfoundry-1",
        "assistant",
        "agent",
        "bot",
        "llm",
        "planner",
        "classifier",
        "auto",
        "self",
    }
)


class ActionScopeError(ValueError):
    """Raised when an action proposal violates host allowlist, read-only separation or schema."""


def _is_strict_int(v: Any) -> bool:
    return type(v) is int


def _validate_principal(principal: Any) -> str:
    if not isinstance(principal, str) or not PRINCIPAL_RE.fullmatch(principal):
        raise ValueError("approved_by must be a valid host principal identifier")
    lower = principal.lower()
    if lower in FORBIDDEN_PRINCIPALS:
        raise ValueError(f"Model/agent principal cannot grant approval: {principal}")
    tokens = [tok for tok in re.split(r"[:._@-]+", lower) if tok]
    if any(tok in FORBIDDEN_PRINCIPALS or tok.startswith("tokenfoundry") for tok in tokens):
        raise ValueError(f"Model/agent principal cannot grant approval: {principal}")
    return principal


def _validate_amount_currency(amount_minor: Any, currency: Any) -> tuple[int, str | None]:
    if not _is_strict_int(amount_minor) or not (0 <= amount_minor <= MAX_AMOUNT_MINOR):
        raise ValueError("amount_minor must be a non-negative integer")
    if amount_minor > 0:
        if not isinstance(currency, str) or not CURRENCY_RE.fullmatch(currency):
            raise ValueError("Positive amount_minor requires a 3-letter uppercase ISO currency")
        return amount_minor, currency
    if currency is not None and (
        not isinstance(currency, str) or not CURRENCY_RE.fullmatch(currency)
    ):
        raise ValueError("currency must be a 3-letter uppercase ISO code or None")
    return 0, currency


def canonical_action_payload(
    action: str,
    arguments: dict[str, Any],
    *,
    amount_minor: int = 0,
    currency: str | None = None,
) -> tuple[str, str]:
    """Return canonical deterministic JSON payload and its SHA-256 hex digest."""
    body: dict[str, Any] = {
        "action": action,
        "amount_minor": amount_minor,
        "arguments": arguments,
        "currency": currency,
    }
    payload_json = json.dumps(body, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
    return payload_json, digest


@dataclass(frozen=True)
class ActionIntent:
    intent_key: str
    action: str
    arguments: dict[str, Any]
    amount_minor: int
    currency: str | None
    payload_json: str
    payload_sha256: str


def build_action_intent(
    intent_key: str,
    proposal_or_action: ToolProposal | str,
    arguments: Mapping[str, Any] | None = None,
    *,
    action_specs: Mapping[str, ToolSpec],
    read_only_ids: Sequence[str] = (),
    amount_minor: int = 0,
    currency: str | None = None,
) -> ActionIntent:
    """Bind an advisory ToolProposal or action dict to a host-assigned intent key.

    Enforces read-only separation, host write allowlist, strict JSON Schema validation
    and exact canonical payload serialization.
    """
    if not isinstance(intent_key, str) or not INTENT_KEY_RE.fullmatch(intent_key):
        raise ActionScopeError("intent_key must match [A-Za-z0-9_-]{1,64}")

    read_only_set = frozenset(read_only_ids)
    if isinstance(proposal_or_action, ToolProposal):
        if arguments is not None:
            raise ActionScopeError("Pass either ToolProposal or (action, arguments), not both")
        action = proposal_or_action.name
        raw_args = proposal_or_action.arguments
    elif isinstance(proposal_or_action, str):
        action = proposal_or_action
        raw_args = None
    else:
        raise ActionScopeError("proposal_or_action must be a ToolProposal or action name")

    if not ACTION_NAME_RE.fullmatch(action):
        raise ActionScopeError(f"Invalid action name: {action}")
    if action in read_only_set:
        raise ActionScopeError(
            f"Read-only capability cannot be invoked as a write action: {action}"
        )
    if action not in action_specs:
        raise ActionScopeError(f"Action is not in host write allowlist: {action}")

    spec = action_specs[action]
    try:
        if raw_args is not None:
            validated_args = parse_and_validate_json(raw_args, spec.parameters)
        else:
            if not isinstance(arguments, Mapping):
                raise ActionScopeError("Action arguments must be a mapping")
            copied = json.loads(
                json.dumps(dict(arguments), allow_nan=False),
                object_pairs_hook=unique,
            )
            validate_json_schema(copied, spec.parameters)
            validated_args = copied
    except (OutputValidationError, ValueError, TypeError) as exc:
        raise ActionScopeError(f"Action arguments failed schema validation: {exc}") from None

    if not isinstance(validated_args, dict):
        raise ActionScopeError("Action arguments must be a JSON object")

    try:
        amt, cur = _validate_amount_currency(amount_minor, currency)
    except ValueError as exc:
        raise ActionScopeError(str(exc)) from None

    payload_json, payload_sha256 = canonical_action_payload(
        action, validated_args, amount_minor=amt, currency=cur
    )
    return ActionIntent(
        intent_key=intent_key,
        action=action,
        arguments=validated_args,
        amount_minor=amt,
        currency=cur,
        payload_json=payload_json,
        payload_sha256=payload_sha256,
    )


@dataclass(frozen=True)
class ApprovalGrant:
    intent_key: str
    action: str
    payload_json: str
    expires_at: int
    max_amount_minor: int = 0
    currency: str | None = None
    approved_by: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.intent_key, str) or not INTENT_KEY_RE.fullmatch(self.intent_key):
            raise ValueError("Invalid grant intent_key")
        if not isinstance(self.action, str) or not ACTION_NAME_RE.fullmatch(self.action):
            raise ValueError("Invalid grant action")
        if not isinstance(self.payload_json, str) or not self.payload_json.strip():
            raise ValueError("Grant payload_json must be a non-empty string")
        if not _is_strict_int(self.expires_at) or self.expires_at <= 0:
            raise ValueError("Grant expires_at must be a positive integer epoch timestamp")
        _validate_amount_currency(self.max_amount_minor, self.currency)
        _validate_principal(self.approved_by)


class ApprovalStore:
    """Host-owned store of explicit action approvals. Never writable by the model."""

    def __init__(self, grants: Sequence[ApprovalGrant] = ()) -> None:
        self._lock = threading.Lock()
        self._grants: dict[str, ApprovalGrant] = {}
        for g in grants:
            self.grant(g)

    def grant(self, approval: ApprovalGrant) -> None:
        if not isinstance(approval, ApprovalGrant):
            raise TypeError("approval must be an ApprovalGrant")
        with self._lock:
            self._grants[approval.intent_key] = approval

    def revoke(self, intent_key: str) -> None:
        with self._lock:
            self._grants.pop(intent_key, None)

    def lookup(self, intent_key: str) -> ApprovalGrant | None:
        with self._lock:
            return self._grants.get(intent_key)

    @classmethod
    def from_json_file(cls, path: str) -> ApprovalStore:
        if not isinstance(path, str) or not os.path.isabs(path):
            raise ValueError("Approval store path must be an absolute path")
        with open(path, encoding="utf-8") as fh:
            raw = fh.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise ValueError("Approval store file exceeds 1 MiB")
        data = json.loads(raw, object_pairs_hook=unique)
        if not isinstance(data, dict) or set(data) != {"grants"} or not isinstance(data["grants"], list):
            raise ValueError("Approval store JSON must contain only a 'grants' list")
        allowed_keys = {
            "intent_key",
            "action",
            "payload_json",
            "expires_at",
            "max_amount_minor",
            "currency",
            "approved_by",
        }
        grants: list[ApprovalGrant] = []
        for item in data["grants"]:
            if not isinstance(item, dict) or not set(item).issubset(allowed_keys):
                raise ValueError("Invalid grant entry in approval store")
            grants.append(
                ApprovalGrant(
                    intent_key=item["intent_key"],
                    action=item["action"],
                    payload_json=item["payload_json"],
                    expires_at=item["expires_at"],
                    max_amount_minor=item.get("max_amount_minor", 0),
                    currency=item.get("currency"),
                    approved_by=item["approved_by"],
                )
            )
        return cls(grants)


@dataclass(frozen=True)
class ActionPolicy:
    journal_path: str
    cumulative_budget_minor: int = 0
    currency: str | None = None
    stop_file: str | None = None
    enabled: Callable[[], bool] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.journal_path, str) or not self.journal_path.strip() or self.journal_path == ":memory:":
            raise ValueError("journal_path must be a durable file path, never ':memory:'")
        _validate_amount_currency(self.cumulative_budget_minor, self.currency)
        if self.stop_file is not None and (not isinstance(self.stop_file, str) or not self.stop_file.strip()):
            raise ValueError("stop_file must be a non-empty path or None")
        if self.enabled is not None and not callable(self.enabled):
            raise ValueError("enabled must be callable or None")


@dataclass(frozen=True)
class ActionOutcome:
    intent_key: str
    action: str
    state: str  # "denied" | "uncertain" | "verified"
    payload_sha256: str
    reason: str | None
    cumulative_committed_minor: int


class SupervisedActionExecutor:
    """Host-owned executor enforcing approvals, stop controls, spend limits and readback."""

    def __init__(
        self,
        *,
        action_specs: Mapping[str, ToolSpec],
        policy: ActionPolicy,
        approvals: ApprovalStore,
        read_only_ids: Sequence[str] = (),
        audit: AuditLog | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._specs = dict(action_specs)
        self._policy = policy
        self._approvals = approvals
        self._read_only = frozenset(read_only_ids)
        self._audit = audit
        self._clock = clock or time.time
        self._lock = threading.Lock()
        self._init_tables()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._policy.journal_path, timeout=10.0)

    def _init_tables(self) -> None:
        with closing(self._connect()) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS actions("
                "id TEXT PRIMARY KEY, payload TEXT NOT NULL, state TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS action_budgets("
                "id TEXT PRIMARY KEY, amount_minor INTEGER NOT NULL, "
                "currency TEXT, payload_sha256 TEXT NOT NULL)"
            )

    def _is_enabled(self) -> bool:
        if self._policy.stop_file and os.path.exists(self._policy.stop_file):
            return False
        if self._policy.enabled is not None:
            try:
                return self._policy.enabled() is True
            except Exception:  # noqa: BLE001 - fail closed on stop-control error
                return False
        return True

    def _committed_total(self) -> int:
        with closing(self._connect()) as db:
            row = db.execute("SELECT coalesce(sum(amount_minor), 0) FROM action_budgets").fetchone()
            return int(row[0]) if row else 0

    def _verify_intent(self, intent: ActionIntent) -> None:
        if not isinstance(intent, ActionIntent):
            raise ActionScopeError("intent must be an ActionIntent")
        if intent.action in self._read_only:
            raise ActionScopeError("Read-only capability cannot be invoked as a write action")
        if intent.action not in self._specs:
            raise ActionScopeError("Action is not in host write allowlist")
        validate_json_schema(intent.arguments, self._specs[intent.action].parameters)
        expected_json, expected_sha = canonical_action_payload(
            intent.action,
            intent.arguments,
            amount_minor=intent.amount_minor,
            currency=intent.currency,
        )
        if intent.payload_json != expected_json or intent.payload_sha256 != expected_sha:
            raise ActionScopeError("ActionIntent payload does not match canonical serialization")

    def _record_audit(
        self,
        *,
        intent: ActionIntent,
        outcome: str,
        reason: str | None,
        start: float,
    ) -> None:
        if self._audit is None:
            return
        self._audit.record(
            AuditRecord(
                input_sha256=intent.payload_sha256,
                plan_source="host_approval_gate",
                operation="supervised_action",
                cadence=None,
                horizons=(),
                observation_count=0,
                dated=False,
                model_calls=0,
                outcome=outcome,
                reason=reason[:160] if reason else None,
                elapsed_ms=int((time.monotonic() - start) * 1000),
            )
        )

    def _check_grant(self, intent: ActionIntent) -> tuple[ApprovalGrant | None, str | None]:
        grant = self._approvals.lookup(intent.intent_key)
        if grant is None:
            return None, "No host approval grant for intent"
        if grant.action != intent.action or grant.payload_json != intent.payload_json:
            return None, "Approval grant does not match exact action intent"
        if grant.expires_at <= self._clock():
            return None, "Approval grant expired"
        if intent.amount_minor > grant.max_amount_minor:
            return None, "Intent amount exceeds approved grant cap"
        if intent.amount_minor > 0:
            if intent.currency != grant.currency:
                return None, "Intent currency does not match approval grant"
            if intent.currency != self._policy.currency:
                return None, "Intent currency does not match host spending policy"
        return grant, None

    def execute(
        self,
        intent: ActionIntent,
        *,
        submit: Callable[[str, str], Any],
        observe: Callable[[str], str | None],
    ) -> ActionOutcome:
        """Reserve and dispatch once if approved, or reconcile an existing matching intent."""
        start = time.monotonic()
        self._verify_intent(intent)

        with self._lock:
            with closing(self._connect()) as db:
                row = db.execute(
                    "SELECT payload, state FROM actions WHERE id=?",
                    (intent.intent_key,),
                ).fetchone()

            # Existing intent: never resubmit; either deny conflict or reconcile by readback
            if row is not None:
                if row[0] != intent.payload_json:
                    reason = "Conflicting payload for existing intent key"
                    self._record_audit(intent=intent, outcome="denied", reason=reason, start=start)
                    return ActionOutcome(
                        intent_key=intent.intent_key,
                        action=intent.action,
                        state="denied",
                        payload_sha256=intent.payload_sha256,
                        reason=reason,
                        cumulative_committed_minor=self._committed_total(),
                    )
                return self._reconcile_locked(intent, observe=observe, start=start)

            # New intent: verify stop control, exact host approval and cumulative budget
            if not self._is_enabled():
                reason = "Global action stop control is engaged"
                self._record_audit(intent=intent, outcome="denied", reason=reason, start=start)
                return ActionOutcome(
                    intent_key=intent.intent_key,
                    action=intent.action,
                    state="denied",
                    payload_sha256=intent.payload_sha256,
                    reason=reason,
                    cumulative_committed_minor=self._committed_total(),
                )

            grant, grant_err = self._check_grant(intent)
            if grant is None:
                self._record_audit(intent=intent, outcome="denied", reason=grant_err, start=start)
                return ActionOutcome(
                    intent_key=intent.intent_key,
                    action=intent.action,
                    state="denied",
                    payload_sha256=intent.payload_sha256,
                    reason=grant_err,
                    cumulative_committed_minor=self._committed_total(),
                )

            # Atomically check and reserve cumulative budget before dispatch
            with closing(self._connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                raced = db.execute(
                    "SELECT payload FROM actions WHERE id=?",
                    (intent.intent_key,),
                ).fetchone()
                if raced is not None:
                    if raced[0] != intent.payload_json:
                        reason = "Conflicting payload for existing intent key"
                        self._record_audit(
                            intent=intent, outcome="denied", reason=reason, start=start
                        )
                        return ActionOutcome(
                            intent_key=intent.intent_key,
                            action=intent.action,
                            state="denied",
                            payload_sha256=intent.payload_sha256,
                            reason=reason,
                            cumulative_committed_minor=self._committed_total(),
                        )
                    return self._reconcile_locked(intent, observe=observe, start=start)

                orphan = db.execute(
                    "SELECT amount_minor, payload_sha256 FROM action_budgets WHERE id=?",
                    (intent.intent_key,),
                ).fetchone()
                used = int(
                    db.execute(
                        "SELECT coalesce(sum(amount_minor), 0) FROM action_budgets"
                    ).fetchone()[0]
                )
                if orphan is not None:
                    if int(orphan[0]) != intent.amount_minor or orphan[1] != intent.payload_sha256:
                        reason = "Conflicting payload for existing intent key"
                        self._record_audit(
                            intent=intent, outcome="denied", reason=reason, start=start
                        )
                        return ActionOutcome(
                            intent_key=intent.intent_key,
                            action=intent.action,
                            state="denied",
                            payload_sha256=intent.payload_sha256,
                            reason=reason,
                            cumulative_committed_minor=used,
                        )
                    if used > self._policy.cumulative_budget_minor:
                        reason = "Intent exceeds host cumulative spending budget"
                        self._record_audit(
                            intent=intent, outcome="denied", reason=reason, start=start
                        )
                        return ActionOutcome(
                            intent_key=intent.intent_key,
                            action=intent.action,
                            state="denied",
                            payload_sha256=intent.payload_sha256,
                            reason=reason,
                            cumulative_committed_minor=used,
                        )
                else:
                    if used + intent.amount_minor > self._policy.cumulative_budget_minor:
                        reason = "Intent exceeds host cumulative spending budget"
                        self._record_audit(
                            intent=intent, outcome="denied", reason=reason, start=start
                        )
                        return ActionOutcome(
                            intent_key=intent.intent_key,
                            action=intent.action,
                            state="denied",
                            payload_sha256=intent.payload_sha256,
                            reason=reason,
                            cumulative_committed_minor=used,
                        )
                    db.execute(
                        "INSERT INTO action_budgets VALUES(?, ?, ?, ?)",
                        (
                            intent.intent_key,
                            intent.amount_minor,
                            intent.currency,
                            intent.payload_sha256,
                        ),
                    )

            def _approval_cb(key: str) -> tuple[str, int]:
                g = self._approvals.lookup(key)
                if (
                    g is None
                    or g.action != intent.action
                    or g.payload_json != intent.payload_json
                    or intent.amount_minor > g.max_amount_minor
                    or (intent.amount_minor > 0 and intent.currency != g.currency)
                ):
                    return ("", 0)
                return (g.payload_json, g.expires_at)

            state = run_journaled_action(
                self._policy.journal_path,
                intent.intent_key,
                intent.payload_json,
                _approval_cb,
                self._is_enabled,
                submit,
                observe,
                clock=self._clock,
            )

            # Release budget row ONLY if tf_actions.run denied before persisting a reservation
            if state == "denied":
                with closing(self._connect()) as db, db:
                    db.execute("BEGIN IMMEDIATE")
                    exists = db.execute(
                        "SELECT 1 FROM actions WHERE id=?", (intent.intent_key,)
                    ).fetchone()
                    if exists is None:
                        db.execute(
                            "DELETE FROM action_budgets WHERE id=?",
                            (intent.intent_key,),
                        )

            reason = (
                None
                if state == "verified"
                else "Awaiting independent target readback confirmation"
                if state == "uncertain"
                else "Action denied by host gate"
            )
            self._record_audit(intent=intent, outcome=state, reason=reason, start=start)
            return ActionOutcome(
                intent_key=intent.intent_key,
                action=intent.action,
                state=state,
                payload_sha256=intent.payload_sha256,
                reason=reason,
                cumulative_committed_minor=self._committed_total(),
            )

    def _reconcile_locked(
        self,
        intent: ActionIntent,
        *,
        observe: Callable[[str], str | None],
        start: float,
    ) -> ActionOutcome:
        def _never_submit(_key: str, _payload: str) -> None:
            raise AssertionError("Reconcile must never resubmit an already-reserved intent")

        state = run_journaled_action(
            self._policy.journal_path,
            intent.intent_key,
            intent.payload_json,
            lambda _k: ("", 0),
            lambda: False,
            _never_submit,
            observe,
            clock=self._clock,
        )
        reason = (
            None
            if state == "verified"
            else "Awaiting independent target readback confirmation"
            if state == "uncertain"
            else "Action denied by host gate"
        )
        self._record_audit(intent=intent, outcome=state, reason=reason, start=start)
        return ActionOutcome(
            intent_key=intent.intent_key,
            action=intent.action,
            state=state,
            payload_sha256=intent.payload_sha256,
            reason=reason,
            cumulative_committed_minor=self._committed_total(),
        )

    def reconcile(
        self,
        intent: ActionIntent,
        *,
        observe: Callable[[str], str | None],
    ) -> ActionOutcome:
        """Independently reconcile an already-reserved intent via readback only (zero retries)."""
        start = time.monotonic()
        self._verify_intent(intent)
        with self._lock:
            with closing(self._connect()) as db:
                row = db.execute(
                    "SELECT payload FROM actions WHERE id=?",
                    (intent.intent_key,),
                ).fetchone()
            if row is None:
                reason = "No existing reservation found to reconcile"
                self._record_audit(intent=intent, outcome="denied", reason=reason, start=start)
                return ActionOutcome(
                    intent_key=intent.intent_key,
                    action=intent.action,
                    state="denied",
                    payload_sha256=intent.payload_sha256,
                    reason=reason,
                    cumulative_committed_minor=self._committed_total(),
                )
            if row[0] != intent.payload_json:
                reason = "Conflicting payload for existing intent key"
                self._record_audit(intent=intent, outcome="denied", reason=reason, start=start)
                return ActionOutcome(
                    intent_key=intent.intent_key,
                    action=intent.action,
                    state="denied",
                    payload_sha256=intent.payload_sha256,
                    reason=reason,
                    cumulative_committed_minor=self._committed_total(),
                )
            return self._reconcile_locked(intent, observe=observe, start=start)

"""Hybrid local decision routing, multi-turn coordination and strict schema validation."""

from __future__ import annotations

import json
import math
import os
import re
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from local_agent import unique
from tf_actions import decide
from tf_planner import (
    AuditLog,
    AuditRecord,
    PlanBudget,
    PlanningError,
    _prompt_digest,
    execute_plan,
    plan_request,
    sanitize_audit_reason,
)
from tf_sandbox import (
    SandboxError,
    SandboxLimits,
    execute_plan_isolated,
    run_bounded_subprocess,
)

MAX_SCHEMA_DEPTH = 6
MAX_SCHEMA_PROPERTIES = 32
MAX_ANYOF_BRANCHES = 4
MAX_TOOLS = 16
MAX_TURNS = 32
MAX_TOTAL_CHARS = 16384
TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
RESERVED_DECISION_LABELS = frozenset({"direct_answer", "abstain"})
ALLOWED_ROLES = frozenset({"system", "developer", "user", "assistant", "tool"})
RESEARCH_UNAVAILABLE_MSG = (
    "Supply a supported time series with explicit cadence and horizon; "
    "autonomous research unavailable"
)
ALLOWED_SCHEMA_TYPES = frozenset(
    {"object", "array", "string", "integer", "number", "boolean", "null"}
)
ALLOWED_SCHEMA_KEYS = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "enum",
        "const",
        "anyOf",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "minItems",
        "maxItems",
        "description",
        "title",
    }
)


class RequestValidationError(ValueError):
    """Raised when a client request, tool definition, schema or transcript is invalid (HTTP 400)."""


class OutputValidationError(ValueError):
    """Raised when local model or classifier output fails server-side validation or abstains (HTTP 422)."""


class BackendUnavailableError(LookupError):
    """Raised when local inference is required and unavailable; never falls back remotely (HTTP 503)."""


def _is_int(v: Any) -> bool:
    return type(v) is int


def _is_number(v: Any) -> bool:
    return type(v) in (int, float) and math.isfinite(v)


def _exact_equal(a: Any, b: Any) -> bool:
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_exact_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_exact_equal(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b if not (_is_number(a) and _is_number(b)) else a == b


def validate_schema_definition(
    schema: Any, *, strict: bool = False, _depth: int = 0
) -> None:
    """Validate a bounded local JSON Schema definition. Fail closed on unsupported/remote keywords."""
    if _depth > MAX_SCHEMA_DEPTH:
        raise RequestValidationError("JSON schema exceeds maximum nesting depth")
    if not isinstance(schema, dict) or not schema:
        raise RequestValidationError("JSON schema must be a non-empty object")
    unknown = set(schema) - ALLOWED_SCHEMA_KEYS
    if unknown:
        raise RequestValidationError(
            "Unsupported JSON schema keywords: " + ", ".join(sorted(unknown))
        )

    if "anyOf" in schema:
        branches = schema["anyOf"]
        if (
            not isinstance(branches, list)
            or not 1 <= len(branches) <= MAX_ANYOF_BRANCHES
        ):
            raise RequestValidationError("anyOf must contain 1 to 4 schema branches")
        for branch in branches:
            validate_schema_definition(branch, strict=strict, _depth=_depth + 1)
        if "type" not in schema:
            return

    schema_type = schema.get("type")
    if schema_type is not None:
        if not isinstance(schema_type, str) or schema_type not in ALLOWED_SCHEMA_TYPES:
            raise RequestValidationError(f"Unsupported JSON schema type: {schema_type}")
    elif "enum" not in schema and "const" not in schema:
        raise RequestValidationError("JSON schema node must define type, enum, const or anyOf")

    if "enum" in schema:
        enum_vals = schema["enum"]
        if not isinstance(enum_vals, list) or not 1 <= len(enum_vals) <= 64:
            raise RequestValidationError("enum must be a list of 1 to 64 values")

    if "minLength" in schema and (not _is_int(schema["minLength"]) or schema["minLength"] < 0):
        raise RequestValidationError("minLength must be a non-negative integer")
    if "maxLength" in schema and (not _is_int(schema["maxLength"]) or schema["maxLength"] < 0):
        raise RequestValidationError("maxLength must be a non-negative integer")
    if (
        "minLength" in schema
        and "maxLength" in schema
        and schema["minLength"] > schema["maxLength"]
    ):
        raise RequestValidationError("minLength cannot exceed maxLength")

    if "minimum" in schema and not _is_number(schema["minimum"]):
        raise RequestValidationError("minimum must be a finite number")
    if "maximum" in schema and not _is_number(schema["maximum"]):
        raise RequestValidationError("maximum must be a finite number")
    if (
        "minimum" in schema
        and "maximum" in schema
        and schema["minimum"] > schema["maximum"]
    ):
        raise RequestValidationError("minimum cannot exceed maximum")

    if "minItems" in schema and (not _is_int(schema["minItems"]) or schema["minItems"] < 0):
        raise RequestValidationError("minItems must be a non-negative integer")
    if "maxItems" in schema and (not _is_int(schema["maxItems"]) or schema["maxItems"] < 0):
        raise RequestValidationError("maxItems must be a non-negative integer")
    if (
        "minItems" in schema
        and "maxItems" in schema
        and schema["minItems"] > schema["maxItems"]
    ):
        raise RequestValidationError("minItems cannot exceed maxItems")

    if schema_type == "object":
        props = schema.get("properties", {})
        if not isinstance(props, dict) or len(props) > MAX_SCHEMA_PROPERTIES:
            raise RequestValidationError(
                f"Object properties must be a mapping with at most {MAX_SCHEMA_PROPERTIES} keys"
            )
        for prop_name, prop_schema in props.items():
            if not isinstance(prop_name, str) or not prop_name:
                raise RequestValidationError("Property names must be non-empty strings")
            validate_schema_definition(prop_schema, strict=strict, _depth=_depth + 1)

        addl = schema.get("additionalProperties", True)
        if type(addl) is not bool:
            raise RequestValidationError("additionalProperties must be a boolean")
        if strict and addl is not False:
            raise RequestValidationError(
                "Strict object schemas must set additionalProperties to false"
            )

        required = schema.get("required", [])
        if not isinstance(required, list) or any(
            not isinstance(r, str) or not r for r in required
        ):
            raise RequestValidationError("required must be a list of non-empty strings")
        if len(set(required)) != len(required):
            raise RequestValidationError("required contains duplicate keys")
        unknown_req = set(required) - set(props)
        if unknown_req:
            raise RequestValidationError(
                "required references undeclared properties: "
                + ", ".join(sorted(unknown_req))
            )
        if strict and set(required) != set(props):
            raise RequestValidationError(
                "Strict object schemas must list all properties in required"
            )

    if schema_type == "array":
        if "items" not in schema:
            raise RequestValidationError("Array schema must declare items")
        validate_schema_definition(schema["items"], strict=strict, _depth=_depth + 1)


def validate_json_schema(instance: Any, schema: dict[str, Any], *, _path: str = "$") -> None:
    """Strictly validate a parsed JSON value against a validated local JSON Schema."""
    if "anyOf" in schema:
        for branch in schema["anyOf"]:
            try:
                validate_json_schema(instance, branch, _path=_path)
                return
            except OutputValidationError:
                continue
        raise OutputValidationError(f"{_path} did not match any allowed schema branch")

    if "const" in schema and not _exact_equal(instance, schema["const"]):
        raise OutputValidationError(f"{_path} does not match required constant")

    if "enum" in schema and not any(_exact_equal(instance, v) for v in schema["enum"]):
        raise OutputValidationError(f"{_path} value is not in allowed enum")

    schema_type = schema.get("type")
    if schema_type == "null":
        if instance is not None:
            raise OutputValidationError(f"{_path} must be null")
        return
    if schema_type == "boolean":
        if type(instance) is not bool:
            raise OutputValidationError(f"{_path} must be a boolean")
        return
    if schema_type == "integer":
        if not _is_int(instance):
            raise OutputValidationError(f"{_path} must be an integer")
        if "minimum" in schema and instance < schema["minimum"]:
            raise OutputValidationError(f"{_path} is below minimum")
        if "maximum" in schema and instance > schema["maximum"]:
            raise OutputValidationError(f"{_path} exceeds maximum")
        return
    if schema_type == "number":
        if not _is_number(instance):
            raise OutputValidationError(f"{_path} must be a finite number")
        if "minimum" in schema and instance < schema["minimum"]:
            raise OutputValidationError(f"{_path} is below minimum")
        if "maximum" in schema and instance > schema["maximum"]:
            raise OutputValidationError(f"{_path} exceeds maximum")
        return
    if schema_type == "string":
        if type(instance) is not str:
            raise OutputValidationError(f"{_path} must be a string")
        if "minLength" in schema and len(instance) < schema["minLength"]:
            raise OutputValidationError(f"{_path} is shorter than minLength")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            raise OutputValidationError(f"{_path} exceeds maxLength")
        return
    if schema_type == "array":
        if type(instance) is not list:
            raise OutputValidationError(f"{_path} must be an array")
        if "minItems" in schema and len(instance) < schema["minItems"]:
            raise OutputValidationError(f"{_path} has fewer items than minItems")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            raise OutputValidationError(f"{_path} exceeds maxItems")
        item_schema = schema["items"]
        for idx, item in enumerate(instance):
            validate_json_schema(item, item_schema, _path=f"{_path}[{idx}]")
        return
    if schema_type == "object":
        if type(instance) is not dict:
            raise OutputValidationError(f"{_path} must be an object")
        props = schema.get("properties", {})
        required = schema.get("required", [])
        for req in required:
            if req not in instance:
                raise OutputValidationError(f"{_path}.{req} is required")
        addl = schema.get("additionalProperties", True)
        if addl is False:
            extra = set(instance) - set(props)
            if extra:
                raise OutputValidationError(
                    f"{_path} has unexpected keys: " + ", ".join(sorted(extra))
                )
        for key, value in instance.items():
            if key in props:
                validate_json_schema(value, props[key], _path=f"{_path}.{key}")


def parse_strict_json(raw_text: str) -> Any:
    """Parse strict JSON (optional single markdown fence), rejecting duplicate keys and non-finite constants."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise OutputValidationError("Model returned empty JSON output")
    text = raw_text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    payload = fenced.group(1) if fenced else text

    def _reject_constant(token: str):
        raise ValueError(f"Non-finite JSON constant: {token}")

    try:
        return json.loads(
            payload,
            object_pairs_hook=unique,
            parse_constant=_reject_constant,
        )
    except (json.JSONDecodeError, ValueError) as exc:
        raise OutputValidationError(f"Invalid JSON output: {exc}") from None


def parse_and_validate_json(raw_text: str, schema: dict[str, Any]) -> Any:
    parsed = parse_strict_json(raw_text)
    validate_json_schema(parsed, schema)
    return parsed


@dataclass(frozen=True)
class ToolSpec:
    name: str
    parameters: dict[str, Any]
    description: str = ""
    strict: bool = False


@dataclass(frozen=True)
class ToolCallRecord:
    call_id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class Turn:
    role: str
    content: str | None = None
    tool_calls: tuple[ToolCallRecord, ...] = ()
    tool_call_id: str | None = None


@dataclass(frozen=True)
class OutputFormat:
    kind: str = "text"  # "text" | "json_object" | "json_schema"
    name: str = ""
    schema: dict[str, Any] | None = None
    strict: bool = False


@dataclass(frozen=True)
class ToolProposal:
    call_id: str
    name: str
    arguments: str
    decision_source: str


@dataclass(frozen=True)
class TurnResult:
    kind: str  # "text" | "tool_call"
    text: str = ""
    tool_call: ToolProposal | None = None
    route: str = ""
    model_calls: int = 0


def _check_text_safe(text: str, *, field_name: str = "text") -> str:
    if not isinstance(text, str):
        raise RequestValidationError(f"{field_name} must be a string")
    if any(ord(ch) < 32 and ch not in "\n\r\t" for ch in text):
        raise RequestValidationError("Control characters are not allowed in requests")
    return text


def _validate_tools(tools: Sequence[ToolSpec] | None) -> dict[str, ToolSpec]:
    if not tools:
        return {}
    if len(tools) > MAX_TOOLS:
        raise RequestValidationError(f"At most {MAX_TOOLS} tools may be declared")
    tool_map: dict[str, ToolSpec] = {}
    for spec in tools:
        if not isinstance(spec, ToolSpec):
            raise RequestValidationError("Invalid tool specification")
        if not TOOL_NAME_RE.fullmatch(spec.name):
            raise RequestValidationError(f"Invalid tool name: {spec.name}")
        if spec.name in RESERVED_DECISION_LABELS:
            raise RequestValidationError(f"Tool name is reserved: {spec.name}")
        if spec.name in tool_map:
            raise RequestValidationError(f"Duplicate tool name: {spec.name}")
        _check_text_safe(spec.description, field_name="tool.description")
        if len(spec.description) > 512:
            raise RequestValidationError("Tool description exceeds 512 characters")
        if not isinstance(spec.parameters, dict) or spec.parameters.get("type") != "object":
            raise RequestValidationError(
                f"Tool {spec.name} parameters must be a JSON Schema object"
            )
        validate_schema_definition(spec.parameters, strict=spec.strict)
        tool_map[spec.name] = spec
    return tool_map


def _normalize_tool_choice(
    tool_choice: Any, tool_map: dict[str, ToolSpec]
) -> tuple[str, str | None]:
    if tool_choice is None:
        return ("auto" if tool_map else "none"), None
    if isinstance(tool_choice, str):
        if tool_choice not in ("none", "auto", "required"):
            raise RequestValidationError(f"Unsupported tool_choice: {tool_choice}")
        if tool_choice == "required" and not tool_map:
            raise RequestValidationError("tool_choice='required' requires at least one tool")
        return tool_choice, None
    if isinstance(tool_choice, dict):
        if tool_choice.get("type") != "function":
            raise RequestValidationError("Only function tool_choice is supported")
        if "name" in tool_choice and set(tool_choice) == {"type", "name"}:
            name = tool_choice["name"]
        elif (
            "function" in tool_choice
            and set(tool_choice) == {"type", "function"}
            and isinstance(tool_choice["function"], dict)
            and set(tool_choice["function"]) == {"name"}
        ):
            name = tool_choice["function"]["name"]
        else:
            raise RequestValidationError("Invalid function tool_choice object")
        if not isinstance(name, str) or name not in tool_map:
            raise RequestValidationError(
                f"tool_choice references undeclared tool: {name}"
            )
        return "forced", name
    raise RequestValidationError("Unsupported tool_choice")


def _validate_output_format(fmt: OutputFormat | None) -> OutputFormat:
    if fmt is None:
        return OutputFormat(kind="text")
    if fmt.kind == "text":
        return fmt
    if fmt.kind == "json_object":
        return fmt
    if fmt.kind == "json_schema":
        if not TOOL_NAME_RE.fullmatch(fmt.name):
            raise RequestValidationError("json_schema format requires a valid name")
        if not isinstance(fmt.schema, dict):
            raise RequestValidationError("json_schema format requires a schema object")
        validate_schema_definition(fmt.schema, strict=fmt.strict)
        return fmt
    raise RequestValidationError(f"Unsupported output format: {fmt.kind}")


def _validate_turns(turns: Sequence[Turn]) -> tuple[Turn, ...]:
    if not turns or len(turns) > MAX_TURNS:
        raise RequestValidationError(f"Conversation must contain 1 to {MAX_TURNS} turns")
    total_chars = 0
    seen_call_ids: set[str] = set()
    answered_call_ids: set[str] = set()
    user_count = 0
    normalized: list[Turn] = []

    for turn in turns:
        if not isinstance(turn, Turn) or turn.role not in ALLOWED_ROLES:
            raise RequestValidationError("Unsupported conversation role")
        if turn.role in ("system", "developer", "user"):
            if turn.tool_calls or turn.tool_call_id is not None:
                raise RequestValidationError(
                    f"{turn.role} turns cannot carry tool_calls or tool_call_id"
                )
            if not isinstance(turn.content, str) or not turn.content.strip():
                raise RequestValidationError(f"{turn.role} turn requires non-empty text")
            _check_text_safe(turn.content, field_name="content")
            total_chars += len(turn.content)
            if turn.role == "user":
                user_count += 1
        elif turn.role == "assistant":
            if turn.tool_call_id is not None:
                raise RequestValidationError("assistant turn cannot carry tool_call_id")
            if turn.content is not None:
                _check_text_safe(turn.content, field_name="assistant.content")
                total_chars += len(turn.content)
            if not (turn.content and turn.content.strip()) and not turn.tool_calls:
                raise RequestValidationError(
                    "assistant turn must contain text or tool_calls"
                )
            for tc in turn.tool_calls:
                if (
                    not isinstance(tc, ToolCallRecord)
                    or not tc.call_id.strip()
                    or not TOOL_NAME_RE.fullmatch(tc.name)
                ):
                    raise RequestValidationError("Invalid assistant tool_call record")
                _check_text_safe(tc.call_id, field_name="call_id")
                _check_text_safe(tc.arguments, field_name="arguments")
                if tc.call_id in seen_call_ids:
                    raise RequestValidationError(f"Duplicate tool call_id: {tc.call_id}")
                seen_call_ids.add(tc.call_id)
                total_chars += len(tc.arguments)
        elif turn.role == "tool":
            if turn.tool_calls:
                raise RequestValidationError("tool turn cannot carry tool_calls")
            if not isinstance(turn.tool_call_id, str) or not turn.tool_call_id.strip():
                raise RequestValidationError("tool turn requires tool_call_id")
            if turn.tool_call_id not in seen_call_ids:
                raise RequestValidationError(
                    f"tool turn references unknown tool_call_id: {turn.tool_call_id}"
                )
            if turn.tool_call_id in answered_call_ids:
                raise RequestValidationError(
                    f"Duplicate tool output for tool_call_id: {turn.tool_call_id}"
                )
            if not isinstance(turn.content, str) or not turn.content.strip():
                raise RequestValidationError("tool turn requires non-empty output")
            _check_text_safe(turn.content, field_name="tool.content")
            answered_call_ids.add(turn.tool_call_id)
            total_chars += len(turn.content)
        normalized.append(turn)

    if total_chars > MAX_TOTAL_CHARS:
        raise RequestValidationError(
            f"Conversation exceeds maximum {MAX_TOTAL_CHARS} characters"
        )
    if user_count == 0:
        raise RequestValidationError("Conversation must include at least one user turn")
    if normalized[-1].role not in ("user", "tool"):
        raise RequestValidationError("Conversation must end with a user or tool turn")
    return tuple(normalized)


def subprocess_classifier(
    binary: str, *, timeout: int = 15, limits: SandboxLimits | None = None
):
    """Build a bounded local-only classifier scorer from an absolute executable path.

    Runs in a disposable scratch cwd with an empty environment, POSIX rlimits,
    process-group timeout kill and output byte caps so host secrets are never exposed.
    """
    if not isinstance(binary, str) or not os.path.isabs(binary):
        raise ValueError("Classifier binary must be an absolute path")
    eff_limits = (
        limits
        if limits is not None
        else SandboxLimits(
            wall_seconds=float(max(1, min(timeout, 60))),
            cpu_seconds=max(1, min(timeout, 60)),
            max_output_bytes=65536,
        )
    )

    def _scorer(options: tuple[str, ...], prompt: str) -> dict[str, Any]:
        payload = json.dumps({"options": list(options), "prompt": prompt}).encode("utf-8")
        outcome = run_bounded_subprocess(
            binary,
            stdin_bytes=payload,
            limits=eff_limits,
            allowed_env={},
        )
        parsed = parse_strict_json(outcome.stdout.decode("utf-8"))
        if type(parsed) is not dict:
            raise ValueError("Classifier output must be a JSON object")
        return parsed

    return _scorer


def _invoke_local_infer(
    local_infer: Callable[[str], str],
    prompt: str,
    model_calls: list[int],
) -> str | None:
    """Invoke local_infer once, counting the callback attempt and isolating failures."""
    model_calls.append(1)
    try:
        out = local_infer(prompt)
    except Exception:  # noqa: BLE001 - suppress raw backend details and isolate failures
        return None
    if not isinstance(out, str) or not out.strip():
        return None
    return out


def route_decision(
    options: Sequence[str],
    prompt: str,
    *,
    classifier_scorer: Callable[..., dict[str, Any]] | None = None,
    local_infer: Callable[[str], str] | None = None,
    call_counter: list[int] | None = None,
) -> str | None:
    """Choose at most one option from a closed server-owned list via tf_actions.decide.

    Validates all options and scores server-side. Abstains (returns None) on ties,
    low confidence (<0.8), malformed scores, out-of-set labels, or classifier errors.
    Never performs remote fallback or executes the chosen option.
    """
    choices = tuple(options)
    if (
        not choices
        or len(choices) > 32
        or any(type(c) is not str or not c.strip() for c in choices)
        or len(set(choices)) != len(choices)
    ):
        raise RequestValidationError("Decision options must be 1 to 32 unique strings")
    _check_text_safe(prompt, field_name="prompt")

    if len(choices) == 1:
        return decide(choices)

    if classifier_scorer is not None:

        def _invoke(opts: tuple[str, ...]) -> dict[str, Any]:
            try:
                return classifier_scorer(opts, prompt)
            except TypeError:
                return classifier_scorer(opts)

        return decide(choices, _invoke)

    if local_infer is None:
        raise BackendUnavailableError("Local decision backend unavailable")

    classifier_prompt = (
        "LOCAL_DECISION_SCORES\n"
        "Assign probabilities summing to 1.0 across ONLY these exact option IDs: "
        + json.dumps(list(choices))
        + ".\nReturn ONLY a single JSON object mapping every exact option ID to a number in [0, 1]. "
        "If uncertain, assign low confidence (<0.8) or assign >=0.8 to 'abstain' if listed. "
        "No prose or extra keys.\nContext:\n"
        + prompt
    )

    def _model_scorer(opts: tuple[str, ...]) -> dict[str, Any]:
        if call_counter is not None:
            call_counter.append(1)
        raw = local_infer(classifier_prompt)
        parsed = parse_strict_json(raw)
        if type(parsed) is not dict:
            raise ValueError("Classifier output must be a JSON object")
        return parsed

    return decide(choices, _model_scorer)


def _format_transcript(turns: Sequence[Turn]) -> str:
    lines: list[str] = []
    for turn in turns:
        if turn.role == "assistant" and turn.tool_calls:
            calls_desc = ", ".join(
                f"{tc.name}({tc.arguments}) [id={tc.call_id}]"
                for tc in turn.tool_calls
            )
            prefix = f"{turn.content}\n" if turn.content else ""
            lines.append(f"ASSISTANT: {prefix}[tool_calls: {calls_desc}]")
        elif turn.role == "tool":
            lines.append(f"TOOL[{turn.tool_call_id}]: {turn.content}")
        else:
            lines.append(f"{turn.role.upper()}: {turn.content}")
    return "\n".join(lines)


def _record_audit(
    audit: AuditLog | None,
    *,
    digest: str,
    plan_source: str,
    operation: str,
    outcome: str,
    model_calls: int,
    start: float,
    cadence: str | None = None,
    horizons: tuple[int, ...] = (),
    observation_count: int = 0,
    dated: bool = False,
    reason: str | None = None,
    strategy_ref: str | None = None,
    untrusted_reason: bool = False,
    fallback_reason: str = "Request rejected",
) -> None:
    if audit is None:
        return
    audit.record(
        AuditRecord(
            input_sha256=digest,
            plan_source=plan_source,
            operation=operation,
            cadence=cadence,
            horizons=horizons,
            observation_count=observation_count,
            dated=dated,
            model_calls=model_calls,
            outcome=outcome,
            reason=sanitize_audit_reason(
                reason,
                untrusted=untrusted_reason,
                fallback=fallback_reason,
            ),
            elapsed_ms=int((time.monotonic() - start) * 1000),
            strategy_ref=strategy_ref,
        )
    )


def _try_plan_turns(
    turns: tuple[Turn, ...],
    *,
    local_infer: Callable[[str], str] | None,
    budget: PlanBudget,
    plan_calls: list[int],
):
    """Attempt deterministic/validated planning on latest user or multi-turn evidence."""
    last = turns[-1]

    # Case 1: Latest turn is a caller-supplied tool output -> pair triggering user turn + recent tool outputs
    if last.role == "tool":
        latest_user_idx = max(i for i, t in enumerate(turns) if t.role == "user")
        latest_user_text = turns[latest_user_idx].content or ""
        tool_outputs = [
            t.content for t in turns[latest_user_idx + 1 :] if t.role == "tool" and t.content
        ]
        combined = (latest_user_text + "\n" + "\n".join(tool_outputs)).strip()
        if len(combined) <= budget.max_input_chars:
            try:
                return plan_request(
                    combined,
                    planner_infer=local_infer,
                    budget=budget,
                    call_counter=plan_calls,
                )
            except PlanningError as exc:
                if str(exc) == RESEARCH_UNAVAILABLE_MSG:
                    return None
                raise
        return None

    # Case 2: Latest turn is user
    latest_text = last.content or ""
    prior_user_texts = [t.content for t in turns[:-1] if t.role == "user" and t.content]
    first_err: PlanningError | None = None
    try:
        plan = plan_request(
            latest_text,
            planner_infer=local_infer if not prior_user_texts else None,
            budget=budget,
            call_counter=plan_calls,
        )
        if plan is not None:
            return plan
    except PlanningError as exc:
        first_err = exc

    # Multi-turn follow-up: combine user turns when latest turn alone lacked series/horizon
    if prior_user_texts:
        combined = "\n".join([*prior_user_texts[-3:], latest_text]).strip()
        if len(combined) <= budget.max_input_chars:
            try:
                plan = plan_request(
                    combined,
                    planner_infer=local_infer,
                    budget=budget,
                    call_counter=plan_calls,
                )
                if plan is not None:
                    return plan
            except PlanningError as exc:
                if first_err is None:
                    first_err = exc
                else:
                    # Prefer the more specific error if combined also failed
                    first_err = exc

    if first_err is not None:
        raise first_err
    return None


def _finalize_text_output(
    raw_text: str,
    output_format: OutputFormat,
    *,
    local_infer: Callable[[str], str] | None,
    transcript: str,
    model_calls: list[int],
    already_raw_json: bool = False,
) -> str:
    if output_format.kind == "text":
        return raw_text
    if already_raw_json:
        candidate = raw_text
    else:
        if local_infer is None:
            raise BackendUnavailableError("Local inference unavailable")
        schema_clause = (
            "conforming strictly to this JSON Schema:\n"
            + json.dumps(output_format.schema, sort_keys=True)
            if output_format.kind == "json_schema"
            else "as a single valid JSON object"
        )
        prompt = (
            "STRUCTURED_OUTPUT_JSON\n"
            f"Return ONLY valid JSON {schema_clause}.\n"
            "Do not alter verified numbers or add prose.\n"
            f"Verified result:\n{raw_text}\nContext:\n{transcript}"
        )
        candidate = _invoke_local_infer(local_infer, prompt, model_calls)
        if candidate is None:
            raise BackendUnavailableError("Local inference unavailable")

    parsed = parse_strict_json(candidate)
    if output_format.kind == "json_object":
        if type(parsed) is not dict:
            raise OutputValidationError("json_object output must be a JSON object")
    elif output_format.kind == "json_schema":
        assert output_format.schema is not None
        validate_json_schema(parsed, output_format.schema)
    return json.dumps(parsed, separators=(",", ":"), sort_keys=True)


def _try_research_turns(
    turns: tuple[Turn, ...],
    *,
    catalog: Any,
    evidence_cutoff: str | None,
    local_infer: Callable[[str], str] | None,
    budget: PlanBudget,
    model_calls: list[int],
    sandbox_limits: SandboxLimits | None = None,
    strategy: Any = None,
):
    """Run approved research forecast on the latest user turn (with multi-turn clarification fallback)."""
    from tf_research import ResearchRequestError, run_research_forecast

    last = turns[-1]
    if last.role != "user" or not last.content:
        return None

    latest_text = last.content
    prior_user_texts = [t.content for t in turns[:-1] if t.role == "user" and t.content]
    first_err: ResearchRequestError | None = None
    try:
        return run_research_forecast(
            latest_text,
            catalog,
            selector_infer=local_infer if not prior_user_texts else None,
            evidence_cutoff=evidence_cutoff,
            budget=budget,
            call_counter=model_calls,
            sandbox_limits=sandbox_limits,
            strategy=strategy,
        )
    except ResearchRequestError as exc:
        first_err = exc

    if prior_user_texts:
        combined = "\n".join([*prior_user_texts[-3:], latest_text]).strip()
        if len(combined) <= budget.max_input_chars:
            return run_research_forecast(
                combined,
                catalog,
                selector_infer=local_infer,
                evidence_cutoff=evidence_cutoff,
                budget=budget,
                call_counter=model_calls,
                sandbox_limits=sandbox_limits,
                strategy=strategy,
            )

    assert first_err is not None
    raise first_err


def _try_public_research_turns(
    turns: tuple[Turn, ...],
    *,
    policy: Any,
    evidence_cutoff: str | None,
    local_infer: Callable[[str], str] | None,
    budget: PlanBudget,
    model_calls: list[int],
    sandbox_limits: SandboxLimits | None = None,
    strategy: Any = None,
):
    """Run host-governed public research forecast on latest user turn (with multi-turn fallback)."""
    from tf_public_research import run_public_research_forecast
    from tf_research import ResearchRequestError

    last = turns[-1]
    if last.role != "user" or not last.content:
        return None

    latest_text = last.content
    prior_user_texts = [t.content for t in turns[:-1] if t.role == "user" and t.content]
    first_err: ResearchRequestError | None = None
    try:
        return run_public_research_forecast(
            latest_text,
            policy,
            selector_infer=local_infer if not prior_user_texts else None,
            evidence_cutoff=evidence_cutoff,
            budget=budget,
            call_counter=model_calls,
            sandbox_limits=sandbox_limits,
            use_sandbox=True,
            strategy=strategy,
        )
    except ResearchRequestError as exc:
        first_err = exc

    if prior_user_texts:
        combined = "\n".join([*prior_user_texts[-3:], latest_text]).strip()
        if len(combined) <= budget.max_input_chars:
            return run_public_research_forecast(
                combined,
                policy,
                selector_infer=local_infer,
                evidence_cutoff=evidence_cutoff,
                budget=budget,
                call_counter=model_calls,
                sandbox_limits=sandbox_limits,
                use_sandbox=True,
                strategy=strategy,
            )

    assert first_err is not None
    raise first_err


def handle_turn(
    turns: Sequence[Turn],
    *,
    tools: Sequence[ToolSpec] | None = None,
    tool_choice: Any = None,
    output_format: OutputFormat | None = None,
    classifier_scorer: Callable[..., dict[str, Any]] | None = None,
    local_infer: Callable[[str], str] | None = None,
    research_catalog: Any = None,
    public_research_policy: Any = None,
    research_cutoff: str | None = None,
    sandbox_limits: SandboxLimits | None = None,
    strategy: Any = None,
    budget: PlanBudget | None = None,
    audit: AuditLog | None = None,
) -> TurnResult:
    """Route a single- or multi-turn request with deterministic-first hybrid routing.

    Guarantees:
    - Exact calculation and validated deterministic forecasting execute before any model call
      when tools are not forced.
    - Classifier choices are constrained to server-owned allowlists and validated via tf_actions.decide.
    - Tool calls are strictly advisory, validated against declared JSON Schemas, and never executed
      implicitly on the server.
    - Missing local backends fail closed with BackendUnavailableError (no remote fallback).
    """
    start = time.monotonic()
    effective_budget = budget if budget is not None else PlanBudget()
    valid_turns = _validate_turns(turns)
    tool_map = _validate_tools(tools)
    choice_mode, forced_name = _normalize_tool_choice(tool_choice, tool_map)
    fmt = _validate_output_format(output_format)

    transcript = _format_transcript(valid_turns)
    digest = _prompt_digest(transcript)
    model_calls: list[int] = []

    # 1. Exact calculation & validated planning first (unless caller explicitly forced a tool)
    if choice_mode in ("none", "auto"):
        try:
            plan = _try_plan_turns(
                valid_turns,
                local_infer=local_infer,
                budget=effective_budget,
                plan_calls=model_calls,
            )
        except PlanningError as exc:
            # When tools are enabled and the only gap is missing inline series, defer to bounded tool selection
            if (
                choice_mode == "auto"
                and tool_map
                and str(exc) == RESEARCH_UNAVAILABLE_MSG
            ):
                plan = None
            elif (
                (research_catalog is not None or public_research_policy is not None)
                and str(exc) == RESEARCH_UNAVAILABLE_MSG
            ):
                research_res = None
                try_public_fallback = research_catalog is None
                if research_catalog is not None:
                    try:
                        research_res = _try_research_turns(
                            valid_turns,
                            catalog=research_catalog,
                            evidence_cutoff=research_cutoff,
                            local_infer=local_infer,
                            budget=effective_budget,
                            model_calls=model_calls,
                            sandbox_limits=sandbox_limits,
                            strategy=strategy,
                        )
                    except PlanningError as r_exc:
                        if (
                            public_research_policy is not None
                            and "No approved research source matched" in str(r_exc)
                        ):
                            try_public_fallback = True
                        else:
                            _record_audit(
                                audit,
                                digest=digest,
                                plan_source="approved_research",
                                operation="research_forecast",
                                outcome="clarify",
                                model_calls=len(model_calls),
                                start=start,
                                reason=str(r_exc),
                                untrusted_reason=bool(model_calls),
                                fallback_reason="Approved research request clarification required",
                            )
                            raise
                    except OutputValidationError as r_exc:
                        _record_audit(
                            audit,
                            digest=digest,
                            plan_source="approved_research",
                            operation="research_forecast",
                            outcome="rejected",
                            model_calls=len(model_calls),
                            start=start,
                            reason=str(r_exc),
                            untrusted_reason=True,
                            fallback_reason="Approved research selection or evidence validation failed",
                        )
                        raise
                    except BackendUnavailableError:
                        _record_audit(
                            audit,
                            digest=digest,
                            plan_source="approved_research",
                            operation="research_forecast",
                            outcome="unavailable",
                            model_calls=len(model_calls),
                            start=start,
                            reason="Approved research source unavailable",
                        )
                        raise

                if research_res is not None:
                    try:
                        final_text = _finalize_text_output(
                            research_res.text,
                            fmt,
                            local_infer=local_infer,
                            transcript=transcript,
                            model_calls=model_calls,
                        )
                    except BackendUnavailableError:
                        _record_audit(
                            audit,
                            digest=digest,
                            plan_source=research_res.selection_mode,
                            operation="research_forecast",
                            outcome="unavailable",
                            model_calls=len(model_calls),
                            start=start,
                            reason="Local inference unavailable",
                        )
                        raise
                    except OutputValidationError as exc:
                        _record_audit(
                            audit,
                            digest=digest,
                            plan_source=research_res.selection_mode,
                            operation="research_forecast",
                            outcome="rejected",
                            model_calls=len(model_calls),
                            start=start,
                            reason=str(exc),
                            untrusted_reason=True,
                            fallback_reason="Structured output failed schema validation",
                        )
                        raise
                    _record_audit(
                        audit,
                        digest=digest,
                        plan_source=research_res.selection_mode,
                        operation="research_forecast",
                        outcome="answered",
                        model_calls=len(model_calls),
                        start=start,
                        cadence=research_res.evidence.cadence,
                        horizons=research_res.horizons,
                        observation_count=len(research_res.evidence.observations),
                        dated=True,
                        strategy_ref=strategy.ref if strategy is not None else None,
                    )
                    return TurnResult(
                        kind="text",
                        text=final_text,
                        route="research_forecast",
                        model_calls=len(model_calls),
                    )

                if try_public_fallback and public_research_policy is not None:
                    try:
                        pub_res = _try_public_research_turns(
                            valid_turns,
                            policy=public_research_policy,
                            evidence_cutoff=research_cutoff,
                            local_infer=local_infer,
                            budget=effective_budget,
                            model_calls=model_calls,
                            sandbox_limits=sandbox_limits,
                            strategy=strategy,
                        )
                    except PlanningError as p_exc:
                        _record_audit(
                            audit,
                            digest=digest,
                            plan_source="approved_public_research",
                            operation="public_research_forecast",
                            outcome="clarify",
                            model_calls=len(model_calls),
                            start=start,
                            reason=str(p_exc),
                            untrusted_reason=True,
                            fallback_reason="Approved public research request clarification required",
                        )
                        raise
                    except OutputValidationError as p_exc:
                        _record_audit(
                            audit,
                            digest=digest,
                            plan_source="approved_public_research",
                            operation="public_research_forecast",
                            outcome="rejected",
                            model_calls=len(model_calls),
                            start=start,
                            reason=str(p_exc),
                            untrusted_reason=True,
                            fallback_reason="Approved public research selection or evidence validation failed",
                        )
                        raise
                    except BackendUnavailableError:
                        _record_audit(
                            audit,
                            digest=digest,
                            plan_source="approved_public_research",
                            operation="public_research_forecast",
                            outcome="unavailable",
                            model_calls=len(model_calls),
                            start=start,
                            reason="Approved research source unavailable",
                        )
                        raise

                    if pub_res is not None:
                        try:
                            final_text = _finalize_text_output(
                                pub_res.text,
                                fmt,
                                local_infer=local_infer,
                                transcript=transcript,
                                model_calls=model_calls,
                            )
                        except BackendUnavailableError:
                            _record_audit(
                                audit,
                                digest=digest,
                                plan_source=pub_res.selection_mode,
                                operation="public_research_forecast",
                                outcome="unavailable",
                                model_calls=len(model_calls),
                                start=start,
                                reason="Local inference unavailable",
                            )
                            raise
                        except OutputValidationError as exc:
                            _record_audit(
                                audit,
                                digest=digest,
                                plan_source=pub_res.selection_mode,
                                operation="public_research_forecast",
                                outcome="rejected",
                                model_calls=len(model_calls),
                                start=start,
                                reason=str(exc),
                                untrusted_reason=True,
                                fallback_reason="Structured output failed schema validation",
                            )
                            raise
                        _record_audit(
                            audit,
                            digest=digest,
                            plan_source=pub_res.selection_mode,
                            operation="public_research_forecast",
                            outcome="answered",
                            model_calls=len(model_calls),
                            start=start,
                            cadence=pub_res.evidence.cadence,
                            horizons=pub_res.horizons,
                            observation_count=len(pub_res.evidence.observations),
                            dated=True,
                            strategy_ref=strategy.ref if strategy is not None else None,
                        )
                        return TurnResult(
                            kind="text",
                            text=final_text,
                            route="public_research_forecast",
                            model_calls=len(model_calls),
                        )
                plan = None
            else:
                _record_audit(
                    audit,
                    digest=digest,
                    plan_source="local_planner" if model_calls else "rejected",
                    operation="clarify",
                    outcome="clarify",
                    model_calls=len(model_calls),
                    start=start,
                    reason=str(exc),
                    untrusted_reason=bool(model_calls),
                    fallback_reason="Local planner rejected or requested clarification",
                )
                raise

        if plan is not None:
            if plan.intent == "forecast" and strategy is not None:
                plan = replace(
                    plan,
                    strategy_id=strategy.strategy_id,
                    strategy_version=strategy.version,
                    candidate_methods=strategy.candidates,
                    strategy_params=strategy.parameter_items,
                )
            if sandbox_limits is not None:
                try:
                    exec_res, _ = execute_plan_isolated(plan, limits=sandbox_limits)
                except SandboxError:
                    _record_audit(
                        audit,
                        digest=digest,
                        plan_source=plan.source,
                        operation=plan.operation,
                        outcome="unavailable",
                        model_calls=len(model_calls),
                        start=start,
                        reason="Isolated execution unavailable",
                        strategy_ref=strategy.ref if strategy is not None else None,
                    )
                    raise BackendUnavailableError("Local inference unavailable") from None
            else:
                exec_res = execute_plan(plan)
            try:
                final_text = _finalize_text_output(
                    exec_res.text,
                    fmt,
                    local_infer=local_infer,
                    transcript=transcript,
                    model_calls=model_calls,
                )
            except BackendUnavailableError:
                _record_audit(
                    audit,
                    digest=digest,
                    plan_source=plan.source,
                    operation=plan.operation,
                    outcome="unavailable",
                    model_calls=len(model_calls),
                    start=start,
                    reason="Local inference unavailable",
                    strategy_ref=strategy.ref if strategy is not None else None,
                )
                raise
            except OutputValidationError as exc:
                _record_audit(
                    audit,
                    digest=digest,
                    plan_source=plan.source,
                    operation=plan.operation,
                    outcome="rejected",
                    model_calls=len(model_calls),
                    start=start,
                    reason=str(exc),
                    strategy_ref=strategy.ref if strategy is not None else None,
                    untrusted_reason=True,
                    fallback_reason="Structured output failed schema validation",
                )
                raise
            _record_audit(
                audit,
                digest=digest,
                plan_source=plan.source,
                operation=plan.operation,
                outcome="answered",
                model_calls=len(model_calls),
                start=start,
                cadence=plan.cadence,
                horizons=plan.horizons,
                observation_count=len(plan.observations),
                dated=bool(plan.period_labels),
                strategy_ref=strategy.ref if strategy is not None else None,
            )
            return TurnResult(
                kind="text",
                text=final_text,
                route=plan.operation,
                model_calls=len(model_calls),
            )

    # 2. Constrained local decision routing for declared tools (advisory only, zero implicit dispatch)
    if tool_map and choice_mode != "none":
        tool_names = list(tool_map.keys())
        if choice_mode == "forced":
            assert forced_name is not None
            options = [forced_name]
        elif choice_mode == "required":
            options = [*tool_names, "abstain"]
        else:
            options = [*tool_names, "direct_answer", "abstain"]

        decision_context = (
            "Declared tools: "
            + json.dumps(
                [
                    {"name": t.name, "description": t.description}
                    for t in tool_map.values()
                ]
            )
            + "\nTranscript:\n"
            + transcript
        )
        decision_source = (
            "deterministic_forced"
            if choice_mode == "forced"
            else "local_classifier"
            if classifier_scorer is not None
            else "local_gateway_classifier"
        )
        try:
            selected = route_decision(
                options,
                decision_context,
                classifier_scorer=classifier_scorer,
                local_infer=local_infer,
                call_counter=model_calls,
            )
        except BackendUnavailableError:
            _record_audit(
                audit,
                digest=digest,
                plan_source=decision_source,
                operation="tool_decision",
                outcome="unavailable",
                model_calls=len(model_calls),
                start=start,
                reason="Local inference unavailable",
            )
            raise

        if selected is None or selected == "abstain":
            _record_audit(
                audit,
                digest=digest,
                plan_source=decision_source,
                operation="tool_decision",
                outcome="abstained",
                model_calls=len(model_calls),
                start=start,
                reason="Uncertain or ambiguous tool choice",
            )
            if choice_mode in ("required", "forced"):
                raise OutputValidationError(
                    "Local decision router abstained: request is ambiguous or uncertain"
                )
            abstention_text = (
                "Abstaining: request is ambiguous or lacks sufficient confidence to select a tool."
            )
            if fmt.kind != "text":
                raise OutputValidationError(abstention_text)
            return TurnResult(
                kind="text",
                text=abstention_text,
                route="abstain",
                model_calls=len(model_calls),
            )

        if selected in tool_map:
            spec = tool_map[selected]
            if local_infer is None:
                _record_audit(
                    audit,
                    digest=digest,
                    plan_source=decision_source,
                    operation="tool_args",
                    outcome="unavailable",
                    model_calls=len(model_calls),
                    start=start,
                    reason="Local inference unavailable",
                )
                raise BackendUnavailableError("Local inference unavailable")

            args_prompt = (
                "TOOL_ARGS_JSON\n"
                f"Produce ONLY a JSON object of arguments for tool '{spec.name}'.\n"
                f"Description: {spec.description}\n"
                "JSON Schema: "
                + json.dumps(spec.parameters, sort_keys=True)
                + "\nCopy identifier strings verbatim from the conversation without stripping prefixes or reformatting. "
                "Do not invent values absent from the conversation. Return ONLY JSON.\n"
                f"Transcript:\n{transcript}"
            )
            raw_args = _invoke_local_infer(local_infer, args_prompt, model_calls)
            if raw_args is None:
                _record_audit(
                    audit,
                    digest=digest,
                    plan_source=decision_source,
                    operation="tool_args",
                    outcome="unavailable",
                    model_calls=len(model_calls),
                    start=start,
                    reason="Local inference unavailable",
                )
                raise BackendUnavailableError("Local inference unavailable")
            try:
                parsed_args = parse_and_validate_json(raw_args, spec.parameters)
            except OutputValidationError as exc:
                _record_audit(
                    audit,
                    digest=digest,
                    plan_source=decision_source,
                    operation="tool_args",
                    outcome="rejected",
                    model_calls=len(model_calls),
                    start=start,
                    reason=str(exc),
                    untrusted_reason=True,
                    fallback_reason="Tool arguments failed schema validation",
                )
                raise

            proposal = ToolProposal(
                call_id="call_" + uuid.uuid4().hex[:24],
                name=spec.name,
                arguments=json.dumps(parsed_args, separators=(",", ":"), sort_keys=True),
                decision_source=decision_source,
            )
            _record_audit(
                audit,
                digest=digest,
                plan_source=decision_source,
                operation="tool_proposal",
                outcome="tool_proposed",
                model_calls=len(model_calls),
                start=start,
            )
            return TurnResult(
                kind="tool_call",
                tool_call=proposal,
                route="tool_proposal",
                model_calls=len(model_calls),
            )

        if selected != "direct_answer":
            raise OutputValidationError("Classifier selected an out-of-scope option")

    # 3. Direct bounded local inference (no remote fallback)
    if local_infer is None:
        _record_audit(
            audit,
            digest=digest,
            plan_source="direct_gateway",
            operation="local_inference",
            outcome="unavailable",
            model_calls=len(model_calls),
            start=start,
            reason="Local inference unavailable",
        )
        raise BackendUnavailableError("Local inference unavailable")

    if fmt.kind == "text":
        prompt_text = (
            valid_turns[0].content
            if len(valid_turns) == 1 and valid_turns[0].role == "user"
            else transcript
        )
        assert prompt_text is not None
        raw_out = _invoke_local_infer(local_infer, prompt_text, model_calls)
        if raw_out is None:
            _record_audit(
                audit,
                digest=digest,
                plan_source="direct_gateway",
                operation="local_inference",
                outcome="unavailable",
                model_calls=len(model_calls),
                start=start,
                reason="Local inference unavailable",
            )
            raise BackendUnavailableError("Local inference unavailable")
        final_text = raw_out
    else:
        schema_clause = (
            "conforming strictly to this JSON Schema:\n"
            + json.dumps(fmt.schema, sort_keys=True)
            if fmt.kind == "json_schema"
            else "as a single valid JSON object"
        )
        prompt_text = (
            "STRUCTURED_OUTPUT_JSON\n"
            f"Return ONLY valid JSON {schema_clause}.\n"
            f"Transcript:\n{transcript}"
        )
        raw_out = _invoke_local_infer(local_infer, prompt_text, model_calls)
        if raw_out is None:
            _record_audit(
                audit,
                digest=digest,
                plan_source="direct_gateway",
                operation="structured_output",
                outcome="unavailable",
                model_calls=len(model_calls),
                start=start,
                reason="Local inference unavailable",
            )
            raise BackendUnavailableError("Local inference unavailable")
        try:
            final_text = _finalize_text_output(
                raw_out,
                fmt,
                local_infer=None,
                transcript=transcript,
                model_calls=model_calls,
                already_raw_json=True,
            )
        except OutputValidationError as exc:
            _record_audit(
                audit,
                digest=digest,
                plan_source="direct_gateway",
                operation="structured_output",
                outcome="rejected",
                model_calls=len(model_calls),
                start=start,
                reason=str(exc),
                untrusted_reason=True,
                fallback_reason="Structured output failed schema validation",
            )
            raise

    _record_audit(
        audit,
        digest=digest,
        plan_source="direct_gateway",
        operation="structured_output" if fmt.kind != "text" else "local_inference",
        outcome="answered",
        model_calls=len(model_calls),
        start=start,
    )
    return TurnResult(
        kind="text",
        text=final_text,
        route="direct_gateway",
        model_calls=len(model_calls),
    )

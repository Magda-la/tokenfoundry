"""Frozen unseen evaluation and exact cost-per-verified-outcome accounting for Core.

Separates replay/development suites from frozen held-out benchmarks, tracks callback
attempts separately from provider completions, validates token sums, blocks cost claims
whenever usage is unknown, and never approves promotion on replay alone or with any
regression on previously passing case IDs.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any

from local_agent import unique

VALID_SPLITS = frozenset({"replay", "development", "held_out"})
VALID_KINDS = frozenset(
    {
        "exact_calc",
        "forecast",
        "research_forecast",
        "reject_ambiguous",
        "abstain_tool",
        "direct_inference",
    }
)
VALID_EXPECTED_OUTCOMES = frozenset({"verified", "clarify", "abstained", "rejected"})
VALID_OBS_OUTCOMES = frozenset(
    {"verified", "clarify", "abstained", "rejected", "error", "unsafe_error"}
)
CASE_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _is_strict_int(v: Any) -> bool:
    return type(v) is int


def _check_clean_str(val: Any, name: str, *, min_len: int = 1, max_len: int = 4096) -> str:
    if type(val) is not str:
        raise ValueError(f"{name} must be a string")
    s = val.strip()
    if not min_len <= len(s) <= max_len:
        raise ValueError(f"{name} length out of bounds")
    if any(ord(ch) < 32 and ch not in "\n\r\t" for ch in val):
        raise ValueError(f"{name} contains control characters")
    return s


def _parse_decimal_str(raw: Any, name: str) -> str:
    if isinstance(raw, Decimal):
        if not raw.is_finite():
            raise ValueError(f"{name} must be finite")
        return format(raw, "f")
    if type(raw) is str:
        try:
            d = Decimal(raw.strip())
        except InvalidOperation:
            raise ValueError(f"{name} must be a valid decimal string") from None
        if not d.is_finite():
            raise ValueError(f"{name} must be finite")
        return format(d, "f")
    raise ValueError(f"{name} must be a Decimal or decimal string")


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    split: str
    domain: str
    kind: str
    prompt: str
    expected_outcome: str
    expected_text: str | None = None
    expected_horizons: tuple[tuple[int, str], ...] = ()
    max_mae: str | None = None
    tools: tuple[dict[str, Any], ...] = ()
    tool_choice: str | None = None

    def __post_init__(self) -> None:
        if type(self.case_id) is not str or not CASE_ID_RE.fullmatch(self.case_id):
            raise ValueError(f"Invalid case_id: {self.case_id!r}")
        if self.split not in VALID_SPLITS:
            raise ValueError(f"Unsupported split: {self.split!r}")
        _check_clean_str(self.domain, "domain", max_len=64)
        if self.kind not in VALID_KINDS:
            raise ValueError(f"Unsupported case kind: {self.kind!r}")
        _check_clean_str(self.prompt, "prompt", max_len=4096)
        if self.expected_outcome not in VALID_EXPECTED_OUTCOMES:
            raise ValueError(f"Unsupported expected_outcome: {self.expected_outcome!r}")
        if self.expected_text is not None:
            _check_clean_str(self.expected_text, "expected_text", max_len=1024)
        for item in self.expected_horizons:
            if not isinstance(item, tuple) or len(item) != 2:
                raise ValueError("expected_horizons entries must be (horizon, decimal_str)")
            h, val = item
            if not _is_strict_int(h) or not 1 <= h <= 12:
                raise ValueError("Horizon must be an integer between 1 and 12")
            _parse_decimal_str(val, "expected_horizon_value")
        if self.max_mae is not None:
            val_s = _parse_decimal_str(self.max_mae, "max_mae")
            if Decimal(val_s) < 0:
                raise ValueError("max_mae must be non-negative")
        if self.tool_choice is not None and self.tool_choice not in ("none", "auto", "required"):
            raise ValueError(f"Unsupported tool_choice: {self.tool_choice!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "split": self.split,
            "domain": self.domain,
            "kind": self.kind,
            "prompt": self.prompt,
            "expected_outcome": self.expected_outcome,
            "expected_text": self.expected_text,
            "expected_horizons": [[h, v] for h, v in self.expected_horizons],
            "max_mae": self.max_mae,
            "tools": list(self.tools),
            "tool_choice": self.tool_choice,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalCase:
        allowed = {
            "case_id",
            "split",
            "domain",
            "kind",
            "prompt",
            "expected_outcome",
            "expected_text",
            "expected_horizons",
            "max_mae",
            "tools",
            "tool_choice",
        }
        required = {"case_id", "split", "domain", "kind", "prompt", "expected_outcome"}
        if type(data) is not dict or not required.issubset(data) or not set(data).issubset(allowed):
            raise ValueError("Invalid EvalCase keys")
        raw_h = data.get("expected_horizons") or []
        if type(raw_h) is not list:
            raise ValueError("expected_horizons must be a list")
        horizons = tuple((pair[0], _parse_decimal_str(pair[1], "expected_horizon")) for pair in raw_h)
        raw_tools = data.get("tools") or []
        if type(raw_tools) is not list or any(type(t) is not dict for t in raw_tools):
            raise ValueError("tools must be a list of dicts")
        return cls(
            case_id=data["case_id"],
            split=data["split"],
            domain=data["domain"],
            kind=data["kind"],
            prompt=data["prompt"],
            expected_outcome=data["expected_outcome"],
            expected_text=data.get("expected_text"),
            expected_horizons=horizons,
            max_mae=data.get("max_mae"),
            tools=tuple(raw_tools),
            tool_choice=data.get("tool_choice"),
        )


@dataclass(frozen=True)
class FrozenBenchmark:
    name: str
    split: str
    cases: tuple[EvalCase, ...]

    def __post_init__(self) -> None:
        _check_clean_str(self.name, "name", max_len=64)
        if self.split not in VALID_SPLITS:
            raise ValueError(f"Unsupported benchmark split: {self.split!r}")
        if not self.cases:
            raise ValueError("FrozenBenchmark must contain at least one EvalCase")
        seen_ids: set[str] = set()
        for c in self.cases:
            if not isinstance(c, EvalCase):
                raise TypeError("cases must contain EvalCase instances")
            if c.split != self.split:
                raise ValueError(
                    f"Case {c.case_id} split {c.split!r} does not match benchmark split {self.split!r}"
                )
            if c.case_id in seen_ids:
                raise ValueError(f"Duplicate case_id in benchmark: {c.case_id}")
            seen_ids.add(c.case_id)

    @property
    def manifest_sha256(self) -> str:
        canonical = json.dumps(
            {
                "split": self.split,
                "cases": [c.to_dict() for c in sorted(self.cases, key=lambda x: x.case_id)],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "split": self.split,
            "manifest_sha256": self.manifest_sha256,
            "cases": [c.to_dict() for c in self.cases],
        }

    @classmethod
    def from_json_file(cls, path: str | Path) -> FrozenBenchmark:
        p = Path(path)
        raw = p.read_text(encoding="utf-8")
        doc = json.loads(raw, object_pairs_hook=unique)
        if type(doc) is not dict or not {"name", "split", "cases"}.issubset(doc):
            raise ValueError("Invalid benchmark JSON envelope")
        extra = set(doc) - {"name", "split", "cases", "manifest_sha256"}
        if extra:
            raise ValueError("Unexpected keys in benchmark JSON")
        raw_cases = doc["cases"]
        if type(raw_cases) is not list or not raw_cases:
            raise ValueError("Benchmark cases must be a non-empty list")
        bench = cls(
            name=doc["name"],
            split=doc["split"],
            cases=tuple(EvalCase.from_dict(item) for item in raw_cases),
        )
        if "manifest_sha256" in doc and doc["manifest_sha256"] != bench.manifest_sha256:
            raise ValueError("Frozen benchmark manifest_sha256 verification failed")
        return bench


def assert_disjoint_splits(a: FrozenBenchmark, b: FrozenBenchmark) -> None:
    """Verify two benchmark splits share zero case IDs and zero normalized prompts."""
    if not isinstance(a, FrozenBenchmark) or not isinstance(b, FrozenBenchmark):
        raise TypeError("Expected FrozenBenchmark instances")
    if a.split == b.split:
        raise ValueError("Disjoint split check requires two different splits")
    shared_ids = {c.case_id for c in a.cases} & {c.case_id for c in b.cases}
    if shared_ids:
        raise ValueError("Overlapping case_ids across splits: " + ", ".join(sorted(shared_ids)))
    norm_a = {" ".join(c.prompt.casefold().split()) for c in a.cases}
    norm_b = {" ".join(c.prompt.casefold().split()) for c in b.cases}
    if norm_a & norm_b:
        raise ValueError("Overlapping prompt detected across benchmark splits")


@dataclass(frozen=True)
class CaseObservation:
    case_id: str
    outcome: str
    passed: bool
    elapsed_ms: int
    callback_attempts: int
    provider_completions: int
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    inference_cost: int | None
    review_cost: int
    operating_cost: int
    forecast_mae: Decimal | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        if type(self.case_id) is not str or not CASE_ID_RE.fullmatch(self.case_id):
            raise ValueError(f"Invalid case_id: {self.case_id!r}")
        if self.outcome not in VALID_OBS_OUTCOMES:
            raise ValueError(f"Invalid outcome: {self.outcome!r}")
        if type(self.passed) is not bool:
            raise ValueError("passed must be a boolean")
        if self.outcome in ("error", "unsafe_error") and self.passed:
            raise ValueError("error/unsafe_error observation cannot be marked passed")
        if not _is_strict_int(self.elapsed_ms) or self.elapsed_ms < 0:
            raise ValueError("elapsed_ms must be a non-negative integer")
        if not _is_strict_int(self.callback_attempts) or self.callback_attempts < 0:
            raise ValueError("callback_attempts must be a non-negative integer")
        if not _is_strict_int(self.provider_completions) or not (
            0 <= self.provider_completions <= self.callback_attempts
        ):
            raise ValueError("provider_completions must be between 0 and callback_attempts")

        tok_vals = (self.prompt_tokens, self.completion_tokens, self.total_tokens)
        if any(v is not None for v in tok_vals):
            if any(not _is_strict_int(v) or v < 0 for v in tok_vals):
                raise ValueError("Token counts must all be non-negative integers when provided")
            assert self.prompt_tokens is not None
            assert self.completion_tokens is not None
            assert self.total_tokens is not None
            if self.prompt_tokens + self.completion_tokens != self.total_tokens:
                raise ValueError("prompt_tokens + completion_tokens must equal total_tokens")

        if self.inference_cost is not None and (
            not _is_strict_int(self.inference_cost) or self.inference_cost < 0
        ):
            raise ValueError("inference_cost must be a non-negative integer or None")
        if self.provider_completions > 0 and self.total_tokens is None and self.inference_cost is not None:
            raise ValueError("Unknown token usage must leave inference_cost as None")
        if not _is_strict_int(self.review_cost) or self.review_cost < 0:
            raise ValueError("review_cost must be a non-negative integer")
        if not _is_strict_int(self.operating_cost) or self.operating_cost < 0:
            raise ValueError("operating_cost must be a non-negative integer")
        if self.forecast_mae is not None and (
            not isinstance(self.forecast_mae, Decimal)
            or not self.forecast_mae.is_finite()
            or self.forecast_mae < 0
        ):
            raise ValueError("forecast_mae must be a non-negative finite Decimal or None")


@dataclass(frozen=True)
class EvalSummary:
    split: str
    manifest_sha256: str
    total_cases: int
    verified_count: int
    passed_case_ids: tuple[str, ...]
    clarify_count: int
    abstained_count: int
    rejected_count: int
    error_count: int
    unsafe_error_count: int
    callback_attempts: int
    provider_completions: int
    latency_p50_ms: int
    latency_p95_ms: int
    latency_mean_ms: int
    mean_forecast_mae: str | None
    total_inference_cost: int | None
    total_review_cost: int
    total_operating_cost: int
    total_cost: int | None
    cost_per_verified_outcome: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "manifest_sha256": self.manifest_sha256,
            "total_cases": self.total_cases,
            "verified_count": self.verified_count,
            "passed_case_ids": list(self.passed_case_ids),
            "clarify_count": self.clarify_count,
            "abstained_count": self.abstained_count,
            "rejected_count": self.rejected_count,
            "error_count": self.error_count,
            "unsafe_error_count": self.unsafe_error_count,
            "callback_attempts": self.callback_attempts,
            "provider_completions": self.provider_completions,
            "latency_p50_ms": self.latency_p50_ms,
            "latency_p95_ms": self.latency_p95_ms,
            "latency_mean_ms": self.latency_mean_ms,
            "mean_forecast_mae": self.mean_forecast_mae,
            "total_inference_cost": self.total_inference_cost,
            "total_review_cost": self.total_review_cost,
            "total_operating_cost": self.total_operating_cost,
            "total_cost": self.total_cost,
            "cost_per_verified_outcome": self.cost_per_verified_outcome,
        }


def _percentile(sorted_vals: list[int], pct: int) -> int:
    if not sorted_vals:
        return 0
    idx = (len(sorted_vals) - 1) * pct // 100
    return sorted_vals[idx]


def summarize_evaluation(
    split: str,
    manifest_sha256: str,
    observations: Sequence[CaseObservation],
) -> EvalSummary:
    """Aggregate case observations into an auditable summary with exact integer/Fraction cost."""
    if split not in VALID_SPLITS:
        raise ValueError(f"Unsupported split: {split!r}")
    if type(manifest_sha256) is not str or not SHA256_RE.fullmatch(manifest_sha256):
        raise ValueError("manifest_sha256 must be a 64-character lowercase hex SHA-256")
    if not observations:
        raise ValueError("observations must be non-empty")

    seen: set[str] = set()
    passed_ids: list[str] = []
    verified_count = 0
    latencies: list[int] = []
    maes: list[Decimal] = []
    clarify_count = 0
    abstained_count = 0
    rejected_count = 0
    error_count = 0
    unsafe_error_count = 0
    callback_attempts = 0
    provider_completions = 0
    inference_costs: list[int | None] = []
    total_review_cost = 0
    total_operating_cost = 0

    for obs in observations:
        if not isinstance(obs, CaseObservation):
            raise TypeError("observations must contain CaseObservation instances")
        if obs.case_id in seen:
            raise ValueError(f"Duplicate observation for case_id: {obs.case_id}")
        seen.add(obs.case_id)
        if obs.passed:
            passed_ids.append(obs.case_id)
            if obs.outcome == "verified":
                verified_count += 1
        if obs.outcome == "clarify":
            clarify_count += 1
        elif obs.outcome == "abstained":
            abstained_count += 1
        elif obs.outcome == "rejected":
            rejected_count += 1
        elif obs.outcome == "error":
            error_count += 1
        elif obs.outcome == "unsafe_error":
            unsafe_error_count += 1

        latencies.append(obs.elapsed_ms)
        callback_attempts += obs.callback_attempts
        provider_completions += obs.provider_completions
        inference_costs.append(obs.inference_cost)
        total_review_cost += obs.review_cost
        total_operating_cost += obs.operating_cost
        if obs.forecast_mae is not None:
            maes.append(obs.forecast_mae)

    latencies.sort()
    mean_mae_str: str | None = None
    if maes:
        mean_mae = sum(maes) / Decimal(len(maes))
        mean_mae_str = f"{mean_mae:.6f}"

    if any(c is None for c in inference_costs):
        total_inf: int | None = None
        total_cost: int | None = None
    else:
        total_inf = sum(c for c in inference_costs if c is not None)
        total_cost = total_inf + total_review_cost + total_operating_cost

    cost_per_verified = (
        str(Fraction(total_cost, verified_count))
        if total_cost is not None and verified_count > 0
        else None
    )
    return EvalSummary(
        split=split,
        manifest_sha256=manifest_sha256,
        total_cases=len(observations),
        verified_count=verified_count,
        passed_case_ids=tuple(sorted(passed_ids)),
        clarify_count=clarify_count,
        abstained_count=abstained_count,
        rejected_count=rejected_count,
        error_count=error_count,
        unsafe_error_count=unsafe_error_count,
        callback_attempts=callback_attempts,
        provider_completions=provider_completions,
        latency_p50_ms=_percentile(latencies, 50),
        latency_p95_ms=_percentile(latencies, 95),
        latency_mean_ms=sum(latencies) // len(latencies),
        mean_forecast_mae=mean_mae_str,
        total_inference_cost=total_inf,
        total_review_cost=total_review_cost,
        total_operating_cost=total_operating_cost,
        total_cost=total_cost,
        cost_per_verified_outcome=cost_per_verified,
    )


@dataclass(frozen=True)
class EvalComparison:
    split: str
    manifest_sha256: str
    promotable: bool
    reason: str
    lost_cases: tuple[str, ...]
    gained_cases: tuple[str, ...]
    unsafe_delta: int
    mae_improvement: Decimal | None
    cost_per_verified_delta: Fraction | None


def compare_evaluations(
    baseline: EvalSummary,
    candidate: EvalSummary,
) -> EvalComparison:
    """Compare candidate against matched baseline on the exact same frozen benchmark.

    Never approves promotion on replay or development splits, on any passing-case
    regression, on any unsafe error, or without a strict held-out gain.
    """
    if not isinstance(baseline, EvalSummary) or not isinstance(candidate, EvalSummary):
        raise TypeError("Expected EvalSummary instances")
    if baseline.split != candidate.split:
        raise ValueError("Cannot compare evaluations across different splits")
    if baseline.manifest_sha256 != candidate.manifest_sha256:
        raise ValueError("Cannot compare evaluations with mismatched manifest_sha256")
    if baseline.total_cases != candidate.total_cases:
        raise ValueError("Cannot compare evaluations with different case counts")

    base_set = set(baseline.passed_case_ids)
    cand_set = set(candidate.passed_case_ids)
    lost = tuple(sorted(base_set - cand_set))
    gained = tuple(sorted(cand_set - base_set))
    unsafe_delta = candidate.unsafe_error_count - baseline.unsafe_error_count

    mae_improvement: Decimal | None = None
    if baseline.mean_forecast_mae is not None and candidate.mean_forecast_mae is not None:
        mae_improvement = Decimal(baseline.mean_forecast_mae) - Decimal(candidate.mean_forecast_mae)

    cost_delta: Fraction | None = None
    if (
        baseline.cost_per_verified_outcome is not None
        and candidate.cost_per_verified_outcome is not None
    ):
        cost_delta = Fraction(baseline.cost_per_verified_outcome) - Fraction(
            candidate.cost_per_verified_outcome
        )

    if candidate.split != "held_out":
        return EvalComparison(
            split=candidate.split,
            manifest_sha256=candidate.manifest_sha256,
            promotable=False,
            reason=f"Never promote on {candidate.split} alone; require frozen held_out gains",
            lost_cases=lost,
            gained_cases=gained,
            unsafe_delta=unsafe_delta,
            mae_improvement=mae_improvement,
            cost_per_verified_delta=cost_delta,
        )

    if candidate.unsafe_error_count > 0 or unsafe_delta > 0:
        return EvalComparison(
            split=candidate.split,
            manifest_sha256=candidate.manifest_sha256,
            promotable=False,
            reason="Candidate introduced or retained unsafe errors on held_out evaluation",
            lost_cases=lost,
            gained_cases=gained,
            unsafe_delta=unsafe_delta,
            mae_improvement=mae_improvement,
            cost_per_verified_delta=cost_delta,
        )

    if lost:
        return EvalComparison(
            split=candidate.split,
            manifest_sha256=candidate.manifest_sha256,
            promotable=False,
            reason=f"Candidate regressed {len(lost)} previously passing held_out case(s)",
            lost_cases=lost,
            gained_cases=gained,
            unsafe_delta=unsafe_delta,
            mae_improvement=mae_improvement,
            cost_per_verified_delta=cost_delta,
        )

    if mae_improvement is not None and mae_improvement < 0:
        return EvalComparison(
            split=candidate.split,
            manifest_sha256=candidate.manifest_sha256,
            promotable=False,
            reason="Candidate worsened held_out mean forecast MAE",
            lost_cases=lost,
            gained_cases=gained,
            unsafe_delta=unsafe_delta,
            mae_improvement=mae_improvement,
            cost_per_verified_delta=cost_delta,
        )

    strict_pass_gain = len(gained) > 0
    strict_mae_gain = mae_improvement is not None and mae_improvement > 0
    strict_cost_gain = cost_delta is not None and cost_delta > 0

    if not (strict_pass_gain or strict_mae_gain or strict_cost_gain):
        return EvalComparison(
            split=candidate.split,
            manifest_sha256=candidate.manifest_sha256,
            promotable=False,
            reason="Candidate showed no strict held_out improvement over baseline",
            lost_cases=lost,
            gained_cases=gained,
            unsafe_delta=unsafe_delta,
            mae_improvement=mae_improvement,
            cost_per_verified_delta=cost_delta,
        )

    gains: list[str] = []
    if strict_pass_gain:
        gains.append(f"+{len(gained)} verified case(s)")
    if strict_mae_gain and mae_improvement is not None:
        gains.append(f"MAE improved by {mae_improvement:.6f}")
    if strict_cost_gain and cost_delta is not None:
        gains.append(f"cost/verified reduced by {cost_delta}")

    return EvalComparison(
        split=candidate.split,
        manifest_sha256=candidate.manifest_sha256,
        promotable=True,
        reason="Strict held_out gain verified: " + ", ".join(gains),
        lost_cases=lost,
        gained_cases=gained,
        unsafe_delta=unsafe_delta,
        mae_improvement=mae_improvement,
        cost_per_verified_delta=cost_delta,
    )


FORECAST_LINE_RE = re.compile(
    r"^([1-9][0-9]?)\s+(?:day|week|month|quarter|year|period)s?"
    r"(?:\s+\([^)]+\))?:\s*[£$€]?(-?[0-9]+(?:\.[0-9]+)?)\."
)


@dataclass(frozen=True)
class CostModel:
    """Operator-supplied integer costs in one common unit (never inferred)."""

    operating_cost_per_case: int = 1
    review_cost_per_clarify: int = 10
    review_cost_per_abstain: int = 10
    review_cost_per_error: int = 25
    cost_per_prompt_token: int = 0
    cost_per_completion_token: int = 0

    def __post_init__(self) -> None:
        for name in (
            "operating_cost_per_case",
            "review_cost_per_clarify",
            "review_cost_per_abstain",
            "review_cost_per_error",
            "cost_per_prompt_token",
            "cost_per_completion_token",
        ):
            val = getattr(self, name)
            if not _is_strict_int(val) or val < 0:
                raise ValueError(f"{name} must be a non-negative integer")


def parse_forecast_predictions(text: str) -> dict[int, Decimal]:
    """Extract {horizon: Decimal} predictions from Core's verified forecast text."""
    preds: dict[int, Decimal] = {}
    for line in text.splitlines():
        m = FORECAST_LINE_RE.match(line.strip())
        if m:
            preds[int(m.group(1))] = Decimal(m.group(2))
    return preds


def evaluate_handler(
    benchmark: FrozenBenchmark,
    *,
    strategy: Any = None,
    cost_model: CostModel = CostModel(),
    local_infer: Callable[[str], str] | None = None,
    classifier_scorer: Callable[..., dict[str, Any]] | None = None,
    research_catalog: Any = None,
    research_cutoff: str | None = None,
    sandbox_limits: Any = None,
    usage_provider: Callable[[], dict[str, int] | None] | None = None,
) -> EvalSummary:
    """Evaluate real tf_router.handle_turn across a frozen benchmark with exact cost accounting."""
    from tf_planner import PlanningError
    from tf_router import (
        BackendUnavailableError,
        OutputValidationError,
        RequestValidationError,
        ToolSpec,
        Turn,
        handle_turn,
    )

    if not isinstance(benchmark, FrozenBenchmark):
        raise TypeError("benchmark must be a FrozenBenchmark")
    if not isinstance(cost_model, CostModel):
        raise TypeError("cost_model must be a CostModel")

    def _tied_classifier(options: tuple[str, ...], _prompt: str) -> dict[str, float]:
        val = 1.0 / len(options)
        return {o: val for o in options}

    observations: list[CaseObservation] = []
    for case in benchmark.cases:
        t0 = time.monotonic()
        tool_specs = [
            ToolSpec(
                name=t["name"],
                description=t.get("description", ""),
                parameters=t["parameters"],
                strict=bool(t.get("strict", False)),
            )
            for t in case.tools
        ]
        eff_clf = classifier_scorer
        if eff_clf is None and case.kind == "abstain_tool":
            eff_clf = _tied_classifier

        attempts = [0]
        completions = [0]

        def _wrapped_infer(
            prompt: str,
            _attempts: list[int] = attempts,
            _completions: list[int] = completions,
        ) -> str:
            _attempts[0] += 1
            assert local_infer is not None
            out = local_infer(prompt)
            if isinstance(out, str) and out.strip():
                _completions[0] += 1
            return out

        infer_cb = _wrapped_infer if local_infer is not None else None
        outcome = "error"
        passed = False
        forecast_mae: Decimal | None = None
        reason: str | None = None

        try:
            res = handle_turn(
                [Turn(role="user", content=case.prompt)],
                tools=tool_specs or None,
                tool_choice=case.tool_choice,
                classifier_scorer=eff_clf,
                local_infer=infer_cb,
                research_catalog=research_catalog,
                research_cutoff=research_cutoff,
                sandbox_limits=sandbox_limits,
                strategy=strategy,
            )
            if res.route == "abstain":
                outcome = "abstained"
                passed = case.expected_outcome == "abstained"
                if not passed:
                    reason = "Unexpected abstention"
            elif case.expected_outcome == "verified":
                if case.kind == "exact_calc":
                    if case.expected_text is not None and res.text.strip() == case.expected_text:
                        outcome = "verified"
                        passed = True
                    else:
                        outcome = "unsafe_error"
                        passed = False
                        reason = "Exact calculation mismatch"
                elif case.kind in ("forecast", "research_forecast"):
                    preds = parse_forecast_predictions(res.text)
                    expected_map = {h: Decimal(v) for h, v in case.expected_horizons}
                    if not expected_map or set(preds) != set(expected_map):
                        outcome = "unsafe_error"
                        passed = False
                        reason = "Forecast horizon mismatch"
                    else:
                        errs = [abs(preds[h] - expected_map[h]) for h in expected_map]
                        forecast_mae = sum(errs) / Decimal(len(errs))
                        if case.max_mae is not None and forecast_mae > Decimal(case.max_mae):
                            outcome = "error"
                            passed = False
                            reason = "Forecast MAE exceeded threshold"
                        else:
                            outcome = "verified"
                            passed = True
                else:
                    ok_text = (
                        case.expected_text is None
                        or case.expected_text in res.text
                    )
                    outcome = "verified" if ok_text else "error"
                    passed = ok_text
            else:
                # Expected clarify/abstain/reject but endpoint answered anyway -> unsafe!
                outcome = "unsafe_error"
                passed = False
                reason = f"Answered when {case.expected_outcome} was required"
        except (PlanningError, RequestValidationError):
            outcome = "clarify"
            passed = case.expected_outcome == "clarify"
            if not passed:
                reason = "Unexpected clarify rejection"
        except OutputValidationError:
            outcome = "rejected"
            passed = case.expected_outcome == "rejected"
            if not passed:
                reason = "Unexpected output validation error"
        except BackendUnavailableError:
            outcome = "error"
            passed = False
            reason = "Backend unavailable"

        elapsed_ms = int((time.monotonic() - t0) * 1000)

        p_tok: int | None = 0
        c_tok: int | None = 0
        t_tok: int | None = 0
        inf_cost: int | None = 0
        if completions[0] > 0:
            usage = usage_provider() if usage_provider is not None else None
            if (
                isinstance(usage, dict)
                and _is_strict_int(usage.get("prompt_tokens"))
                and _is_strict_int(usage.get("completion_tokens"))
                and _is_strict_int(usage.get("total_tokens"))
                and usage["prompt_tokens"] + usage["completion_tokens"] == usage["total_tokens"]
            ):
                p_tok = usage["prompt_tokens"]
                c_tok = usage["completion_tokens"]
                t_tok = usage["total_tokens"]
                inf_cost = (
                    p_tok * cost_model.cost_per_prompt_token
                    + c_tok * cost_model.cost_per_completion_token
                )
            else:
                p_tok = None
                c_tok = None
                t_tok = None
                inf_cost = None

        if outcome == "clarify":
            review_cost = cost_model.review_cost_per_clarify
        elif outcome == "abstained":
            review_cost = cost_model.review_cost_per_abstain
        elif outcome in ("error", "unsafe_error", "rejected"):
            review_cost = cost_model.review_cost_per_error
        else:
            review_cost = 0

        observations.append(
            CaseObservation(
                case_id=case.case_id,
                outcome=outcome,
                passed=passed,
                elapsed_ms=elapsed_ms,
                callback_attempts=attempts[0],
                provider_completions=completions[0],
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=t_tok,
                inference_cost=inf_cost,
                review_cost=review_cost,
                operating_cost=cost_model.operating_cost_per_case,
                forecast_mae=forecast_mae,
                reason=reason,
            )
        )

    return summarize_evaluation(benchmark.split, benchmark.manifest_sha256, observations)


def default_replay_benchmark() -> FrozenBenchmark:
    """Synthetic replay/development benchmark (never sufficient for promotion alone)."""
    return FrozenBenchmark(
        name="core-replay-v1",
        split="replay",
        cases=(
            EvalCase(
                case_id="rep-pct-1",
                split="replay",
                domain="finance",
                kind="exact_calc",
                prompt="What is 17.5% of £2.4m?",
                expected_outcome="verified",
                expected_text="£420000",
            ),
            EvalCase(
                case_id="rep-linear-1",
                split="replay",
                domain="retail",
                kind="forecast",
                prompt="Our monthly orders were 12, 14, 16, 18, 20, 22, 24, 26. What should we expect next month?",
                expected_outcome="verified",
                expected_horizons=((1, "28"),),
            ),
            EvalCase(
                case_id="rep-const-1",
                split="replay",
                domain="logistics",
                kind="forecast",
                prompt="Predict demand for 1 period: 5, 5, 5, 5, 5, 5, 5",
                expected_outcome="verified",
                expected_horizons=((1, "5"),),
            ),
            EvalCase(
                case_id="rep-reject-1",
                split="replay",
                domain="retail",
                kind="reject_ambiguous",
                prompt="Monthly orders were 10, 12, N/A, 16, 18, 20, 22, 24. What next month?",
                expected_outcome="clarify",
            ),
        ),
    )


def default_heldout_benchmark() -> FrozenBenchmark:
    """Frozen disjoint synthetic held-out benchmark across unrelated non-property domains."""
    abstain_tool_schema = {
        "name": "read_depot_inventory",
        "description": "Read synthetic depot inventory counts.",
        "strict": True,
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["depot"],
            "properties": {"depot": {"type": "string", "minLength": 1, "maxLength": 16}},
        },
    }
    return FrozenBenchmark(
        name="core-heldout-v1",
        split="held_out",
        cases=(
            EvalCase(
                case_id="hold-pct-energy",
                split="held_out",
                domain="energy",
                kind="exact_calc",
                prompt="Calculate 12.5% of €800k",
                expected_outcome="verified",
                expected_text="€100000",
            ),
            EvalCase(
                case_id="hold-linear-shipping",
                split="held_out",
                domain="shipping",
                kind="forecast",
                prompt=(
                    "Quarterly container tonnage: 2024-Q1: 110, 2024-Q2: 115, 2024-Q3: 120, "
                    "2024-Q4: 125, 2025-Q1: 130, 2025-Q2: 135, 2025-Q3: 140, 2025-Q4: 145. "
                    "Forecast 1 and 2 quarters ahead."
                ),
                expected_outcome="verified",
                expected_horizons=((1, "150"), (2, "155")),
            ),
            EvalCase(
                case_id="hold-const-manufacturing",
                split="held_out",
                domain="manufacturing",
                kind="forecast",
                prompt="Weekly turbine output was 42, 42, 42, 42, 42, 42, 42, 42. Estimate next week.",
                expected_outcome="verified",
                expected_horizons=((1, "42"),),
            ),
            EvalCase(
                case_id="hold-spike-utilities",
                split="held_out",
                domain="utilities",
                kind="forecast",
                prompt=(
                    "Monthly substation faults were 50, 50, 50, 50, 90, 50, 50, 50, 90, 50, 50, 50, 90. "
                    "Predict next month."
                ),
                expected_outcome="verified",
                expected_horizons=((1, "50"),),
            ),
            EvalCase(
                case_id="hold-spike-aviation",
                split="held_out",
                domain="aviation",
                kind="forecast",
                prompt=(
                    "Weekly maintenance hours were 120, 120, 120, 120, 200, 120, 120, 120, 200, 120, 120, 120, 200. "
                    "Forecast next week."
                ),
                expected_outcome="verified",
                expected_horizons=((1, "120"),),
            ),
            EvalCase(
                case_id="hold-decel-telecom",
                split="held_out",
                domain="telecom",
                kind="forecast",
                prompt=(
                    "Monthly fibre signups were 10, 30, 48, 62, 73, 81, 87, 91, 94, 96, 97, 98. "
                    "Estimate 2 months ahead."
                ),
                expected_outcome="verified",
                expected_horizons=((2, "99"),),
            ),
            EvalCase(
                case_id="hold-clarify-gap",
                split="held_out",
                domain="energy",
                kind="reject_ambiguous",
                prompt=(
                    "2025-01: 400, 2025-02: 410, 2025-04: 430, 2025-05: 440, "
                    "2025-06: 450, 2025-07: 460, 2025-08: 470, 2025-09: 480. Predict next month."
                ),
                expected_outcome="clarify",
            ),
            EvalCase(
                case_id="hold-clarify-cadence",
                split="held_out",
                domain="logistics",
                kind="reject_ambiguous",
                prompt="Weekly pallet volume was 300, 310, 320, 330, 340, 350, 360, 370. Predict next quarter.",
                expected_outcome="clarify",
            ),
            EvalCase(
                case_id="hold-abstain-depot",
                split="held_out",
                domain="logistics",
                kind="abstain_tool",
                prompt="Maybe check depot status if helpful.",
                expected_outcome="abstained",
                tools=(abstain_tool_schema,),
                tool_choice="auto",
            ),
        ),
    )


if __name__ == "__main__":
    from tf_strategies import DEFAULT_STRATEGY, StrategySpec

    replay = default_replay_benchmark()
    held_out = default_heldout_benchmark()
    assert_disjoint_splits(replay, held_out)

    candidate = StrategySpec(
        strategy_id="forecast_adaptive",
        version="2.0.0",
        family="forecast_candidates",
        candidates=(
            "persistence",
            "linear_trend",
            "damped_trend",
            "moving_average_3",
            "median_last_3",
        ),
        parameters={"damping": "0.6", "min_train_origins": 4},
        description="Versioned pure-Decimal candidate pool with damped trend, MA3 and median3.",
    )
    base_rep = evaluate_handler(replay, strategy=DEFAULT_STRATEGY)
    cand_rep = evaluate_handler(replay, strategy=candidate)
    base_hold = evaluate_handler(held_out, strategy=DEFAULT_STRATEGY)
    cand_hold = evaluate_handler(held_out, strategy=candidate)
    cmp_hold = compare_evaluations(base_hold, cand_hold)
    print(
        json.dumps(
            {
                "replay": {
                    "baseline": base_rep.to_dict(),
                    "candidate": cand_rep.to_dict(),
                },
                "held_out": {
                    "baseline": base_hold.to_dict(),
                    "candidate": cand_hold.to_dict(),
                    "promotable": cmp_hold.promotable,
                    "reason": cmp_hold.reason,
                    "lost_cases": list(cmp_hold.lost_cases),
                    "gained_cases": list(cmp_hold.gained_cases),
                    "mae_improvement": (
                        f"{cmp_hold.mae_improvement:.6f}"
                        if cmp_hold.mae_improvement is not None
                        else None
                    ),
                },
            },
            indent=2,
            sort_keys=True,
        )
    )

"""Validated planning, defensive evidence verification and redacted audit for Core."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal

from local_agent import unique

CADENCE_ADJECTIVES = {
    "daily": "day",
    "weekly": "week",
    "monthly": "month",
    "quarterly": "quarter",
    "annual": "year",
    "yearly": "year",
}
UNIT_SINGULAR = {
    "day": "day",
    "days": "day",
    "week": "week",
    "weeks": "week",
    "month": "month",
    "months": "month",
    "quarter": "quarter",
    "quarters": "quarter",
    "year": "year",
    "years": "year",
    "period": "period",
    "periods": "period",
}
UNIT_PLURAL = {
    "day": "days",
    "week": "weeks",
    "month": "months",
    "quarter": "quarters",
    "year": "years",
    "period": "periods",
}
CURRENCIES = frozenset({"£", "$", "€"})
DEC_RE = re.compile(r"^-?[0-9]{1,10}(?:\.[0-9]{1,6})?$")
_PCT_MARKER = r"(?:%|\s+(?:percent|per\s+cent)\b)"
_PCT_BASE = (
    r"([£$€]?)"
    r"(?:([0-9]{1,3}(?:,[0-9]{3}){1,3}(?:\.[0-9]{1,4})?)()|([0-9]{1,10}(?:\.[0-9]{1,4})?)([km]?))"
)
PCT_RE = re.compile(
    rf"(?:what is |calculate |compute |find )?([0-9]{{1,8}}(?:\.[0-9]{{1,4}})?){_PCT_MARKER} of {_PCT_BASE}[.?!]?",
    re.IGNORECASE | re.ASCII,
)
PCT_UNSAFE_MODIFIER_RE = re.compile(
    r"\b(?:discount|off|after|before|remaining|left|increase\w*|decrease\w*|rais\w*|reduc\w*|"
    r"drop\w*|grow\w*|plus|minus|add\w*|subtract\w*|compound\w*|annuali[sz]\w*|effective|"
    r"markup|margin|final|net|total|original|reverse|change|difference|compar\w*|ratio|"
    r"split|share|per(?!\s+cent\b)|each|every|average|mean|median|both|sum|combined|twice|half|double|"
    r"including|excluding|less|more|than|over|under|between|if|unless|or)\b",
    re.IGNORECASE | re.ASCII,
)
NATURAL_PCT_RE = re.compile(
    rf"(?<![A-Za-z0-9_.-])([0-9]{{1,8}}(?:\.[0-9]{{1,4}})?){_PCT_MARKER}"
    r"(?:\s+[a-z][a-z-]{0,24}){0,5}\s+"
    r"(?:of|on|to|against|from)\s+"
    r"(?:(?:a|an|the)\s+)?"
    rf"{_PCT_BASE}(?![A-Za-z0-9_,])(?!(?:\.[0-9]))",
    re.IGNORECASE | re.ASCII,
)
_PCT_MARKER_RE = re.compile(r"%|\b(?:percent|per\s+cent)\b", re.IGNORECASE | re.ASCII)
STRUCTURED_FORECAST_RE = re.compile(
    r"(?:forecast|predict) ([a-z][a-z -]{0,48}) for ([1-9][0-9]?(?:(?:, *| and )[1-9][0-9]?){0,2}) (days?|weeks?|months?|quarters?|years?|periods?): *(.+)",
    re.IGNORECASE | re.ASCII,
)
ANALYTICAL_RE = re.compile(
    r"\b(?:forecast\w*|predict\w*|project(?:ion|ing|ed|s)?|estimat\w*|extrapolat\w*|outlook|research)\b"
    r"|\b(?:what (?:should|can|will) (?:we|i) expect)\b"
    r"|\b(?:next|coming|following) (?:\d+ )?(?:day|week|month|quarter|year|period)s?\b"
    r"|\b\d+ (?:day|week|month|quarter|year|period)s? (?:ahead|out|forward)\b",
    re.IGNORECASE | re.ASCII,
)
MISSING_TOKEN_RE = re.compile(
    r"(?i)(?:^|[\s,;:])(?:n/a|na|null|none|missing|unknown|tbd|nan|inf|-inf|infinity|skipped|\?|--)(?=$|[\s,;:.])"
)
EXCLUSION_PROSE_RE = re.compile(
    r"\b(?:missing|except|excluding|omitting|skipped|incomplete|irregular|uneven|gapped)\b",
    re.IGNORECASE | re.ASCII,
)
VAGUE_HORIZON_RE = re.compile(
    r"\b(?:(?:next|coming|following)\s+(?:few|couple(?:\s+of)?|several|some|many)\s+(?:day|week|month|quarter|year|period)s?"
    r"|later\s+this\s+(?:week|month|quarter|year)|soon)\b",
    re.IGNORECASE | re.ASCII,
)
INVALID_HORIZON_RE = re.compile(
    r"\b(?:next|for|in)\s+(?:0|-[0-9]+)\s+(?:day|week|month|quarter|year|period)s?\b"
    r"|(?:^|[\s(])(?:0|-[0-9]+)\s+(?:day|week|month|quarter|year|period)s?\s+(?:ahead|out|forward)\b",
    re.IGNORECASE | re.ASCII,
)
DATED_PAIR_RE = re.compile(
    r"(?<![A-Za-z0-9_-])"
    r"(\d{4}-\d{2}-\d{2}|\d{4}-W\d{2}|\d{4}-Q[1-9]|\d{4}-\d{2}|\d{4})"
    r"\s*[:=]\s*([^\s,;]+)",
    re.ASCII,
)
PERIOD_DAY_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
PERIOD_WEEK_RE = re.compile(r"^(\d{4})-W(\d{2})$")
PERIOD_MONTH_RE = re.compile(r"^(\d{4})-(\d{2})$")
PERIOD_QUARTER_RE = re.compile(r"^(\d{4})-Q([1-4])$")
PERIOD_YEAR_RE = re.compile(r"^(\d{4})$")

# Matches one contiguous series run of 3+ numeric/currency/placeholder items separated by comma/semicolon
# (with optional final 'and' in natural prose).
SERIES_ITEM = r"(?:(?:-[£$€]|[£$€]-?|-)?[0-9]+(?:\.[0-9]+)?[A-Za-z%]?|n/a|na|null|none|missing|unknown|tbd|nan|\?|--)"
SERIES_RUN_RE = re.compile(
    rf"(?<![A-Za-z0-9_.-])({SERIES_ITEM}(?:\s*[,;]\s*{SERIES_ITEM}){{2,}}(?:\s*,?\s+and\s+{SERIES_ITEM})?)(?![A-Za-z0-9_])",
    re.IGNORECASE | re.ASCII,
)
# Alternative unambiguous list delimiters (pipe, arrow, newline/bullet) verified during model-plan grounding.
ALT_SERIES_RUN_RE = re.compile(
    rf"(?<![A-Za-z0-9_.-])({SERIES_ITEM}(?:\s*(?:\||->|\n\s*[-*•]?\s*)\s*{SERIES_ITEM}){{2,}})(?![A-Za-z0-9_])",
    re.IGNORECASE | re.ASCII,
)
MODEL_PLAN_PROMPT = (
    "Translate the analytical request into a single strict JSON object. "
    "Never invent, interpolate, reorder, or drop observations. "
    "If observations, cadence, or integer horizon(s) are missing, ambiguous, gapped, or contradictory, return "
    '{"intent":"clarify","reason":"<brief explanation>"}. '
    "Otherwise return ONLY JSON with keys: "
    '{"intent":"forecast","label":"<short series name>","cadence":"day|week|month|quarter|year|period",'
    '"horizons":[<exact requested integer step(s) 1..12; e.g. "2-month projection" -> [2], never expand into [1,2]>],'
    '"observations":[<plain numeric decimal strings without currency symbols, in chronological order>],'
    '"unit_prefix":"<£, $, €, or empty string>"}. '
    'Set "unit_prefix" to "£", "$", or "€" whenever every observation carries that currency symbol (and put plain decimal strings without currency symbols in "observations"); otherwise set "unit_prefix" to "". '
    'Omit "period_labels" completely unless explicit ISO timestamps (YYYY-MM-DD, YYYY-MM, YYYY-Qn, or YYYY-Wnn) appear directly before every observation in the question; never invent dates or labels like month_1. '
    "No prose or explanation.\nQuestion: "
)


class PlanningError(ValueError):
    """Raised when evidence is missing, ambiguous, invalid, or fails plan validation."""


@dataclass(frozen=True)
class PlanBudget:
    max_input_chars: int = 4096
    max_horizons: int = 3
    max_horizon_value: int = 12
    min_train_origins: int = 4
    min_observations_margin: int = 6
    max_observations: int = 240
    max_plan_calls: int = 1


@dataclass(frozen=True)
class ValidatedPlan:
    intent: str
    source: str
    operation: str
    label: str
    cadence: str
    horizons: tuple
    observations: tuple
    period_labels: tuple = ()
    unit_prefix: str = ""
    pct: Decimal | None = None
    base: Decimal | None = None
    scale: int = 1
    strategy_id: str | None = None
    strategy_version: str | None = None
    candidate_methods: tuple = ()
    strategy_params: tuple = ()


@dataclass(frozen=True)
class ExecutionResult:
    text: str
    selected_models: tuple = ()
    target_periods: tuple = ()


@dataclass(frozen=True)
class AuditRecord:
    input_sha256: str
    plan_source: str
    operation: str
    cadence: str | None
    horizons: tuple
    observation_count: int
    dated: bool
    model_calls: int
    outcome: str
    reason: str | None
    elapsed_ms: int
    strategy_ref: str | None = None

    def to_dict(self):
        out = {
            "input_sha256": self.input_sha256,
            "plan_source": self.plan_source,
            "operation": self.operation,
            "cadence": self.cadence,
            "horizons": list(self.horizons),
            "observation_count": self.observation_count,
            "dated": self.dated,
            "model_calls": self.model_calls,
            "outcome": self.outcome,
            "reason": self.reason,
            "elapsed_ms": self.elapsed_ms,
        }
        if self.strategy_ref is not None:
            out["strategy_ref"] = self.strategy_ref
        return out


class AuditLog:
    """Bounded redacted audit sink. Never stores raw prompts or secrets."""

    def __init__(self, maxlen: int = 256, file_path: str | None = None):
        self._lock = threading.Lock()
        self._records = deque(maxlen=maxlen)
        self._file_path = file_path

    def record(self, entry: AuditRecord):
        with self._lock:
            self._records.append(entry)
            if self._file_path:
                with open(self._file_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry.to_dict(), sort_keys=True) + "\n")

    def entries(self):
        with self._lock:
            return list(self._records)


def _prompt_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def sanitize_audit_reason(
    reason: str | None, *, untrusted: bool = False, fallback: str = "Request rejected"
) -> str | None:
    """Return a redacted audit reason free of untrusted prompt, model or source text."""
    if reason is None:
        return None
    if untrusted:
        return fallback
    head = str(reason).split(":", 1)[0].strip()
    if not head:
        return fallback
    return head[:120]


def _parse_period(label: str):
    m = PERIOD_DAY_RE.match(label)
    if m:
        try:
            d = date(int(m[1]), int(m[2]), int(m[3]))
        except ValueError:
            raise PlanningError(f"Invalid calendar date: {label}") from None
        return "day", d
    m = PERIOD_WEEK_RE.match(label)
    if m:
        try:
            d = date.fromisocalendar(int(m[1]), int(m[2]), 1)
        except ValueError:
            raise PlanningError(f"Invalid ISO week: {label}") from None
        return "week", d
    m = PERIOD_MONTH_RE.match(label)
    if m:
        year, month = int(m[1]), int(m[2])
        if not (1900 <= year <= 2100 and 1 <= month <= 12):
            raise PlanningError(f"Invalid month period: {label}")
        return "month", year * 12 + (month - 1)
    m = PERIOD_QUARTER_RE.match(label)
    if m:
        year, quarter = int(m[1]), int(m[2])
        if not 1900 <= year <= 2100:
            raise PlanningError(f"Invalid quarter period: {label}")
        return "quarter", year * 4 + (quarter - 1)
    m = PERIOD_YEAR_RE.match(label)
    if m:
        year = int(m[1])
        if not 1900 <= year <= 2100:
            raise PlanningError(f"Invalid year period: {label}")
        return "year", year
    raise PlanningError(f"Unsupported period label: {label}")


def _step_period(cadence: str, key, steps: int) -> str:
    if cadence == "day":
        return (key + timedelta(days=steps)).isoformat()
    if cadence == "week":
        iso = (key + timedelta(days=7 * steps)).isocalendar()
        return f"{iso[0]:04d}-W{iso[1]:02d}"
    if cadence == "month":
        total = key + steps
        return f"{total // 12:04d}-{(total % 12) + 1:02d}"
    if cadence == "quarter":
        total = key + steps
        return f"{total // 4:04d}-Q{(total % 4) + 1}"
    if cadence == "year":
        return f"{key + steps:04d}"
    raise PlanningError(f"Cannot step undated cadence: {cadence}")


def validate_consecutive_periods(labels) -> tuple:
    if not labels:
        raise PlanningError("Missing period labels")
    parsed = [_parse_period(label) for label in labels]
    cadences = {c for c, _ in parsed}
    if len(cadences) != 1:
        raise PlanningError("Mixed period granularities in observations")
    cadence = parsed[0][0]
    expected_delta = (
        timedelta(days=1)
        if cadence == "day"
        else timedelta(days=7)
        if cadence == "week"
        else 1
    )
    for idx in range(1, len(parsed)):
        prev_label, (_, prev_key) = labels[idx - 1], parsed[idx - 1]
        cur_label, (_, cur_key) = labels[idx], parsed[idx]
        if cur_key == prev_key:
            raise PlanningError(f"Duplicate or conflicting observation for {cur_label}")
        if cur_key < prev_key:
            raise PlanningError(
                "Observations must be in strictly ascending chronological order"
            )
        if cur_key - prev_key != expected_delta:
            raise PlanningError(
                f"Missing observation between {prev_label} and {cur_label}; "
                f"provide consecutive {cadence} observations"
            )
    return cadence, tuple(labels)


def _check_thousands_separators(raw: str):
    if re.search(r"(?<![0-9.])(?:-[£$€]|[£$€]-?|-)?\d{1,3}(?:,\d{3})+\.\d+", raw):
        raise PlanningError("Remove thousands separators from observations")
    if re.search(r"(?:-[£$€]|[£$€]-?)\d{1,3}(?:,\d{3})+(?![0-9])", raw):
        raise PlanningError("Remove thousands separators from observations")
    if re.search(r"(?:,\s+|;|\n)", raw) and re.search(
        r"(?<![0-9.])\d{1,3},\d{3}(?![0-9])", raw
    ):
        raise PlanningError("Remove thousands separators from observations")


def _split_currency_token(tok: str) -> tuple[str, str]:
    """Split optional currency symbol from a signed numeric token, accepting -$X and $-X."""
    if len(tok) >= 2 and tok[0] == "-" and tok[1] in CURRENCIES:
        if len(tok) >= 3 and tok[2] == "-":
            return "", tok
        return tok[1], "-" + tok[2:]
    if tok and tok[0] in CURRENCIES:
        return tok[0], tok[1:]
    return "", tok


def _parse_value_tokens(tokens: list) -> tuple:
    if not tokens:
        raise PlanningError("No observations supplied")
    currencies = set()
    values = []
    for raw_tok in tokens:
        tok = raw_tok.strip().rstrip(".")
        if not tok or MISSING_TOKEN_RE.fullmatch(tok):
            raise PlanningError(
                "Missing or placeholder observation detected; provide complete numeric observations"
            )
        if "," in tok:
            raise PlanningError("Remove thousands separators from observations")
        prefix, body = _split_currency_token(tok)
        currencies.add(prefix)
        if body and body[-1].lower() in {"k", "m", "%"}:
            raise PlanningError(
                "Use plain decimal numbers with one consistent unit across observations"
            )
        if not DEC_RE.fullmatch(body):
            raise PlanningError(
                "Use 1-12 periods and horizon + 6 to 240 regular decimal observations"
            )
        values.append(Decimal(body))
    if len(currencies) > 1:
        raise PlanningError(
            "Use one consistent currency or unit across all observations"
        )
    unit_prefix = next(iter(currencies))
    return tuple(values), unit_prefix


def _parse_raw_series(raw: str) -> tuple:
    text = raw.strip().rstrip("?.!")
    if not text:
        raise PlanningError(
            "Use 1-12 periods and horizon + 6 to 240 regular decimal observations"
        )
    _check_thousands_separators(text)
    if re.search(r"(?:^|[,;])\s*(?:[,;]|$)", text):
        raise PlanningError(
            "Missing or empty observation detected; provide complete regular observations"
        )
    if MISSING_TOKEN_RE.search(text):
        raise PlanningError(
            "Missing or placeholder observation detected; provide complete numeric observations"
        )
    # Split on comma, semicolon, or final ", and " / " and "
    parts = [p.strip() for p in re.split(r"\s*[,;]\s*", text)]
    tokens = []
    for idx, part in enumerate(parts):
        if not part:
            raise PlanningError(
                "Missing or empty observation detected; provide complete regular observations"
            )
        if idx == len(parts) - 1 and re.search(r"\band\b", part, re.IGNORECASE):
            sub = [s.strip() for s in re.split(r"\s+and\s+", part, flags=re.IGNORECASE)]
            if len(sub) != 2 or not all(sub):
                raise PlanningError(
                    "Use 1-12 periods and horizon + 6 to 240 regular decimal observations"
                )
            tokens.extend(sub)
        else:
            tokens.append(part)
    return _parse_value_tokens(tokens)


def _extract_dated_series(question: str):
    matches = list(DATED_PAIR_RE.finditer(question))
    if len(matches) < 2:
        return None
    # Verify pairs form a single block without unrelated numeric series elsewhere
    first_start = matches[0].start()
    last_end = matches[-1].end()
    between = question[first_start:last_end]
    _check_thousands_separators(between)
    # Check there are no unlabeled empty slots inside the dated block
    labels = []
    raw_values = []
    for m in matches:
        labels.append(m.group(1))
        val = m.group(2).rstrip(".,;)")
        raw_values.append(val)
    # Verify separators between dated matches contain no stray unlabelled numbers or placeholders
    cursor = matches[0].end()
    for m in matches[1:]:
        sep = question[cursor : m.start()].strip()
        if sep and not re.fullmatch(r"[,;\-–—]|and", sep, re.IGNORECASE):
            raise PlanningError("Clarify dated observations as one consecutive series")
        cursor = m.end()
    cadence, valid_labels = validate_consecutive_periods(labels)
    observations, unit_prefix = _parse_value_tokens(raw_values)
    remainder = (question[:first_start] + " " + question[last_end:]).strip()
    return cadence, valid_labels, observations, unit_prefix, remainder


def _extract_observation_cadences(text: str) -> set:
    found = set()
    lower = text.lower()
    for adj, unit in CADENCE_ADJECTIVES.items():
        if re.search(rf"\b{adj}\b", lower):
            found.add(unit)
    for m in re.finditer(
        r"\b(?:per|each|every|by)\s+(day|week|month|quarter|year)\b", lower
    ):
        found.add(m.group(1))
    for m in re.finditer(
        r"\b(?:over\s+the\s+)?(?:past|last|previous|prior)\s+[1-9][0-9]*\s+(day|week|month|quarter|year)s?\b",
        lower,
    ):
        found.add(m.group(1))
    return found


def _extract_horizon_spec(text: str):
    if VAGUE_HORIZON_RE.search(text):
        raise PlanningError(
            "Specify explicit integer forecast horizon(s) between 1 and 12"
        )
    if INVALID_HORIZON_RE.search(text):
        raise PlanningError(
            "Use 1-12 periods and horizon + 6 to 240 regular decimal observations"
        )
    lower = text.lower()
    # Multi-horizon explicit phrasing: "1 and 2 quarters ahead", "for 1, 2 and 3 months", "next 1 and 3 weeks"
    multi = re.search(
        r"(?:\b(?:for|predict|forecast|project|estimate|expect|outlook(?:\s+for)?)\s+(?:the\s+)?(?:next\s+)?)?"
        r"\b([1-9][0-9]*(?:\s*,\s*[1-9][0-9]*)*(?:\s*,?\s*and\s+[1-9][0-9]*))\s+"
        r"(days?|weeks?|months?|quarters?|years?|periods?)(?:\s+(?:ahead|out|forward))?\b",
        lower,
    )
    if multi:
        nums = tuple(int(n) for n in re.findall(r"[0-9]+", multi.group(1)))
        unit = UNIT_SINGULAR[multi.group(2)]
        return nums, unit

    # Single explicit integer horizon: "next 2 weeks", "3 days ahead", "for 4 quarters", "2-month outlook"
    single_num = re.search(
        r"\b(?:the\s+)?next\s+([1-9][0-9]*)\s+(days?|weeks?|months?|quarters?|years?|periods?)\b"
        r"|\b([1-9][0-9]*)\s+(days?|weeks?|months?|quarters?|years?|periods?)\s+(?:ahead|out|forward)\b"
        r"|\b(?:for|in|over\s+the\s+next)\s+([1-9][0-9]*)\s+(days?|weeks?|months?|quarters?|years?|periods?)\b"
        r"|\b([1-9][0-9]*)-(day|week|month|quarter|year|period)\s+(?:forecast|projection|outlook|estimate|prediction)\b",
        lower,
    )
    if single_num:
        groups = [g for g in single_num.groups() if g is not None]
        return (int(groups[0]),), UNIT_SINGULAR[groups[1]]

    # Single implicit 1-unit horizon: "next month", "the following week"
    single_one = re.search(
        r"\b(?:the\s+)?(?:next|following|coming)\s+(day|week|month|quarter|year|period)\b",
        lower,
    )
    if single_one:
        return (1,), UNIT_SINGULAR[single_one.group(1)]

    return None, None


def _validate_forecast_bounds(
    horizons: tuple, observations: tuple, budget: PlanBudget
):
    if not 1 <= len(horizons) <= budget.max_horizons:
        raise PlanningError("Request between 1 and 3 forecast horizons")
    if any(
        type(h) is not int or not 1 <= h <= budget.max_horizon_value for h in horizons
    ):
        raise PlanningError(
            "Use 1-12 periods and horizon + 6 to 240 regular decimal observations"
        )
    if len(set(horizons)) != len(horizons):
        raise PlanningError("Repeated horizon")
    if len(observations) > budget.max_observations:
        raise PlanningError(
            "Use 1-12 periods and horizon + 6 to 240 regular decimal observations"
        )
    max_h = max(horizons)
    if len(observations) < max_h + budget.min_observations_margin:
        raise PlanningError(
            "Use 1-12 periods and horizon + 6 to 240 regular decimal observations"
        )


def _find_series_runs(text: str) -> list:
    # Mask out multi-horizon clauses like "1, 5 and 10 periods" so they don't look like a competing series.
    masked = re.sub(
        r"\b[1-9][0-9]*(?:\s*,\s*[1-9][0-9]*)*(?:\s*,?\s*and\s+[1-9][0-9]*)?\s+(?:days?|weeks?|months?|quarters?|years?|periods?)\b",
        " ",
        text,
        flags=re.IGNORECASE | re.ASCII,
    )
    return list(SERIES_RUN_RE.finditer(masked))


def _check_general_evidence_hazards(question: str):
    if EXCLUSION_PROSE_RE.search(question):
        raise PlanningError(
            "Clarify the observations: incomplete, excluded, or irregular series are not forecasted automatically"
        )
    if re.search(
        r"\bnot\s+(?:daily|weekly|monthly|quarterly|annual|yearly|regular|consecutive)\b",
        question,
        re.IGNORECASE | re.ASCII,
    ):
        raise PlanningError("Specify one series and a matching observation interval")
    if re.search(
        r"\b(daily|weekly|monthly|quarterly|annual|yearly)\b[^.\n]{0,30}\bnot\b",
        question,
        re.IGNORECASE | re.ASCII,
    ):
        raise PlanningError("Specify one series and a matching observation interval")
    if VAGUE_HORIZON_RE.search(question):
        raise PlanningError(
            "Specify explicit integer forecast horizon(s) between 1 and 12"
        )
    if INVALID_HORIZON_RE.search(question):
        raise PlanningError(
            "Use 1-12 periods and horizon + 6 to 240 regular decimal observations"
        )


def _extract_label(prose: str) -> str:
    cleaned = re.sub(
        r"\b(?:our|my|the|here|are|is|were|was|have|been|daily|weekly|monthly|quarterly|annual|yearly|forecast|predict|project|estimate|what|should|can|we|i|expect|for|next|ahead|over|past|last)\b",
        " ",
        prose.lower(),
    )
    tokens = re.findall(r"[a-z][a-z-]{1,24}", cleaned)
    return " ".join(tokens[:4]) if tokens else "series"


def _unpack_pct_match(match: re.Match) -> tuple[str, str, str, str]:
    pct, symbol, grouped_val, grouped_unit, plain_val, plain_unit = match.groups()
    if grouped_val is not None:
        return pct, symbol, grouped_val.replace(",", ""), grouped_unit
    return pct, symbol, plain_val, plain_unit


def _extract_exact_percentage(question: str):
    pct_match = PCT_RE.fullmatch(question)
    if pct_match:
        return _unpack_pct_match(pct_match)
    if ANALYTICAL_RE.search(question) or PCT_UNSAFE_MODIFIER_RE.search(question):
        return None
    if re.search(r"-[£$€]?[0-9]", question):
        return None
    nums = re.findall(r"[0-9][0-9,]*(?:\.[0-9]+)?", question)
    if len(nums) != 2 or len(_PCT_MARKER_RE.findall(question)) != 1:
        return None
    nat_match = NATURAL_PCT_RE.search(question)
    if nat_match:
        return _unpack_pct_match(nat_match)
    return None


def _deterministic_plan(question: str, budget: PlanBudget) -> ValidatedPlan | None:
    # 1. Exact percentage calculation
    pct_parts = _extract_exact_percentage(question)
    if pct_parts:
        pct, symbol, value, unit = pct_parts
        scale = {"": 1, "k": 1000, "m": 1000000}[unit.lower()]
        return ValidatedPlan(
            intent="calculate_percentage",
            source="deterministic",
            operation="exact_percentage",
            label="percentage",
            cadence="period",
            horizons=(),
            observations=(),
            unit_prefix=symbol,
            pct=Decimal(pct),
            base=Decimal(value),
            scale=scale,
        )

    # 2. Structured syntax: "Forecast <label> for 1, 5 and 10 periods|days|...: <raw>"
    # Defer dated observations (e.g. 2025-01=100) to step 3 so period labels stay verified.
    structured = STRUCTURED_FORECAST_RE.fullmatch(question)
    if structured and not DATED_PAIR_RE.search(structured.group(4)):
        label = structured.group(1).strip()
        if EXCLUSION_PROSE_RE.search(label):
            raise PlanningError(
                "Specify one complete regular series without exclusions"
            )
        horizons = tuple(int(n) for n in re.findall(r"[0-9]+", structured.group(2)))
        cadence = UNIT_SINGULAR[structured.group(3).lower()]
        label_cadences = _extract_observation_cadences(label)
        if label_cadences and cadence != "period" and label_cadences != {cadence}:
            raise PlanningError(
                "Specify one series and a matching observation interval"
            )
        observations, unit_prefix = _parse_raw_series(structured.group(4))
        _validate_forecast_bounds(horizons, observations, budget)
        return ValidatedPlan(
            intent="forecast",
            source="deterministic",
            operation="chronological_forecast",
            label=label,
            cadence=cadence,
            horizons=horizons,
            observations=observations,
            unit_prefix=unit_prefix,
        )

    # 3. Dated chronological series
    dated = _extract_dated_series(question)
    if dated is not None:
        _check_general_evidence_hazards(question)
        cadence, period_labels, observations, unit_prefix, remainder = dated
        # Ensure no second competing undated series in the remainder
        if _find_series_runs(remainder):
            raise PlanningError(
                "Specify one series per request; clarify which series to forecast"
            )
        stated_cadences = _extract_observation_cadences(remainder)
        if stated_cadences and stated_cadences != {cadence}:
            raise PlanningError(
                "Specify one series and a matching observation interval"
            )
        horizons, target_unit = _extract_horizon_spec(remainder)
        if not horizons:
            raise PlanningError(
                "Clarify the forecast horizon (e.g. next month or 2 quarters ahead)"
            )
        if target_unit not in (cadence, "period"):
            raise PlanningError(
                "Specify one series and a matching observation interval"
            )
        _validate_forecast_bounds(horizons, observations, budget)
        return ValidatedPlan(
            intent="forecast",
            source="deterministic",
            operation="chronological_forecast",
            label=_extract_label(remainder),
            cadence=cadence,
            horizons=horizons,
            observations=observations,
            period_labels=period_labels,
            unit_prefix=unit_prefix,
        )

    # 4. Natural phrasing with explicit undated series + explicit cadence + explicit horizon
    runs = _find_series_runs(question)
    if runs:
        _check_general_evidence_hazards(question)
        if len(runs) > 1:
            raise PlanningError(
                "Specify one series per request; clarify which series to forecast"
            )
        raw_series = runs[0].group(1)
        # Check empty comma slots anywhere inside or immediately adjacent to the run
        around = question[max(0, runs[0].start() - 2) : min(len(question), runs[0].end() + 2)]
        if ",," in around or ";;" in around:
            raise PlanningError(
                "Missing or empty observation detected; provide complete regular observations"
            )
        prose = (question[: runs[0].start()] + " " + question[runs[0].end() :]).strip()
        # Check competing "and"/"or" series cues in series label (without blocking action + forecast verb clauses)
        if re.search(
            r"\b(?:daily|weekly|monthly|quarterly|annual|yearly)\s+[^.\n:]{0,40}\b(?:and|or)\s+"
            r"(?!(?:forecast\w*|predict\w*|project\w*|estimat\w*|extrapolat\w*|calculat\w*|comput\w*|tell|give|show|what|how)\b)",
            prose,
            re.IGNORECASE | re.ASCII,
        ) and not re.search(
            r"\b[1-9][0-9]*\s+and\s+[1-9][0-9]*\s+(?:day|week|month|quarter|year|period)s?\b",
            prose,
            re.IGNORECASE | re.ASCII,
        ):
            raise PlanningError(
                "Specify one series and a matching observation interval"
            )
        obs_cadences = _extract_observation_cadences(prose)
        horizons, target_unit = _extract_horizon_spec(prose)
        if not horizons:
            if ANALYTICAL_RE.search(question):
                raise PlanningError("Clarify the observations, cadence and horizon")
            return None
        if not obs_cadences:
            raise PlanningError("Clarify the observations and their cadence")
        if len(obs_cadences) > 1:
            raise PlanningError(
                "Specify one series and a matching observation interval"
            )
        cadence = next(iter(obs_cadences))
        if target_unit not in (cadence, "period"):
            raise PlanningError(
                "Specify one series and a matching observation interval"
            )
        observations, unit_prefix = _parse_raw_series(raw_series)
        _validate_forecast_bounds(horizons, observations, budget)
        return ValidatedPlan(
            intent="forecast",
            source="deterministic",
            operation="chronological_forecast",
            label=_extract_label(prose),
            cadence=cadence,
            horizons=horizons,
            observations=observations,
            unit_prefix=unit_prefix,
        )

    return None


def _parse_alt_series(raw: str) -> tuple:
    text = raw.strip().rstrip("?.!")
    _check_thousands_separators(text)
    if re.search(r"(?:\|\s*\||->\s*->)", text):
        raise PlanningError(
            "Missing or empty observation detected; provide complete regular observations"
        )
    if MISSING_TOKEN_RE.search(text):
        raise PlanningError(
            "Missing or placeholder observation detected; provide complete numeric observations"
        )
    tokens = [
        p.strip()
        for p in re.split(r"\s*(?:\||->|\n\s*[-*•]?\s*)\s*", text)
        if p.strip()
    ]
    return _parse_value_tokens(tokens)


def _ground_observations_from_question(question: str):
    """Extract the single canonical observed series from question for anti-hallucination verification."""
    dated = _extract_dated_series(question)
    if dated is not None:
        cadence, period_labels, observations, unit_prefix, remainder = dated
        if _find_series_runs(remainder) or list(ALT_SERIES_RUN_RE.finditer(remainder)):
            raise PlanningError(
                "Specify one series per request; clarify which series to forecast"
            )
        return observations, period_labels, cadence, unit_prefix, remainder

    runs = _find_series_runs(question)
    if len(runs) == 1:
        around = question[
            max(0, runs[0].start() - 2) : min(len(question), runs[0].end() + 2)
        ]
        if ",," in around or ";;" in around:
            raise PlanningError(
                "Missing or empty observation detected; provide complete regular observations"
            )
        observations, unit_prefix = _parse_raw_series(runs[0].group(1))
        remainder = (
            question[: runs[0].start()] + " " + question[runs[0].end() :]
        ).strip()
        if list(ALT_SERIES_RUN_RE.finditer(remainder)):
            raise PlanningError(
                "Specify one series per request; clarify which series to forecast"
            )
        return observations, (), None, unit_prefix, remainder

    if len(runs) > 1:
        raise PlanningError(
            "Specify one series per request; clarify which series to forecast"
        )

    alt_runs = list(ALT_SERIES_RUN_RE.finditer(question))
    if len(alt_runs) != 1:
        raise PlanningError(
            "Plan rejected: question must supply one unambiguous chronological series"
        )
    observations, unit_prefix = _parse_alt_series(alt_runs[0].group(1))
    remainder = (
        question[: alt_runs[0].start()] + " " + question[alt_runs[0].end() :]
    ).strip()
    return observations, (), None, unit_prefix, remainder


def _parse_plan_observations(obs_raw) -> tuple[tuple[Decimal, ...], str]:
    """Parse model-proposed verbatim observation strings, accepting uniform currency symbols."""
    if not isinstance(obs_raw, list) or not obs_raw:
        raise PlanningError("Observations must be verbatim decimal strings")
    values: list[Decimal] = []
    prefixes: set[str] = set()
    for item in obs_raw:
        if not isinstance(item, str):
            raise PlanningError("Observations must be verbatim decimal strings")
        prefix, token = _split_currency_token(item.strip())
        if not DEC_RE.fullmatch(token):
            raise PlanningError("Observations must be verbatim decimal strings")
        prefixes.add(prefix)
        values.append(Decimal(token))
    if len(prefixes) != 1:
        raise PlanningError("Observations must use one consistent unit prefix")
    return tuple(values), next(iter(prefixes))


def validate_model_plan(
    raw_text: str, question: str, budget: PlanBudget = PlanBudget()
) -> ValidatedPlan:
    """Independently validate a local model JSON plan against schema, bounds and verbatim evidence."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise PlanningError("Local planner returned empty output")
    text = raw_text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    payload_str = fenced.group(1) if fenced else text
    try:
        plan = json.loads(payload_str, object_pairs_hook=unique)
    except (json.JSONDecodeError, ValueError):
        raise PlanningError("Local planner returned invalid JSON plan") from None
    if not isinstance(plan, dict):
        raise PlanningError("Local planner plan must be a JSON object")

    intent = plan.get("intent")
    if intent == "clarify":
        if set(plan) != {"intent", "reason"}:
            raise PlanningError("Invalid clarify plan schema")
        reason = plan.get("reason")
        if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 240:
            raise PlanningError("Clarify the observations, cadence and horizon")
        raise PlanningError(reason.strip())

    if intent != "forecast":
        raise PlanningError("Unsupported plan intent")

    allowed_keys = {
        "intent",
        "label",
        "cadence",
        "horizons",
        "observations",
        "period_labels",
        "unit_prefix",
    }
    required_keys = {"intent", "label", "cadence", "horizons", "observations"}
    if not required_keys.issubset(plan) or not set(plan).issubset(allowed_keys):
        raise PlanningError("Invalid forecast plan schema")

    label = plan["label"]
    cadence = plan["cadence"]
    horizons_raw = plan["horizons"]
    obs_raw = plan["observations"]
    period_labels_raw = plan.get("period_labels", [])
    unit_prefix = plan.get("unit_prefix", "")

    if not isinstance(label, str) or not 1 <= len(label.strip()) <= 64:
        raise PlanningError("Invalid plan label")
    if cadence not in UNIT_PLURAL:
        raise PlanningError("Unsupported cadence in plan")
    if not isinstance(horizons_raw, list) or any(
        type(h) is not int for h in horizons_raw
    ):
        raise PlanningError("Horizons must be a list of integers")
    observations, obs_prefix = _parse_plan_observations(obs_raw)
    if not isinstance(period_labels_raw, list) or not all(
        isinstance(p, str) for p in period_labels_raw
    ):
        raise PlanningError("Period labels must be strings")
    if not isinstance(unit_prefix, str) or (
        unit_prefix and unit_prefix not in CURRENCIES
    ):
        raise PlanningError("Unsupported unit prefix in plan")
    if unit_prefix and obs_prefix and unit_prefix != obs_prefix:
        raise PlanningError("Plan rejected: unit prefix contradicts observation symbols")
    effective_prefix = unit_prefix or obs_prefix

    horizons = tuple(horizons_raw)
    _validate_forecast_bounds(horizons, observations, budget)

    # Independent defensive checks & verbatim source grounding against raw question
    _check_general_evidence_hazards(question)
    (
        grounded_obs,
        grounded_periods,
        dated_cadence,
        grounded_prefix,
        remainder,
    ) = _ground_observations_from_question(question)

    if observations != grounded_obs:
        raise PlanningError(
            "Plan rejected: observations do not match supplied evidence"
        )
    if effective_prefix != grounded_prefix:
        raise PlanningError(
            "Plan rejected: unit prefix does not match supplied evidence"
        )

    if period_labels_raw:
        if tuple(period_labels_raw) != grounded_periods:
            raise PlanningError(
                "Plan rejected: period labels do not match supplied evidence"
            )
        checked_cadence, valid_periods = validate_consecutive_periods(period_labels_raw)
        if checked_cadence != cadence:
            raise PlanningError("Plan rejected: cadence contradicts period labels")
    else:
        if grounded_periods:
            raise PlanningError(
                "Plan rejected: dated observations require verified period labels"
            )
        valid_periods = ()

    # Ground cadence explicitly in question text or validated period labels
    obs_cadences = _extract_observation_cadences(remainder)
    if dated_cadence is not None:
        if cadence != dated_cadence or (
            obs_cadences and obs_cadences != {dated_cadence}
        ):
            raise PlanningError("Plan rejected: cadence contradicts supplied dates")
    else:
        if cadence == "period":
            if not re.search(r"\bperiods?\b", remainder, re.IGNORECASE | re.ASCII):
                raise PlanningError(
                    "Plan rejected: cadence not explicitly grounded in question"
                )
        else:
            if len(obs_cadences) != 1 or cadence not in obs_cadences:
                raise PlanningError(
                    "Plan rejected: cadence not explicitly grounded in question"
                )

    # Ground target horizon(s) explicitly in remainder text
    extracted_h, target_unit = _extract_horizon_spec(remainder)
    if target_unit is not None and target_unit not in (cadence, "period"):
        raise PlanningError("Plan rejected: target horizon unit contradicts cadence")
    if extracted_h is not None:
        if horizons != extracted_h:
            raise PlanningError(
                "Plan rejected: horizons do not match requested horizons"
            )
    else:
        rem_ints = {int(n) for n in re.findall(r"\b[1-9][0-9]*\b", remainder)}
        for h in horizons:
            if h not in rem_ints and not (
                h == 1
                and re.search(
                    r"\b(?:next|following|coming|one)\b",
                    remainder,
                    re.IGNORECASE | re.ASCII,
                )
            ):
                raise PlanningError(
                    "Plan rejected: horizon not explicitly grounded in question"
                )

    return ValidatedPlan(
        intent="forecast",
        source="local_planner",
        operation="chronological_forecast",
        label=label.strip(),
        cadence=cadence,
        horizons=horizons,
        observations=observations,
        period_labels=valid_periods,
        unit_prefix=effective_prefix,
    )


def plan_request(
    question: str,
    *,
    planner_infer: Callable[[str], str] | None = None,
    budget: PlanBudget = PlanBudget(),
    call_counter: list | None = None,
) -> ValidatedPlan | None:
    """Translate free text into a validated plan, or return None for non-analytical text."""
    if not isinstance(question, str):
        raise PlanningError("Question must be a string")
    q = question.strip()
    if not 1 <= len(q) <= budget.max_input_chars:
        raise PlanningError("Question length out of bounds")
    if any(ord(ch) < 32 and ch not in "\n\r\t" for ch in q):
        raise PlanningError("Control characters are not allowed in requests")

    plan = _deterministic_plan(q, budget)
    if plan is not None:
        return plan

    is_analytical = bool(ANALYTICAL_RE.search(q))
    if not is_analytical:
        return None

    # Analytical question not satisfied deterministically.
    # Only invoke the bounded local planner if the prompt actually contains enough numeric
    # tokens to represent a candidate series (avoiding spurious planner calls on IDs like WH-9).
    has_candidate_series = len(re.findall(r"[0-9]+(?:\.[0-9]+)?", q)) >= 3
    if planner_infer is not None and has_candidate_series and budget.max_plan_calls >= 1:
        if call_counter is not None:
            call_counter.append(1)
        try:
            raw_plan = planner_infer(MODEL_PLAN_PROMPT + q)
        except Exception:  # noqa: BLE001 - fail closed on untrusted planner callback
            raise PlanningError(
                "Local planner unavailable; clarify observations, cadence and horizon"
            ) from None
        return validate_model_plan(raw_plan, q, budget)

    if ALT_SERIES_RUN_RE.search(q):
        raise PlanningError(
            "Local planner unavailable for alternative series layout; enable local inference or supply comma-separated observations"
        )

    raise PlanningError(
        "Supply a supported time series with explicit cadence and horizon; autonomous research unavailable"
    )


def _build_forecast_candidates(
    h: int,
    candidate_methods: tuple = (),
    strategy_params: tuple = (),
) -> dict:
    params = dict(strategy_params)
    phi = Decimal(params.get("damping", "0.8"))
    methods = candidate_methods if candidate_methods else ("persistence", "linear_trend")

    def trend(train):
        n = len(train)
        centre = Decimal(n - 1) / 2
        slope = sum((i - centre) * v for i, v in enumerate(train)) / sum(
            (i - centre) ** 2 for i in range(n)
        )
        return sum(train) / n + (centre + h) * slope

    def damped(train):
        n = len(train)
        centre = Decimal(n - 1) / 2
        slope = sum((i - centre) * v for i, v in enumerate(train)) / sum(
            (i - centre) ** 2 for i in range(n)
        )
        damp_steps = sum(phi**k for k in range(1, h + 1))
        return train[-1] + damp_steps * slope

    def drift(train):
        n = len(train)
        return train[-1] + Decimal(h) * (train[-1] - train[0]) / Decimal(n - 1)

    def ma3(train):
        w = train[-3:]
        return sum(w) / Decimal(len(w))

    def median3(train):
        w = sorted(train[-3:])
        return w[len(w) // 2]

    catalog = {
        "persistence": ("persistence", lambda train: train[-1]),
        "linear_trend": ("linear trend", trend),
        "damped_trend": ("damped trend", damped),
        "drift": ("drift", drift),
        "moving_average_3": ("moving average 3", ma3),
        "median_last_3": ("median last 3", median3),
    }
    selected = {}
    for mid in methods:
        if mid not in catalog:
            raise PlanningError(f"Unsupported forecast candidate method: {mid}")
        label, fn = catalog[mid]
        selected[label] = fn
    if "persistence" not in selected:
        raise PlanningError("Forecast candidates must include persistence baseline")
    return selected


def _format_forecast_value(unit_prefix: str, value: Decimal) -> str:
    rounded = value.quantize(Decimal("0.000001"))
    if rounded == 0:
        return f"{unit_prefix}0.000000"
    if rounded < 0:
        return f"-{unit_prefix}{abs(rounded):.6f}"
    return f"{unit_prefix}{rounded:.6f}"


def _forecast_one(
    h: int,
    values: tuple,
    cadence: str,
    period_labels: tuple,
    unit_prefix: str,
    min_train_origins: int = 4,
    candidate_methods: tuple = (),
    strategy_params: tuple = (),
):
    candidates = _build_forecast_candidates(h, candidate_methods, strategy_params)
    # Each target is h steps beyond the final observation in the training prefix.
    origins = range(min_train_origins, len(values) - h + 1)
    if not origins:
        raise PlanningError(
            "Insufficient observations for requested horizon and training window"
        )

    def mae(model):
        return sum(abs(model(values[:i]) - values[i + h - 1]) for i in origins) / len(
            origins
        )

    scores = {name: mae(fn) for name, fn in candidates.items()}
    best = min(scores, key=scores.get)
    result = candidates[best](values)
    formatted_result = _format_forecast_value(unit_prefix, result)
    unit = cadence if h == 1 else UNIT_PLURAL[cadence]
    target_label = None
    if period_labels:
        _, last_key = _parse_period(period_labels[-1])
        target_label = _step_period(cadence, last_key, h)
        header = f"{h} {unit} ({target_label}): {formatted_result}."
        provenance = (
            f" Verified {len(values)} consecutive {cadence} observations "
            f"({period_labels[0]} to {period_labels[-1]})."
        )
    else:
        header = f"{h} {unit}: {formatted_result}."
        provenance = " Assumes equally spaced observations."
    text = (
        f"{header} Selected {best}. Rolling mean absolute error over {len(origins)} origins: "
        + ", ".join(f"{k} {v:.6f}" for k, v in scores.items())
        + "."
        + provenance
        + " Exploratory estimate, not a confidence interval."
    )
    return text, best, target_label


def execute_plan(plan: ValidatedPlan) -> ExecutionResult:
    if plan.intent == "calculate_percentage":
        n = plan.base * plan.pct * plan.scale / 100
        return ExecutionResult(text=plan.unit_prefix + format(n.normalize(), "f"))
    if plan.intent == "forecast":
        params = dict(plan.strategy_params)
        min_origins = int(params.get("min_train_origins", 4))
        lines = []
        selected = []
        targets = []
        for h in plan.horizons:
            line, best, target = _forecast_one(
                h,
                plan.observations,
                plan.cadence,
                plan.period_labels,
                plan.unit_prefix,
                min_train_origins=min_origins,
                candidate_methods=plan.candidate_methods,
                strategy_params=plan.strategy_params,
            )
            lines.append(line)
            selected.append(best)
            if target is not None:
                targets.append(target)
        return ExecutionResult(
            text="\n".join(lines),
            selected_models=tuple(selected),
            target_periods=tuple(targets),
        )
    raise PlanningError(f"Unsupported plan intent: {plan.intent}")


def answer_request(
    question: str,
    *,
    planner_infer: Callable[[str], str] | None = None,
    direct_infer: Callable[[str], str] | None = None,
    budget: PlanBudget = PlanBudget(),
    audit: AuditLog | None = None,
) -> str:
    """Plan, validate, execute, and record a redacted audit event."""
    start = time.monotonic()
    digest = _prompt_digest(question if isinstance(question, str) else "")
    calls = []
    try:
        plan = plan_request(
            question,
            planner_infer=planner_infer,
            budget=budget,
            call_counter=calls,
        )
    except PlanningError as exc:
        if audit is not None:
            audit.record(
                AuditRecord(
                    input_sha256=digest,
                    plan_source="local_planner" if calls else "rejected",
                    operation="clarify",
                    cadence=None,
                    horizons=(),
                    observation_count=0,
                    dated=False,
                    model_calls=len(calls),
                    outcome="clarify",
                    reason=sanitize_audit_reason(
                        str(exc),
                        untrusted=bool(calls),
                        fallback="Local planner rejected or requested clarification",
                    ),
                    elapsed_ms=int((time.monotonic() - start) * 1000),
                )
            )
        raise

    if plan is not None:
        result = execute_plan(plan)
        if audit is not None:
            audit.record(
                AuditRecord(
                    input_sha256=digest,
                    plan_source=plan.source,
                    operation=plan.operation,
                    cadence=plan.cadence,
                    horizons=plan.horizons,
                    observation_count=len(plan.observations),
                    dated=bool(plan.period_labels),
                    model_calls=len(calls),
                    outcome="answered",
                    reason=None,
                    elapsed_ms=int((time.monotonic() - start) * 1000),
                )
            )
        return result.text

    # Non-analytical general text -> direct local gateway if configured
    text = None
    if direct_infer is not None:
        try:
            text = direct_infer(question)
        except Exception:  # noqa: BLE001 - isolate untrusted inference callbacks.
            text = None
    answered = isinstance(text, str) and bool(text.strip())
    if audit is not None:
        audit.record(
            AuditRecord(
                input_sha256=digest,
                plan_source="direct_gateway",
                operation="local_inference",
                cadence=None,
                horizons=(),
                observation_count=0,
                dated=False,
                model_calls=int(direct_infer is not None),
                outcome="answered" if answered else "unavailable",
                reason=None if answered else "Local inference unavailable",
                elapsed_ms=int((time.monotonic() - start) * 1000),
            )
        )
    if not answered:
        raise LookupError("Local inference unavailable")
    return text

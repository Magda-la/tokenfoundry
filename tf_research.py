"""Approved source discovery, evidence validation and reproducible research forecasts."""

from __future__ import annotations

import calendar
import hashlib
import json
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from http.client import HTTPConnection, HTTPSConnection
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from local_agent import unique
from tf_planner import (
    CURRENCIES,
    DEC_RE,
    ExecutionResult,
    PlanBudget,
    PlanningError,
    ValidatedPlan,
    _extract_horizon_spec,
    _validate_forecast_bounds,
    execute_plan,
    validate_consecutive_periods,
)
from tf_router import BackendUnavailableError, OutputValidationError, parse_strict_json

SOURCE_ID_RE = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
VALID_CADENCES = frozenset({"day", "week", "month", "quarter", "year"})
MAX_CATALOG_SOURCES = 64
MAX_RESPONSE_BYTES = 1_048_576
SELECTOR_PROMPT = (
    "RESEARCH_SOURCE_SELECT\n"
    "Select the matching approved source ID(s) from the directory below for the user's question.\n"
    'Return ONLY a strict JSON array of unique exact source IDs from the directory (for example ["source_id"]), '
    "or [] if no source matches.\n"
    "Never include distractors, URLs, prose, explanations, or IDs outside the directory.\n"
)
_DISCOVERY_STOPWORDS = frozenset(
    {
        "a",
        "ahead",
        "an",
        "analyse",
        "analyze",
        "and",
        "annual",
        "approved",
        "are",
        "assess",
        "be",
        "by",
        "calculate",
        "can",
        "check",
        "coming",
        "compare",
        "compute",
        "daily",
        "day",
        "determine",
        "estimate",
        "evaluate",
        "examine",
        "expect",
        "extrapolate",
        "following",
        "for",
        "forecast",
        "forward",
        "from",
        "give",
        "how",
        "i",
        "in",
        "inspect",
        "is",
        "me",
        "month",
        "monthly",
        "my",
        "next",
        "of",
        "official",
        "on",
        "or",
        "our",
        "out",
        "outlook",
        "over",
        "past",
        "period",
        "please",
        "predict",
        "project",
        "projection",
        "quarter",
        "quarterly",
        "research",
        "review",
        "should",
        "show",
        "source",
        "summarise",
        "summarize",
        "tell",
        "the",
        "this",
        "to",
        "us",
        "we",
        "week",
        "weekly",
        "what",
        "will",
        "with",
        "year",
        "yearly",
    }
)
_SENTENCE_START_RE = re.compile(r"(?:^|[.!?\n])[\s\"'“”‘’(\[\-•*]*$")
_SENTENCE_OPENER_WORDS = frozenset(
    {
        "about",
        "across",
        "after",
        "also",
        "analysing",
        "analyzing",
        "appraise",
        "assessing",
        "audit",
        "auditing",
        "based",
        "before",
        "benchmark",
        "build",
        "calculating",
        "checking",
        "collect",
        "comparing",
        "compile",
        "computing",
        "concerning",
        "confirm",
        "consider",
        "considering",
        "consult",
        "consulting",
        "continue",
        "could",
        "derive",
        "did",
        "display",
        "do",
        "does",
        "during",
        "evaluating",
        "examining",
        "explain",
        "explore",
        "extract",
        "fetch",
        "finally",
        "find",
        "first",
        "focus",
        "focusing",
        "forecasting",
        "gather",
        "generate",
        "get",
        "given",
        "had",
        "has",
        "have",
        "help",
        "here",
        "however",
        "if",
        "inspecting",
        "instead",
        "into",
        "investigate",
        "let",
        "list",
        "look",
        "looking",
        "measure",
        "measuring",
        "model",
        "modeling",
        "modelling",
        "monitor",
        "monitoring",
        "need",
        "now",
        "obtain",
        "outline",
        "per",
        "plan",
        "planning",
        "plot",
        "predicting",
        "prepare",
        "present",
        "produce",
        "projecting",
        "provide",
        "pull",
        "query",
        "read",
        "reassess",
        "recalculate",
        "recheck",
        "recompute",
        "reestimate",
        "reforecast",
        "regarding",
        "report",
        "retrieve",
        "return",
        "reviewing",
        "run",
        "search",
        "second",
        "since",
        "start",
        "study",
        "survey",
        "switch",
        "take",
        "that",
        "then",
        "there",
        "these",
        "third",
        "those",
        "track",
        "tracking",
        "under",
        "update",
        "use",
        "using",
        "validate",
        "verify",
        "via",
        "want",
        "when",
        "where",
        "which",
        "who",
        "why",
        "within",
        "without",
        "would",
    }
)


class ResearchRequestError(PlanningError):
    """Client prompt is missing horizon, ambiguous, or has no matching approved source (HTTP 400)."""


class ResearchSelectionError(OutputValidationError):
    """Model selector returned invalid JSON, duplicates, or out-of-scope source IDs (HTTP 422)."""


class ResearchEvidenceError(OutputValidationError):
    """Fetched source failed identity, provenance, date, cutoff, unit, or completeness checks (HTTP 422)."""


class ResearchUnavailableError(BackendUnavailableError):
    """Approved source transport or required local backend is unavailable (HTTP 503)."""


def _reject_constant(token: str):
    raise ValueError(f"Non-finite JSON constant: {token}")


def _check_clean_str(val: Any, name: str, *, min_len: int = 1, max_len: int = 128) -> str:
    if type(val) is not str:
        raise ValueError(f"{name} must be a string")
    stripped = val.strip()
    if not min_len <= len(stripped) <= max_len:
        raise ValueError(f"{name} length out of bounds")
    if any(ord(ch) < 32 and ch not in "\n\r\t" for ch in val):
        raise ValueError(f"{name} contains control characters")
    return stripped


@dataclass(frozen=True)
class ResearchSource:
    source_id: str
    title: str
    description: str
    publisher: str
    cadence: str
    unit: str
    fetcher: Callable[[], dict[str, Any]]
    unit_prefix: str = ""
    tags: tuple[str, ...] = ()
    expected_version: str | None = None

    def __post_init__(self):
        if type(self.source_id) is not str or not SOURCE_ID_RE.fullmatch(self.source_id):
            raise ValueError(f"Invalid source_id: {self.source_id!r}")
        _check_clean_str(self.title, "title", max_len=128)
        _check_clean_str(self.description, "description", max_len=512)
        _check_clean_str(self.publisher, "publisher", max_len=128)
        if self.cadence not in VALID_CADENCES:
            raise ValueError(f"Unsupported cadence: {self.cadence!r}")
        _check_clean_str(self.unit, "unit", max_len=32)
        if type(self.unit_prefix) is not str or (
            self.unit_prefix and self.unit_prefix not in CURRENCIES
        ):
            raise ValueError(f"Unsupported unit_prefix: {self.unit_prefix!r}")
        if not callable(self.fetcher):
            raise TypeError("fetcher must be callable")
        if not isinstance(self.tags, tuple) or len(self.tags) > 16:
            raise ValueError("tags must be a tuple of at most 16 strings")
        for tag in self.tags:
            _check_clean_str(tag, "tag", max_len=48)
        if self.expected_version is not None:
            _check_clean_str(self.expected_version, "expected_version", max_len=64)

    def metadata(self) -> dict[str, Any]:
        """Compact safe metadata exposed for discovery. Never includes fetchers, URLs or secrets."""
        return {
            "id": self.source_id,
            "title": self.title,
            "description": self.description,
            "publisher": self.publisher,
            "cadence": self.cadence,
            "unit": self.unit,
            "tags": list(self.tags),
        }


def http_source_fetcher(
    url: str,
    *,
    allow_loopback_http: bool = True,
    allowed_https_origins: frozenset[str] = frozenset(),
    timeout: int = 10,
    max_bytes: int = MAX_RESPONSE_BYTES,
) -> Callable[[], dict[str, Any]]:
    """Bind a single host-approved read URL. No redirects, no arbitrary hosts, strict JSON."""
    if type(url) is not str or not url.strip():
        raise ValueError("Source URL must be a non-empty string")
    parsed = urlsplit(url)
    if parsed.username or parsed.password or parsed.fragment:
        raise ValueError("Source URL cannot contain credentials or fragments")
    if parsed.scheme == "http":
        if not allow_loopback_http or parsed.hostname != "127.0.0.1" or parsed.port is None:
            raise ValueError("HTTP sources are restricted to explicit 127.0.0.1:<port>")
        if not 1 <= parsed.port <= 65535:
            raise ValueError("Invalid source port")
        use_tls = False
        host = "127.0.0.1"
        port = parsed.port
    elif parsed.scheme == "https":
        origin = parsed.netloc
        if not origin or origin not in allowed_https_origins:
            raise ValueError("HTTPS source origin is not on host allowlist")
        use_tls = True
        host = parsed.hostname or ""
        port = parsed.port
    else:
        raise ValueError("Unsupported source URL scheme")

    target_path = parsed.path or "/"
    if parsed.query:
        target_path = f"{target_path}?{parsed.query}"
    if any(ord(ch) < 32 for ch in target_path):
        raise ValueError("Control characters not allowed in source path")

    headers = {
        "Accept": "application/json",
        "User-Agent": "TokenFoundry-Core/1.0",
    }

    def _fetch() -> dict[str, Any]:
        conn = (
            HTTPSConnection(host, port=port, timeout=timeout)
            if use_tls
            else HTTPConnection(host, port=port, timeout=timeout)
        )
        try:
            conn.request("GET", target_path, headers=headers)
            resp = conn.getresponse()
            if resp.status != 200:
                raise ResearchUnavailableError(
                    f"Approved source returned HTTP {resp.status}"
                )
            raw = resp.read(max_bytes + 1)
            if len(raw) > max_bytes:
                raise ResearchUnavailableError("Approved source response exceeded size limit")
            doc = json.loads(
                raw.decode("utf-8"),
                object_pairs_hook=unique,
                parse_float=Decimal,
                parse_constant=_reject_constant,
            )
            if type(doc) is not dict:
                raise ResearchUnavailableError("Approved source returned non-object JSON")
            return doc
        except ResearchUnavailableError:
            raise
        except Exception:  # noqa: BLE001 - fail closed without exposing transport details
            raise ResearchUnavailableError("Approved source read failed") from None
        finally:
            conn.close()

    return _fetch


class ResearchCatalog:
    """Host-owned allowlist of approved research sources."""

    def __init__(self, sources: Sequence[ResearchSource]):
        if not sources or len(sources) > MAX_CATALOG_SOURCES:
            raise ValueError(
                f"Catalog must contain 1 to {MAX_CATALOG_SOURCES} approved sources"
            )
        mapping: dict[str, ResearchSource] = {}
        for src in sources:
            if not isinstance(src, ResearchSource):
                raise TypeError("Catalog entries must be ResearchSource instances")
            if src.source_id in mapping:
                raise ValueError(f"Duplicate source_id in catalog: {src.source_id}")
            mapping[src.source_id] = src
        self._sources = mapping

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(self._sources.keys())

    def __len__(self) -> int:
        return len(self._sources)

    def get(self, source_id: str) -> ResearchSource:
        if source_id not in self._sources:
            raise KeyError(f"Unknown source_id: {source_id}")
        return self._sources[source_id]

    def directory(self) -> list[dict[str, Any]]:
        return [src.metadata() for src in self._sources.values()]

    @classmethod
    def from_json_file(
        cls,
        path: str | Path,
        *,
        allow_loopback_http: bool = True,
        allowed_https_origins: frozenset[str] = frozenset(),
        timeout: int = 10,
    ) -> ResearchCatalog:
        p = Path(path)
        if not os.path.isabs(str(p)):
            raise ValueError("Catalog path must be absolute")
        with p.open("rb") as fh:
            raw_bytes = fh.read(MAX_RESPONSE_BYTES + 1)
        if len(raw_bytes) > MAX_RESPONSE_BYTES:
            raise ValueError("Catalog manifest exceeds 1 MiB size limit")
        raw = raw_bytes.decode("utf-8")
        manifest = json.loads(
            raw,
            object_pairs_hook=unique,
            parse_constant=_reject_constant,
        )
        if type(manifest) is not dict or set(manifest) != {"sources"}:
            raise ValueError("Catalog manifest must be an object with a single 'sources' key")
        items = manifest["sources"]
        if type(items) is not list or not items:
            raise ValueError("Catalog 'sources' must be a non-empty list")

        allowed_entry_keys = {
            "source_id",
            "title",
            "description",
            "publisher",
            "cadence",
            "unit",
            "unit_prefix",
            "tags",
            "expected_version",
            "url",
        }
        required_entry_keys = {
            "source_id",
            "title",
            "description",
            "publisher",
            "cadence",
            "unit",
            "url",
        }
        sources: list[ResearchSource] = []
        for entry in items:
            if type(entry) is not dict:
                raise ValueError("Each catalog entry must be a JSON object")
            if not required_entry_keys.issubset(entry) or not set(entry).issubset(
                allowed_entry_keys
            ):
                raise ValueError("Invalid catalog entry keys")
            tags_raw = entry.get("tags", [])
            if type(tags_raw) is not list or not all(type(t) is str for t in tags_raw):
                raise ValueError("tags must be a list of strings")
            fetcher = http_source_fetcher(
                entry["url"],
                allow_loopback_http=allow_loopback_http,
                allowed_https_origins=allowed_https_origins,
                timeout=timeout,
            )
            sources.append(
                ResearchSource(
                    source_id=entry["source_id"],
                    title=entry["title"],
                    description=entry["description"],
                    publisher=entry["publisher"],
                    cadence=entry["cadence"],
                    unit=entry["unit"],
                    unit_prefix=entry.get("unit_prefix", ""),
                    tags=tuple(tags_raw),
                    expected_version=entry.get("expected_version"),
                    fetcher=fetcher,
                )
            )
        return cls(sources)


def _singular(word: str) -> str:
    if len(word) > 5 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _tokens(text: str) -> set[str]:
    cleaned = re.sub(r"['’]s\b", "", text.casefold())
    return {_singular(w) for w in re.findall(r"[a-z]{2,}", cleaned)}


def _extract_proper_and_opener_tokens(stripped_possessive: str) -> tuple[set[str], set[str]]:
    """Extract mandatory proper-noun tokens without misclassifying sentence-leading openers."""
    proper_tokens: set[str] = set()
    opener_candidates: set[str] = set()
    mid_sentence_tokens: set[str] = set()
    ignored_caps = _DISCOVERY_STOPWORDS | {"gbp", "usd", "eur"}

    for match in re.finditer(r"\b[A-Za-z]{2,}\b", stripped_possessive):
        word = match.group(0)
        norm = _singular(word.casefold())
        is_sentence_start = match.start() == 0 or bool(
            _SENTENCE_START_RE.search(stripped_possessive[: match.start()])
        )
        if not is_sentence_start:
            mid_sentence_tokens.add(norm)
        if not word[0].isupper() or norm in ignored_caps:
            continue
        if is_sentence_start and norm in _SENTENCE_OPENER_WORDS:
            opener_candidates.add(norm)
        else:
            proper_tokens.add(norm)

    dropped_openers = opener_candidates - mid_sentence_tokens
    return proper_tokens, dropped_openers


def discover_sources(
    question: str,
    catalog: ResearchCatalog,
    *,
    preferred_cadence: str | None = None,
    max_candidates: int = 3,
) -> dict[str, Any]:
    """Deterministically shortlist host-approved sources locally with zero inference or fetches."""
    if type(question) is not str or not 0 < len(question.strip()) <= 4096:
        raise ValueError("Expected a non-empty question")
    if not isinstance(catalog, ResearchCatalog):
        raise TypeError("Expected a ResearchCatalog")
    if not 1 <= max_candidates <= 8:
        raise ValueError("max_candidates must be between 1 and 8")

    stripped_possessive = re.sub(r"['’]s\b", "", question)
    proper_tokens, dropped_openers = _extract_proper_and_opener_tokens(stripped_possessive)
    query_tokens = _tokens(question) - _DISCOVERY_STOPWORDS - dropped_openers
    if not query_tokens:
        return {"status": "no_match", "candidates": []}

    all_catalog_tokens: set[str] = set()
    entries: list[tuple[dict[str, Any], set[str], set[str]]] = []
    for meta in catalog.directory():
        primary = (
            _tokens(meta["title"])
            | _tokens(meta["id"].replace("_", " ").replace("-", " "))
            | {_singular(t.casefold()) for t in meta["tags"]}
        ) - _DISCOVERY_STOPWORDS
        secondary = _tokens(meta["description"]) - _DISCOVERY_STOPWORDS
        all_catalog_tokens |= primary | secondary
        entries.append((meta, primary, primary | secondary))

    has_unknown_query_term = bool(query_tokens - all_catalog_tokens)
    scored: list[tuple[tuple[int, int, int], dict[str, Any]]] = []
    for meta, primary, combined in entries:
        if proper_tokens and not proper_tokens <= combined:
            continue
        matched_primary = query_tokens & primary
        matched_all = query_tokens & combined
        if not matched_primary:
            continue
        coverage = len(matched_all) / len(query_tokens)
        if has_unknown_query_term and coverage < 0.75:
            continue
        if coverage < 0.5:
            continue
        if len(query_tokens) >= 2 and len(matched_all) < 2:
            continue
        cadence_match = (
            1
            if preferred_cadence in VALID_CADENCES and meta["cadence"] == preferred_cadence
            else 0
        )
        scored.append(((len(matched_primary), len(matched_all), cadence_match), meta))

    if not scored:
        return {"status": "no_match", "candidates": []}

    scored.sort(key=lambda item: (-item[0][0], -item[0][1], -item[0][2], item[1]["id"]))
    best_topic = scored[0][0][:2]
    top_topic = [item for item in scored if item[0][:2] == best_topic]

    if len(top_topic) == 1:
        return {"status": "candidate", "candidates": [top_topic[0][1]]}

    # Break exact topic ties only if preferred_cadence selects a unique candidate
    if preferred_cadence in VALID_CADENCES:
        cadence_hits = [item for item in top_topic if item[0][2] == 1]
        if len(cadence_hits) == 1:
            return {"status": "candidate", "candidates": [cadence_hits[0][1]]}

    return {
        "status": "clarify",
        "candidates": [meta for _, meta in top_topic[:max_candidates]],
    }


def parse_source_selection(raw_text: str, allowed_ids: Sequence[str]) -> tuple[str, ...]:
    """Parse a strict JSON array of unique exact allowlisted source IDs. Never match prose substrings."""
    allowed_set = set(allowed_ids)
    try:
        parsed = parse_strict_json(raw_text)
    except OutputValidationError as exc:
        raise ResearchSelectionError(str(exc)) from None
    if type(parsed) is not list:
        raise ResearchSelectionError("Source selection must be a JSON array of source IDs")
    if any(type(item) is not str or not item for item in parsed):
        raise ResearchSelectionError("Source selection entries must be non-empty strings")
    if len(set(parsed)) != len(parsed):
        raise ResearchSelectionError("Source selection contains duplicate source IDs")
    unknown = [item for item in parsed if item not in allowed_set]
    if unknown:
        raise ResearchSelectionError(
            "Source selection contains out-of-scope ID(s): " + ", ".join(sorted(unknown))
        )
    return tuple(parsed)


def evaluate_selection(
    selected_ids: Sequence[str],
    expected_ids: Sequence[str],
    allowed_ids: Sequence[str],
) -> dict[str, Any]:
    """Measure pre-fetch selection precision and recall against frozen expected IDs."""
    allowed_set = set(allowed_ids)
    sel = tuple(selected_ids)
    exp = tuple(expected_ids)
    if not set(sel) <= allowed_set or not set(exp) <= allowed_set:
        raise ValueError("Selected and expected IDs must belong to allowed_ids")
    omissions = tuple(sorted(set(exp) - set(sel)))
    unnecessary = tuple(sorted(set(sel) - set(exp)))
    return {
        "exact_match": set(sel) == set(exp),
        "selected_ids": sel,
        "expected_ids": exp,
        "omissions": omissions,
        "unnecessary": unnecessary,
    }


def select_sources(
    question: str,
    catalog: ResearchCatalog,
    *,
    selector_infer: Callable[[str], str] | None = None,
    preferred_cadence: str | None = None,
    call_counter: list[int] | None = None,
) -> tuple[tuple[str, ...], str]:
    """Select matching source ID(s) from the host-approved directory without reading records."""
    if selector_infer is not None:
        prompt = (
            SELECTOR_PROMPT
            + "Directory:\n"
            + json.dumps(catalog.directory(), sort_keys=True)
            + "\nQuestion: "
            + question.strip()
        )
        if call_counter is not None:
            call_counter.append(1)
        try:
            raw = selector_infer(prompt)
        except Exception:  # noqa: BLE001 - fail closed on untrusted selector callback
            raise ResearchUnavailableError("Local source selector unavailable") from None
        return parse_source_selection(raw, catalog.ids), "local_model_selector"

    shortlist = discover_sources(
        question, catalog, preferred_cadence=preferred_cadence
    )
    if shortlist["status"] == "no_match":
        return (), "deterministic_catalog"
    return (
        tuple(c["id"] for c in shortlist["candidates"]),
        "deterministic_catalog",
    )


ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
ISO_UTC_TS_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})Z$")
ACCEPTED_ROW_STATUSES = frozenset({"final", "verified"})
ALLOWED_ROW_KEYS = frozenset({"period", "value", "unit", "status", "source_ref"})


@dataclass(frozen=True)
class ValidatedEvidence:
    source_id: str
    title: str
    publisher: str
    version: str
    published_at: str
    cadence: str
    unit: str
    unit_prefix: str
    period_labels: tuple[str, ...]
    observations: tuple[Decimal, ...]
    evidence_sha256: str


def _parse_iso_date(raw: Any, field: str) -> date:
    if type(raw) is not str:
        raise ResearchEvidenceError(f"{field} must be an ISO date string")
    s = raw.strip()
    m = ISO_DATE_RE.fullmatch(s)
    if m:
        try:
            return date(int(m[1]), int(m[2]), int(m[3]))
        except ValueError:
            raise ResearchEvidenceError(f"Invalid calendar date in {field}: {s}") from None
    m_ts = ISO_UTC_TS_RE.fullmatch(s)
    if m_ts:
        try:
            dt = datetime(
                int(m_ts[1]),
                int(m_ts[2]),
                int(m_ts[3]),
                int(m_ts[4]),
                int(m_ts[5]),
                int(m_ts[6]),
            )
            return dt.date()
        except ValueError:
            raise ResearchEvidenceError(f"Invalid UTC timestamp in {field}: {s}") from None
    raise ResearchEvidenceError(
        f"{field} must use ISO YYYY-MM-DD or YYYY-MM-DDTHH:MM:SSZ"
    )


def _period_end_date(cadence: str, label: str) -> date:
    if cadence == "day":
        y, mo, d = (int(x) for x in label.split("-"))
        return date(y, mo, d)
    if cadence == "week":
        year_str, week_str = label.split("-W")
        return date.fromisocalendar(int(year_str), int(week_str), 7)
    if cadence == "month":
        y, mo = (int(x) for x in label.split("-"))
        return date(y, mo, calendar.monthrange(y, mo)[1])
    if cadence == "quarter":
        y_str, q_str = label.split("-Q")
        y, q = int(y_str), int(q_str)
        end_month = q * 3
        return date(y, end_month, calendar.monthrange(y, end_month)[1])
    if cadence == "year":
        return date(int(label), 12, 31)
    raise ResearchEvidenceError(f"Unsupported cadence for cutoff check: {cadence}")


def _parse_obs_decimal(raw: Any) -> Decimal:
    if type(raw) is bool or raw is None:
        raise ResearchEvidenceError("Missing or non-numeric observation value")
    if isinstance(raw, Decimal):
        if not raw.is_finite():
            raise ResearchEvidenceError("Non-finite observation value")
        s = format(raw, "f")
        if not DEC_RE.fullmatch(s):
            raise ResearchEvidenceError("Observation value out of decimal bounds")
        return raw
    if type(raw) is int:
        s = str(raw)
        if not DEC_RE.fullmatch(s):
            raise ResearchEvidenceError("Observation integer out of decimal bounds")
        return Decimal(s)
    if type(raw) is str:
        s = raw.strip()
        if not DEC_RE.fullmatch(s):
            raise ResearchEvidenceError(
                "Observation value must be a plain decimal without placeholders or separators"
            )
        return Decimal(s)
    raise ResearchEvidenceError("Unsupported observation value type")


def validate_source_payload(
    source: ResearchSource,
    payload: Any,
    *,
    evidence_cutoff: str | None = None,
    budget: PlanBudget | None = None,
) -> ValidatedEvidence:
    """Independently verify identity, provenance, dates, units, cutoff and completeness."""
    effective_budget = budget if budget is not None else PlanBudget()
    if type(payload) is not dict or "error" in payload or "errors" in payload:
        raise ResearchEvidenceError("Source payload is invalid or contains an error")
    if payload.get("source_id") != source.source_id:
        raise ResearchEvidenceError("Source payload identity mismatch")
    if payload.get("publisher") != source.publisher:
        raise ResearchEvidenceError("Source payload publisher provenance mismatch")

    version_raw = payload.get("version")
    try:
        version = _check_clean_str(version_raw, "version", max_len=64)
    except ValueError as exc:
        raise ResearchEvidenceError(str(exc)) from None
    if source.expected_version is not None and version != source.expected_version:
        raise ResearchEvidenceError("Source version does not match pinned expected version")

    published_raw = payload.get("published_at")
    published_date = _parse_iso_date(published_raw, "published_at")
    cutoff_date: date | None = None
    if evidence_cutoff is not None:
        cutoff_date = _parse_iso_date(evidence_cutoff, "evidence_cutoff")
        if published_date > cutoff_date:
            raise ResearchEvidenceError(
                f"Source snapshot published_at ({published_raw}) exceeds evidence cutoff ({evidence_cutoff})"
            )

    if payload.get("cadence") != source.cadence:
        raise ResearchEvidenceError("Source payload cadence mismatch")
    if payload.get("unit") != source.unit:
        raise ResearchEvidenceError("Source payload unit mismatch")

    for flag in ("missing_periods", "gaps"):
        if flag in payload:
            val = payload[flag]
            if type(val) is not list or len(val) != 0:
                raise ResearchEvidenceError(f"Source reports {flag}; incomplete evidence rejected")

    rows = payload.get("observations")
    if type(rows) is not list or not rows:
        raise ResearchEvidenceError("Source observations missing or empty")
    if len(rows) > effective_budget.max_observations:
        raise ResearchEvidenceError("Source observations exceed maximum allowed count")
    if "total" in payload:
        total = payload["total"]
        if type(total) is not int or total != len(rows):
            raise ResearchEvidenceError("Incomplete source read: total does not match observation count")

    period_labels: list[str] = []
    values: list[Decimal] = []
    for row in rows:
        if type(row) is not dict:
            raise ResearchEvidenceError("Each observation row must be a JSON object")
        if not {"period", "value"}.issubset(row) or not set(row).issubset(ALLOWED_ROW_KEYS):
            raise ResearchEvidenceError("Observation row has invalid or missing keys")
        if "status" in row:
            st = row["status"]
            if type(st) is not str or st not in ACCEPTED_ROW_STATUSES:
                raise ResearchEvidenceError(
                    f"Unverified or missing observation status rejected: {st!r}"
                )
        if "unit" in row and row["unit"] != source.unit:
            raise ResearchEvidenceError("Mixed observation units detected in source payload")
        try:
            period = _check_clean_str(row["period"], "period", max_len=16)
        except ValueError as exc:
            raise ResearchEvidenceError(str(exc)) from None
        val = _parse_obs_decimal(row["value"])
        period_labels.append(period)
        values.append(val)

    try:
        checked_cadence, valid_labels = validate_consecutive_periods(period_labels)
    except PlanningError as exc:
        raise ResearchEvidenceError(str(exc)) from None
    if checked_cadence != source.cadence:
        raise ResearchEvidenceError("Observation period granularity contradicts source cadence")

    if cutoff_date is not None:
        for lbl in valid_labels:
            if _period_end_date(checked_cadence, lbl) > cutoff_date:
                raise ResearchEvidenceError(
                    f"Observation {lbl} extends beyond evidence cutoff {evidence_cutoff}"
                )

    canonical = json.dumps(
        {
            "source_id": source.source_id,
            "publisher": source.publisher,
            "version": version,
            "cadence": source.cadence,
            "unit": source.unit,
            "period_labels": list(valid_labels),
            "observations": [format(v, "f") for v in values],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    return ValidatedEvidence(
        source_id=source.source_id,
        title=source.title,
        publisher=source.publisher,
        version=version,
        published_at=str(published_raw).strip(),
        cadence=source.cadence,
        unit=source.unit,
        unit_prefix=source.unit_prefix,
        period_labels=valid_labels,
        observations=tuple(values),
        evidence_sha256=digest,
    )


_CURRENCY_WORDS = {
    "gbp": "GBP",
    "pounds": "GBP",
    "sterling": "GBP",
    "usd": "USD",
    "dollars": "USD",
    "eur": "EUR",
    "euros": "EUR",
}
_CURRENCY_SYMBOLS = {"£": "GBP", "$": "USD", "€": "EUR"}


@dataclass(frozen=True)
class ResearchResult:
    text: str
    evidence: ValidatedEvidence
    execution: ExecutionResult
    horizons: tuple[int, ...]
    selected_ids: tuple[str, ...]
    selection_mode: str
    catalog_size: int
    evidence_cutoff: str | None
    model_calls: int


def _extract_prompt_currencies(question: str) -> set[str]:
    found = {
        code for sym, code in _CURRENCY_SYMBOLS.items() if sym in question
    }
    for m in re.finditer(r"\b(gbp|pounds|sterling|usd|dollars|eur|euros)\b", question, re.IGNORECASE | re.ASCII):
        found.add(_CURRENCY_WORDS[m.group(1).lower()])
    return found


def run_research_forecast(
    question: str,
    catalog: ResearchCatalog,
    *,
    selector_infer: Callable[[str], str] | None = None,
    evidence_cutoff: str | None = None,
    budget: PlanBudget | None = None,
    call_counter: list[int] | None = None,
    sandbox_limits: Any = None,
    strategy: Any = None,
) -> ResearchResult:
    """Discover an approved source, validate evidence and run a reproducible deterministic forecast."""
    effective_budget = budget if budget is not None else PlanBudget()
    if type(question) is not str:
        raise ResearchRequestError("Question must be a string")
    q = question.strip()
    if not 1 <= len(q) <= effective_budget.max_input_chars:
        raise ResearchRequestError("Question length out of bounds")
    if any(ord(ch) < 32 and ch not in "\n\r\t" for ch in q):
        raise ResearchRequestError("Control characters are not allowed in requests")

    # 1. Extract and validate explicit forecast horizons BEFORE selecting or fetching any source
    try:
        horizons, requested_unit = _extract_horizon_spec(q)
    except PlanningError as exc:
        raise ResearchRequestError(str(exc)) from None
    if not horizons or requested_unit is None:
        raise ResearchRequestError(
            "Clarify explicit integer forecast horizon(s) between 1 and 12"
        )
    if not 1 <= len(horizons) <= effective_budget.max_horizons:
        raise ResearchRequestError("Request between 1 and 3 forecast horizons")
    if any(type(h) is not int or not 1 <= h <= effective_budget.max_horizon_value for h in horizons):
        raise ResearchRequestError("Specify explicit integer forecast horizon(s) between 1 and 12")
    if len(set(horizons)) != len(horizons):
        raise ResearchRequestError("Repeated horizon")

    prompt_currencies = _extract_prompt_currencies(q)
    if len(prompt_currencies) > 1:
        raise ResearchRequestError("Specify one consistent currency in the request")

    # 2. Discover / select approved source(s) strictly within the host catalog
    local_calls: list[int] = []
    selected_ids, selection_mode = select_sources(
        q,
        catalog,
        selector_infer=selector_infer,
        preferred_cadence=requested_unit if requested_unit in VALID_CADENCES else None,
        call_counter=local_calls,
    )
    if call_counter is not None:
        call_counter.extend(local_calls)

    if len(selected_ids) == 0:
        raise ResearchRequestError("No approved research source matched the request")
    if len(selected_ids) > 1:
        if selection_mode == "local_model_selector":
            raise ResearchSelectionError(
                "Source selector returned multiple sources for a single-series forecast: "
                + ", ".join(selected_ids)
            )
        raise ResearchRequestError(
            "Ambiguous research request; clarify which approved source to use: "
            + ", ".join(selected_ids)
        )

    source = catalog.get(selected_ids[0])

    # 3. Verify cadence & prompt unit compatibility BEFORE network/file fetch
    if requested_unit not in (source.cadence, "period"):
        raise ResearchRequestError(
            f"Cadence mismatch: requested {requested_unit} horizon but approved source "
            f"{source.source_id} uses {source.cadence} observations"
        )
    if prompt_currencies:
        req_cur = next(iter(prompt_currencies))
        if source.unit.upper() != req_cur:
            raise ResearchRequestError(
                f"Unit mismatch: prompt requested {req_cur} but approved source "
                f"{source.source_id} uses {source.unit}"
            )

    # 4. Execute single host-bound fetch and verify evidence integrity
    try:
        payload = source.fetcher()
    except ResearchUnavailableError:
        raise
    except Exception:  # noqa: BLE001 - fail closed without leaking transport details
        raise ResearchUnavailableError("Approved source read failed") from None

    evidence = validate_source_payload(
        source,
        payload,
        evidence_cutoff=evidence_cutoff,
        budget=effective_budget,
    )
    try:
        _validate_forecast_bounds(horizons, evidence.observations, effective_budget)
    except PlanningError as exc:
        raise ResearchEvidenceError(str(exc)) from None

    # 5. Run exact deterministic rolling-origin competing-model forecast outside the model
    plan = ValidatedPlan(
        intent="forecast",
        source="approved_research",
        operation="research_forecast",
        label=source.title,
        cadence=evidence.cadence,
        horizons=horizons,
        observations=evidence.observations,
        period_labels=evidence.period_labels,
        unit_prefix=evidence.unit_prefix,
        strategy_id=strategy.strategy_id if strategy is not None else None,
        strategy_version=strategy.version if strategy is not None else None,
        candidate_methods=strategy.candidates if strategy is not None else (),
        strategy_params=strategy.parameter_items if strategy is not None else (),
    )
    if sandbox_limits is not None:
        from tf_sandbox import SandboxError, execute_plan_isolated

        try:
            exec_result, _ = execute_plan_isolated(plan, limits=sandbox_limits)
        except SandboxError:
            raise ResearchUnavailableError("Isolated research forecast execution failed") from None
    else:
        exec_result = execute_plan(plan)

    cutoff_clause = f", cutoff {evidence_cutoff}" if evidence_cutoff else ""
    citation = (
        f"Source: {evidence.source_id} ({evidence.publisher}, version {evidence.version}, "
        f"published {evidence.published_at}, unit {evidence.unit}{cutoff_clause}, "
        f"discovery {selection_mode}, evidence {evidence.evidence_sha256[:12]})."
    )
    full_text = exec_result.text + "\n" + citation
    return ResearchResult(
        text=full_text,
        evidence=evidence,
        execution=exec_result,
        horizons=horizons,
        selected_ids=selected_ids,
        selection_mode=selection_mode,
        catalog_size=len(catalog),
        evidence_cutoff=evidence_cutoff,
        model_calls=len(local_calls),
    )

"""Host-governed public research search, authoritative provenance verification and isolated execution.

Extends TokenFoundry Core research beyond static supplied catalogues (`TF_RESEARCH_CATALOG`)
without ever allowing arbitrary caller/model URLs, unapproved domains, redirects, SSRF to
private networks, or in-process execution on untrusted remote evidence.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import socket
import ssl
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from http.client import HTTPConnection, HTTPSConnection
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlsplit

from local_agent import unique
from tf_planner import (
    ExecutionResult,
    PlanBudget,
    PlanningError,
    ValidatedPlan,
    _extract_horizon_spec,
    _validate_forecast_bounds,
    execute_plan,
)
from tf_research import (
    ISO_DATE_RE,
    MAX_RESPONSE_BYTES,
    SOURCE_ID_RE,
    VALID_CADENCES,
    ResearchCatalog,
    ResearchEvidenceError,
    ResearchRequestError,
    ResearchSelectionError,
    ResearchSource,
    ResearchUnavailableError,
    ValidatedEvidence,
    _extract_prompt_currencies,
    _reject_constant,
    select_sources,
    validate_source_payload,
)
from tf_sandbox import SandboxError, SandboxLimits, execute_plan_isolated

MAX_SEARCH_RESULTS = 16
MAX_QUERY_CHARS = 200
_SAFE_QUERY_RE = re.compile(r"[^A-Za-z0-9 ,._-]+")


@dataclass(frozen=True)
class ValidatedUrl:
    scheme: str
    origin: str
    host: str
    port: int | None
    path: str
    target_path: str
    use_tls: bool


def validate_public_url(
    url: str,
    *,
    allowed_origins: frozenset[str],
    allowed_path_prefixes: tuple[str, ...] = (),
    allow_loopback_http: bool = False,
) -> ValidatedUrl:
    """Validate an approved HTTP(S) URL strictly against host allowlists and path hygiene."""
    if type(url) is not str or not url.strip() or len(url) > 2048:
        raise ValueError("URL must be a bounded non-empty string")
    if any(ord(ch) < 32 for ch in url):
        raise ValueError("Control characters not allowed in URL")
    parsed = urlsplit(url)
    if parsed.username or parsed.password or parsed.fragment:
        raise ValueError("URL cannot contain credentials or fragments")

    path = parsed.path or "/"
    segments = path.split("/")
    lower_path = path.lower()
    if (
        "." in segments
        or ".." in segments
        or "//" in path
        or "\\" in path
        or any(tok in lower_path for tok in ("%2e", "%2f", "%5c", "%00"))
    ):
        raise ValueError("Path traversal or encoded separator segments are not allowed in URL")

    if allowed_path_prefixes and not any(path.startswith(pref) for pref in allowed_path_prefixes):
        raise ValueError("URL path is outside host-approved path prefixes")

    origin = parsed.netloc
    if not origin or origin not in allowed_origins:
        raise ValueError("URL origin is not on host allowlist")

    if parsed.scheme == "http":
        if not allow_loopback_http or parsed.hostname != "127.0.0.1" or parsed.port is None:
            raise ValueError("HTTP URLs are restricted to explicit loopback 127.0.0.1:<port>")
        if not 1 <= parsed.port <= 65535:
            raise ValueError("Invalid HTTP port")
        use_tls = False
        host = "127.0.0.1"
        port: int | None = parsed.port
    elif parsed.scheme == "https":
        if not parsed.hostname:
            raise ValueError("HTTPS URL missing hostname")
        use_tls = True
        host = parsed.hostname
        port = parsed.port
    else:
        raise ValueError("Unsupported URL scheme")

    target_path = f"{path}?{parsed.query}" if parsed.query else path
    return ValidatedUrl(
        scheme=parsed.scheme,
        origin=origin,
        host=host,
        port=port,
        path=path,
        target_path=target_path,
        use_tls=use_tls,
    )


def _is_strictly_public_ip(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> bool:
    """Return True only for globally routable public IPs, unwrapping embedded IPv6 transitions."""
    if (
        not ip_obj.is_global
        or ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    ):
        return False
    if isinstance(ip_obj, ipaddress.IPv6Address):
        if ip_obj.ipv4_mapped is not None and not _is_strictly_public_ip(ip_obj.ipv4_mapped):
            return False
        if ip_obj.sixtofour is not None and not _is_strictly_public_ip(ip_obj.sixtofour):
            return False
        if ip_obj.teredo is not None:
            server_ip, client_ip = ip_obj.teredo
            if not _is_strictly_public_ip(server_ip) or not _is_strictly_public_ip(client_ip):
                return False
    return True


def assert_public_dns_target(
    host: str,
    port: int | None,
    *,
    resolver: Callable[..., list[Any]] | None = None,
) -> tuple[str, ...]:
    """Ensure HTTPS hostname resolves exclusively to globally routable public IPs (SSRF guard)."""
    lookup = resolver if resolver is not None else socket.getaddrinfo
    try:
        infos = lookup(host, port or 443)
    except Exception:  # noqa: BLE001 - fail closed without leaking DNS internals
        raise ResearchUnavailableError("Unable to resolve approved public host") from None
    if not infos:
        raise ResearchUnavailableError("Approved public host resolved to no addresses")

    resolved: list[str] = []
    for item in infos:
        sockaddr = item[4]
        ip_str = str(sockaddr[0])
        try:
            ip_obj = ipaddress.ip_address(ip_str)
        except ValueError:
            raise ResearchUnavailableError("Invalid IP returned by resolver") from None
        if not _is_strictly_public_ip(ip_obj):
            raise ResearchUnavailableError("Blocked non-public destination IP address")
        if ip_str not in resolved:
            resolved.append(ip_str)
    return tuple(resolved)


class _PinnedHTTPSConnection(HTTPSConnection):
    """HTTPSConnection connecting strictly to pre-validated IPs while keeping TLS SNI/cert verification."""

    def __init__(
        self,
        host: str,
        *,
        pinned_ips: tuple[str, ...],
        port: int | None = None,
        timeout: float | None = None,
        context: ssl.SSLContext | None = None,
    ) -> None:
        if not pinned_ips:
            raise ValueError("pinned_ips must be non-empty")
        super().__init__(
            host,
            port=port,
            timeout=timeout,
            context=context if context is not None else ssl.create_default_context(),
        )
        self._pinned_ips = pinned_ips

    def connect(self) -> None:
        last_err: OSError | None = None
        for pinned_ip in self._pinned_ips:
            raw_sock = None
            try:
                raw_sock = socket.create_connection(
                    (pinned_ip, self.port),
                    self.timeout,
                    self.source_address,
                )
                if self._tunnel_host:
                    self.sock = raw_sock
                    self._tunnel()
                    server_hostname = self._tunnel_host
                else:
                    server_hostname = self.host
                self.sock = self._context.wrap_socket(
                    raw_sock,
                    server_hostname=server_hostname,
                )
                return
            except OSError as exc:
                last_err = exc
                if raw_sock is not None:
                    try:
                        raw_sock.close()
                    except OSError:
                        pass
                self.sock = None
        assert last_err is not None
        raise last_err


def safe_http_get_json(
    validated: ValidatedUrl,
    *,
    timeout_s: int = 8,
    max_bytes: int = 524_288,
    resolver: Callable[..., list[Any]] | None = None,
) -> tuple[dict[str, Any], str]:
    """Execute one bounded GET with SSRF DNS-pinning guard, zero redirects, strict JSON and raw SHA-256."""
    pinned_ips: tuple[str, ...] = ()
    if validated.use_tls:
        pinned_ips = assert_public_dns_target(validated.host, validated.port, resolver=resolver)

    headers = {
        "Accept": "application/json",
        "User-Agent": "TokenFoundry-Core/1.0",
    }
    conn: HTTPConnection = (
        _PinnedHTTPSConnection(
            validated.host,
            pinned_ips=pinned_ips,
            port=validated.port,
            timeout=timeout_s,
        )
        if validated.use_tls
        else HTTPConnection(validated.host, port=validated.port, timeout=timeout_s)
    )
    try:
        conn.request("GET", validated.target_path, headers=headers)
        resp = conn.getresponse()
        if 300 <= resp.status < 400:
            raise ResearchUnavailableError("Redirects are blocked for public research reads")
        if resp.status != 200:
            raise ResearchUnavailableError(f"Approved public endpoint returned HTTP {resp.status}")
        raw = resp.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise ResearchUnavailableError("Approved public response exceeded byte cap")
        raw_sha256 = hashlib.sha256(raw).hexdigest()
        doc = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=unique,
            parse_float=Decimal,
            parse_constant=_reject_constant,
        )
        if type(doc) is not dict:
            raise ResearchUnavailableError("Approved public endpoint returned non-object JSON")
        return doc, raw_sha256
    except ResearchUnavailableError:
        raise
    except Exception:  # noqa: BLE001 - fail closed without exposing backend/network trace
        raise ResearchUnavailableError("Approved public research read failed") from None
    finally:
        conn.close()


@dataclass(frozen=True)
class PublicResearchPolicy:
    """Host-owned policy governing approved public search and authoritative source allowlists."""

    provider_id: str
    search_url: str
    allowed_search_origins: frozenset[str]
    allowed_source_origins: frozenset[str]
    allowed_publishers: frozenset[str]
    allowed_path_prefixes: tuple[str, ...] = ()
    max_search_results: int = 8
    max_response_bytes: int = 524_288
    timeout_s: int = 8
    allow_loopback_http: bool = False
    evidence_cutoff: str | None = None

    def __post_init__(self) -> None:
        if type(self.provider_id) is not str or not SOURCE_ID_RE.fullmatch(self.provider_id):
            raise ValueError(f"Invalid provider_id: {self.provider_id!r}")
        if not self.allowed_search_origins:
            raise ValueError("allowed_search_origins must be non-empty")
        if not self.allowed_source_origins:
            raise ValueError("allowed_source_origins must be non-empty")
        if not self.allowed_publishers:
            raise ValueError("allowed_publishers must be non-empty")
        if not 1 <= self.max_search_results <= MAX_SEARCH_RESULTS:
            raise ValueError(f"max_search_results must be between 1 and {MAX_SEARCH_RESULTS}")
        if not 1024 <= self.max_response_bytes <= MAX_RESPONSE_BYTES:
            raise ValueError(f"max_response_bytes must be between 1024 and {MAX_RESPONSE_BYTES}")
        if not 1 <= self.timeout_s <= 15:
            raise ValueError("timeout_s must be between 1 and 15")
        if self.evidence_cutoff is not None and (
            type(self.evidence_cutoff) is not str
            or not ISO_DATE_RE.fullmatch(self.evidence_cutoff)
        ):
            raise ValueError("evidence_cutoff must be an ISO YYYY-MM-DD date")
        validate_public_url(
            self.search_url,
            allowed_origins=self.allowed_search_origins,
            allow_loopback_http=self.allow_loopback_http,
        )

    @classmethod
    def from_json_file(cls, path: str | Path) -> PublicResearchPolicy:
        p = Path(path)
        if not os.path.isabs(str(p)):
            raise ValueError("Public research policy path must be absolute")
        with p.open("rb") as fh:
            raw = fh.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise ValueError("Policy manifest exceeds size limit")
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_constant=_reject_constant)
        if type(data) is not dict:
            raise ValueError("Policy manifest must be a JSON object")
        allowed_keys = {
            "provider_id",
            "search_url",
            "allowed_search_origins",
            "allowed_source_origins",
            "allowed_publishers",
            "allowed_path_prefixes",
            "max_search_results",
            "max_response_bytes",
            "timeout_s",
            "allow_loopback_http",
            "evidence_cutoff",
        }
        required_keys = {
            "provider_id",
            "search_url",
            "allowed_search_origins",
            "allowed_source_origins",
            "allowed_publishers",
        }
        if not required_keys.issubset(data) or not set(data).issubset(allowed_keys):
            raise ValueError("Invalid public research policy manifest keys")
        return cls(
            provider_id=data["provider_id"],
            search_url=data["search_url"],
            allowed_search_origins=frozenset(data["allowed_search_origins"]),
            allowed_source_origins=frozenset(data["allowed_source_origins"]),
            allowed_publishers=frozenset(data["allowed_publishers"]),
            allowed_path_prefixes=tuple(data.get("allowed_path_prefixes", [])),
            max_search_results=int(data.get("max_search_results", 8)),
            max_response_bytes=int(data.get("max_response_bytes", 524_288)),
            timeout_s=int(data.get("timeout_s", 8)),
            allow_loopback_http=bool(data.get("allow_loopback_http", False)),
            evidence_cutoff=data.get("evidence_cutoff"),
        )


@dataclass(frozen=True)
class PublicResearchResult:
    text: str
    evidence: ValidatedEvidence
    execution: ExecutionResult
    horizons: tuple[int, ...]
    selected_ids: tuple[str, ...]
    selection_mode: str
    provider_id: str
    search_candidates_total: int
    search_candidates_approved: int
    search_candidates_rejected: int
    source_origin: str
    raw_response_sha256: str
    search_response_sha256: str
    evidence_cutoff: str | None
    isolated_execution: bool
    model_calls: int

    def audit_record(self) -> dict[str, Any]:
        """Redacted operator audit record containing zero prompts, queries, URLs or secrets."""
        return {
            "provider_id": self.provider_id,
            "selection_mode": self.selection_mode,
            "search_candidates_total": self.search_candidates_total,
            "search_candidates_approved": self.search_candidates_approved,
            "search_candidates_rejected": self.search_candidates_rejected,
            "selected_source_id": self.evidence.source_id,
            "publisher": self.evidence.publisher,
            "source_origin_sha256": hashlib.sha256(self.source_origin.encode("utf-8")).hexdigest()[:16],
            "raw_response_sha256": self.raw_response_sha256,
            "search_response_sha256": self.search_response_sha256,
            "evidence_sha256": self.evidence.evidence_sha256,
            "isolated_execution": self.isolated_execution,
            "model_calls": self.model_calls,
            "horizons": list(self.horizons),
        }


def _sanitize_search_query(question: str) -> str:
    cleaned = _SAFE_QUERY_RE.sub(" ", question).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned[:MAX_QUERY_CHARS]


def _build_validated_search_url(policy: PublicResearchPolicy, question: str) -> ValidatedUrl:
    q = _sanitize_search_query(question)
    if not q:
        raise ResearchRequestError("Search query empty after sanitization")
    sep = "&" if "?" in policy.search_url else "?"
    full_url = f"{policy.search_url}{sep}{urlencode({'q': q, 'limit': str(policy.max_search_results)})}"
    return validate_public_url(
        full_url,
        allowed_origins=policy.allowed_search_origins,
        allow_loopback_http=policy.allow_loopback_http,
    )


def run_public_research_forecast(
    question: str,
    policy: PublicResearchPolicy,
    *,
    selector_infer: Callable[[str], str] | None = None,
    evidence_cutoff: str | None = None,
    budget: PlanBudget | None = None,
    call_counter: list[int] | None = None,
    sandbox_limits: SandboxLimits | None = None,
    use_sandbox: bool = True,
    strategy: Any = None,
    resolver: Callable[..., list[Any]] | None = None,
) -> PublicResearchResult:
    """Discover authoritative public series via approved search, verify provenance and forecast in isolation."""
    effective_budget = budget if budget is not None else PlanBudget()
    effective_cutoff = evidence_cutoff if evidence_cutoff is not None else policy.evidence_cutoff
    if effective_cutoff is not None and (
        type(effective_cutoff) is not str or not ISO_DATE_RE.fullmatch(effective_cutoff)
    ):
        raise ResearchRequestError("Invalid evidence cutoff date")
    if type(question) is not str:
        raise ResearchRequestError("Question must be a string")
    q = question.strip()
    if not 1 <= len(q) <= effective_budget.max_input_chars:
        raise ResearchRequestError("Question length out of bounds")
    if any(ord(ch) < 32 and ch not in "\n\r\t" for ch in q):
        raise ResearchRequestError("Control characters are not allowed in requests")

    # 1. Validate explicit forecast horizons and prompt currency BEFORE any network search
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

    # 2. Query approved search provider (host-bound, bounded bytes, no redirects, SSRF-checked)
    search_url = _build_validated_search_url(policy, q)
    search_doc, search_sha256 = safe_http_get_json(
        search_url,
        timeout_s=policy.timeout_s,
        max_bytes=policy.max_response_bytes,
        resolver=resolver,
    )
    if search_doc.get("provider_id") != policy.provider_id:
        raise ResearchUnavailableError("Approved public search provider identity mismatch")
    raw_results = search_doc.get("results")
    if type(raw_results) is not list:
        raise ResearchUnavailableError("Approved public search response missing results list")

    capped_results = raw_results[: policy.max_search_results]
    approved_sources: list[ResearchSource] = []
    validated_urls_by_id: dict[str, tuple[ValidatedUrl, str]] = {}
    rejected_count = 0

    # 3. Authoritative filtering BEFORE selection: untrusted domains/publishers never reach selector
    for entry in capped_results:
        if type(entry) is not dict:
            rejected_count += 1
            continue
        url_raw = entry.get("url")
        pub_raw = entry.get("publisher")
        if type(pub_raw) is not str or pub_raw.strip() not in policy.allowed_publishers:
            rejected_count += 1
            continue
        try:
            v_url = validate_public_url(
                url_raw,
                allowed_origins=policy.allowed_source_origins,
                allowed_path_prefixes=policy.allowed_path_prefixes,
                allow_loopback_http=policy.allow_loopback_http,
            )
            tags_raw = entry.get("tags", [])
            if type(tags_raw) is not list or not all(type(t) is str for t in tags_raw):
                raise ValueError("Invalid tags")
            sid = entry.get("source_id")
            if sid in validated_urls_by_id:
                raise ValueError("Duplicate source_id in search results")
            src = ResearchSource(
                source_id=sid,
                title=entry.get("title"),
                description=entry.get("description"),
                publisher=pub_raw.strip(),
                cadence=entry.get("cadence"),
                unit=entry.get("unit"),
                unit_prefix=entry.get("unit_prefix", ""),
                tags=tuple(tags_raw),
                expected_version=entry.get("expected_version"),
                fetcher=dict,  # actual fetch bound below after selection
            )
            approved_sources.append(src)
            validated_urls_by_id[src.source_id] = (v_url, url_raw)
        except (ValueError, TypeError):
            rejected_count += 1
            continue

    if not approved_sources:
        raise ResearchRequestError("No authoritative public research source matched the request")

    ephemeral_catalog = ResearchCatalog(approved_sources)

    # 4. Compact URL-free selection (deterministic or strict JSON-array local model)
    local_calls: list[int] = []
    selected_ids, raw_mode = select_sources(
        q,
        ephemeral_catalog,
        selector_infer=selector_infer,
        preferred_cadence=requested_unit if requested_unit in VALID_CADENCES else None,
        call_counter=local_calls,
    )
    if call_counter is not None:
        call_counter.extend(local_calls)

    selection_mode = (
        "public_search_local_model"
        if raw_mode == "local_model_selector"
        else "public_search_deterministic"
    )
    if len(selected_ids) == 0:
        raise ResearchRequestError("No authoritative public research source matched the request")
    if len(selected_ids) > 1:
        if raw_mode == "local_model_selector":
            raise ResearchSelectionError(
                "Source selector returned multiple sources for a single-series forecast: "
                + ", ".join(selected_ids)
            )
        raise ResearchRequestError(
            "Ambiguous public research request; clarify which authoritative source to use: "
            + ", ".join(selected_ids)
        )

    source = ephemeral_catalog.get(selected_ids[0])
    chosen_vurl, _chosen_url_raw = validated_urls_by_id[source.source_id]

    if requested_unit not in (source.cadence, "period"):
        raise ResearchRequestError(
            f"Cadence mismatch: requested {requested_unit} horizon but authoritative source "
            f"{source.source_id} uses {source.cadence} observations"
        )
    if prompt_currencies:
        req_cur = next(iter(prompt_currencies))
        if source.unit.upper() != req_cur:
            raise ResearchRequestError(
                f"Unit mismatch: prompt requested {req_cur} but authoritative source "
                f"{source.source_id} uses {source.unit}"
            )

    # 5. Single authoritative fetch + raw & canonical provenance verification
    payload, raw_response_sha256 = safe_http_get_json(
        chosen_vurl,
        timeout_s=policy.timeout_s,
        max_bytes=policy.max_response_bytes,
        resolver=resolver,
    )
    if "canonical_url" in payload:
        canon_raw = payload["canonical_url"]
        try:
            canon_vurl = validate_public_url(
                canon_raw,
                allowed_origins=policy.allowed_source_origins,
                allowed_path_prefixes=policy.allowed_path_prefixes,
                allow_loopback_http=policy.allow_loopback_http,
            )
        except ValueError:
            raise ResearchEvidenceError("Source payload canonical_url failed authority validation") from None
        if canon_vurl.origin != chosen_vurl.origin or canon_vurl.path != chosen_vurl.path:
            raise ResearchEvidenceError("Source payload canonical_url mismatches approved origin/path")
    if payload.get("publisher") not in policy.allowed_publishers:
        raise ResearchEvidenceError("Source payload publisher is not on authoritative allowlist")

    evidence = validate_source_payload(
        source,
        payload,
        evidence_cutoff=effective_cutoff,
        budget=effective_budget,
    )
    try:
        _validate_forecast_bounds(horizons, evidence.observations, effective_budget)
    except PlanningError as exc:
        raise ResearchEvidenceError(str(exc)) from None

    # 6. Execute deterministic forecast inside isolated -I -B sandbox by default
    plan = ValidatedPlan(
        intent="forecast",
        source="approved_public_research",
        operation="public_research_forecast",
        label=source.title,
        cadence=evidence.cadence,
        horizons=horizons,
        observations=evidence.observations,
        period_labels=evidence.period_labels,
        unit_prefix=evidence.unit_prefix,
        strategy_id=strategy.strategy_id if strategy is not None else "forecast_baseline",
        strategy_version=strategy.version if strategy is not None else "1.0.0",
        candidate_methods=strategy.candidates if strategy is not None else (),
        strategy_params=strategy.parameter_items if strategy is not None else (),
    )
    if use_sandbox:
        effective_limits = sandbox_limits if sandbox_limits is not None else SandboxLimits()
        try:
            exec_result, _ = execute_plan_isolated(plan, limits=effective_limits)
        except SandboxError:
            raise ResearchUnavailableError("Isolated public research forecast execution failed") from None
    else:
        exec_result = execute_plan(plan)

    cutoff_clause = f", cutoff {effective_cutoff}" if effective_cutoff else ""
    citation = (
        f"Source: {evidence.source_id} ({evidence.publisher}, origin {chosen_vurl.origin}, "
        f"version {evidence.version}, published {evidence.published_at}, unit {evidence.unit}"
        f"{cutoff_clause}, discovery {selection_mode}, raw {raw_response_sha256[:12]}, "
        f"evidence {evidence.evidence_sha256[:12]})."
    )
    return PublicResearchResult(
        text=exec_result.text + "\n" + citation,
        evidence=evidence,
        execution=exec_result,
        horizons=horizons,
        selected_ids=selected_ids,
        selection_mode=selection_mode,
        provider_id=policy.provider_id,
        search_candidates_total=len(capped_results),
        search_candidates_approved=len(approved_sources),
        search_candidates_rejected=rejected_count,
        source_origin=chosen_vurl.origin,
        raw_response_sha256=raw_response_sha256,
        search_response_sha256=search_sha256,
        evidence_cutoff=effective_cutoff,
        isolated_execution=use_sandbox,
        model_calls=len(local_calls),
    )

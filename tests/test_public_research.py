"""TDD tests for host-governed approved public search, authoritative provenance and isolation."""

from __future__ import annotations

import hashlib
import http.server
import json
import socket
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from tf_public_research import (
    PublicResearchPolicy,
    assert_public_dns_target,
    run_public_research_forecast,
    validate_public_url,
)
from tf_research import (
    ResearchEvidenceError,
    ResearchRequestError,
    ResearchSelectionError,
    ResearchUnavailableError,
)


def _monthly_rows(values: list[str], unit: str, status: str = "final") -> list[dict]:
    return [
        {
            "period": f"2025-{idx:02d}",
            "value": val,
            "unit": unit,
            "status": status,
            "source_ref": f"pub-{idx:02d}",
        }
        for idx, val in enumerate(values, start=1)
    ]


class _MockPublicResearchEnv:
    """Loopback approved search provider + authoritative source host + untrusted host."""

    def __init__(self) -> None:
        self.search_hits_log: list[str] = []
        self.auth_fetches: list[str] = []
        self.untrusted_fetches: list[str] = []
        self.auth_payloads: dict[str, bytes] = {}
        self.auth_redirects: dict[str, str] = {}
        self.search_results_factory = None
        self._servers: list[http.server.ThreadingHTTPServer] = []
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        env = self

        class AuthHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                path = urlsplit(self.path).path
                env.auth_fetches.append(path)
                if path in env.auth_redirects:
                    self.send_response(302)
                    self.send_header("Location", env.auth_redirects[path])
                    self.end_headers()
                    return
                if path in env.auth_payloads:
                    raw = env.auth_payloads[path]
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(404)
                self.end_headers()

            def log_message(self, fmt: str, *args) -> None:
                return

        class UntrustedHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                env.untrusted_fetches.append(self.path)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"hijack":true}')

            def log_message(self, fmt: str, *args) -> None:
                return

        class SearchHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                parsed = urlsplit(self.path)
                q = parse_qs(parsed.query).get("q", [""])[0]
                env.search_hits_log.append(q)
                results = env.search_results_factory(q) if env.search_results_factory else []
                body = json.dumps({"provider_id": "approved_public_index", "results": results}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt: str, *args) -> None:
                return

        self.auth_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), AuthHandler)
        self.untrusted_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), UntrustedHandler)
        self.search_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), SearchHandler)
        self.auth_port = int(self.auth_server.server_address[1])
        self.untrusted_port = int(self.untrusted_server.server_address[1])
        self.search_port = int(self.search_server.server_address[1])

        for srv in (self.auth_server, self.untrusted_server, self.search_server):
            self._servers.append(srv)
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        for srv in self._servers:
            srv.shutdown()
            srv.server_close()


class PublicResearchSafeguardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.env = _MockPublicResearchEnv()
        self.env.start()
        self.addCleanup(self.env.stop)

        self.valid_doc = {
            "source_id": "uk_ons_freight_monthly",
            "publisher": "Office for Synthetic Statistics",
            "canonical_url": f"http://127.0.0.1:{self.env.auth_port}/v1/series/uk_ons_freight_monthly.json",
            "version": "2025.09",
            "published_at": "2025-10-12",
            "cadence": "month",
            "unit": "million_tonne_km",
            "observations": _monthly_rows(["100", "105", "110", "115", "120", "125", "130", "135", "140"], "million_tonne_km"),
        }
        self.valid_raw = json.dumps(self.valid_doc, sort_keys=True).encode("utf-8")
        self.env.auth_payloads["/v1/series/uk_ons_freight_monthly.json"] = self.valid_raw

        self.distractor_doc = {
            "source_id": "uk_ons_passengers_monthly",
            "publisher": "Office for Synthetic Statistics",
            "canonical_url": f"http://127.0.0.1:{self.env.auth_port}/v1/series/uk_ons_passengers_monthly.json",
            "version": "2025.09",
            "published_at": "2025-10-12",
            "cadence": "month",
            "unit": "million_journeys",
            "observations": _monthly_rows(["50", "51", "52", "53", "54", "55", "56", "57", "58"], "million_journeys"),
        }
        self.env.auth_payloads["/v1/series/uk_ons_passengers_monthly.json"] = json.dumps(
            self.distractor_doc, sort_keys=True
        ).encode("utf-8")

        self.policy = PublicResearchPolicy(
            provider_id="approved_public_index",
            search_url=f"http://127.0.0.1:{self.env.search_port}/search",
            allowed_search_origins=frozenset({f"127.0.0.1:{self.env.search_port}"}),
            allowed_source_origins=frozenset({f"127.0.0.1:{self.env.auth_port}"}),
            allowed_publishers=frozenset({"Office for Synthetic Statistics"}),
            allowed_path_prefixes=("/v1/series/",),
            allow_loopback_http=True,
            evidence_cutoff="2025-10-31",
        )

    def test_public_search_filters_untrusted_hits_verifies_provenance_and_executes_isolated(self) -> None:
        self.env.search_results_factory = lambda _q: [
            # Untrusted origin -> MUST be rejected before selection & never fetched
            {
                "source_id": "blog_freight_rumour",
                "title": "UK Rail Freight Monthly Rumours",
                "description": "Unverified blog post on UK rail freight volumes.",
                "publisher": "Office for Synthetic Statistics",
                "cadence": "month",
                "unit": "million_tonne_km",
                "tags": ["uk", "rail", "freight"],
                "url": f"http://127.0.0.1:{self.env.untrusted_port}/v1/series/blog.json",
            },
            # Unapproved publisher on approved host -> MUST be rejected before selection
            {
                "source_id": "uk_unapproved_pub",
                "title": "UK Rail Freight Unapproved Publisher",
                "description": "Unapproved publisher rail freight series.",
                "publisher": "Unknown Blog LLC",
                "cadence": "month",
                "unit": "million_tonne_km",
                "tags": ["uk", "rail", "freight"],
                "url": f"http://127.0.0.1:{self.env.auth_port}/v1/series/uk_ons_freight_monthly.json",
            },
            # Valid authoritative target
            {
                "source_id": "uk_ons_freight_monthly",
                "title": "UK Rail Freight Monthly Volume",
                "description": "Official monthly rail freight movement in Great Britain.",
                "publisher": "Office for Synthetic Statistics",
                "cadence": "month",
                "unit": "million_tonne_km",
                "tags": ["uk", "rail", "freight", "volume"],
                "url": f"http://127.0.0.1:{self.env.auth_port}/v1/series/uk_ons_freight_monthly.json",
            },
            # Valid distractor on approved host -> MUST NOT be fetched
            {
                "source_id": "uk_ons_passengers_monthly",
                "title": "UK Bus Passenger Monthly Journeys",
                "description": "Official monthly bus passenger journeys.",
                "publisher": "Office for Synthetic Statistics",
                "cadence": "month",
                "unit": "million_journeys",
                "tags": ["uk", "bus", "passengers"],
                "url": f"http://127.0.0.1:{self.env.auth_port}/v1/series/uk_ons_passengers_monthly.json",
            },
        ]

        res = run_public_research_forecast(
            "Forecast UK rail freight monthly volume 1 month ahead.",
            self.policy,
        )
        self.assertEqual(self.env.untrusted_fetches, [])
        self.assertEqual(self.env.auth_fetches, ["/v1/series/uk_ons_freight_monthly.json"])
        self.assertIn("1 month (2025-10): 145.000000.", res.text)
        self.assertIn("Selected linear trend", res.text)
        self.assertEqual(res.raw_response_sha256, hashlib.sha256(self.valid_raw).hexdigest())
        self.assertTrue(res.isolated_execution)
        self.assertEqual(res.search_candidates_total, 4)
        self.assertEqual(res.search_candidates_approved, 2)
        self.assertEqual(res.search_candidates_rejected, 2)
        self.assertIn(res.raw_response_sha256[:12], res.text)
        self.assertIn(res.evidence.evidence_sha256[:12], res.text)

        # Redacted operator audit must contain zero URLs, query text or secrets
        audit = res.audit_record()
        audit_blob = json.dumps(audit)
        self.assertNotIn("http://", audit_blob)
        self.assertNotIn("127.0.0.1", audit_blob)
        self.assertNotIn("Forecast UK rail freight", audit_blob)
        self.assertEqual(audit["isolated_execution"], True)
        self.assertEqual(audit["raw_response_sha256"], res.raw_response_sha256)

    def test_local_model_selector_receives_no_urls_and_rejects_out_of_scope_ids(self) -> None:
        self.env.search_results_factory = lambda _q: [
            {
                "source_id": "uk_ons_freight_monthly",
                "title": "UK Rail Freight Monthly Volume",
                "description": "Official monthly rail freight movement.",
                "publisher": "Office for Synthetic Statistics",
                "cadence": "month",
                "unit": "million_tonne_km",
                "tags": ["uk", "rail", "freight"],
                "url": f"http://127.0.0.1:{self.env.auth_port}/v1/series/uk_ons_freight_monthly.json",
            }
        ]
        seen_prompts: list[str] = []

        def fake_selector(prompt: str) -> str:
            seen_prompts.append(prompt)
            return '["uk_ons_freight_monthly"]'

        res = run_public_research_forecast(
            "Forecast UK rail freight monthly volume 1 month ahead.",
            self.policy,
            selector_infer=fake_selector,
        )
        self.assertEqual(len(seen_prompts), 1)
        self.assertNotIn("http://", seen_prompts[0])
        self.assertNotIn("/v1/series/", seen_prompts[0])
        self.assertEqual(res.selection_mode, "public_search_local_model")

        # Out-of-scope ID rejected BEFORE any source fetch
        self.env.auth_fetches.clear()
        with self.assertRaises(ResearchSelectionError):
            run_public_research_forecast(
                "Forecast UK rail freight monthly volume 1 month ahead.",
                self.policy,
                selector_infer=lambda _p: '["blog_freight_rumour"]',
            )
        self.assertEqual(self.env.auth_fetches, [])

    def test_redirect_on_authoritative_source_fails_closed(self) -> None:
        self.env.auth_redirects["/v1/series/redirect_trap.json"] = f"http://127.0.0.1:{self.env.untrusted_port}/hijack"
        self.env.search_results_factory = lambda _q: [
            {
                "source_id": "uk_redirect_trap",
                "title": "UK Freight Redirect Trap",
                "description": "Authoritative endpoint returning HTTP 302.",
                "publisher": "Office for Synthetic Statistics",
                "cadence": "month",
                "unit": "million_tonne_km",
                "tags": ["uk", "freight", "redirect"],
                "url": f"http://127.0.0.1:{self.env.auth_port}/v1/series/redirect_trap.json",
            }
        ]
        with self.assertRaises(ResearchUnavailableError):
            run_public_research_forecast(
                "Forecast UK freight redirect trap 1 month ahead.",
                self.policy,
            )
        self.assertEqual(self.env.untrusted_fetches, [])

    def test_ssrf_dns_private_loopback_and_metadata_ips_blocked_for_https(self) -> None:
        # Private, loopback, link-local metadata and IPv6 loopback must all fail closed
        for bad_ip in ("127.0.0.1", "10.0.0.8", "192.168.1.42", "169.254.169.254", "::1", "fc00::1"):
            fake_resolver = lambda host, port, ip=bad_ip: [(socket.AF_INET6 if ":" in ip else socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port or 443))]
            with self.assertRaises(ResearchUnavailableError, msg=f"Failed to block {bad_ip}"):
                assert_public_dns_target("data.gov.example", 443, resolver=fake_resolver)

        # Public routable IP passes
        good_resolver = lambda host, port: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 443))]
        ips = assert_public_dns_target("data.gov.example", 443, resolver=good_resolver)
        self.assertEqual(ips, ("93.184.216.34",))

    def test_url_and_policy_validation_blocks_traversal_credentials_and_unapproved_origins(self) -> None:
        allowed = frozenset({"api.ons.example"})
        # Valid HTTPS URL
        parsed = validate_public_url(
            "https://api.ons.example/v1/series/freight.json",
            allowed_origins=allowed,
            allowed_path_prefixes=("/v1/series/",),
            allow_loopback_http=False,
        )
        self.assertEqual(parsed.origin, "api.ons.example")

        for bad_url in (
            "http://api.ons.example/v1/series/freight.json",  # HTTP non-loopback
            "https://evil.example/v1/series/freight.json",  # unapproved origin
            "https://user:pass@api.ons.example/v1/series/freight.json",  # credentials
            "https://api.ons.example/v1/series/../secret.json",  # path traversal
            "https://api.ons.example/other/freight.json",  # wrong path prefix
            "http://127.0.0.1:8080/v1/series/freight.json",  # loopback blocked when allow_loopback_http=False
        ):
            with self.assertRaises(ValueError, msg=f"Failed to reject {bad_url}"):
                validate_public_url(
                    bad_url,
                    allowed_origins=allowed,
                    allowed_path_prefixes=("/v1/series/",),
                    allow_loopback_http=False,
                )

    def test_oversized_response_and_cutoff_or_provisional_evidence_rejected(self) -> None:
        # Oversized authoritative payload
        self.env.auth_payloads["/v1/series/huge.json"] = b'{"x":"' + (b"a" * 5000) + b'"}'
        self.env.search_results_factory = lambda _q: [
            {
                "source_id": "uk_huge_series",
                "title": "UK Huge Series",
                "description": "Oversized test series.",
                "publisher": "Office for Synthetic Statistics",
                "cadence": "month",
                "unit": "tonnes",
                "tags": ["uk", "huge", "series"],
                "url": f"http://127.0.0.1:{self.env.auth_port}/v1/series/huge.json",
            }
        ]
        tight_policy = PublicResearchPolicy(
            provider_id="approved_public_index",
            search_url=f"http://127.0.0.1:{self.env.search_port}/search",
            allowed_search_origins=frozenset({f"127.0.0.1:{self.env.search_port}"}),
            allowed_source_origins=frozenset({f"127.0.0.1:{self.env.auth_port}"}),
            allowed_publishers=frozenset({"Office for Synthetic Statistics"}),
            allowed_path_prefixes=("/v1/series/",),
            allow_loopback_http=True,
            max_response_bytes=1024,
        )
        with self.assertRaises(ResearchUnavailableError):
            run_public_research_forecast("Forecast UK huge series 1 month ahead.", tight_policy)

        # Cutoff breach rejected as ResearchEvidenceError
        future_doc = dict(self.valid_doc, source_id="uk_future_freight", published_at="2025-11-15")
        future_doc["canonical_url"] = f"http://127.0.0.1:{self.env.auth_port}/v1/series/uk_future_freight.json"
        self.env.auth_payloads["/v1/series/uk_future_freight.json"] = json.dumps(future_doc).encode("utf-8")
        self.env.search_results_factory = lambda _q: [
            {
                "source_id": "uk_future_freight",
                "title": "UK Future Freight Series",
                "description": "Future dated publication.",
                "publisher": "Office for Synthetic Statistics",
                "cadence": "month",
                "unit": "million_tonne_km",
                "tags": ["uk", "future", "freight"],
                "url": f"http://127.0.0.1:{self.env.auth_port}/v1/series/uk_future_freight.json",
            }
        ]
        with self.assertRaises(ResearchEvidenceError):
            run_public_research_forecast("Forecast UK future freight series 1 month ahead.", self.policy)

        # Spoofed canonical_url pointing to unapproved origin rejected as ResearchEvidenceError
        spoofed_doc = dict(self.valid_doc, source_id="uk_spoofed_canon", canonical_url="https://evil.example/v1/series/x.json")
        self.env.auth_payloads["/v1/series/uk_spoofed_canon.json"] = json.dumps(spoofed_doc).encode("utf-8")
        self.env.search_results_factory = lambda _q: [
            {
                "source_id": "uk_spoofed_canon",
                "title": "UK Spoofed Canonical Series",
                "description": "Payload with spoofed canonical_url.",
                "publisher": "Office for Synthetic Statistics",
                "cadence": "month",
                "unit": "million_tonne_km",
                "tags": ["uk", "spoofed", "canonical"],
                "url": f"http://127.0.0.1:{self.env.auth_port}/v1/series/uk_spoofed_canon.json",
            }
        ]
        with self.assertRaises(ResearchEvidenceError):
            run_public_research_forecast("Forecast UK spoofed canonical series 1 month ahead.", self.policy)

    def test_policy_manifest_from_json_file_and_missing_horizon_abstains_before_search(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "policy.json"
            p.write_text(
                json.dumps(
                    {
                        "provider_id": "approved_public_index",
                        "search_url": f"http://127.0.0.1:{self.env.search_port}/search",
                        "allowed_search_origins": [f"127.0.0.1:{self.env.search_port}"],
                        "allowed_source_origins": [f"127.0.0.1:{self.env.auth_port}"],
                        "allowed_publishers": ["Office for Synthetic Statistics"],
                        "allowed_path_prefixes": ["/v1/series/"],
                        "allow_loopback_http": True,
                        "evidence_cutoff": "2025-10-31",
                    }
                ),
                encoding="utf-8",
            )
            loaded = PublicResearchPolicy.from_json_file(p)
            self.assertEqual(loaded.provider_id, "approved_public_index")

        # Relative path rejected
        with self.assertRaises(ValueError):
            PublicResearchPolicy.from_json_file("relative/policy.json")

        # Missing horizon fails BEFORE hitting search provider
        self.env.search_hits_log.clear()
        with self.assertRaises(ResearchRequestError):
            run_public_research_forecast("Forecast UK rail freight soon.", self.policy)
        self.assertEqual(self.env.search_hits_log, [])

    def test_handle_turn_routes_public_research_with_strategy_fallback_and_redacted_audit(self) -> None:
        from tf_planner import AuditLog
        from tf_research import ResearchCatalog, ResearchSource
        from tf_router import Turn, handle_turn
        from tf_strategies import StrategySpec

        # Use an oscillating/spike series (2024-09..2025-09, within 2025-10-31 cutoff)
        # where median_last_3 differs from persistence
        spike_vals = ["50", "50", "50", "50", "90", "50", "50", "50", "90", "50", "50", "50", "90"]
        spike_periods = [
            "2024-09", "2024-10", "2024-11", "2024-12",
            "2025-01", "2025-02", "2025-03", "2025-04",
            "2025-05", "2025-06", "2025-07", "2025-08", "2025-09",
        ]
        spike_doc = dict(
            self.valid_doc,
            source_id="uk_ons_freight_monthly",
            published_at="2025-10-12",
            observations=[
                {"period": p, "value": v, "unit": "million_tonne_km", "status": "final", "source_ref": f"pub-{i:02d}"}
                for i, (p, v) in enumerate(zip(spike_periods, spike_vals), start=1)
            ],
        )
        self.env.auth_payloads["/v1/series/uk_ons_freight_monthly.json"] = json.dumps(
            spike_doc, sort_keys=True
        ).encode("utf-8")

        self.env.search_results_factory = lambda _q: [
            {
                "source_id": "uk_ons_freight_monthly",
                "title": "UK Rail Freight Monthly Volume",
                "description": "Official monthly rail freight movement in Great Britain.",
                "publisher": "Office for Synthetic Statistics",
                "cadence": "month",
                "unit": "million_tonne_km",
                "tags": ["uk", "rail", "freight", "volume"],
                "url": f"http://127.0.0.1:{self.env.auth_port}/v1/series/uk_ons_freight_monthly.json",
            }
        ]
        cand = StrategySpec(
            strategy_id="forecast_adaptive",
            version="2.0.0",
            family="forecast_candidates",
            candidates=("persistence", "linear_trend", "damped_trend", "moving_average_3", "median_last_3"),
            parameters={"damping": "0.6", "min_train_origins": 4},
            description="Adaptive candidate strategy.",
        )

        # Static catalog with unrelated source -> falls back cleanly to public_research_policy
        static_catalog = ResearchCatalog(
            [
                ResearchSource(
                    source_id="other_unrelated_series",
                    title="Antarctic Ice Core Annual Index",
                    description="Unrelated static catalog series.",
                    publisher="Polar Institute",
                    cadence="year",
                    unit="index",
                    tags=("antarctic", "ice", "polar"),
                    fetcher=dict,
                )
            ]
        )

        audit = AuditLog()
        res = handle_turn(
            [Turn(role="user", content="Forecast UK rail freight monthly volume 1 month ahead.")],
            research_catalog=static_catalog,
            public_research_policy=self.policy,
            strategy=cand,
            audit=audit,
        )
        self.assertEqual(res.route, "public_research_forecast")
        self.assertIn("1 month (2025-10): 50.000000", res.text)
        self.assertIn("Selected median last 3", res.text)
        self.assertEqual(len(audit.entries()), 1)
        rec = audit.entries()[0]
        self.assertEqual(rec.operation, "public_research_forecast")
        self.assertEqual(rec.outcome, "answered")
        self.assertEqual(rec.strategy_ref, "forecast_adaptive@2.0.0")
        rec_blob = json.dumps(rec.to_dict())
        self.assertNotIn("http://", rec_blob)
        self.assertNotIn("127.0.0.1", rec_blob)
        self.assertNotIn("freight", rec_blob)

        # Multi-turn clarification follow-up
        mt_res = handle_turn(
            [
                Turn(role="user", content="What is the outlook for UK rail freight monthly volume?"),
                Turn(role="assistant", content="Please specify an explicit forecast horizon."),
                Turn(role="user", content="Predict 1 month ahead."),
            ],
            public_research_policy=self.policy,
            audit=audit,
        )
        self.assertEqual(mt_res.route, "public_research_forecast")
        self.assertIn("1 month (2025-10): 90.000000", mt_res.text)

        # Missing horizon must NOT bypass static catalog rejection to hit search
        self.env.search_hits_log.clear()
        with self.assertRaises(ResearchRequestError):
            handle_turn(
                [Turn(role="user", content="Forecast UK rail freight soon.")],
                research_catalog=static_catalog,
                public_research_policy=self.policy,
                audit=audit,
            )
        self.assertEqual(self.env.search_hits_log, [])

    def test_public_research_deterministic_handles_sentence_openers_and_rejects_unknown_entities(self) -> None:
        from tf_router import Turn, handle_turn

        self.env.search_results_factory = lambda _q: [
            {
                "source_id": "uk_ons_freight_monthly",
                "title": "UK Rail Freight Monthly Volume",
                "description": "Official monthly rail freight movement in Great Britain.",
                "publisher": "Office for Synthetic Statistics",
                "cadence": "month",
                "unit": "million_tonne_km",
                "tags": ["uk", "rail", "freight", "volume"],
                "url": f"http://127.0.0.1:{self.env.auth_port}/v1/series/uk_ons_freight_monthly.json",
            },
            {
                "source_id": "uk_ons_passengers_monthly",
                "title": "UK Rail Passengers Monthly Journeys",
                "description": "Official monthly rail passenger journeys in Great Britain.",
                "publisher": "Office for Synthetic Statistics",
                "cadence": "month",
                "unit": "million_journeys",
                "tags": ["uk", "rail", "passengers", "journeys"],
                "url": f"http://127.0.0.1:{self.env.auth_port}/v1/series/uk_ons_passengers_monthly.json",
            },
        ]

        # Multi-turn imperative opener succeeds deterministically without fetching distractor
        self.env.auth_fetches.clear()
        res = handle_turn(
            [
                Turn(role="user", content="Inspect UK rail freight monthly volume."),
                Turn(role="assistant", content="Please provide an explicit forecast horizon."),
                Turn(role="user", content="Check 1 month ahead."),
            ],
            public_research_policy=self.policy,
        )
        self.assertEqual(res.route, "public_research_forecast")
        self.assertIn("1 month (2025-10): 145.000000", res.text)
        self.assertIn("discovery public_search_deterministic", res.text)
        self.assertEqual(self.env.auth_fetches, ["/v1/series/uk_ons_freight_monthly.json"])

        # Sentence-initial unknown proper noun fails closed with zero authoritative fetches
        self.env.auth_fetches.clear()
        with self.assertRaises(ResearchRequestError):
            run_public_research_forecast(
                "Svalbard rail freight monthly volume 1 month ahead.",
                self.policy,
            )
        self.assertEqual(self.env.auth_fetches, [])


if __name__ == "__main__":
    unittest.main()
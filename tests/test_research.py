import http.server
import json
import socketserver
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, ClassVar

from tf_research import (
    ResearchCatalog,
    ResearchEvidenceError,
    ResearchRequestError,
    ResearchSelectionError,
    ResearchSource,
    ResearchUnavailableError,
    discover_sources,
    evaluate_selection,
    http_source_fetcher,
    parse_source_selection,
    run_research_forecast,
    select_sources,
    validate_source_payload,
)


class _StubHandler(http.server.BaseHTTPRequestHandler):
    routes: ClassVar[dict[str, Any]] = {}

    def do_GET(self):
        entry = self.routes.get(self.path)
        if entry is None:
            self.send_response(404)
            self.end_headers()
            return
        status, headers, body = entry
        self.send_response(status)
        for k, v in headers.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        return


def _start_http_fixture(test_case, routes):
    class Handler(_StubHandler):
        pass

    Handler.routes = routes
    server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    test_case.addCleanup(server.server_close)
    test_case.addCleanup(server.shutdown)
    return port


class CatalogAndTransportTests(unittest.TestCase):
    def test_catalog_registration_directory_and_loopback_http_fetcher(self):
        payload = json.dumps(
            {
                "source_id": "uk_london_residential_hpi",
                "publisher": "Synthetic Housing Statistics",
                "version": "2026-Q3-r1",
                "cadence": "quarter",
                "unit": "GBP",
                "published_at": "2026-10-15",
                "observations": [
                    {"period": "2024-Q4", "value": "510000"},
                    {"period": "2025-Q1", "value": "512000"},
                ],
            }
        ).encode("utf-8")
        dup_json = b'{"source_id": "a", "source_id": "b"}'
        oversized = b"{" + b" " * 1_048_600 + b"}"
        port = _start_http_fixture(
            self,
            {
                "/series/london": (200, {"Content-Type": "application/json"}, payload),
                "/series/redirect": (
                    302,
                    {"Location": "http://127.0.0.1/series/london"},
                    b"",
                ),
                "/series/dup": (200, {"Content-Type": "application/json"}, dup_json),
                "/series/big": (200, {"Content-Type": "application/json"}, oversized),
            },
        )

        # Manifest load from operator JSON file binds safe loopback HTTP fetcher
        with TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "catalog.json"
            manifest.write_text(
                json.dumps(
                    {
                        "sources": [
                            {
                                "source_id": "uk_london_residential_hpi",
                                "title": "London residential property price index",
                                "description": "Quarterly London residential average price in GBP.",
                                "publisher": "Synthetic Housing Statistics",
                                "cadence": "quarter",
                                "unit": "GBP",
                                "unit_prefix": "£",
                                "tags": ["london", "residential", "property", "price", "hpi"],
                                "url": f"http://127.0.0.1:{port}/series/london",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            catalog = ResearchCatalog.from_json_file(manifest)
            self.assertEqual(catalog.ids, ("uk_london_residential_hpi",))
            directory = catalog.directory()
            self.assertEqual(len(directory), 1)
            # Directory exposed to planner/selector must NEVER leak URLs or fetchers
            self.assertNotIn("url", directory[0])
            self.assertNotIn("fetcher", directory[0])
            fetched = catalog.get("uk_london_residential_hpi").fetcher()
            self.assertEqual(fetched["source_id"], "uk_london_residential_hpi")

        # Unsafe origins, redirects, duplicate keys, oversized bodies must fail closed
        for bad_url in [
            "http://example.com/data.json",
            "http://169.254.169.254/latest/meta-data/",
            "file:///etc/passwd",
            "https://unapproved.example.org/series",
            f"http://user:pass@127.0.0.1:{port}/series/london",
        ]:
            with self.subTest(bad_url=bad_url), self.assertRaises(ValueError):
                http_source_fetcher(bad_url)

        with self.assertRaises(ResearchUnavailableError):
            http_source_fetcher(f"http://127.0.0.1:{port}/series/redirect")()
        with self.assertRaises(ResearchUnavailableError):
            http_source_fetcher(f"http://127.0.0.1:{port}/series/dup")()
        with self.assertRaises(ResearchUnavailableError):
            http_source_fetcher(f"http://127.0.0.1:{port}/series/big")()

        # Invalid source IDs or duplicate catalog entries fail closed
        with self.assertRaises(ValueError):
            ResearchSource(
                source_id="Bad ID!",
                title="t",
                description="d",
                publisher="p",
                cadence="quarter",
                unit="GBP",
                fetcher=dict,
            )


def _noop_fetch():
    raise AssertionError("discovery must never invoke fetchers")


def _sample_catalog():
    return ResearchCatalog(
        [
            ResearchSource(
                source_id="uk_london_residential_hpi",
                title="London residential property price index",
                description="Quarterly London residential average price in GBP.",
                publisher="Synthetic Housing Statistics",
                cadence="quarter",
                unit="GBP",
                unit_prefix="£",
                tags=("london", "residential", "property", "housing", "hpi", "price"),
                fetcher=_noop_fetch,
            ),
            ResearchSource(
                source_id="uk_national_residential_hpi",
                title="UK national residential property price index",
                description="Quarterly UK national residential average price in GBP.",
                publisher="Synthetic Housing Statistics",
                cadence="quarter",
                unit="GBP",
                unit_prefix="£",
                tags=("uk", "national", "residential", "property", "housing", "hpi", "price"),
                fetcher=_noop_fetch,
            ),
            ResearchSource(
                source_id="uk_manchester_residential_hpi",
                title="Manchester residential property price index",
                description="Quarterly Manchester residential average price in GBP.",
                publisher="Synthetic Housing Statistics",
                cadence="quarter",
                unit="GBP",
                unit_prefix="£",
                tags=("manchester", "residential", "property", "housing", "hpi", "price"),
                fetcher=_noop_fetch,
            ),
            ResearchSource(
                source_id="uk_london_commercial_price",
                title="London commercial office rent price index",
                description="Quarterly London commercial office rent price in GBP.",
                publisher="Synthetic Commercial Registry",
                cadence="quarter",
                unit="GBP",
                unit_prefix="£",
                tags=("london", "commercial", "office", "rent", "price"),
                fetcher=_noop_fetch,
            ),
            ResearchSource(
                source_id="north_sea_wind_monthly_mwh",
                title="North Sea offshore wind generation",
                description="Monthly North Sea offshore wind electricity output in MWh.",
                publisher="Synthetic Grid Open Data",
                cadence="month",
                unit="MWh",
                tags=("north", "sea", "offshore", "wind", "generation", "electricity", "mwh"),
                fetcher=_noop_fetch,
            ),
            ResearchSource(
                source_id="north_sea_wind_quarterly_mwh",
                title="North Sea offshore wind generation",
                description="Quarterly North Sea offshore wind electricity output in MWh.",
                publisher="Synthetic Grid Open Data",
                cadence="quarter",
                unit="MWh",
                tags=("north", "sea", "offshore", "wind", "generation", "electricity", "mwh"),
                fetcher=_noop_fetch,
            ),
            ResearchSource(
                source_id="irish_sea_wind_monthly_mwh",
                title="Irish Sea offshore wind generation",
                description="Monthly Irish Sea offshore wind electricity output in MWh.",
                publisher="Synthetic Grid Open Data",
                cadence="month",
                unit="MWh",
                tags=("irish", "sea", "offshore", "wind", "generation", "electricity", "mwh"),
                fetcher=_noop_fetch,
            ),
        ]
    )


class DiscoveryAndSelectionTests(unittest.TestCase):
    def test_deterministic_discovery_distinguishes_target_ambiguity_and_no_match(self):
        cat = _sample_catalog()

        # Unambiguous London residential match despite national, Manchester and commercial distractors
        for q in (
            "Forecast London residential property prices for 1 and 2 quarters ahead.",
            "Forecast London's residential property prices for 1 and 2 quarters ahead.",
        ):
            res = discover_sources(q, cat, preferred_cadence="quarter")
            self.assertEqual(res["status"], "candidate")
            self.assertEqual([c["id"] for c in res["candidates"]], ["uk_london_residential_hpi"])

        # Unambiguous unrelated domain (North Sea wind) resolves cadence tie cleanly
        wind = discover_sources(
            "Estimate North Sea offshore wind generation for the next 2 months.",
            cat,
            preferred_cadence="month",
        )
        self.assertEqual(wind["status"], "candidate")
        self.assertEqual([c["id"] for c in wind["candidates"]], ["north_sea_wind_monthly_mwh"])

        # Ambiguous prompt across London residential vs London commercial asks to clarify
        amb = discover_sources(
            "Forecast London prices for next quarter.",
            cat,
            preferred_cadence="quarter",
        )
        self.assertEqual(amb["status"], "clarify")
        self.assertEqual(
            {c["id"] for c in amb["candidates"]},
            {"uk_london_residential_hpi", "uk_london_commercial_price"},
        )

        # Unapproved location/domain must NOT false-match London commercial office rent
        none = discover_sources(
            "Forecast Tokyo office rents for next quarter.",
            cat,
            preferred_cadence="quarter",
        )
        self.assertEqual(none["status"], "no_match")
        self.assertEqual(none["candidates"], [])

    def test_sentence_leading_openers_do_not_block_valid_discovery_or_weaken_proper_noun_guard(self):
        cat = _sample_catalog()

        # Imperative/discourse sentence-leading words must NOT be treated as mandatory proper nouns
        for q, cadence, expected_id in [
            ("Review London residential property prices for 1 quarter ahead.", "quarter", "uk_london_residential_hpi"),
            ("Inspect London HPI 1 quarter ahead.", "quarter", "uk_london_residential_hpi"),
            ("Check Manchester residential housing prices for 2 quarters ahead.", "quarter", "uk_manchester_residential_hpi"),
            ("Compare North Sea offshore wind generation.\nForecast 1 month ahead.", "month", "north_sea_wind_monthly_mwh"),
            ("Examine Irish Sea offshore wind electricity output 1 month ahead.", "month", "irish_sea_wind_monthly_mwh"),
            ("Based on official records, forecast London commercial office rent 1 quarter ahead.", "quarter", "uk_london_commercial_price"),
            ("Using approved statistics, evaluate North Sea offshore wind generation 1 quarter ahead.", "quarter", "north_sea_wind_quarterly_mwh"),
            ("London residential property prices for 1 quarter ahead.", "quarter", "uk_london_residential_hpi"),
            ("Manchester residential property prices for 1 quarter ahead.", "quarter", "uk_manchester_residential_hpi"),
        ]:
            with self.subTest(q=q):
                res = discover_sources(q, cat, preferred_cadence=cadence)
                self.assertEqual(res["status"], "candidate")
                self.assertEqual([c["id"] for c in res["candidates"]], [expected_id])

        # Genuine unknown proper nouns (sentence-initial OR mid-sentence) MUST still fail closed
        for bad_q, cadence in [
            ("Tokyo commercial office rent price index 1 quarter ahead.", "quarter"),
            ("Osaka residential property price index 1 quarter ahead.", "quarter"),
            ("Kathmandu residential property price index 1 quarter ahead.", "quarter"),
            ("Svalbard offshore wind generation electricity output 1 month ahead.", "month"),
            ("Review Tokyo commercial office rent price index 1 quarter ahead.", "quarter"),
            ("Inspect Svalbard offshore wind generation 1 month ahead.", "month"),
            ("Compare London and Manchester residential property prices 1 quarter ahead.", "quarter"),
            ("Review. Inspect. Check.", "quarter"),
        ]:
            with self.subTest(bad_q=bad_q):
                res = discover_sources(bad_q, cat, preferred_cadence=cadence)
                self.assertEqual(res["status"], "no_match")
                self.assertEqual(res["candidates"], [])

    def test_strict_json_array_selection_and_pre_fetch_scoring(self):
        cat = _sample_catalog()

        # Exact JSON array succeeds
        self.assertEqual(
            parse_source_selection('["uk_london_residential_hpi"]', cat.ids),
            ("uk_london_residential_hpi",),
        )
        self.assertEqual(parse_source_selection("[]", cat.ids), ())

        # Prose substrings, non-arrays, duplicates, and ANY non-allowlisted ID must fail closed
        for bad in [
            "I recommend uk_london_residential_hpi for this forecast.",
            '{"source_id": "uk_london_residential_hpi"}',
            '["uk_london_residential_hpi", "uk_london_residential_hpi"]',
            '["uk_london_residential_hpi", "https://evil.example/data.json"]',
            '["uk_london_residential_hpi", "unapproved_source"]',
            "[123]",
        ]:
            with self.subTest(bad=bad), self.assertRaises(ResearchSelectionError):
                parse_source_selection(bad, cat.ids)

        # Pre-fetch selection scoring measures omissions and unnecessary selections explicitly
        ev_exact = evaluate_selection(
            ("uk_london_residential_hpi",),
            ("uk_london_residential_hpi",),
            cat.ids,
        )
        self.assertTrue(ev_exact["exact_match"])
        self.assertEqual(ev_exact["omissions"], ())
        self.assertEqual(ev_exact["unnecessary"], ())

        ev_all = evaluate_selection(
            ("uk_london_residential_hpi", "uk_national_residential_hpi"),
            ("uk_london_residential_hpi",),
            cat.ids,
        )
        self.assertFalse(ev_all["exact_match"])
        self.assertEqual(ev_all["omissions"], ())
        self.assertEqual(ev_all["unnecessary"], ("uk_national_residential_hpi",))

        # Model selector receives directory metadata only and increments call_counter
        seen_prompts = []
        calls = []
        selected, mode = select_sources(
            "Forecast London residential property prices for next quarter.",
            cat,
            selector_infer=lambda p: seen_prompts.append(p) or '["uk_london_residential_hpi"]',
            call_counter=calls,
        )
        self.assertEqual(selected, ("uk_london_residential_hpi",))
        self.assertEqual(mode, "local_model_selector")
        self.assertEqual(len(calls), 1)
        self.assertIn("uk_london_residential_hpi", seen_prompts[0])
        self.assertNotIn("fetcher", seen_prompts[0])


def _valid_quarterly_payload(source_id="uk_london_residential_hpi"):
    periods = [
        "2024-Q3",
        "2024-Q4",
        "2025-Q1",
        "2025-Q2",
        "2025-Q3",
        "2025-Q4",
        "2026-Q1",
        "2026-Q2",
        "2026-Q3",
    ]
    return {
        "source_id": source_id,
        "publisher": "Synthetic Housing Statistics",
        "version": "2026-Q3-r1",
        "published_at": "2026-10-15",
        "cadence": "quarter",
        "unit": "GBP",
        "total": len(periods),
        "observations": [
            {"period": p, "value": str(500000 + i * 2500), "unit": "GBP", "status": "final"}
            for i, p in enumerate(periods)
        ],
    }


class EvidenceValidationTests(unittest.TestCase):
    def test_validates_provenance_dates_units_cutoff_and_missing_evidence(self):
        src = ResearchSource(
            source_id="uk_london_residential_hpi",
            title="London residential property price index",
            description="Quarterly London residential average price in GBP.",
            publisher="Synthetic Housing Statistics",
            cadence="quarter",
            unit="GBP",
            unit_prefix="£",
            expected_version="2026-Q3-r1",
            fetcher=_noop_fetch,
        )
        ok_payload = _valid_quarterly_payload()
        ev = validate_source_payload(src, ok_payload, evidence_cutoff="2026-10-31")
        self.assertEqual(ev.source_id, "uk_london_residential_hpi")
        self.assertEqual(ev.version, "2026-Q3-r1")
        self.assertEqual(len(ev.observations), 9)
        self.assertEqual(ev.period_labels[0], "2024-Q3")
        self.assertEqual(ev.period_labels[-1], "2026-Q3")
        # Reproducible digest
        ev2 = validate_source_payload(src, ok_payload, evidence_cutoff="2026-10-31")
        self.assertEqual(ev.evidence_sha256, ev2.evidence_sha256)

        # Every adversarial integrity failure must fail closed
        cases = []

        # 1. Source identity mismatch
        p = _valid_quarterly_payload()
        p["source_id"] = "uk_national_residential_hpi"
        cases.append(("identity_mismatch", p, None))

        # 2. Publisher provenance mismatch
        p = _valid_quarterly_payload()
        p["publisher"] = "Unknown Blog"
        cases.append(("publisher_mismatch", p, None))

        # 3. Version mismatch against pinned expected_version
        p = _valid_quarterly_payload()
        p["version"] = "2026-Q3-unverified"
        cases.append(("version_mismatch", p, None))

        # 4. Date gap (missing 2025-Q2)
        p = _valid_quarterly_payload()
        p["observations"] = [r for r in p["observations"] if r["period"] != "2025-Q2"]
        p["total"] = len(p["observations"])
        cases.append(("date_gap", p, None))

        # 5. Out-of-order dates
        p = _valid_quarterly_payload()
        p["observations"][2], p["observations"][3] = p["observations"][3], p["observations"][2]
        cases.append(("out_of_order", p, None))

        # 6. Mixed units inside observations
        p = _valid_quarterly_payload()
        p["observations"][4]["unit"] = "USD"
        cases.append(("mixed_row_unit", p, None))

        # 7. Payload-level unit mismatch
        p = _valid_quarterly_payload()
        p["unit"] = "EUR"
        cases.append(("payload_unit_mismatch", p, None))

        # 8. Missing / provisional / null / boolean value
        p = _valid_quarterly_payload()
        p["observations"][3]["status"] = "provisional"
        cases.append(("provisional_status", p, None))

        p = _valid_quarterly_payload()
        p["observations"][3]["value"] = None
        cases.append(("null_value", p, None))

        p = _valid_quarterly_payload()
        p["observations"][3]["value"] = True
        cases.append(("bool_value", p, None))

        p = _valid_quarterly_payload()
        p["observations"][3]["value"] = "507,500"
        cases.append(("thousands_sep", p, None))

        # 9. Incomplete read (total != len(observations))
        p = _valid_quarterly_payload()
        p["total"] = 12
        cases.append(("incomplete_total", p, None))

        # 10. Explicit missing_periods flag
        p = _valid_quarterly_payload()
        p["missing_periods"] = ["2024-Q2"]
        cases.append(("explicit_missing_periods", p, None))

        # 11. Post-cutoff observation leakage (2026-Q3 ends 2026-09-30 > 2026-06-30)
        p = _valid_quarterly_payload()
        p["published_at"] = "2026-06-30"
        cases.append(("post_cutoff_obs", p, "2026-06-30"))

        # 12. Snapshot published after cutoff
        p = _valid_quarterly_payload()
        cases.append(("post_cutoff_published_at", p, "2026-09-30"))

        # 13. Cadence mismatch between payload and catalog
        p = _valid_quarterly_payload()
        p["cadence"] = "month"
        cases.append(("cadence_mismatch", p, None))

        for name, bad_payload, cutoff in cases:
            with self.subTest(case=name), self.assertRaises(ResearchEvidenceError):
                validate_source_payload(src, bad_payload, evidence_cutoff=cutoff)


def _valid_monthly_payload(source_id, publisher, unit, start_val, step):
    periods = [
        "2025-11",
        "2025-12",
        "2026-01",
        "2026-02",
        "2026-03",
        "2026-04",
        "2026-05",
        "2026-06",
        "2026-07",
        "2026-08",
        "2026-09",
    ]
    return {
        "source_id": source_id,
        "publisher": publisher,
        "version": "2026-09-r1",
        "published_at": "2026-10-05",
        "cadence": "month",
        "unit": unit,
        "total": len(periods),
        "observations": [
            {"period": p, "value": str(start_val + i * step), "unit": unit, "status": "final"}
            for i, p in enumerate(periods)
        ],
    }


class ResearchForecastEndToEndTests(unittest.TestCase):
    def test_london_replay_and_fresh_unrelated_domains_reproducible(self):
        fetch_log = []

        def tracked(sid, payload):
            def _f():
                fetch_log.append(sid)
                return payload

            return _f

        london_payload = _valid_quarterly_payload("uk_london_residential_hpi")
        wind_payload = _valid_monthly_payload(
            "north_sea_wind_monthly_mwh",
            "Synthetic Grid Open Data",
            "MWh",
            4100,
            150,
        )
        cat = ResearchCatalog(
            [
                ResearchSource(
                    source_id="uk_london_residential_hpi",
                    title="London residential property price index",
                    description="Quarterly London residential average price in GBP.",
                    publisher="Synthetic Housing Statistics",
                    cadence="quarter",
                    unit="GBP",
                    unit_prefix="£",
                    tags=("london", "residential", "property", "housing", "hpi", "price"),
                    fetcher=tracked("uk_london_residential_hpi", london_payload),
                ),
                ResearchSource(
                    source_id="uk_national_residential_hpi",
                    title="UK national residential property price index",
                    description="Quarterly UK national residential average price in GBP.",
                    publisher="Synthetic Housing Statistics",
                    cadence="quarter",
                    unit="GBP",
                    unit_prefix="£",
                    tags=("uk", "national", "residential", "property", "housing", "hpi", "price"),
                    fetcher=tracked("uk_national_residential_hpi", _valid_quarterly_payload("uk_national_residential_hpi")),
                ),
                ResearchSource(
                    source_id="uk_london_commercial_price",
                    title="London commercial office rent price index",
                    description="Quarterly London commercial office rent price in GBP.",
                    publisher="Synthetic Commercial Registry",
                    cadence="quarter",
                    unit="GBP",
                    unit_prefix="£",
                    tags=("london", "commercial", "office", "rent", "price"),
                    fetcher=tracked("uk_london_commercial_price", _valid_quarterly_payload("uk_london_commercial_price")),
                ),
                ResearchSource(
                    source_id="north_sea_wind_monthly_mwh",
                    title="North Sea offshore wind generation",
                    description="Monthly North Sea offshore wind electricity output in MWh.",
                    publisher="Synthetic Grid Open Data",
                    cadence="month",
                    unit="MWh",
                    tags=("north", "sea", "offshore", "wind", "generation", "electricity", "mwh"),
                    fetcher=tracked("north_sea_wind_monthly_mwh", wind_payload),
                ),
                ResearchSource(
                    source_id="irish_sea_wind_monthly_mwh",
                    title="Irish Sea offshore wind generation",
                    description="Monthly Irish Sea offshore wind electricity output in MWh.",
                    publisher="Synthetic Grid Open Data",
                    cadence="month",
                    unit="MWh",
                    tags=("irish", "sea", "offshore", "wind", "generation", "electricity", "mwh"),
                    fetcher=tracked("irish_sea_wind_monthly_mwh", _valid_monthly_payload("irish_sea_wind_monthly_mwh", "Synthetic Grid Open Data", "MWh", 1200, 20)),
                ),
            ]
        )

        # 1. London regression replay (no inline series supplied; exact reproducible calculation)
        q_london = "Forecast London residential property prices for 1 and 2 quarters ahead."
        r1 = run_research_forecast(q_london, cat, evidence_cutoff="2026-10-31")
        r2 = run_research_forecast(q_london, cat, evidence_cutoff="2026-10-31")
        self.assertEqual(r1.text, r2.text)
        self.assertEqual(r1.evidence.evidence_sha256, r2.evidence.evidence_sha256)
        self.assertEqual(r1.selected_ids, ("uk_london_residential_hpi",))
        self.assertEqual(r1.execution.target_periods, ("2026-Q4", "2027-Q1"))
        self.assertIn("1 quarter (2026-Q4): £522500.000000", r1.text)
        self.assertIn("2 quarters (2027-Q1): £525000.000000", r1.text)
        self.assertIn("Source: uk_london_residential_hpi", r1.text)
        self.assertIn("Synthetic Housing Statistics", r1.text)
        self.assertIn("version 2026-Q3-r1", r1.text)
        self.assertIn("cutoff 2026-10-31", r1.text)
        # Only the exact approved source was fetched, never any distractor
        self.assertEqual(fetch_log, ["uk_london_residential_hpi", "uk_london_residential_hpi"])

        # 2. Fresh unrelated prompt (North Sea offshore wind generation in MWh)
        fetch_log.clear()
        wind = run_research_forecast(
            "Estimate North Sea offshore wind generation for the next 2 months.",
            cat,
            evidence_cutoff="2026-10-31",
        )
        self.assertEqual(wind.selected_ids, ("north_sea_wind_monthly_mwh",))
        self.assertEqual(wind.execution.target_periods, ("2026-11",))
        self.assertIn("2 months (2026-11): 5900.000000", wind.text)
        self.assertIn("unit MWh", wind.text)
        self.assertIn("Source: north_sea_wind_monthly_mwh", wind.text)
        self.assertEqual(fetch_log, ["north_sea_wind_monthly_mwh"])

        # 3. Fresh unseen domain via local model selector (Port of Rotterdam container throughput)
        rotterdam_fetches = []
        rotterdam_payload = _valid_monthly_payload(
            "port_rotterdam_teu_monthly",
            "Synthetic Maritime Authority",
            "TEU",
            800000,
            5000,
        )
        maritime_cat = ResearchCatalog(
            [
                ResearchSource(
                    source_id="port_rotterdam_teu_monthly",
                    title="Port of Rotterdam container throughput",
                    description="Monthly Port of Rotterdam container volume in TEU.",
                    publisher="Synthetic Maritime Authority",
                    cadence="month",
                    unit="TEU",
                    tags=("rotterdam", "port", "container", "throughput", "teu"),
                    fetcher=lambda: rotterdam_fetches.append("rotterdam") or rotterdam_payload,
                ),
                ResearchSource(
                    source_id="port_antwerp_teu_monthly",
                    title="Port of Antwerp container throughput",
                    description="Monthly Port of Antwerp container volume in TEU.",
                    publisher="Synthetic Maritime Authority",
                    cadence="month",
                    unit="TEU",
                    tags=("antwerp", "port", "container", "throughput", "teu"),
                    fetcher=lambda: rotterdam_fetches.append("antwerp") or {},
                ),
            ]
        )
        maritime_res = run_research_forecast(
            "Predict Port of Rotterdam container throughput for 1 and 3 months ahead.",
            maritime_cat,
            selector_infer=lambda _p: '["port_rotterdam_teu_monthly"]',
            evidence_cutoff="2026-10-31",
        )
        self.assertEqual(maritime_res.selection_mode, "local_model_selector")
        self.assertEqual(maritime_res.model_calls, 1)
        self.assertEqual(rotterdam_fetches, ["rotterdam"])
        self.assertIn("1 month (2026-10): 855000.000000", maritime_res.text)
        self.assertIn("3 months (2026-12): 865000.000000", maritime_res.text)
        self.assertIn("unit TEU", maritime_res.text)

    def test_defensive_rejections_block_fetch_before_transport(self):
        fetched = []

        def spy_fetch():
            fetched.append(1)
            return _valid_quarterly_payload("uk_london_residential_hpi")

        cat = ResearchCatalog(
            [
                ResearchSource(
                    source_id="uk_london_residential_hpi",
                    title="London residential property price index",
                    description="Quarterly London residential average price in GBP.",
                    publisher="Synthetic Housing Statistics",
                    cadence="quarter",
                    unit="GBP",
                    unit_prefix="£",
                    tags=("london", "residential", "property", "price"),
                    fetcher=spy_fetch,
                ),
                ResearchSource(
                    source_id="uk_london_commercial_price",
                    title="London commercial office rent price index",
                    description="Quarterly London commercial office rent price in GBP.",
                    publisher="Synthetic Commercial Registry",
                    cadence="quarter",
                    unit="GBP",
                    unit_prefix="£",
                    tags=("london", "commercial", "office", "rent", "price"),
                    fetcher=spy_fetch,
                ),
            ]
        )

        # Missing horizon, vague horizon, cadence mismatch, currency conflict, ambiguity, unapproved city
        expected_reasons = [
            ("Forecast London residential property prices", "horizon"),
            ("Forecast London residential property prices over the next few quarters", "horizon"),
            ("Forecast London residential property prices for the next 2 months", "Cadence mismatch"),
            ("Forecast London residential property prices in USD for next quarter", "Unit mismatch"),
            ("Forecast London prices for next quarter", "Ambiguous"),
            ("Forecast Tokyo office rents for next quarter", "No approved research source"),
        ]
        for bad_q, snippet in expected_reasons:
            with self.subTest(bad_q=bad_q):
                with self.assertRaises(ResearchRequestError) as ctx:
                    run_research_forecast(bad_q, cat)
                self.assertIn(snippet.lower(), str(ctx.exception).lower())

        # Selector dumping all sources MUST fail closed before any fetch
        with self.assertRaises(ResearchSelectionError):
            run_research_forecast(
                "Forecast London residential property prices for next quarter.",
                cat,
                selector_infer=lambda _p: '["uk_london_residential_hpi", "uk_london_commercial_price"]',
            )

        # ZERO upstream fetches should have occurred across all rejected requests
        self.assertEqual(fetched, [])


class RouterResearchIntegrationTests(unittest.TestCase):
    def test_handle_turn_routes_approved_research_multiturn_and_redacted_audit(self):
        from tf_planner import AuditLog
        from tf_router import OutputFormat, Turn, handle_turn

        london_payload = _valid_quarterly_payload("uk_london_residential_hpi")
        wind_payload = _valid_monthly_payload(
            "north_sea_wind_monthly_mwh",
            "Synthetic Grid Open Data",
            "MWh",
            4100,
            150,
        )
        cat = ResearchCatalog(
            [
                ResearchSource(
                    source_id="uk_london_residential_hpi",
                    title="London residential property price index",
                    description="Quarterly London residential average price in GBP.",
                    publisher="Synthetic Housing Statistics",
                    cadence="quarter",
                    unit="GBP",
                    unit_prefix="£",
                    tags=("london", "residential", "property", "price"),
                    fetcher=lambda: london_payload,
                ),
                ResearchSource(
                    source_id="north_sea_wind_monthly_mwh",
                    title="North Sea offshore wind generation",
                    description="Monthly North Sea offshore wind electricity output in MWh.",
                    publisher="Synthetic Grid Open Data",
                    cadence="month",
                    unit="MWh",
                    tags=("north", "sea", "offshore", "wind", "generation"),
                    fetcher=lambda: wind_payload,
                ),
            ]
        )
        audit = AuditLog()

        # 1. Deterministic catalog discovery through handle_turn (no model call)
        res = handle_turn(
            [
                Turn(
                    role="user",
                    content="Forecast London residential property prices for 1 and 2 quarters ahead.",
                )
            ],
            research_catalog=cat,
            research_cutoff="2026-10-31",
            audit=audit,
        )
        self.assertEqual(res.kind, "text")
        self.assertEqual(res.route, "research_forecast")
        self.assertEqual(res.model_calls, 0)
        self.assertIn("1 quarter (2026-Q4): £522500.000000", res.text)
        self.assertIn("Source: uk_london_residential_hpi", res.text)

        # 2. Multi-turn follow-up supplying horizon on turn 2
        mt = handle_turn(
            [
                Turn(role="user", content="Estimate North Sea offshore wind generation."),
                Turn(role="assistant", content="Clarify the forecast horizon."),
                Turn(role="user", content="Next 2 months."),
            ],
            research_catalog=cat,
            research_cutoff="2026-10-31",
            audit=audit,
        )
        self.assertEqual(mt.route, "research_forecast")
        self.assertIn("2 months (2026-11): 5900.000000", mt.text)

        # 3. Local model selector path + structured JSON output
        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["source_id", "estimate"],
            "properties": {
                "source_id": {"type": "string"},
                "estimate": {"type": "number"},
            },
        }

        def fake_infer(prompt: str) -> str:
            if prompt.startswith("RESEARCH_SOURCE_SELECT"):
                return '["north_sea_wind_monthly_mwh"]'
            if prompt.startswith("STRUCTURED_OUTPUT_JSON"):
                return '{"source_id":"north_sea_wind_monthly_mwh","estimate":5900}'
            raise AssertionError(f"Unexpected prompt: {prompt[:80]}")

        structured = handle_turn(
            [
                Turn(
                    role="user",
                    content="Estimate North Sea offshore wind generation for the next 2 months.",
                )
            ],
            output_format=OutputFormat(
                kind="json_schema", name="wind_out", schema=schema, strict=True
            ),
            local_infer=fake_infer,
            research_catalog=cat,
            research_cutoff="2026-10-31",
            audit=audit,
        )
        self.assertEqual(structured.model_calls, 2)
        self.assertEqual(
            json.loads(structured.text),
            {"estimate": 5900, "source_id": "north_sea_wind_monthly_mwh"},
        )

        # 4. Redacted audit recorded every research turn without raw prompts
        entries = audit.entries()
        self.assertEqual(len(entries), 3)
        self.assertTrue(all(e.operation == "research_forecast" for e in entries))
        self.assertTrue(all(e.dated for e in entries))
        dumped = json.dumps([e.to_dict() for e in entries])
        self.assertNotIn("North Sea", dumped)
        self.assertNotIn("London", dumped)

    def test_from_json_file_rejects_oversized_catalog_manifest(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from tf_research import MAX_RESPONSE_BYTES, ResearchCatalog

        with TemporaryDirectory() as tmp:
            big = Path(tmp) / "oversized_catalog.json"
            big.write_text(
                '{"sources":[' + (" " * (MAX_RESPONSE_BYTES + 16)) + "]}",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "exceeds"):
                ResearchCatalog.from_json_file(str(big))


if __name__ == "__main__":
    unittest.main()

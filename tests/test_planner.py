import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tf_planner import (
    AuditLog,
    PlanBudget,
    PlanningError,
    answer_request,
    execute_plan,
    plan_request,
    validate_model_plan,
)


class PlannerTests(unittest.TestCase):
    def test_exact_percentage_and_structured_forecast(self):
        pct_plan = plan_request("What is 17.5% of £2.4m?")
        self.assertIsNotNone(pct_plan)
        self.assertEqual(pct_plan.intent, "calculate_percentage")
        self.assertEqual(pct_plan.source, "deterministic")
        self.assertEqual(execute_plan(pct_plan).text, "£420000")

        fc_plan = plan_request(
            "Forecast throughput for 1, 5 and 10 periods: "
            + ",".join(map(str, range(16)))
        )
        self.assertIsNotNone(fc_plan)
        self.assertEqual(fc_plan.horizons, (1, 5, 10))
        lines = execute_plan(fc_plan).text.splitlines()
        self.assertEqual(
            [line.split(".")[0] for line in lines],
            ["1 period: 16", "5 periods: 20", "10 periods: 25"],
        )

        # Positive control: tight 3-digit comma-separated numbers are NOT thousands separators
        tight = plan_request("Forecast sales for 1 period: 100,200,300,400,500,600,700")
        self.assertEqual(len(tight.observations), 7)
        self.assertIn("1 period: 800.000000", execute_plan(tight).text)

    def test_structured_forecast_calendar_units_and_conflict_rejection(self):
        plan = plan_request(
            "Forecast parcel sorting throughput for 1 and 2 weeks: 120, 130, 140, 150, 160, 170, 180, 190"
        )
        self.assertIsNotNone(plan)
        self.assertEqual(plan.source, "deterministic")
        self.assertEqual(plan.cadence, "week")
        self.assertEqual(plan.horizons, (1, 2))
        text = execute_plan(plan).text
        self.assertIn("1 week: 200.000000", text)
        self.assertIn("2 weeks: 210.000000", text)

        with self.assertRaises(PlanningError):
            plan_request(
                "Forecast monthly parcel volume for 1 and 2 days: 120, 130, 140, 150, 160, 170, 180, 190"
            )

        dated_structured = plan_request(
            "Forecast monthly parcel volume for 1 and 2 months: "
            "2025-01=120, 2025-02=130, 2025-03=140, 2025-04=150, "
            "2025-05=160, 2025-06=170, 2025-07=180, 2025-08=190"
        )
        self.assertIsNotNone(dated_structured)
        self.assertEqual(dated_structured.cadence, "month")
        self.assertEqual(dated_structured.period_labels[0], "2025-01")
        self.assertIn("2 months (2025-10): 210.000000", execute_plan(dated_structured).text)

    def test_exact_percentage_trailing_punctuation_natural_phrasing_and_negative_controls(self):
        positives = [
            ("Calculate 12.5% of $400k.", "$50000"),
            ("Compute 8% of €50000.", "€4000"),
            (
                "A freight broker charges a 6.5% handling levy on £200000 of timber cargo. Give the exact levy.",
                "£13000",
            ),
            (
                "Spillage equals 3.2% of 25000 litres. How many litres is that?",
                "800",
            ),
            (
                "A studio retains a 15% agency fee from a $120000 licensing contract. What is the exact fee?",
                "$18000",
            ),
            (
                "A insurer applies a 4.5% deductible to a £300000 hull claim. Return only the exact amount.",
                "£13500",
            ),
            (
                "Treasury holds a 10% buffer against €640000 of liabilities. State the exact buffer.",
                "€64000",
            ),
        ]
        for prompt, expected in positives:
            with self.subTest(prompt=prompt):
                plan = plan_request(prompt)
                self.assertIsNotNone(plan)
                self.assertEqual(plan.intent, "calculate_percentage")
                self.assertEqual(plan.source, "deterministic")
                self.assertEqual(execute_plan(plan).text, expected)

        negatives = [
            "Apply a 20% discount off £500. What is the final price?",
            "Increase $400 by 10%.",
            "Calculate 10% of £500 plus 5% of £200.",
            "After a 15% tax on £1000, how much is remaining?",
            "A 12% margin on £500000 leaves what net figure?",
        ]
        for prompt in negatives:
            with self.subTest(negative=prompt):
                self.assertIsNone(plan_request(prompt))

    def test_natural_phrasing_with_explicit_cadence_and_horizons(self):
        cases = [
            (
                "Our monthly orders were 12, 14, 16, 18, 20, 22, 24, 26. What should we expect next month?",
                "month",
                (1,),
                "1 month: 28.000000",
            ),
            (
                "Weekly signups over the past 8 weeks: 100, 110, 120, 130, 140, 150, 160, 170. Project the next 2 weeks.",
                "week",
                (2,),
                "2 weeks: 190.000000",
            ),
            (
                "Quarterly revenue was 40, 42, 44, 46, 48, 50, 52, 54. Estimate 1 and 2 quarters ahead.",
                "quarter",
                (1, 2),
                "2 quarters: 58.000000",
            ),
            (
                "Daily tickets: 10, 12, 14, 16, 18, 20, 22, 24, 26. Forecast for the next 3 days.",
                "day",
                (3,),
                "3 days: 32.000000",
            ),
            (
                "Annual renewals were £100, £105, £110, £115, £120, £125, £130, £135. Predict next year.",
                "year",
                (1,),
                "1 year: £140.000000",
            ),
        ]
        for question, cadence, horizons, expected in cases:
            with self.subTest(question=question):
                plan = plan_request(question)
                self.assertIsNotNone(plan)
                self.assertEqual(plan.cadence, cadence)
                self.assertEqual(plan.horizons, horizons)
                self.assertIn(expected, execute_plan(plan).text)

    def test_dated_consecutive_series_validates_calendar_and_target_period(self):
        monthly = (
            "Monthly orders: 2025-01: 12, 2025-02: 14, 2025-03: 16, 2025-04: 18, "
            "2025-05: 20, 2025-06: 22, 2025-07: 24, 2025-08: 26. "
            "What should we expect next month?"
        )
        plan = plan_request(monthly)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.cadence, "month")
        self.assertEqual(plan.period_labels[0], "2025-01")
        self.assertEqual(plan.period_labels[-1], "2025-08")
        res = execute_plan(plan)
        self.assertIn("1 month (2025-09): 28.000000", res.text)
        self.assertIn("2025-01 to 2025-08", res.text)

        quarterly = (
            "2024-Q1: 40, 2024-Q2: 42, 2024-Q3: 44, 2024-Q4: 46, "
            "2025-Q1: 48, 2025-Q2: 50, 2025-Q3: 52, 2025-Q4: 54. "
            "Predict 1 and 2 quarters ahead."
        )
        q_plan = plan_request(quarterly)
        self.assertEqual(q_plan.cadence, "quarter")
        self.assertEqual(q_plan.horizons, (1, 2))
        q_res = execute_plan(q_plan)
        self.assertIn("1 quarter (2026-Q1): 56.000000", q_res.text)
        self.assertIn("2 quarters (2026-Q2): 58.000000", q_res.text)

        # Daily series crossing leap day 2024-02-29
        daily = (
            "2024-02-25: 10, 2024-02-26: 12, 2024-02-27: 14, 2024-02-28: 16, "
            "2024-02-29: 18, 2024-03-01: 20, 2024-03-02: 22, 2024-03-03: 24. "
            "Forecast next day."
        )
        d_res = execute_plan(plan_request(daily))
        self.assertIn("1 day (2024-03-04): 26.000000", d_res.text)

        # ISO weekly series crossing year boundary 2025-W52 -> 2026-W01
        weekly = (
            "2025-W50: 10, 2025-W51: 12, 2025-W52: 14, 2026-W01: 16, "
            "2026-W02: 18, 2026-W03: 20, 2026-W04: 22, 2026-W05: 24. "
            "Forecast next week."
        )
        w_res = execute_plan(plan_request(weekly))
        self.assertIn("1 week (2026-W06): 26.000000", w_res.text)

    def test_defensive_evidence_rejections(self):
        bad_prompts = [
            # Thousands separators
            "Forecast sales for 1 period: 1,200, 1,300, 1,400, 1,500, 1,600, 1,700, 1,800",
            "Monthly revenue was £1,200, £1,300, £1,400, £1,500, £1,600, £1,700, £1,800. What next month?",
            "Forecast revenue for 1 period: 1,200.50, 1,300.50, 1,400.50, 1,500.50, 1,600.50, 1,700.50, 1,800.50",
            # Missing / placeholder / exclusion markers
            "Predict X for 1 period: 1,2,,4,5,6,7",
            "Monthly orders were 10, 12, N/A, 16, 18, 20, 22, 24. What should we expect next month?",
            "Monthly orders were 10, 12, null, 16, 18, 20, 22, 24. What should we expect next month?",
            "Monthly orders were 10, 12, ?, 16, 18, 20, 22, 24. What should we expect next month?",
            "Monthly orders excluding March were 10, 12, 16, 18, 20, 22, 24, 26. What next month?",
            "2025-01: 10, 2025-02: missing, 2025-03: 14, 2025-04: 16, 2025-05: 18, 2025-06: 20, 2025-07: 22, 2025-08: 24. Predict next month.",
            # Mixed currencies / scale suffixes
            "Monthly sales were £10, $12, £14, £16, £18, £20, £22, £24. What next month?",
            "Monthly sales were £10, 12, 14, 16, 18, 20, 22, 24. What next month?",
            "Monthly sales were 10k, 12k, 14k, 16k, 18k, 20k, 22k, 24k. What next month?",
            # Multiple competing series
            "Monthly sales were 10, 12, 14, 16, 18, 20, 22, 24 and monthly costs were 4, 5, 6, 7, 8, 9, 10, 11. What next month?",
            # Dated gaps, duplicates, out-of-order, invalid leap day, mixed granularity, cadence mismatch
            "2025-01: 10, 2025-02: 12, 2025-04: 16, 2025-05: 18, 2025-06: 20, 2025-07: 22, 2025-08: 24, 2025-09: 26. Predict next month.",
            "2025-01: 10, 2025-02: 12, 2025-02: 13, 2025-03: 14, 2025-04: 16, 2025-05: 18, 2025-06: 20, 2025-07: 22. Predict next month.",
            "2025-01: 10, 2025-03: 14, 2025-02: 12, 2025-04: 16, 2025-05: 18, 2025-06: 20, 2025-07: 22, 2025-08: 24. Predict next month.",
            "2025-02-26: 10, 2025-02-27: 12, 2025-02-28: 14, 2025-02-29: 16, 2025-03-01: 18, 2025-03-02: 20, 2025-03-03: 22, 2025-03-04: 24. Forecast next day.",
            "2025-01: 10, 2025-Q2: 12, 2025-03: 14, 2025-04: 16, 2025-05: 18, 2025-06: 20, 2025-07: 22, 2025-08: 24. Predict next month.",
            "2025-01: 10, 2025-02: 12, 2025-03: 14, 2025-04: 16, 2025-05: 18, 2025-06: 20, 2025-07: 22, 2025-08: 24. Forecast next year.",
            # Cadence & horizon ambiguity / bounds
            "Orders were 12, 14, 16, 18, 20, 22, 24, 26. What should we expect next month?",
            "Monthly orders were 12,14,16,18,20,22,24. What should we expect next year?",
            "Our monthly orders were 12, 14, 16, 18, 20, 22, 24, 26. What should we expect over the next few months?",
            "Our weekly bookings were 10, 12, 14, 16, 18, 20, 22, 24. Predict next couple of weeks.",
            "Our monthly orders were 12, 14, 16, 18, 20, 22, 24, 26. Forecast for 0 months.",
            "Forecast demand for 1 and 10 periods: 1,2,3,4,5,6,7",
            "Forecast sales for 5 periods: 1,2,3",
            "Forecast sales for 1 and 1 periods: 1,2,3,4,5,6,7,8",
            # No series supplied / autonomous research
            "Forecast London prices",
            "What will our revenue be next quarter?",
            # Control character & oversized prompt
            "Forecast sales for 1 period: 1,2,3,4,5,6,7\x00",
            "x" * 4097,
        ]
        for bad in bad_prompts:
            with self.subTest(prompt=bad[:60]), self.assertRaises(PlanningError):
                plan_request(bad)

    def test_local_model_planner_accepts_grounded_plan_once(self):
        question = (
            "Monthly widget counts ran 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26. "
            "Give me a 2-month projection."
        )
        calls = []

        def fake_planner(prompt):
            calls.append(prompt)
            return json.dumps(
                {
                    "intent": "forecast",
                    "label": "widget counts",
                    "cadence": "month",
                    "horizons": [2],
                    "observations": ["12", "14", "16", "18", "20", "22", "24", "26"],
                }
            )

        plan = plan_request(question, planner_infer=fake_planner)
        self.assertIsNotNone(plan)
        self.assertEqual(len(calls), 1)
        self.assertIn("never expand", calls[0].lower())
        self.assertIn('omit "period_labels"', calls[0].lower())
        self.assertNotIn("2025-01", calls[0])
        self.assertNotIn("2025-Q1", calls[0])
        self.assertIn("without currency symbols", calls[0].lower())
        self.assertEqual(plan.source, "local_planner")
        self.assertEqual(plan.cadence, "month")
        self.assertEqual(plan.horizons, (2,))
        self.assertIn("2 months: 30.000000", execute_plan(plan).text)

    def test_local_model_planner_preserves_verified_currency_unit_prefix_and_fails_closed(self):
        gbp_q = (
            "Monthly timber pallet invoices moved £210 -> £220 -> £230 -> £240 -> £250 -> £260 -> £270 -> £280. "
            "Forecast 1 month ahead."
        )
        usd_q = (
            "Quarterly forklift lease costs: $410 -> $425 -> $440 -> $455 -> $470 -> $485 -> $500 -> $515. "
            "Project 1 quarter ahead."
        )
        eur_q = (
            "Weekly olive oil drum exports: €150 | €160 | €170 | €180 | €190 | €200 | €210 | €220. "
            "Forecast 1 week ahead."
        )
        plain_q = (
            "Monthly widget counts ran 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26. "
            "Give me a 2-month projection."
        )

        # Prompt JSON skeleton must expose unit_prefix directly so small local models emit it
        prompts = []
        plan_gbp = plan_request(
            gbp_q,
            planner_infer=lambda p: prompts.append(p)
            or json.dumps(
                {
                    "intent": "forecast",
                    "label": "timber pallet invoices",
                    "cadence": "month",
                    "horizons": [1],
                    "observations": ["210", "220", "230", "240", "250", "260", "270", "280"],
                    "unit_prefix": "£",
                }
            ),
        )
        self.assertEqual(len(prompts), 1)
        self.assertIn('"unit_prefix":"<', prompts[0])
        self.assertEqual(plan_gbp.unit_prefix, "£")
        self.assertIn("1 month: £290.000000", execute_plan(plan_gbp).text)

        # Verbatim uniformly currency-prefixed observations accepted with omitted, empty, or matching unit_prefix
        for extra in ({}, {"unit_prefix": ""}, {"unit_prefix": "$"}):
            with self.subTest(extra=extra):
                raw = json.dumps(
                    {
                        "intent": "forecast",
                        "label": "forklift lease costs",
                        "cadence": "quarter",
                        "horizons": [1],
                        "observations": ["$410", "$425", "$440", "$455", "$470", "$485", "$500", "$515"],
                        **extra,
                    }
                )
                plan_usd = validate_model_plan(raw, usd_q)
                self.assertEqual(plan_usd.unit_prefix, "$")
                self.assertIn("1 quarter: $530.000000", execute_plan(plan_usd).text)

        plan_eur = validate_model_plan(
            json.dumps(
                {
                    "intent": "forecast",
                    "label": "olive oil exports",
                    "cadence": "week",
                    "horizons": [1],
                    "observations": ["€150", "€160", "€170", "€180", "€190", "€200", "€210", "€220"],
                }
            ),
            eur_q,
        )
        self.assertEqual(plan_eur.unit_prefix, "€")
        self.assertIn("1 week: €230.000000", execute_plan(plan_eur).text)

        # Adversarial currency mismatches must still fail closed
        bad_cases = [
            # Dropped currency symbol from both observations and unit_prefix
            (
                usd_q,
                {
                    "intent": "forecast",
                    "label": "forklift lease costs",
                    "cadence": "quarter",
                    "horizons": [1],
                    "observations": ["410", "425", "440", "455", "470", "485", "500", "515"],
                },
            ),
            # Wrong unit_prefix vs grounded evidence
            (
                usd_q,
                {
                    "intent": "forecast",
                    "label": "forklift lease costs",
                    "cadence": "quarter",
                    "horizons": [1],
                    "observations": ["410", "425", "440", "455", "470", "485", "500", "515"],
                    "unit_prefix": "£",
                },
            ),
            # Contradicting unit_prefix vs observation symbols
            (
                usd_q,
                {
                    "intent": "forecast",
                    "label": "forklift lease costs",
                    "cadence": "quarter",
                    "horizons": [1],
                    "observations": ["$410", "$425", "$440", "$455", "$470", "$485", "$500", "$515"],
                    "unit_prefix": "£",
                },
            ),
            # Mixed currency symbols inside observations
            (
                usd_q,
                {
                    "intent": "forecast",
                    "label": "forklift lease costs",
                    "cadence": "quarter",
                    "horizons": [1],
                    "observations": ["$410", "€425", "$440", "$455", "$470", "$485", "$500", "$515"],
                },
            ),
            # Partial currency symbols inside observations
            (
                usd_q,
                {
                    "intent": "forecast",
                    "label": "forklift lease costs",
                    "cadence": "quarter",
                    "horizons": [1],
                    "observations": ["$410", "425", "$440", "$455", "$470", "$485", "$500", "$515"],
                },
            ),
            # Invented currency on a plain numeric series
            (
                plain_q,
                {
                    "intent": "forecast",
                    "label": "widget counts",
                    "cadence": "month",
                    "horizons": [2],
                    "observations": ["£12", "£14", "£16", "£18", "£20", "£22", "£24", "£26"],
                },
            ),
        ]
        for q, payload in bad_cases:
            with self.subTest(payload=payload), self.assertRaises(PlanningError):
                validate_model_plan(json.dumps(payload), q)

    def test_local_model_planner_rejects_hallucinated_and_tampered_plans(self):
        question = (
            "Monthly widget counts ran 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26. "
            "Give me a 2-month projection."
        )
        adversarial_outputs = [
            # Invented extra observation
            json.dumps(
                {
                    "intent": "forecast",
                    "label": "widgets",
                    "cadence": "month",
                    "horizons": [2],
                    "observations": ["12", "14", "16", "18", "20", "22", "24", "26", "28"],
                }
            ),
            # Altered observation
            json.dumps(
                {
                    "intent": "forecast",
                    "label": "widgets",
                    "cadence": "month",
                    "horizons": [2],
                    "observations": ["12", "14", "17", "18", "20", "22", "24", "26"],
                }
            ),
            # Silently dropped observation
            json.dumps(
                {
                    "intent": "forecast",
                    "label": "widgets",
                    "cadence": "month",
                    "horizons": [2],
                    "observations": ["12", "14", "16", "18", "20", "22", "24"],
                }
            ),
            # Reordered observations
            json.dumps(
                {
                    "intent": "forecast",
                    "label": "widgets",
                    "cadence": "month",
                    "horizons": [2],
                    "observations": ["14", "12", "16", "18", "20", "22", "24", "26"],
                }
            ),
            # Expanded horizon list instead of exact requested horizon
            json.dumps(
                {
                    "intent": "forecast",
                    "label": "widgets",
                    "cadence": "month",
                    "horizons": [1, 2],
                    "observations": ["12", "14", "16", "18", "20", "22", "24", "26"],
                }
            ),
            # Synthetic invented period_labels when prompt has no dates
            json.dumps(
                {
                    "intent": "forecast",
                    "label": "widgets",
                    "cadence": "month",
                    "horizons": [2],
                    "observations": ["12", "14", "16", "18", "20", "22", "24", "26"],
                    "period_labels": [
                        "month_1",
                        "month_2",
                        "month_3",
                        "month_4",
                        "month_5",
                        "month_6",
                        "month_7",
                        "month_8",
                    ],
                }
            ),
            # Invented horizon
            json.dumps(
                {
                    "intent": "forecast",
                    "label": "widgets",
                    "cadence": "month",
                    "horizons": [3],
                    "observations": ["12", "14", "16", "18", "20", "22", "24", "26"],
                }
            ),
            # Wrong cadence
            json.dumps(
                {
                    "intent": "forecast",
                    "label": "widgets",
                    "cadence": "week",
                    "horizons": [2],
                    "observations": ["12", "14", "16", "18", "20", "22", "24", "26"],
                }
            ),
            # Boolean masquerading as int horizon
            '{"intent":"forecast","label":"widgets","cadence":"month","horizons":[true],"observations":["12","14","16","18","20","22","24","26"]}',
            # Duplicate JSON keys
            '{"intent":"clarify","intent":"forecast","label":"widgets","cadence":"month","horizons":[2],"observations":["12","14","16","18","20","22","24","26"]}',
            # Extra unexpected key
            json.dumps(
                {
                    "intent": "forecast",
                    "label": "widgets",
                    "cadence": "month",
                    "horizons": [2],
                    "observations": ["12", "14", "16", "18", "20", "22", "24", "26"],
                    "shell": "echo bad",
                }
            ),
            # Explicit clarify intent from planner
            json.dumps({"intent": "clarify", "reason": "Provide regular monthly counts"}),
            # Malformed / non-JSON output
            "I think the answer is about 30.",
            "",
        ]
        for raw in adversarial_outputs:
            with self.subTest(raw=raw[:50]), self.assertRaises(PlanningError):
                validate_model_plan(raw, question)

        # Ungrounded cadence when question never stated a cadence
        no_cadence_q = "Widget counts ran 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26. Project 1 month."
        with self.assertRaises(PlanningError):
            validate_model_plan(
                json.dumps(
                    {
                        "intent": "forecast",
                        "label": "widgets",
                        "cadence": "month",
                        "horizons": [1],
                        "observations": ["12", "14", "16", "18", "20", "22", "24", "26"],
                    }
                ),
                no_cadence_q,
            )

        # Planner callback exception must fail closed
        with self.assertRaises(PlanningError):
            plan_request(question, planner_infer=lambda _: 1 / 0)

        # Budget max_plan_calls=0 never invokes planner
        called = []
        with self.assertRaises(PlanningError):
            plan_request(
                question,
                planner_infer=lambda p: called.append(p) or "",
                budget=PlanBudget(max_plan_calls=0),
            )
        self.assertEqual(called, [])

        # Research question with no numbers never wastes a planner call
        with self.assertRaises(PlanningError):
            plan_request("Forecast London prices", planner_infer=lambda p: called.append(p) or "")
        self.assertEqual(called, [])

        # Inline alt-delimited series without local planner must NOT report autonomous research unavailable
        with self.assertRaises(PlanningError) as ctx:
            plan_request(
                "Monthly kiln counts: 100 | 110 | 120 | 130 | 140 | 150 | 160 | 170. Forecast 1 month ahead."
            )
        self.assertNotIn("autonomous research unavailable", str(ctx.exception).lower())

    def test_redacted_audit_records_outcomes_without_prompt_leakage(self):
        with TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "audit.jsonl"
            audit = AuditLog(maxlen=3, file_path=str(log_path))
            secret_marker = "CONFIDENTIAL_CUSTOMER_MARKER_999"

            out = answer_request(
                "Our monthly orders were 12, 14, 16, 18, 20, 22, 24, 26. What should we expect next month?",
                audit=audit,
            )
            self.assertIn("1 month: 28.000000", out)

            with self.assertRaises(PlanningError):
                answer_request(f"Forecast {secret_marker} prices next month", audit=audit)

            with self.assertRaises(LookupError):
                answer_request(f"Explain {secret_marker}", audit=audit)

            raw_file = log_path.read_text(encoding="utf-8")
            self.assertNotIn(secret_marker, raw_file)
            records = [json.loads(line) for line in raw_file.splitlines()]
            self.assertEqual(
                [r["outcome"] for r in records],
                ["answered", "clarify", "unavailable"],
            )
            self.assertEqual(records[0]["plan_source"], "deterministic")
            self.assertEqual(records[0]["model_calls"], 0)
            self.assertEqual(len(audit.entries()), 3)

    def test_non_analytical_text_returns_none(self):
        self.assertIsNone(plan_request("Explain symmetry"))

    def test_exact_percentage_thousands_grouped_and_percent_wording_with_negative_controls(
        self,
    ):
        positives = [
            ("What is 15% of £12,500?", "£1875"),
            ("Calculate 7.5% of $1,200,000.", "$90000"),
            ("Compute 4.5% of €2,500.50.", "€112.5225"),
            ("What is 8% of 250,000?", "20000"),
            ("Compute the 7.5% broker fee on $1,200,000.", "$90000"),
            ("What is 12.5 percent of €4,000?", "€500"),
            ("Calculate 6 per cent of £15,000.", "£900"),
            ("Find the 3.5 percent commission on $40,000.", "$1400"),
        ]
        for prompt, expected in positives:
            with self.subTest(positive=prompt):
                plan = plan_request(prompt)
                self.assertIsNotNone(plan)
                assert plan is not None
                self.assertEqual(plan.intent, "calculate_percentage")
                self.assertEqual(plan.source, "deterministic")
                self.assertEqual(execute_plan(plan).text, expected)

        negatives = [
            "What is 15% of 1000,000?",
            "What is 15% of 12,50?",
            "What is 15% of £1,2345?",
            "What is 15% of 12,,500?",
            "What is 15% of £1,500k?",
            "Calculate 10% of $1,200m.",
            "What is 15% of -£12,500?",
            "What is 15% of -12,500?",
            "Apply a 20% discount off £12,500.",
            "Increase $1,200,000 by 10%.",
            "What is 10 percent of £1,000 plus 5 percent of £500?",
            "After a 15 percent fee on €2,000, what remains?",
        ]
        for prompt in negatives:
            with self.subTest(negative=prompt):
                self.assertIsNone(plan_request(prompt))

    def test_negative_currency_observations_and_formatting_with_negative_controls(self):
        # Dated negative currency crossing zero to positive
        plan_pos = plan_request(
            "Forecast monthly operating cashflow 1 month ahead: "
            "2025-01=-£120, 2025-02=-£90, 2025-03=-£60, 2025-04=-£30, "
            "2025-05=£0, 2025-06=£30, 2025-07=£60, 2025-08=£90."
        )
        self.assertIsNotNone(plan_pos)
        assert plan_pos is not None
        self.assertEqual(plan_pos.unit_prefix, "£")
        self.assertIn("1 month (2025-09): £120.000000.", execute_plan(plan_pos).text)

        # Dated negative currency forecasting a negative amount formats as -$90.000000
        plan_neg = plan_request(
            "Forecast monthly net deficit 1 month ahead: "
            "2025-01=-$10, 2025-02=-$20, 2025-03=-$30, 2025-04=-$40, "
            "2025-05=-$50, 2025-06=-$60, 2025-07=-$70, 2025-08=-$80."
        )
        self.assertIsNotNone(plan_neg)
        assert plan_neg is not None
        out_neg = execute_plan(plan_neg).text
        self.assertIn("1 month (2025-09): -$90.000000.", out_neg)
        self.assertNotIn("$-90.000000", out_neg)

        # Undated negative currency reaching exact zero renders cleanly without -€0.000000
        plan_zero = plan_request(
            "Monthly variance ran -€40, -€35, -€30, -€25, -€20, -€15, -€10, -€5. "
            "Forecast 1 month ahead."
        )
        self.assertIsNotNone(plan_zero)
        assert plan_zero is not None
        out_zero = execute_plan(plan_zero).text
        self.assertIn("1 month: €0.000000.", out_zero)
        self.assertNotIn("-€0.000000", out_zero)

        # Alt-layout negative currency works with both plain decimals + unit_prefix and verbatim -$ tokens
        alt_q = (
            "Monthly depot cashflow ran -$120 | -$90 | -$60 | -$30 | $0 | $30 | $60 | $90. "
            "Forecast 1 month ahead."
        )
        for obs, prefix in (
            (["-120", "-90", "-60", "-30", "0", "30", "60", "90"], "$"),
            (["-$120", "-$90", "-$60", "-$30", "$0", "$30", "$60", "$90"], "$"),
            (["-$120", "-$90", "-$60", "-$30", "$0", "$30", "$60", "$90"], ""),
        ):
            with self.subTest(obs=obs[0], prefix=prefix):
                payload = {
                    "intent": "forecast",
                    "label": "depot cashflow",
                    "cadence": "month",
                    "horizons": [1],
                    "observations": obs,
                    "unit_prefix": prefix,
                }
                plan_alt = plan_request(alt_q, planner_infer=lambda _p, d=payload: json.dumps(d))
                self.assertIsNotNone(plan_alt)
                assert plan_alt is not None
                self.assertEqual(plan_alt.unit_prefix, "$")
                self.assertIn("1 month: $120.000000.", execute_plan(plan_alt).text)

        # Negative controls must fail closed
        bad_prompts = [
            # Double sign
            "Forecast monthly cashflow 1 month ahead: 2025-01=-£-120, 2025-02=-£90, 2025-03=-£60, 2025-04=-£30, 2025-05=£0, 2025-06=£30, 2025-07=£60, 2025-08=£90.",
            "Monthly cashflow ran --£120, -£90, -£60, -£30, £0, £30, £60, £90. Forecast 1 month ahead.",
            # Mixed negative currencies
            "Monthly cashflow ran -£120, -$90, -£60, -£30, £0, £30, £60, £90. Forecast 1 month ahead.",
            # Partial currency symbols
            "Monthly cashflow ran -£120, -90, -£60, -£30, £0, £30, £60, £90. Forecast 1 month ahead.",
            # Thousands-separated negative currency in series
            "Monthly cashflow ran -£1,200, -£1,100, -£1,000, -£900, -£800, -£700, -£600, -£500. Forecast 1 month ahead.",
        ]
        for bad in bad_prompts:
            with self.subTest(bad=bad[:60]), self.assertRaises(PlanningError):
                plan_request(bad)


if __name__ == "__main__":
    unittest.main()

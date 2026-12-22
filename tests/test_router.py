import json
import unittest

from tf_router import (
    OutputValidationError,
    RequestValidationError,
    parse_and_validate_json,
    validate_json_schema,
    validate_schema_definition,
)


class SchemaValidationTests(unittest.TestCase):
    def test_valid_strict_object_schema_and_instance(self):
        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["route", "estimate", "note", "tags"],
            "properties": {
                "route": {"type": "string", "enum": ["exact", "forecast", "abstain"]},
                "estimate": {"type": "number", "minimum": 0},
                "note": {"anyOf": [{"type": "string", "maxLength": 40}, {"type": "null"}]},
                "tags": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 1},
                    "minItems": 1,
                    "maxItems": 3,
                },
            },
        }
        validate_schema_definition(schema, strict=True)
        parsed = parse_and_validate_json(
            json.dumps(
                {
                    "route": "forecast",
                    "estimate": 28.5,
                    "note": None,
                    "tags": [1, 2],
                }
            ),
            schema,
        )
        self.assertEqual(parsed["route"], "forecast")
        self.assertEqual(parsed["tags"], [1, 2])

    def test_rejects_unsafe_or_malformed_schema_definitions(self):
        bad_schemas = [
            # Remote / reference keywords forbidden
            {"type": "object", "$ref": "https://example.com/s.json"},
            {"type": "object", "$id": "https://example.com/id"},
            # Strict mode requires additionalProperties: False on objects
            {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]},
            # Required field missing from properties
            {
                "type": "object",
                "additionalProperties": False,
                "properties": {"a": {"type": "string"}},
                "required": ["a", "missing"],
            },
            # Unsupported type
            {"type": "binary"},
            # Excessive anyOf branches
            {"anyOf": [{"type": "string"}] * 5},
        ]
        for schema in bad_schemas:
            with self.subTest(schema=schema), self.assertRaises(RequestValidationError):
                validate_schema_definition(schema, strict=True)

    def test_rejects_bool_as_int_duplicate_keys_extra_fields_and_nan(self):
        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["count", "score"],
            "properties": {
                "count": {"type": "integer"},
                "score": {"type": "number"},
            },
        }
        # Booleans must NOT satisfy integer or number
        with self.assertRaises(OutputValidationError):
            validate_json_schema({"count": True, "score": 1.0}, schema)
        with self.assertRaises(OutputValidationError):
            validate_json_schema({"count": 1, "score": False}, schema)
        # Non-finite numbers rejected
        with self.assertRaises(OutputValidationError):
            validate_json_schema({"count": 1, "score": float("nan")}, schema)
        with self.assertRaises(OutputValidationError):
            validate_json_schema({"count": 1, "score": float("inf")}, schema)
        # Extra field rejected
        with self.assertRaises(OutputValidationError):
            validate_json_schema({"count": 1, "score": 2.0, "extra": "nope"}, schema)
        # Duplicate JSON keys rejected
        with self.assertRaises(OutputValidationError):
            parse_and_validate_json('{"count": 1, "count": 2, "score": 3.0}', schema)
        # Enum type-safety: True != 1
        enum_schema = {"type": "integer", "enum": [1, 2]}
        validate_schema_definition(enum_schema, strict=False)
        with self.assertRaises(OutputValidationError):
            validate_json_schema(True, enum_schema)


class LocalDecisionRoutingTests(unittest.TestCase):
    def test_route_decision_constrains_options_and_abstains(self):
        from tf_router import route_decision

        # Single valid option is deterministic without invoking scorer or model
        called = []
        self.assertEqual(
            route_decision(
                ["lookup_orders"],
                "Check orders",
                classifier_scorer=lambda _: called.append(1) or {},
            ),
            "lookup_orders",
        )
        self.assertEqual(called, [])

        # High-confidence local scorer wins
        self.assertEqual(
            route_decision(
                ["lookup_orders", "direct_answer", "abstain"],
                "Check orders",
                classifier_scorer=lambda _: {
                    "lookup_orders": 0.9,
                    "direct_answer": 0.05,
                    "abstain": 0.05,
                },
            ),
            "lookup_orders",
        )

        # Ties, low confidence, injected unknown option, bools, NaN, exceptions -> abstain (None)
        for bad_scores in [
            {"lookup_orders": 0.5, "direct_answer": 0.5},
            {"lookup_orders": 0.79, "direct_answer": 0.21},
            {"delete_database": 0.99, "direct_answer": 0.01},
            {"lookup_orders": True, "direct_answer": False},
            {"lookup_orders": float("nan"), "direct_answer": 0.0},
            {"lookup_orders": 0.9},
        ]:
            with self.subTest(bad_scores=bad_scores):
                self.assertIsNone(
                    route_decision(
                        ["lookup_orders", "direct_answer"],
                        "Check orders",
                        classifier_scorer=lambda _, s=bad_scores: s,
                    )
                )

        self.assertIsNone(
            route_decision(
                ["lookup_orders", "direct_answer"],
                "Check orders",
                classifier_scorer=lambda _: 1 / 0,
            )
        )

        # Local model JSON classifier path: valid strict JSON passes; duplicate keys / unknown choice abstains
        self.assertEqual(
            route_decision(
                ["lookup_orders", "direct_answer"],
                "Check orders",
                local_infer=lambda _: '{"lookup_orders": 0.88, "direct_answer": 0.12}',
            ),
            "lookup_orders",
        )
        self.assertIsNone(
            route_decision(
                ["lookup_orders", "direct_answer"],
                "Check orders",
                local_infer=lambda _: '{"lookup_orders": 0.9, "lookup_orders": 0.9, "direct_answer": 0.1}',
            )
        )
        self.assertIsNone(
            route_decision(
                ["lookup_orders", "direct_answer"],
                "Check orders",
                local_infer=lambda _: '{"shell_exec": 0.95, "direct_answer": 0.05}',
            )
        )

        # Invalid option sets rejected server-side
        for bad_opts in [[], ["a", "a"], [""], [f"o{i}" for i in range(33)]]:
            with self.assertRaises(RequestValidationError):
                route_decision(bad_opts, "Check")


class HybridTurnAndToolTests(unittest.TestCase):
    def _orders_tool(self):
        from tf_router import ToolSpec

        return ToolSpec(
            name="get_monthly_orders",
            description="Read monthly order counts for one warehouse code.",
            parameters={
                "type": "object",
                "additionalProperties": False,
                "required": ["warehouse"],
                "properties": {
                    "warehouse": {"type": "string", "minLength": 1, "maxLength": 16}
                },
            },
            strict=True,
        )

    def test_exact_calculation_runs_first_without_model_calls_when_tools_auto(self):
        from tf_planner import AuditLog
        from tf_router import Turn, handle_turn

        calls = []
        audit = AuditLog()
        res = handle_turn(
            [Turn(role="user", content="What is 17.5% of £2.4m?")],
            tools=[self._orders_tool()],
            tool_choice="auto",
            local_infer=lambda prompt: calls.append(prompt) or "{}",
            audit=audit,
        )
        self.assertEqual(res.kind, "text")
        self.assertEqual(res.text, "£420000")
        self.assertEqual(calls, [])
        self.assertEqual(audit.entries()[-1].outcome, "answered")

    def test_multi_turn_clarification_and_tool_continuation_deterministic(self):
        from tf_router import ToolCallRecord, Turn, handle_turn

        # Multi-turn follow-up supplying horizon after series turn
        res = handle_turn(
            [
                Turn(role="user", content="Our monthly orders were 12, 14, 16, 18, 20, 22, 24, 26."),
                Turn(role="assistant", content="Clarify the forecast horizon."),
                Turn(role="user", content="Predict 2 months ahead."),
            ]
        )
        self.assertEqual(res.kind, "text")
        self.assertIn("2 months: 30.000000", res.text)

        # Latest self-contained turn should not collide with earlier series
        res_pct = handle_turn(
            [
                Turn(role="user", content="Our monthly orders were 12, 14, 16, 18, 20, 22, 24, 26."),
                Turn(role="assistant", content="Clarify the forecast horizon."),
                Turn(role="user", content="What is 10% of 500?"),
            ]
        )
        self.assertEqual(res_pct.text, "50")

        # Multi-turn tool continuation -> deterministic forecast with zero extra model calls
        res_tool = handle_turn(
            [
                Turn(role="user", content="Look up monthly orders for warehouse A and predict next month."),
                Turn(
                    role="assistant",
                    content=None,
                    tool_calls=(
                        ToolCallRecord(
                            call_id="call_1",
                            name="get_monthly_orders",
                            arguments='{"warehouse":"A"}',
                        ),
                    ),
                ),
                Turn(
                    role="tool",
                    tool_call_id="call_1",
                    content="Monthly orders: 12, 14, 16, 18, 20, 22, 24, 26",
                ),
            ]
        )
        self.assertEqual(res_tool.kind, "text")
        self.assertIn("1 month: 28.000000", res_tool.text)

    def test_tool_proposal_is_validated_advisory_only_and_never_dispatched(self):
        from tf_planner import AuditLog
        from tf_router import Turn, handle_turn

        audit = AuditLog()
        side_effects = []

        seen_prompts = []

        def fake_infer(prompt):
            seen_prompts.append(prompt)
            if "TOOL_ARGS_JSON" in prompt:
                return '{"warehouse": "WH-1"}'
            return '{"get_monthly_orders": 0.92, "direct_answer": 0.04, "abstain": 0.04}'

        res = handle_turn(
            [Turn(role="user", content="Check monthly orders for warehouse WH-1.")],
            tools=[self._orders_tool()],
            tool_choice="auto",
            local_infer=fake_infer,
            audit=audit,
        )
        self.assertEqual(res.kind, "tool_call")
        self.assertEqual(res.tool_call.name, "get_monthly_orders")
        self.assertEqual(json.loads(res.tool_call.arguments), {"warehouse": "WH-1"})
        self.assertTrue(
            any(
                "TOOL_ARGS_JSON" in p and "verbatim" in p.lower() and "prefix" in p.lower()
                for p in seen_prompts
            )
        )
        self.assertEqual(side_effects, [])
        self.assertEqual(audit.entries()[-1].outcome, "tool_proposed")
        # Redacted audit must not leak raw arguments or prompt
        dumped = json.dumps(audit.entries()[-1].to_dict())
        self.assertNotIn("WH-1", dumped)

    def test_inline_alt_series_does_not_misroute_to_research_catalog_when_planner_absent(self):
        from tf_planner import PlanningError
        from tf_research import ResearchCatalog, ResearchSource
        from tf_router import Turn, handle_turn

        fetches = []

        def _never_fetch():
            fetches.append(1)
            raise AssertionError("research catalog must not be fetched for inline alt-delimited series")

        cat = ResearchCatalog(
            [
                ResearchSource(
                    source_id="synthetic_kiln_index",
                    title="Synthetic kiln output index",
                    description="Monthly synthetic kiln output.",
                    publisher="Synthetic Stats",
                    cadence="month",
                    unit="units",
                    tags=("kiln", "output"),
                    fetcher=_never_fetch,
                )
            ]
        )
        with self.assertRaises(PlanningError) as ctx:
            handle_turn(
                [
                    Turn(
                        role="user",
                        content="Monthly kiln output: 100 | 110 | 120 | 130 | 140 | 150 | 160 | 170. Forecast 1 month ahead.",
                    )
                ],
                research_catalog=cat,
                local_infer=None,
            )
        self.assertEqual(fetches, [])
        self.assertNotIn("no approved research source", str(ctx.exception).lower())

    def test_invalid_tool_arguments_and_abstention_fail_closed(self):
        from tf_router import BackendUnavailableError, Turn, handle_turn

        # Model returns schema-violating arguments (extra key) -> OutputValidationError
        with self.assertRaises(OutputValidationError):
            handle_turn(
                [Turn(role="user", content="Check monthly orders for warehouse WH-1.")],
                tools=[self._orders_tool()],
                tool_choice={"type": "function", "name": "get_monthly_orders"},
                local_infer=lambda _: '{"warehouse": "WH-1", "delete": true}',
            )

        # Model abstains / low confidence under tool_choice=auto -> explicit abstention text, zero tool calls
        res = handle_turn(
            [Turn(role="user", content="Maybe check something?")],
            tools=[self._orders_tool()],
            tool_choice="auto",
            classifier_scorer=lambda _: {
                "get_monthly_orders": 0.4,
                "direct_answer": 0.3,
                "abstain": 0.3,
            },
        )
        self.assertEqual(res.kind, "text")
        self.assertIn("abstain", res.text.lower())

        # Uncertain classifier under tool_choice=required -> fail closed (OutputValidationError)
        with self.assertRaises(OutputValidationError):
            handle_turn(
                [Turn(role="user", content="Maybe check something?")],
                tools=[self._orders_tool()],
                tool_choice="required",
                classifier_scorer=lambda _: {"get_monthly_orders": 0.5, "abstain": 0.5},
            )

        # Undeclared tool in tool_choice -> RequestValidationError
        with self.assertRaises(RequestValidationError):
            handle_turn(
                [Turn(role="user", content="Check orders")],
                tools=[self._orders_tool()],
                tool_choice={"type": "function", "name": "shell_exec"},
            )

        # Missing local backend when inference is required -> BackendUnavailableError (no remote fallback)
        with self.assertRaises(BackendUnavailableError):
            handle_turn(
                [Turn(role="user", content="Check monthly orders for warehouse WH-1.")],
                tools=[self._orders_tool()],
                tool_choice="required",
            )

    def test_structured_output_schema_validation_and_invalid_transcripts(self):
        from tf_router import OutputFormat, Turn, handle_turn

        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["summary", "count"],
            "properties": {
                "summary": {"type": "string", "minLength": 1},
                "count": {"type": "integer", "minimum": 0},
            },
        }
        fmt = OutputFormat(kind="json_schema", name="report", schema=schema, strict=True)

        # Valid JSON output passes server-side validation
        ok = handle_turn(
            [Turn(role="user", content="Summarise status")],
            output_format=fmt,
            local_infer=lambda _: '{"summary": "ready", "count": 2}',
        )
        self.assertEqual(json.loads(ok.text), {"summary": "ready", "count": 2})

        # Model returns bool for integer -> rejected server-side
        with self.assertRaises(OutputValidationError):
            handle_turn(
                [Turn(role="user", content="Summarise status")],
                output_format=fmt,
                local_infer=lambda _: '{"summary": "ready", "count": true}',
            )

        # Orphan tool message rejected
        with self.assertRaises(RequestValidationError):
            handle_turn(
                [
                    Turn(role="user", content="Hi"),
                    Turn(role="tool", tool_call_id="unknown_id", content="data"),
                ]
            )

        # Transcript ending on assistant rejected
        with self.assertRaises(RequestValidationError):
            handle_turn(
                [
                    Turn(role="user", content="Hi"),
                    Turn(role="assistant", content="Hello"),
                ]
            )

        # Reserved tool names and duplicate tool names rejected
        from tf_router import ToolSpec

        with self.assertRaises(RequestValidationError):
            handle_turn(
                [Turn(role="user", content="Hi")],
                tools=[ToolSpec(name="abstain", parameters={"type": "object", "properties": {}})],
            )
        t = self._orders_tool()
        with self.assertRaises(RequestValidationError):
            handle_turn([Turn(role="user", content="Hi")], tools=[t, t])

        # tool_choice="none" skips classifier and routes directly to local_infer
        classifier_calls = []
        direct = handle_turn(
            [Turn(role="user", content="Explain symmetry")],
            tools=[t],
            tool_choice="none",
            classifier_scorer=lambda *a: classifier_calls.append(a) or {},
            local_infer=lambda _: "Invariance under transformation.",
        )
        self.assertEqual(classifier_calls, [])
        self.assertEqual(direct.text, "Invariance under transformation.")

        # json_object rejects non-object JSON (arrays/primitives)
        with self.assertRaises(OutputValidationError):
            handle_turn(
                [Turn(role="user", content="List items")],
                output_format=OutputFormat(kind="json_object"),
                local_infer=lambda _: "[1, 2, 3]",
            )

        # Subprocess classifier executes with empty environment (no secrets leaked)
        import stat
        import sys
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from tf_router import route_decision, subprocess_classifier

        with TemporaryDirectory() as tmp:
            clf = Path(tmp) / "clf.py"
            clf.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                "assert not any(k.startswith('TF_') for k in os.environ), 'leaked env'\n"
                "req = json.loads(sys.stdin.read())\n"
                "opts = req['options']\n"
                "scores = {o: (0.9 if o == opts[0] else 0.1 / (len(opts) - 1)) for o in opts}\n"
                "print(json.dumps(scores))\n",
                encoding="utf-8",
            )
            clf.chmod(clf.stat().st_mode | stat.S_IXUSR)
            scorer = subprocess_classifier(str(clf))
            self.assertEqual(
                route_decision(["get_orders", "abstain"], "Check orders", classifier_scorer=scorer),
                "get_orders",
            )

    def test_failed_and_blank_inference_paths_emit_one_redacted_audit_record(self):
        from tf_planner import AuditLog
        from tf_router import BackendUnavailableError, OutputFormat, Turn, handle_turn

        def broken(_):
            raise TimeoutError("private backend detail")

        # 1. Direct text path: absent (0), timeout (1), blank (1), valid (1)
        for infer, expected_calls, expected_outcome in [
            (None, 0, "unavailable"),
            (broken, 1, "unavailable"),
            (lambda _: "   ", 1, "unavailable"),
            (lambda _: "Verified local reply.", 1, "answered"),
        ]:
            with self.subTest(path="direct_text", calls=expected_calls, outcome=expected_outcome):
                audit = AuditLog()
                if expected_outcome == "unavailable":
                    with self.assertRaisesRegex(BackendUnavailableError, "^Local inference unavailable$"):
                        handle_turn(
                            [Turn(role="user", content="Explain private concept")],
                            local_infer=infer,
                            audit=audit,
                        )
                else:
                    res = handle_turn(
                        [Turn(role="user", content="Explain private concept")],
                        local_infer=infer,
                        audit=audit,
                    )
                    self.assertEqual(res.text, "Verified local reply.")
                (ev,) = audit.entries()
                self.assertEqual(ev.outcome, expected_outcome)
                self.assertEqual(ev.model_calls, expected_calls)
                self.assertNotIn("private", json.dumps(ev.to_dict()))

        # 2. Structured output callback exception -> 1 unavailable audit, no leak
        audit_struct = AuditLog()
        with self.assertRaisesRegex(BackendUnavailableError, "^Local inference unavailable$"):
            handle_turn(
                [Turn(role="user", content="Summarise private report")],
                output_format=OutputFormat(kind="json_object"),
                local_infer=broken,
                audit=audit_struct,
            )
        (ev_s,) = audit_struct.entries()
        self.assertEqual(ev_s.outcome, "unavailable")
        self.assertEqual(ev_s.model_calls, 1)
        self.assertNotIn("private", json.dumps(ev_s.to_dict()))

        # 3. Tool args callback exception and blank reply -> 1 unavailable audit, no leak
        for bad_infer in (broken, lambda _: "   "):
            audit_tool = AuditLog()
            with self.assertRaisesRegex(BackendUnavailableError, "^Local inference unavailable$"):
                handle_turn(
                    [Turn(role="user", content="Fetch private WH-9 orders")],
                    tools=[self._orders_tool()],
                    tool_choice={"type": "function", "name": "get_monthly_orders"},
                    local_infer=bad_infer,
                    audit=audit_tool,
                )
            (ev_t,) = audit_tool.entries()
            self.assertEqual(ev_t.outcome, "unavailable")
            self.assertEqual(ev_t.model_calls, 1)
            self.assertNotIn("private", json.dumps(ev_t.to_dict()))

        # 4. Missing local decision backend for tool selection -> 1 unavailable audit, 0 calls
        audit_dec = AuditLog()
        with self.assertRaises(BackendUnavailableError):
            handle_turn(
                [Turn(role="user", content="Check private warehouse orders")],
                tools=[self._orders_tool()],
                tool_choice="auto",
                audit=audit_dec,
            )
        (ev_d,) = audit_dec.entries()
        self.assertEqual(ev_d.outcome, "unavailable")
        self.assertEqual(ev_d.model_calls, 0)
        self.assertNotIn("private", json.dumps(ev_d.to_dict()))

    def test_handle_turn_supports_isolated_plan_execution_via_sandbox_limits(self):
        from tf_planner import AuditLog
        from tf_router import Turn, handle_turn
        from tf_sandbox import SandboxLimits

        audit = AuditLog()
        res = handle_turn(
            [
                Turn(
                    role="user",
                    content="Forecast sales for 1 and 2 periods: 10, 20, 30, 40, 50, 60, 70, 80, 90",
                )
            ],
            sandbox_limits=SandboxLimits(wall_seconds=5.0, max_memory_bytes=64 * 1024 * 1024),
            audit=audit,
        )
        self.assertEqual(res.kind, "text")
        self.assertIn("1 period: 100.000000", res.text)
        self.assertIn("2 periods: 110.000000", res.text)
        self.assertEqual(res.model_calls, 0)
        (ev,) = audit.entries()
        self.assertEqual(ev.outcome, "answered")

    def test_audit_redacts_untrusted_model_echoed_tokens(self):
        from tf_planner import AuditLog, PlanningError, answer_request
        from tf_research import ResearchCatalog, ResearchSource
        from tf_router import OutputFormat, OutputValidationError, Turn, handle_turn

        secret = "TOPSECRET_CLIENT_TOKEN_9876"

        # 1. Local planner clarify reason echoing secret -> neither answer_request nor handle_turn leaks it to audit
        audit_plan = AuditLog()
        clarify_reply = json.dumps({"intent": "clarify", "reason": f"Need details on {secret}"})
        q = f"Estimate {secret} monthly output: 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 next month"
        with self.assertRaises(PlanningError):
            answer_request(q, planner_infer=lambda _: clarify_reply, audit=audit_plan)
        with self.assertRaises(PlanningError):
            handle_turn([Turn(role="user", content=q)], local_infer=lambda _: clarify_reply, audit=audit_plan)
        self.assertNotIn(secret, json.dumps([e.to_dict() for e in audit_plan.entries()]))

        # 2. Research model selector returning unknown ID echoing secret -> audit must not leak it
        cat = ResearchCatalog(
            [
                ResearchSource(
                    source_id="uk_london_hpi",
                    title="London HPI",
                    description="Synthetic London index.",
                    publisher="Synthetic",
                    cadence="month",
                    unit="index",
                    tags=("london", "hpi"),
                    fetcher=dict,
                )
            ]
        )
        audit_res = AuditLog()
        with self.assertRaises(OutputValidationError):
            handle_turn(
                [Turn(role="user", content="Forecast London HPI for 1 month ahead.")],
                local_infer=lambda _: json.dumps([secret]),
                research_catalog=cat,
                audit=audit_res,
            )
        self.assertNotIn(secret, json.dumps([e.to_dict() for e in audit_res.entries()]))

        # 3. Structured JSON output echoing secret as unexpected key -> audit must not leak it
        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["ok"],
            "properties": {"ok": {"type": "boolean"}},
        }
        audit_schema = AuditLog()
        with self.assertRaises(OutputValidationError):
            handle_turn(
                [Turn(role="user", content=f"Check {secret}")],
                output_format=OutputFormat(kind="json_schema", name="s", schema=schema, strict=True),
                local_infer=lambda _: json.dumps({"ok": True, secret: 1}),
                audit=audit_schema,
            )
        self.assertNotIn(secret, json.dumps([e.to_dict() for e in audit_schema.entries()]))


if __name__ == "__main__":
    unittest.main()

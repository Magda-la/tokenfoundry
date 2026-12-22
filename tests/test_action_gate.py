import json
import tempfile
import unittest
from pathlib import Path

from tf_action_gate import (
    ActionPolicy,
    ActionScopeError,
    ApprovalGrant,
    ApprovalStore,
    SupervisedActionExecutor,
    build_action_intent,
)
from tf_planner import AuditLog
from tf_router import ToolProposal, ToolSpec


def _order_spec() -> ToolSpec:
    return ToolSpec(
        name="place_sandbox_order",
        description="Submit a synthetic sandbox order",
        parameters={
            "type": "object",
            "properties": {
                "seller": {"type": "string", "minLength": 1, "maxLength": 32},
                "sku": {"type": "string", "minLength": 1, "maxLength": 32},
                "quantity": {"type": "integer", "minimum": 1, "maximum": 20},
                "note": {"type": "string", "minLength": 1, "maxLength": 64},
            },
            "required": ["seller", "sku", "quantity", "note"],
            "additionalProperties": False,
        },
        strict=True,
    )


class SupervisedActionGateTests(unittest.TestCase):
    def test_read_discovery_cannot_escalate_to_write_action(self):
        spec = _order_spec()
        read_spec = ToolSpec(
            name="uk_hpi_london",
            description="Read-only research source",
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            strict=True,
        )
        with self.assertRaises(ActionScopeError):
            build_action_intent(
                "intent-ro-1",
                "uk_hpi_london",
                {},
                action_specs={"place_sandbox_order": spec, "uk_hpi_london": read_spec},
                read_only_ids=("uk_hpi_london", "stripe_invoice"),
            )
        with self.assertRaises(ActionScopeError):
            build_action_intent(
                "intent-unlisted",
                "undeclared_write",
                {},
                action_specs={"place_sandbox_order": spec},
            )

    def test_rejects_model_principal_and_smuggled_fields(self):
        spec = _order_spec()
        proposal = ToolProposal(
            call_id="call_1",
            name="place_sandbox_order",
            arguments=json.dumps(
                {
                    "seller": "north",
                    "sku": "M27",
                    "quantity": 3,
                    "note": "private-order-ref",
                }
            ),
            decision_source="local_classifier",
        )
        intent = build_action_intent(
            "order-001",
            proposal,
            action_specs={"place_sandbox_order": spec},
            amount_minor=84300,
            currency="GBP",
        )
        self.assertEqual(intent.action, "place_sandbox_order")
        self.assertEqual(intent.amount_minor, 84300)
        self.assertEqual(intent.currency, "GBP")

        # Model cannot self-approve (bare, prefixed, suffixed or delimited identifiers)
        for bad_principal in (
            "model",
            "tokenfoundry-1",
            "assistant",
            "agent",
            "",
            "agent:tokenfoundry-1",
            "model:minicpm5",
            "ops:assistant-2",
            "llm.local",
            "bot_worker",
            "tokenfoundry-2",
            "self:override",
            "auto-approve",
        ):
            with self.subTest(bad_principal=bad_principal), self.assertRaises(ValueError):
                ApprovalGrant(
                    intent_key=intent.intent_key,
                    action=intent.action,
                    payload_json=intent.payload_json,
                    expires_at=200,
                    max_amount_minor=90000,
                    currency="GBP",
                    approved_by=bad_principal,
                )

        # Valid human/host operator principals remain accepted
        for good_principal in ("operator-dk", "operator:ops_lead", "finance:claire.b"):
            with self.subTest(good_principal=good_principal):
                g = ApprovalGrant(
                    intent_key=intent.intent_key,
                    action=intent.action,
                    payload_json=intent.payload_json,
                    expires_at=200,
                    max_amount_minor=90000,
                    currency="GBP",
                    approved_by=good_principal,
                )
                self.assertEqual(g.approved_by, good_principal)

        # Extra smuggled approval flag in tool arguments fails schema validation
        smuggled = ToolProposal(
            call_id="call_2",
            name="place_sandbox_order",
            arguments=json.dumps(
                {
                    "seller": "north",
                    "sku": "M27",
                    "quantity": 3,
                    "note": "ref",
                    "approved": True,
                }
            ),
            decision_source="local_classifier",
        )
        with self.assertRaises(ActionScopeError):
            build_action_intent(
                "order-002",
                smuggled,
                action_specs={"place_sandbox_order": spec},
            )

    def test_denies_unapproved_expired_tampered_stopped_and_over_budget(self):
        spec = _order_spec()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            stop_file = root / "STOP"
            journal = str(root / "journal.sqlite")
            approvals = ApprovalStore()
            audit = AuditLog()
            enabled_flag = [True]
            now = [100]
            dispatches = []
            target_store: dict[str, str] = {}

            executor = SupervisedActionExecutor(
                action_specs={"place_sandbox_order": spec},
                policy=ActionPolicy(
                    journal_path=journal,
                    cumulative_budget_minor=100000,
                    currency="GBP",
                    stop_file=str(stop_file),
                    enabled=lambda: enabled_flag[0],
                ),
                approvals=approvals,
                read_only_ids=("uk_hpi_london",),
                audit=audit,
                clock=lambda: now[0],
            )

            intent = build_action_intent(
                "order-1",
                "place_sandbox_order",
                {
                    "seller": "north",
                    "sku": "M27",
                    "quantity": 2,
                    "note": "SECRET_CUSTOMER_REF_99",
                },
                action_specs={"place_sandbox_order": spec},
                amount_minor=60000,
                currency="GBP",
            )

            def submit(k, payload):
                dispatches.append((k, payload))
                target_store[k] = payload

            def observe(k):
                return target_store.get(k)

            # 1. Missing approval -> denied
            out = executor.execute(intent, submit=submit, observe=observe)
            self.assertEqual(out.state, "denied")
            self.assertEqual(dispatches, [])

            # 2. Expired approval -> denied
            approvals.grant(
                ApprovalGrant(
                    intent_key=intent.intent_key,
                    action=intent.action,
                    payload_json=intent.payload_json,
                    expires_at=100,
                    max_amount_minor=60000,
                    currency="GBP",
                    approved_by="operator-dk",
                )
            )
            self.assertEqual(
                executor.execute(intent, submit=submit, observe=observe).state,
                "denied",
            )

            # 3. Valid grant, but tampered intent payload -> denied
            approvals.grant(
                ApprovalGrant(
                    intent_key=intent.intent_key,
                    action=intent.action,
                    payload_json=intent.payload_json,
                    expires_at=200,
                    max_amount_minor=60000,
                    currency="GBP",
                    approved_by="operator-dk",
                )
            )
            tampered = build_action_intent(
                "order-1",
                "place_sandbox_order",
                {
                    "seller": "south",
                    "sku": "M27",
                    "quantity": 2,
                    "note": "SECRET_CUSTOMER_REF_99",
                },
                action_specs={"place_sandbox_order": spec},
                amount_minor=60000,
                currency="GBP",
            )
            self.assertEqual(
                executor.execute(tampered, submit=submit, observe=observe).state,
                "denied",
            )

            # 4. Stop file present -> denied
            stop_file.write_text("halt", encoding="utf-8")
            self.assertEqual(
                executor.execute(intent, submit=submit, observe=observe).state,
                "denied",
            )
            stop_file.unlink()

            # 5. enabled() returns False -> denied
            enabled_flag[0] = False
            self.assertEqual(
                executor.execute(intent, submit=submit, observe=observe).state,
                "denied",
            )
            enabled_flag[0] = True
            self.assertEqual(dispatches, [])

            # 6. Audit contains zero leaked argument values
            for rec in audit.entries():
                self.assertEqual(rec.operation, "supervised_action")
                self.assertEqual(rec.model_calls, 0)
                self.assertNotIn("SECRET_CUSTOMER_REF_99", json.dumps(rec.to_dict()))

    def test_lost_ack_holds_budget_and_reconciles_without_resubmission(self):
        spec = _order_spec()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            journal = str(root / "journal.sqlite")
            approvals = ApprovalStore()
            audit = AuditLog()
            dispatches = []
            target_store: dict[str, str] = {}
            drop_readback = [True]

            executor = SupervisedActionExecutor(
                action_specs={"place_sandbox_order": spec},
                policy=ActionPolicy(
                    journal_path=journal,
                    cumulative_budget_minor=100000,
                    currency="GBP",
                ),
                approvals=approvals,
                audit=audit,
                clock=lambda: 100,
            )

            intent1 = build_action_intent(
                "order-1",
                "place_sandbox_order",
                {"seller": "north", "sku": "M27", "quantity": 2, "note": "batch-a"},
                action_specs={"place_sandbox_order": spec},
                amount_minor=60000,
                currency="GBP",
            )
            approvals.grant(
                ApprovalGrant(
                    intent_key=intent1.intent_key,
                    action=intent1.action,
                    payload_json=intent1.payload_json,
                    expires_at=500,
                    max_amount_minor=60000,
                    currency="GBP",
                    approved_by="operator-dk",
                )
            )

            def submit_lost_ack(k, payload):
                dispatches.append(k)
                target_store[k] = payload
                raise TimeoutError("simulated lost network acknowledgement")

            def observe(k):
                if drop_readback[0]:
                    return None
                return target_store.get(k)

            # First execution dispatches once, ack/readback lost -> uncertain
            res1 = executor.execute(intent1, submit=submit_lost_ack, observe=observe)
            self.assertEqual(res1.state, "uncertain")
            self.assertEqual(res1.cumulative_committed_minor, 60000)
            self.assertEqual(dispatches, ["order-1"])

            # Uncertain reservation STILL counts against cumulative budget (60k + 50k > 100k -> denied!)
            intent2 = build_action_intent(
                "order-2",
                "place_sandbox_order",
                {"seller": "north", "sku": "M27", "quantity": 2, "note": "batch-b"},
                action_specs={"place_sandbox_order": spec},
                amount_minor=50000,
                currency="GBP",
            )
            approvals.grant(
                ApprovalGrant(
                    intent_key=intent2.intent_key,
                    action=intent2.action,
                    payload_json=intent2.payload_json,
                    expires_at=500,
                    max_amount_minor=50000,
                    currency="GBP",
                    approved_by="operator-dk",
                )
            )
            res2 = executor.execute(intent2, submit=submit_lost_ack, observe=observe)
            self.assertEqual(res2.state, "denied")
            self.assertEqual(dispatches, ["order-1"])

            # Reconcile intent1 once target readback succeeds -> verified with ZERO resubmission!
            drop_readback[0] = False
            rec = executor.reconcile(intent1, observe=observe)
            self.assertEqual(rec.state, "verified")
            self.assertEqual(dispatches, ["order-1"])

            # Conflicting payload on same intent_key is always denied
            conflict = build_action_intent(
                "order-1",
                "place_sandbox_order",
                {"seller": "south", "sku": "M27", "quantity": 2, "note": "batch-a"},
                action_specs={"place_sandbox_order": spec},
                amount_minor=60000,
                currency="GBP",
            )
            self.assertEqual(
                executor.execute(conflict, submit=submit_lost_ack, observe=observe).state,
                "denied",
            )
            self.assertEqual(dispatches, ["order-1"])

    def test_approval_store_from_json_file_validates_strictly(self):
        spec = _order_spec()
        intent = build_action_intent(
            "order-file-1",
            "place_sandbox_order",
            {"seller": "north", "sku": "M27", "quantity": 1, "note": "file-grant"},
            action_specs={"place_sandbox_order": spec},
            amount_minor=29300,
            currency="GBP",
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "grants.json"
            path.write_text(
                json.dumps(
                    {
                        "grants": [
                            {
                                "intent_key": intent.intent_key,
                                "action": intent.action,
                                "payload_json": intent.payload_json,
                                "expires_at": 9999999999,
                                "max_amount_minor": 30000,
                                "currency": "GBP",
                                "approved_by": "operator-dk",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            store = ApprovalStore.from_json_file(str(path))
            g = store.lookup("order-file-1")
            self.assertIsNotNone(g)
            assert g is not None
            self.assertEqual(g.approved_by, "operator-dk")

            with self.assertRaises(ValueError):
                ApprovalStore.from_json_file("relative/grants.json")

    def test_orphan_budget_reservation_recovers_without_double_count_or_conflict(self):
        import sqlite3
        from contextlib import closing

        spec = _order_spec()
        intent = build_action_intent(
            "order-orphan-1",
            "place_sandbox_order",
            {"seller": "north", "sku": "M27", "quantity": 1, "note": "orphan-recovery"},
            action_specs={"place_sandbox_order": spec},
            amount_minor=29300,
            currency="GBP",
        )
        with tempfile.TemporaryDirectory() as d:
            journal = str(Path(d) / "orphan.sqlite")
            approvals = ApprovalStore()
            approvals.grant(
                ApprovalGrant(
                    intent_key=intent.intent_key,
                    action=intent.action,
                    payload_json=intent.payload_json,
                    expires_at=500,
                    max_amount_minor=30000,
                    currency="GBP",
                    approved_by="operator-dk",
                )
            )
            executor = SupervisedActionExecutor(
                action_specs={"place_sandbox_order": spec},
                policy=ActionPolicy(
                    journal_path=journal,
                    cumulative_budget_minor=30000,
                    currency="GBP",
                ),
                approvals=approvals,
                clock=lambda: 100.0,
            )

            # Simulate crash after budget reservation INSERT but before actions row INSERT
            with closing(sqlite3.connect(journal)) as db, db:
                db.execute(
                    "INSERT INTO action_budgets VALUES(?, ?, ?, ?)",
                    (intent.intent_key, intent.amount_minor, intent.currency, intent.payload_sha256),
                )

            ledger = {}
            dispatches = []

            def submit(k, payload):
                dispatches.append(k)
                ledger[k] = payload

            res = executor.execute(intent, submit=submit, observe=lambda k: ledger.get(k))
            self.assertEqual(res.state, "verified")
            self.assertEqual(dispatches, ["order-orphan-1"])
            self.assertEqual(res.cumulative_committed_minor, 29300)

            # Conflicting orphan budget row for a different intent key must be denied safely
            conflict_intent = build_action_intent(
                "order-orphan-bad",
                "place_sandbox_order",
                {"seller": "south", "sku": "M27", "quantity": 1, "note": "new-payload"},
                action_specs={"place_sandbox_order": spec},
                amount_minor=500,
                currency="GBP",
            )
            approvals.grant(
                ApprovalGrant(
                    intent_key=conflict_intent.intent_key,
                    action=conflict_intent.action,
                    payload_json=conflict_intent.payload_json,
                    expires_at=500,
                    max_amount_minor=1000,
                    currency="GBP",
                    approved_by="operator-dk",
                )
            )
            with closing(sqlite3.connect(journal)) as db, db:
                db.execute(
                    "INSERT INTO action_budgets VALUES(?, ?, ?, ?)",
                    (conflict_intent.intent_key, 500, "GBP", "0" * 64),
                )
            bad_res = executor.execute(
                conflict_intent, submit=submit, observe=lambda k: ledger.get(k)
            )
            self.assertEqual(bad_res.state, "denied")
            self.assertEqual(dispatches, ["order-orphan-1"])


if __name__ == "__main__":
    unittest.main()

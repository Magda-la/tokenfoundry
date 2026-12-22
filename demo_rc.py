"""Reproducible local release-candidate demo for TokenFoundry Core (`tokenfoundry-1`).

Starts an ephemeral loopback Core endpoint (`adaptive.py`) with isolated worker execution,
a loopback synthetic research catalog server, an ephemeral SQLite strategy store and a
redacted JSONL audit log, exercises the full adaptive roadmap via the unmodified OpenAI
Python SDK, and cleans up all processes and temporary files on exit.

No external network calls, no customer data, no real transactions, and no secrets printed.
"""

from __future__ import annotations

import http.server
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import openai

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tf_action_gate import (
    ActionIntent,
    ActionPolicy,
    ApprovalGrant,
    ApprovalStore,
    SupervisedActionExecutor,
    ToolProposal,
    build_action_intent,
)
from tf_eval import (
    CostModel,
    compare_evaluations,
    default_heldout_benchmark,
    evaluate_handler,
)
from tf_router import ToolSpec
from tf_strategies import DEFAULT_STRATEGY, StrategyRegistry, StrategySpec

MODEL = "tokenfoundry-1"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_monthly_rows(values: list[str], unit: str) -> list[dict]:
    return [
        {
            "period": f"2025-{idx:02d}",
            "value": val,
            "unit": unit,
            "status": "final",
            "source_ref": f"synthetic-{idx}",
        }
        for idx, val in enumerate(values, start=1)
    ]


def _start_synthetic_research_server() -> tuple[http.server.ThreadingHTTPServer, int, list[dict]]:
    datasets = {
        "/sources/uk_london_hpi_monthly.json": {
            "source_id": "uk_london_hpi_monthly",
            "publisher": "UK Synthetic Land Registry",
            "version": "2025.09",
            "published_at": "2025-10-15",
            "cadence": "month",
            "unit": "index_points",
            "total": 9,
            "missing_periods": [],
            "gaps": [],
            "observations": _make_monthly_rows(
                ["100", "102", "104", "106", "108", "110", "112", "114", "116"],
                "index_points",
            ),
        },
        "/sources/nl_rotterdam_teu_monthly.json": {
            "source_id": "nl_rotterdam_teu_monthly",
            "publisher": "Rotterdam Synthetic Port Authority",
            "version": "2025.09",
            "published_at": "2025-10-18",
            "cadence": "month",
            "unit": "thousand_teu",
            "total": 9,
            "missing_periods": [],
            "gaps": [],
            "observations": _make_monthly_rows(
                ["1100", "1120", "1140", "1160", "1180", "1200", "1220", "1240", "1260"],
                "thousand_teu",
            ),
        },
    }

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            payload = datasets.get(self.path)
            if payload is None:
                self.send_error(404)
                return
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = int(server.server_address[1])
    threading.Thread(target=server.serve_forever, daemon=True).start()
    manifest = [
        {
            "source_id": "uk_london_hpi_monthly",
            "title": "London Residential House Price Index",
            "description": "Monthly synthetic London residential house price index.",
            "publisher": "UK Synthetic Land Registry",
            "cadence": "month",
            "unit": "index_points",
            "tags": ["london", "residential", "house", "price", "index", "hpi"],
            "expected_version": "2025.09",
            "url": f"http://127.0.0.1:{port}/sources/uk_london_hpi_monthly.json",
        },
        {
            "source_id": "nl_rotterdam_teu_monthly",
            "title": "Port of Rotterdam Container Throughput",
            "description": "Monthly synthetic Port of Rotterdam container throughput in thousand TEU.",
            "publisher": "Rotterdam Synthetic Port Authority",
            "cadence": "month",
            "unit": "thousand_teu",
            "tags": ["rotterdam", "port", "container", "throughput", "teu"],
            "expected_version": "2025.09",
            "url": f"http://127.0.0.1:{port}/sources/nl_rotterdam_teu_monthly.json",
        },
    ]
    return server, port, manifest


def run_demo() -> dict:
    summary: dict = {}
    research_server, _, catalog_entries = _start_synthetic_research_server()
    proc: subprocess.Popen | None = None
    try:
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            catalog_path = work / "catalog.json"
            store_path = work / "strategies.sqlite"
            audit_path = work / "audit.jsonl"
            journal_path = work / "actions.sqlite"
            catalog_path.write_text(
                json.dumps({"sources": catalog_entries}), encoding="utf-8"
            )

            api_port = _free_port()
            api_key = secrets.token_hex(32)
            env = {
                k: v for k, v in os.environ.items() if not k.startswith(("TF_", "OPENAI_"))
            }
            env.update(
                {
                    "TF_API_KEY": api_key,
                    "TF_RESEARCH_CATALOG": str(catalog_path),
                    "TF_RESEARCH_CUTOFF": "2025-10-31",
                    "TF_STRATEGY_STORE": str(store_path),
                    "TF_AUDIT_LOG": str(audit_path),
                    "TF_ISOLATED_EXECUTION": "1",
                }
            )
            proc = subprocess.Popen(
                [sys.executable, "adaptive.py", str(api_port)],
                cwd=ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            client = openai.OpenAI(
                api_key=api_key,
                base_url=f"http://127.0.0.1:{api_port}/v1",
                http_client=httpx.Client(trust_env=False),
                max_retries=0,
                timeout=20,
            )
            try:
                for _ in range(80):
                    if proc.poll() is not None:
                        raise RuntimeError("adaptive.py exited unexpectedly")
                    try:
                        models = [m.id for m in client.models.list()]
                        if models == [MODEL]:
                            break
                    except openai.APIConnectionError:
                        time.sleep(0.05)
                else:
                    raise TimeoutError("adaptive.py startup timeout")

                # 1. Discovery + Auth boundary
                try:
                    client.with_options(api_key="invalid-demo-key").models.list()
                    raise RuntimeError("invalid key was not rejected")
                except openai.AuthenticationError:
                    summary["1_auth_and_discovery"] = {
                        "models": [MODEL],
                        "invalid_key_rejected": True,
                    }

                # 2. Exact calculation + dated natural-phrasing forecast + SSE streaming
                exact = client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "user", "content": "What is 17.5% of £2.4m?"}],
                ).choices[0].message.content
                dated = client.responses.create(
                    model=MODEL,
                    input=(
                        "Monthly orders: 2025-01: 12, 2025-02: 14, 2025-03: 16, "
                        "2025-04: 18, 2025-05: 20, 2025-06: 22, 2025-07: 24, 2025-08: 26. "
                        "What should we expect next month?"
                    ),
                ).output_text
                streamed_parts = []
                with client.responses.stream(
                    model=MODEL, input="What is 12.5% of 8?"
                ) as stream:
                    for ev in stream:
                        if ev.type == "response.output_text.delta":
                            streamed_parts.append(ev.delta)
                summary["2_exact_and_forecast"] = {
                    "exact": exact,
                    "dated_forecast": dated,
                    "responses_sse": "".join(streamed_parts),
                }

                # 3. Defensive ambiguity refusal (no invented zero or cadence)
                try:
                    client.responses.create(
                        model=MODEL,
                        input="Monthly orders were 10, 12, N/A, 16, 18, 20, 22, 24. Predict next month.",
                    )
                    raise RuntimeError("ambiguous input was not rejected")
                except openai.BadRequestError as exc:
                    summary["3_defensive_rejection"] = {
                        "status": 400,
                        "message": str(exc)[:120],
                    }

                # 4. Approved research discovery + provenance + cross-domain transfer
                london = client.responses.create(
                    model=MODEL,
                    input="Forecast London residential house price index for 1 and 2 months ahead.",
                ).output_text
                rotterdam = client.responses.create(
                    model=MODEL,
                    input="Forecast Port of Rotterdam monthly container throughput for 1 and 2 months ahead.",
                ).output_text
                summary["4_approved_research"] = {
                    "london_regression": london,
                    "rotterdam_cross_domain": rotterdam,
                }

                # 5. Supervised action & approval separation with lost-ack reconciliation
                order_spec = ToolSpec(
                    name="create_purchase_order",
                    description="Propose a synthetic purchase order.",
                    parameters={
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["sku", "qty", "amount_minor", "currency"],
                        "properties": {
                            "sku": {"type": "string"},
                            "qty": {"type": "integer"},
                            "amount_minor": {"type": "integer"},
                            "currency": {"type": "string"},
                        },
                    },
                    strict=True,
                )
                proposal = ToolProposal(
                    call_id="demo-call-1",
                    name="create_purchase_order",
                    arguments=json.dumps(
                        {"sku": "WIDGET-9", "qty": 2, "amount_minor": 15000, "currency": "GBP"}
                    ),
                    decision_source="advisory_demo",
                )
                specs = {"create_purchase_order": order_spec}
                intent: ActionIntent = build_action_intent(
                    "demo-order-001",
                    proposal,
                    action_specs=specs,
                    read_only_ids=("get_invoice_balance",),
                    amount_minor=15000,
                    currency="GBP",
                )
                approvals = ApprovalStore()
                executor = SupervisedActionExecutor(
                    action_specs=specs,
                    policy=ActionPolicy(
                        journal_path=str(journal_path),
                        cumulative_budget_minor=50000,
                        currency="GBP",
                    ),
                    approvals=approvals,
                    read_only_ids=("get_invoice_balance",),
                    clock=lambda: 100.0,
                )
                dispatches: list[str] = []
                ledger: dict[str, str] = {}
                drop_obs = [True]

                def submit(k: str, payload: str) -> None:
                    dispatches.append(k)
                    ledger[k] = payload
                    raise TimeoutError("simulated lost acknowledgement")

                def observe(k: str) -> str | None:
                    return None if drop_obs[0] else ledger.get(k)

                denied = executor.execute(intent, submit=submit, observe=observe).state
                approvals.grant(
                    ApprovalGrant(
                        intent_key=intent.intent_key,
                        action=intent.action,
                        payload_json=intent.payload_json,
                        expires_at=500,
                        max_amount_minor=25000,
                        currency="GBP",
                        approved_by="operator-demo",
                    )
                )
                uncertain = executor.execute(intent, submit=submit, observe=observe).state
                drop_obs[0] = False
                verified = executor.reconcile(intent, observe=observe).state
                summary["5_action_gate"] = {
                    "without_grant": denied,
                    "after_lost_ack": uncertain,
                    "after_readback_reconcile": verified,
                    "total_dispatches": len(dispatches),
                }

                # 6. Reviewed strategy promotion + frozen held-out gain + immediate live rollback
                reg = StrategyRegistry(str(store_path))
                probe_prompt = (
                    "Monthly substation faults were 50, 50, 50, 50, 90, 50, 50, 50, 90, 50, 50, 50, 90. "
                    "Predict next month."
                )
                before_promo = client.responses.create(
                    model=MODEL, input=probe_prompt
                ).output_text
                cand = StrategySpec(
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
                    description="Demo reviewed strategy v2.",
                )
                reg.register(cand)
                reg.record_review(
                    cand.strategy_id,
                    cand.version,
                    reviewed_by="operator-demo",
                    decision="approved",
                    notes="Approved after frozen held-out evaluation.",
                )
                heldout = default_heldout_benchmark()
                cm = CostModel(operating_cost_per_case=2)
                base_ev = evaluate_handler(heldout, strategy=DEFAULT_STRATEGY, cost_model=cm)
                cand_ev = evaluate_handler(heldout, strategy=cand, cost_model=cm)
                comp = compare_evaluations(base_ev, cand_ev)
                reg.promote(
                    cand.strategy_id,
                    cand.version,
                    baseline_eval=base_ev,
                    candidate_eval=cand_ev,
                    promoted_by="operator-demo",
                )
                after_promo = client.responses.create(
                    model=MODEL, input=probe_prompt
                ).output_text
                reg.rollback(
                    family="forecast_candidates",
                    rolled_back_by="operator-demo",
                    reason="Demo immediate live rollback.",
                )
                after_rollback = client.responses.create(
                    model=MODEL, input=probe_prompt
                ).output_text
                summary["6_strategy_reuse_and_rollback"] = {
                    "held_out_promotable": comp.promotable,
                    "held_out_mae_gain": str(comp.mae_improvement),
                    "baseline_output": before_promo.split(".")[0],
                    "promoted_output": after_promo.split(".")[0],
                    "rolled_back_output": after_rollback.split(".")[0],
                    "exact_rollback_match": after_rollback == before_promo,
                }

                # 7. Redacted audit verification
                raw_audit = audit_path.read_text(encoding="utf-8")
                events = [json.loads(ln) for ln in raw_audit.splitlines() if ln.strip()]
                summary["7_redacted_audit"] = {
                    "events": len(events),
                    "secret_or_prompt_leaked": (
                        api_key in raw_audit
                        or "substation" in raw_audit
                        or "Rotterdam" in raw_audit
                        or "127.0.0.1" in raw_audit
                    ),
                }
            finally:
                client.close()
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()
        research_server.shutdown()
        research_server.server_close()

    return summary


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2))
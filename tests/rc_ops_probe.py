"""Operational release-candidate probes against a real loopback adaptive.py server.

Covers authentication boundaries, concurrent mixed HTTP load, resource/input limits,
ungraceful SIGKILL crash recovery against persistent state, and immediate + post-restart
strategy rollback durability.
"""

from __future__ import annotations

import concurrent.futures as cf
import http.client
import json
import os
import secrets
import socket
import subprocess
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import openai

MODEL = "tokenfoundry-1"
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tf_eval import CostModel, default_heldout_benchmark, evaluate_handler
from tf_strategies import DEFAULT_STRATEGY, StrategyRegistry, StrategySpec


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _clean_env(api_key: str, extra_env: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TF_", "OPENAI_"))}
    env["TF_API_KEY"] = api_key
    if extra_env:
        env.update(extra_env)
    return env


def _spawn_server(port: int, api_key: str, extra_env: dict[str, str] | None = None) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "adaptive.py", str(port)],
        cwd=ROOT,
        env=_clean_env(api_key, extra_env),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _wait_ready(proc: subprocess.Popen, port: int, api_key: str, timeout_s: float = 8.0) -> None:
    deadline = time.monotonic() + timeout_s
    client = openai.OpenAI(
        api_key=api_key,
        base_url=f"http://127.0.0.1:{port}/v1",
        http_client=httpx.Client(trust_env=False),
        max_retries=0,
        timeout=5,
    )
    try:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                err = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
                raise RuntimeError(f"adaptive.py exited early (rc={proc.returncode}): {err}")
            try:
                models = client.models.list()
                if [m.id for m in models] == [MODEL]:
                    return
            except openai.APIConnectionError:
                time.sleep(0.05)
        raise TimeoutError("adaptive.py did not become ready in time")
    finally:
        client.close()


def _stop_proc(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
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


def _raw_request(
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> tuple[int, str]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8", errors="replace")
    finally:
        conn.close()


class ReleaseCandidateOpsProbe(unittest.TestCase):
    def test_auth_boundaries_and_startup_key_validation(self):
        # 1. Weak or non-ASCII TF_API_KEY must fail closed on startup
        for bad_key in ("short", "a" * 31, "é" * 32):
            with self.subTest(bad_key=bad_key[:10]):
                port = _free_port()
                proc = _spawn_server(port, bad_key)
                try:
                    rc = proc.wait(timeout=5)
                finally:
                    _stop_proc(proc)
                self.assertNotEqual(rc, 0)

        # 2. Live HTTP auth boundary checks across all API endpoints
        port = _free_port()
        api_key = secrets.token_hex(32)
        proc = _spawn_server(port, api_key)
        self.addCleanup(_stop_proc, proc)
        _wait_ready(proc, port, api_key)

        chat_body = json.dumps(
            {"model": MODEL, "messages": [{"role": "user", "content": "10% of 200"}]}
        ).encode("utf-8")
        resp_body = json.dumps({"model": MODEL, "input": "10% of 200"}).encode("utf-8")

        for method, path, body in (
            ("GET", "/v1/models", None),
            ("POST", "/v1/chat/completions", chat_body),
            ("POST", "/v1/responses", resp_body),
        ):
            for label, hdrs in (
                ("missing", {"Content-Type": "application/json"}),
                ("wrong_bearer", {"Authorization": "Bearer " + "x" * 64, "Content-Type": "application/json"}),
                ("basic_scheme", {"Authorization": "Basic dXNlcjpwYXNz", "Content-Type": "application/json"}),
                ("empty_bearer", {"Authorization": "Bearer ", "Content-Type": "application/json"}),
            ):
                with self.subTest(path=path, auth=label):
                    status, raw = _raw_request(port, method, path, headers=hdrs, body=body)
                    self.assertEqual(status, 401)
                    doc = json.loads(raw)
                    self.assertEqual(doc["error"]["code"], "401")
                    self.assertNotIn(api_key, raw)

        # OpenAPI discovery remains accessible for local preview
        status, schema_raw = _raw_request(port, "GET", "/openapi.json")
        self.assertEqual(status, 200)
        paths = set(json.loads(schema_raw)["paths"])
        self.assertEqual(paths, {"/v1/models", "/v1/chat/completions", "/v1/responses"})

    def test_concurrent_mixed_load_and_audit_integrity(self):
        with TemporaryDirectory() as tmp:
            audit_path = Path(tmp) / "load_audit.jsonl"
            port = _free_port()
            api_key = secrets.token_hex(32)
            proc = _spawn_server(
                port,
                api_key,
                extra_env={
                    "TF_AUDIT_LOG": str(audit_path),
                    "TF_ISOLATED_EXECUTION": "1",
                },
            )
            self.addCleanup(_stop_proc, proc)
            _wait_ready(proc, port, api_key)

            # 16 concurrent mixed tasks matching uvicorn limit_concurrency=16
            tasks: list[tuple[str, int, str]] = []
            for i in range(6):
                base = 100 + i * 10
                tasks.append(("exact", i, f"What is 25% of {base}?"))
            for i in range(4):
                step = i + 1
                tag = chr(ord("A") + i)
                series = ",".join(str(10 + k * step) for k in range(8))
                tasks.append(("forecast", i, f"Forecast batch {tag} for 1 period: {series}"))
            for i in range(3):
                tasks.append(("stream", i, f"What is 10% of {500 + i * 100}?"))
            for i in range(3):
                tasks.append(("bad_400", i, f"Forecast mystery {i} next few months: 1,2,N/A,4,5,6,7"))

            def worker(task: tuple[str, int, str]) -> tuple[str, int, bool, int]:
                kind, idx, prompt = task
                t0 = time.monotonic()
                client = openai.OpenAI(
                    api_key=api_key,
                    base_url=f"http://127.0.0.1:{port}/v1",
                    http_client=httpx.Client(trust_env=False),
                    max_retries=0,
                    timeout=30,
                )
                try:
                    if kind == "exact":
                        base = 100 + idx * 10
                        expected = str(base // 4) if base % 4 == 0 else str(base / 4)
                        out = client.responses.create(model=MODEL, input=prompt).output_text
                        ok = out == expected
                    elif kind == "forecast":
                        step = idx + 1
                        expected_val = 10 + 8 * step
                        out = client.responses.create(model=MODEL, input=prompt).output_text
                        ok = f"1 period: {expected_val}.000000" in out
                    elif kind == "stream":
                        expected = str((500 + idx * 100) // 10)
                        chunks = []
                        with client.responses.stream(model=MODEL, input=prompt) as stream:
                            for ev in stream:
                                if ev.type == "response.output_text.delta":
                                    chunks.append(ev.delta)
                        ok = "".join(chunks) == expected
                    else:
                        try:
                            client.responses.create(model=MODEL, input=prompt)
                            ok = False
                        except openai.BadRequestError:
                            ok = True
                    return kind, idx, ok, int((time.monotonic() - t0) * 1000)
                finally:
                    client.close()

            with cf.ThreadPoolExecutor(max_workers=12) as pool:
                results = list(pool.map(worker, tasks))

            self.assertEqual(len(results), 16)
            failures = [r for r in results if not r[2]]
            self.assertEqual(failures, [], f"Concurrent load failures: {failures}")

            # Verify JSONL audit file integrity and redaction under concurrent writes
            raw_audit = audit_path.read_text(encoding="utf-8")
            lines = [ln for ln in raw_audit.splitlines() if ln.strip()]
            self.assertEqual(len(lines), 16)
            parsed_events = [json.loads(ln) for ln in lines]
            self.assertEqual(sum(1 for e in parsed_events if e["outcome"] == "answered"), 13)
            self.assertEqual(sum(1 for e in parsed_events if e["outcome"] == "clarify"), 3)
            self.assertNotIn(api_key, raw_audit)
            self.assertNotIn("mystery", raw_audit)
            self.assertNotIn("batch", raw_audit)

    def test_input_and_resource_bounds(self):
        port = _free_port()
        api_key = secrets.token_hex(32)
        proc = _spawn_server(port, api_key, extra_env={"TF_ISOLATED_EXECUTION": "1"})
        self.addCleanup(_stop_proc, proc)
        _wait_ready(proc, port, api_key)

        client = openai.OpenAI(
            api_key=api_key,
            base_url=f"http://127.0.0.1:{port}/v1",
            http_client=httpx.Client(trust_env=False),
            max_retries=0,
            timeout=15,
        )
        self.addCleanup(client.close)

        # Oversize single prompt (>4096 chars) -> HTTP 400
        with self.assertRaises(openai.BadRequestError):
            client.responses.create(model=MODEL, input="10% of 100 " + ("x" * 4100))

        # Excessive turn count (>32 turns) -> HTTP 400
        too_many_msgs = [{"role": "user", "content": f"turn {i}"} for i in range(33)]
        with self.assertRaises(openai.BadRequestError):
            client.chat.completions.create(model=MODEL, messages=too_many_msgs)

        # Oversize raw HTTP body (>128 KiB, both Content-Length and chunked) -> HTTP 413 OpenAI envelope
        huge_body = json.dumps({"model": MODEL, "input": "x" * 140_000}).encode("utf-8")
        st_cl, raw_cl = _raw_request(
            port,
            "POST",
            "/v1/responses",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            body=huge_body,
        )
        self.assertEqual(st_cl, 413)
        self.assertEqual(json.loads(raw_cl)["error"]["code"], "413")

        # Chunked transfer without Content-Length must also fail closed with 413
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.putrequest("POST", "/v1/responses")
            conn.putheader("Authorization", f"Bearer {api_key}")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Transfer-Encoding", "chunked")
            conn.endheaders()
            chunk = b"a" * 32768
            for _ in range(5):
                try:
                    conn.send(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                except OSError:
                    break
            try:
                conn.send(b"0\r\n\r\n")
            except OSError:
                pass
            resp = conn.getresponse()
            raw_chunked = resp.read().decode("utf-8", errors="replace")
            self.assertEqual(resp.status, 413)
            self.assertEqual(json.loads(raw_chunked)["error"]["code"], "413")
        finally:
            conn.close()

        # Server remains healthy immediately after rejecting oversized payloads
        self.assertEqual(
            client.responses.create(model=MODEL, input="What is 10% of 200?").output_text,
            "20",
        )

        # Invalid TF_ISOLATED_EXECUTION value fails closed with HTTP 503
        bad_port = _free_port()
        bad_proc = _spawn_server(
            bad_port, api_key, extra_env={"TF_ISOLATED_EXECUTION": "invalid"}
        )
        self.addCleanup(_stop_proc, bad_proc)
        _wait_ready(bad_proc, bad_port, api_key)
        bad_client = openai.OpenAI(
            api_key=api_key,
            base_url=f"http://127.0.0.1:{bad_port}/v1",
            http_client=httpx.Client(trust_env=False),
            max_retries=0,
            timeout=15,
        )
        self.addCleanup(bad_client.close)
        with self.assertRaises(openai.InternalServerError):
            bad_client.responses.create(model=MODEL, input="What is 10% of 200?")

    def test_sigkill_crash_recovery_and_rollback_persistence(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store_path = root / "rc_strategies.sqlite"
            audit_path = root / "rc_recovery_audit.jsonl"
            reg = StrategyRegistry(str(store_path))

            api_key = secrets.token_hex(32)
            extra_env = {
                "TF_STRATEGY_STORE": str(store_path),
                "TF_AUDIT_LOG": str(audit_path),
                "TF_ISOLATED_EXECUTION": "1",
            }
            prompt = (
                "Monthly substation faults were 50, 50, 50, 50, 90, 50, 50, 50, 90, 50, 50, 50, 90. "
                "Predict next month."
            )

            # Boot #1: baseline
            port1 = _free_port()
            proc1 = _spawn_server(port1, api_key, extra_env=extra_env)
            restarts = 0
            try:
                _wait_ready(proc1, port1, api_key)
                c1 = openai.OpenAI(
                    api_key=api_key,
                    base_url=f"http://127.0.0.1:{port1}/v1",
                    http_client=httpx.Client(trust_env=False),
                    max_retries=0,
                    timeout=15,
                )
                try:
                    out_base = c1.responses.create(model=MODEL, input=prompt).output_text
                    self.assertIn("1 month: 90.000000", out_base)
                    self.assertIn("Selected persistence", out_base)

                    # Register, human-review, and promote v2 after matched held-out evaluation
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
                        description="RC candidate with damped trend, moving average and median.",
                    )
                    reg.register(cand)
                    reg.record_review(
                        cand.strategy_id,
                        cand.version,
                        reviewed_by="operator-dk",
                        decision="approved",
                        notes="Approved after independent math and held-out review.",
                    )
                    heldout = default_heldout_benchmark()
                    cm = CostModel(operating_cost_per_case=2)
                    reg.promote(
                        cand.strategy_id,
                        cand.version,
                        baseline_eval=evaluate_handler(heldout, strategy=DEFAULT_STRATEGY, cost_model=cm),
                        candidate_eval=evaluate_handler(heldout, strategy=cand, cost_model=cm),
                        promoted_by="operator-dk",
                    )

                    out_v2 = c1.responses.create(model=MODEL, input=prompt).output_text
                    self.assertIn("1 month: 50.000000", out_v2)
                    self.assertIn("Selected median last 3", out_v2)
                finally:
                    c1.close()

                # Simulate sudden ungraceful process crash (SIGKILL)
                proc1.kill()
                kill_rc = proc1.wait(timeout=5)
                self.assertNotEqual(kill_rc, 0)
            finally:
                _stop_proc(proc1)

            # Boot #2 (Restart #1): recover against identical SQLite store & audit log
            restarts += 1
            port2 = _free_port()
            proc2 = _spawn_server(port2, api_key, extra_env=extra_env)
            self.addCleanup(_stop_proc, proc2)
            _wait_ready(proc2, port2, api_key)

            c2 = openai.OpenAI(
                api_key=api_key,
                base_url=f"http://127.0.0.1:{port2}/v1",
                http_client=httpx.Client(trust_env=False),
                max_retries=0,
                timeout=15,
            )
            try:
                # Promoted strategy survives ungraceful crash
                out_recovered = c2.responses.create(model=MODEL, input=prompt).output_text
                self.assertEqual(out_recovered, out_v2)

                # Immediate live rollback without restart
                reg.rollback(
                    family="forecast_candidates",
                    rolled_back_by="operator-dk",
                    reason="Verify immediate rollback and durability across restart.",
                )
                out_rb_live = c2.responses.create(model=MODEL, input=prompt).output_text
                self.assertEqual(out_rb_live, out_base)
            finally:
                c2.close()
                _stop_proc(proc2)

            # Boot #3 (Restart #2): verify rolled-back baseline persists across clean restart
            restarts += 1
            port3 = _free_port()
            proc3 = _spawn_server(port3, api_key, extra_env=extra_env)
            self.addCleanup(_stop_proc, proc3)
            _wait_ready(proc3, port3, api_key)
            c3 = openai.OpenAI(
                api_key=api_key,
                base_url=f"http://127.0.0.1:{port3}/v1",
                http_client=httpx.Client(trust_env=False),
                max_retries=0,
                timeout=15,
            )
            try:
                out_rb_after_restart = c3.responses.create(model=MODEL, input=prompt).output_text
                self.assertEqual(out_rb_after_restart, out_base)
            finally:
                c3.close()

            self.assertEqual(restarts, 2)
            events = [
                json.loads(ln)
                for ln in audit_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(
                [e.get("strategy_ref") for e in events],
                [
                    "forecast_baseline@1.0.0",
                    "forecast_adaptive@2.0.0",
                    "forecast_adaptive@2.0.0",
                    "forecast_baseline@1.0.0",
                    "forecast_baseline@1.0.0",
                ],
            )


if __name__ == "__main__":
    unittest.main()

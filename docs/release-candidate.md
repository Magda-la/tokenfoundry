# TokenFoundry Core — Adaptive Endpoint Developer Alpha

Developer alpha for `tokenfoundry-1` delivering [ROADMAP.md](../ROADMAP.md) items 1 to 9 on an unmodified OpenAI Python SDK surface. **Not authorised for production deployment, external network exposure, live customer accounts or financial settlement.** Core is licensed under [Apache 2.0](../LICENSE).

## Supported surface

- **Single OpenAI-compatible model (`tokenfoundry-1`):** `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/responses`, local `/openapi.json` and `/docs` on loopback `127.0.0.1` only. All `/v1/*` routes enforce timing-safe Bearer authentication (`TF_API_KEY`, ASCII, minimum 32 characters) and a 128 KiB ASGI request-body cap (`HTTP 413` on both oversized `Content-Length` and chunked bodies).
- **Deterministic calculation and validated planning (`tf_planner.py`):** exact `Decimal` percentage expressions, explicit natural phrasing across daily/weekly/monthly/quarterly/annual cadences, consecutive dated ISO series validation, defensive HTTP 400 refusal on missing/ambiguous/conflicting inputs, and bounded 1-call local model planning verified verbatim against the prompt.
- **Hybrid local routing and SDK compatibility (`tf_router.py`, `adaptive.py`):** stateless multi-turn conversations (up to 32 turns, 16,384 chars), buffered SSE streaming (`stream=true`, `responses.stream()`), strict local JSON Schema validation (`response_format`, `text.format`, `responses.parse()`), and constrained local tool selection via `tf_actions.decide` returning strictly advisory proposals with zero implicit dispatch and zero cloud fallback.
- **Host-bound approved research (`tf_research.py`):** explicit loopback or allowlisted HTTPS catalog (`TF_RESEARCH_CATALOG`), optional cutoff date (`TF_RESEARCH_CUTOFF`), deterministic or strict JSON-array local-model source selection (rejecting prose substrings, duplicates and distractor dumps before transport), provenance/date/cutoff/unit/completeness checks, SHA-256 evidence digests, and exact rolling-origin forecasting without sector modules.
- **Isolated execution and supervised action separation (`tf_sandbox.py`, `tf_action_gate.py`):** default-on `-I -B` isolated Python workers (`TF_ISOLATED_EXECUTION=1`) with empty environment, disposable `0700` scratch directory, POSIX rlimits, wall-time `SIGKILL`, output byte caps, memory watchdog and `sys.addaudithook` lockdown blocking network egress, host file I/O, subprocesses and `ctypes`. Write actions stay strictly outside the endpoint and require host `ApprovalGrant`, expiry, stop control, cumulative SQLite spend caps, single-dispatch reservation and independent readback reconciliation (`tf_actions.run`).
- **Reviewed strategy reuse, immediate rollback and frozen unseen evaluation (`tf_strategies.py`, `tf_eval.py`):** durable SQLite `TF_STRATEGY_STORE` storing immutable versioned Core method descriptors only (no customer data, prompts or arbitrary code), non-model human review gating, frozen held-out gain gating (blocking replay-only promotion and any passing-case regression), immediate live rollback persisted across restarts (strictly restricted to the built-in baseline or previously active superseded versions; unreviewed, rejected or unpromoted targets are blocked), and exact `Fraction` cost-per-verified-outcome accounting separating callback attempts from provider completions.
- **Redacted operator audit (`TF_AUDIT_LOG`):** JSONL records storing SHA-256 transcript digests, routing source, horizons, model callback counts, strategy version and sanitized outcomes with zero raw prompts, model-echoed tokens, secrets, URLs or backend exception traces.

## Residual risks and boundaries

- **Local evaluation only:** `adaptive.py` binds `127.0.0.1` with `limit_concurrency=16` and has no TLS termination, rate limiter, multi-tenant identity broker or external ingress hardening. Do not bind to public interfaces.
- **Single-host SQLite journal scope:** `tf_actions.py`, `tf_action_gate.py` and `tf_strategies.py` enforce local replay protection and budget limits on one host. Distributed multi-host exactly-once delivery still requires target-system idempotency keys and independent spend limits at commit.
- **Rust gateway output cap (`max_tokens: 256`):** `src/gateway.rs` caps direct local inference replies at 256 completion tokens and rejects any `finish_reason != "stop"`. Long narrative answers are intentionally out of scope.
- **Keyword trigger on analytical verbs when `TF_RESEARCH_CATALOG` is set:** prompts containing forecast verbs (such as `"forecast"` or `"predict"`) route to the analytical/research planner and require explicit integer horizons even if phrased as a conceptual question about forecasting.
- **Buffered SSE rather than live token streaming:** `stream=true` validates complete output server-side before emitting OpenAI-compatible SSE frames so unvalidated model output never reaches the client.
- **Local model evaluation scope:** synthetic benchmarks and first-pass MiniCPM5 live runs verify gateway transport, metering, source selection and validation contracts; they do not establish general accuracy on unseen customer production data. Separate blind customer evaluation, dependency/history review and licensing remain required before any external release.
- **Dual interpreter split during preview:** Core stdlib unit tests, marketplace CLI and Rust engine require zero Python dependencies (verified on Python 3.12+ and 3.9+); the optional FastAPI/OpenAI SDK HTTP adapter (`adaptive.py`, `tests/sdk_probe.py`, `tests/rc_ops_probe.py`, `demo_rc.py`) requires `fastapi`, `pydantic`, `uvicorn`, `openai` and `httpx` in a dedicated virtual environment.

## Clean install verification

From a fresh clone of the candidate ref (never overwriting an existing checkout):

```sh
git clone --branch main https://github.com/Magda-la/tokenfoundry.git tf-core-rc
cd tf-core-rc
cargo fetch --locked
cargo test --locked --offline
python3.12 -B -m unittest discover -s tests -q
cargo build --release --locked --offline
./target/release/tokenfoundry-core < example.txt
python3.12 -B -m marketplace invoice
```

Expected receipts from `example.txt`:

```text
v1 invoice-A pass 1000 200 2
v1 invoice-B pass 500 100 1
```

To exercise the optional OpenAI SDK HTTP adapter in a fresh virtual environment:

```sh
python3 -m venv .venv && . .venv/bin/activate
python -m pip install fastapi==0.116.2 pydantic==2.11.9 uvicorn==0.35.0 openai==1.107.3 httpx==0.28.1
python -B tests/sdk_probe.py -v
python -B tests/rc_ops_probe.py -v
python -B -m tf_eval
python -B demo_rc.py
```

Remove the verification clone afterwards with `rm -rf tf-core-rc`.

## Reproducible local demo

Run the self-contained loopback demo (no external network, no customer records, no secrets printed):

```sh
python3 -B demo_rc.py
```

`demo_rc.py` starts an isolated loopback `adaptive.py` process, a local synthetic research catalog server and an ephemeral SQLite strategy registry, then verifies: (1) SDK discovery and Bearer auth rejection, (2) exact calculation, dated natural-phrasing forecast and Responses SSE streaming, (3) defensive HTTP 400 refusal on missing evidence, (4) approved research provenance forecasts on London residential HPI (regression) and Port of Rotterdam container throughput (unrelated domain), (5) host-bound supervised action approval and lost-acknowledgement reconciliation with one dispatch, (6) reviewed strategy promotion gated on frozen held-out gain followed by immediate live rollback, and (7) redacted JSONL audit verification.

## Verification evidence summary

| Gate | Scope and command | Observed result |
| :--- | :--- | :--- |
| Core unit tests (zero-dep) | `python3.12 -B -m unittest discover -s tests -q` | 74 passed, 1 skipped (optional Playwright browser fixture) |
| Core Rust gateway & pool | `cargo test --locked --offline && cargo build --locked --offline && python3.12 -B tests/pool.py` | 10/10 Rust tests + concurrent pool isolation passed |
| OpenAI SDK contract | `python3 -B tests/sdk_probe.py -v` (`openai==1.107.3`) | 6/6 loopback suites passed (Chat, Responses, SSE, tools, schema, research, isolation, action gate, strategy promotion & rollback) |
| Auth, load, limits, crash recovery, rollback | `python3 -B tests/rc_ops_probe.py -v` | 4/4 passed (startup/runtime 401 checks, 16-request concurrent mixed load, input/resource/HTTP-413 body bounds, `SIGKILL` recovery + immediate & post-restart rollback) |
| Frozen unseen evaluation | `python3 -B -m tf_eval` | Held-out verified 6/9 (+ 2 clarify, 1 abstain accounted in review cost), cost/verified `13/2`, MAE improvement `22.972084`, 0 lost cases, `promotable: True` |
| Live Spark 1 MiniCPM5 via Core | Core Rust `infer` & `pool` -> loopback SSH relay -> `MiniCPM5-15B-A2.5B` (preflight `>= 55 GiB` avail, `minicpm5` stopped cleanly to `inactive` afterwards) | Verified per candidate SHA on Core #30: direct Chat/SSE, 1-call local planner (regression + unseen phrasing), unaided 7-source research selection with 3 distractors (London regression, Rotterdam, North Sea, unseen Zurich, Tokyo 0-fetch abstention), strict JSON Schema, constrained tool routing, alternating-width Rust `pool` (widths 1 and 4), checked token sums and 0 audit leaks |
| Optional downstream integration | Separate private acceptance suite, not required to run Core | Not reproduced by the standalone demo |
| Reproducible local demo | `python3 -B demo_rc.py` | All 7 stages passed with clean ephemeral teardown |
# Local OpenAI-compatible subset

See also [Release Candidate Summary, Residual Risks and Demo](release-candidate.md) (`python3 -B demo_rc.py`, `python3 -B tests/rc_ops_probe.py -v`).

Trusted loopback development only. No hosted service, customer access, live actions or automatic cloud fallback. Outbound research requires explicit host configuration. Use a fresh Python environment (3.11 recommended):

```sh
python -m pip install fastapi==0.116.2 pydantic==2.11.9 uvicorn==0.35.0 openai==1.107.3 httpx==0.28.1
python tests/sdk_probe.py
export TF_API_KEY=$(python -c 'import secrets; print(secrets.token_hex(32))')
python adaptive.py 18495
```

Stop with Ctrl-C and unset TF_API_KEY. Share that ephemeral key securely with the local client. Swagger `/docs`, schema `/openapi.json` (unauthenticated local discovery). API calls require Bearer auth.

```python
import os
from openai import OpenAI
c = OpenAI(base_url='http://127.0.0.1:18495/v1', api_key=os.environ['TF_API_KEY'])
print(c.models.list().data)
print(c.chat.completions.create(model='tokenfoundry-1', messages=[{'role':'user','content':'What is 17.5% of £2.4m?'}]).choices[0].message.content)
print(c.responses.create(model='tokenfoundry-1',input='Forecast sales for 1, 5 and 10 periods: 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16').output_text)
```

Supports single-turn and stateless multi-turn conversations (up to 32 turns, 16,384 total characters) on both `/v1/chat/completions` and `/v1/responses`, buffered SSE streaming (`stream=true`, including `responses.stream()`) of completed validated output rather than live token generation, function tool declarations (`tools`, `tool_choice`), strict local JSON Schema validation (`response_format` / `text.format` / `responses.parse()`), and optional host-bound approved research forecasting (`TF_RESEARCH_CATALOG`, `TF_RESEARCH_CUTOFF`). Unsupported fields (`store=true`, `previous_response_id`, `parallel_tool_calls=true`, `temperature`, undeclared tools, remote `$ref`/`$id` schemas) return 400. Server-side validation failures on model outputs, uncertain required tool decisions, invalid research source selections or failed source evidence checks return 422. Optional local backends use operator-set `TF_BINARY` (absolute path), `TF_PORT`, `TF_MODEL`, separate `TF_KEY`, optional `TF_CLASSIFIER` (absolute path, run with an empty environment), and optional `TF_RESEARCH_CATALOG` (absolute path to an operator-owned JSON manifest binding loopback HTTP or allowlisted HTTPS sources; never model-controlled URLs); unavailable local inference or approved research sources return 503 with zero remote fallback. Optional `TF_AUDIT_LOG` records redacted JSONL outcomes (SHA-256 transcript digest and routing metadata only; no raw prompts, tool arguments, tool outputs, URLs or secrets). Without `TF_RESEARCH_CATALOG`, unsupplied research prompts fail closed with HTTP 400. Do not expose this preview to untrusted networks.

## Approved research discovery and reproducible forecasts

When an operator configures `TF_RESEARCH_CATALOG` (and optionally `TF_RESEARCH_CUTOFF` as an ISO `YYYY-MM-DD` date), analytical forecast requests without an inline series route through `tf_research.py`:

- **Host-bound allowlist, no prepared pack:** only operator-registered sources in the catalog directory can be discovered (`id`, `title`, `description`, `publisher`, `cadence`, `unit`, `tags`). URLs, transport bindings and credentials stay in the host, never in prompts or model output. No HTTP redirects, max 1 MiB response, strict duplicate-key and non-finite JSON rejection.
- **Strict source selection:** deterministic local catalog matching requires a single unambiguous match (clarifying on competing matches and returning HTTP 400 on unmatched topics, missing/vague horizons, cadence mismatches or prompt currency conflicts before fetching). When `TF_BINARY` is configured, the local model returns a strict JSON array of unique exact allowlisted IDs; prose substrings, duplicate IDs, non-allowlisted IDs or multi-source distractor dumps fail closed with HTTP 422 before any fetch.
- **Evidence integrity and provenance checks:** every fetched snapshot is checked against the catalog for exact `source_id`, `publisher`, optional pinned `version`, valid ISO `published_at`, `evidence_cutoff` (rejecting both post-cutoff publication dates and post-cutoff observation periods), cadence consistency, uniform unit consistency across payload and rows, `total` completeness, zero `missing_periods`/`gaps`, `final`/`verified` row status, finite `Decimal` values, and consecutive chronological periods via `validate_consecutive_periods`.
- **Reproducible deterministic calculation:** validated observations pass directly into `tf_planner.execute_plan` (rolling-origin `persistence` vs `linear trend` in exact `Decimal` arithmetic) and append a provenance citation with `source_id`, publisher, version, publication date, unit, optional cutoff, discovery mode and canonical SHA-256 evidence digest.

## Hybrid local decision routing and advisory tools

Requests flow through `tf_router.py` before reaching any model:

- **Exact calculation and deterministic planning first:** when `tool_choice` is `"auto"` or `"none"`, deterministic percentages and validated forecasts execute with zero model calls.
- **Constrained local decision routing:** tool selection delegates to `tf_actions.decide` over a closed server-owned allowlist (declared tool names plus `"direct_answer"` / `"abstain"`). Ties, confidence below `0.8`, invalid JSON, duplicate keys, booleans, non-finite numbers or out-of-scope labels abstain cleanly instead of guessing.
- **No implicit dispatch or remote fallback:** tool calls returned to the SDK are strictly advisory proposals validated server-side against the declared JSON Schema. The server never executes tools, calls external URLs, or falls back to remote models; the caller executes approved tools and sends `tool` / `function_call_output` turns back on the next request.

## Execution isolation and supervised action separation

- **Isolated worker execution (`tf_sandbox.py`):** `adaptive.py` executes validated analytical plans (inline percentages, inline forecasts and approved research forecasts) inside isolated `-I -B` Python workers by default (`TF_ISOLATED_EXECUTION=1`, set `0` only for local in-process comparison). Workers run in a disposable `0700` scratch directory with an empty environment (zero host API keys), POSIX resource limits (`RLIMIT_CPU`, `RLIMIT_FSIZE`, `RLIMIT_NOFILE`, `RLIMIT_CORE=0`, plus `RLIMIT_AS` on Linux), process-group timeout termination, output byte caps, memory watchdog + `tracemalloc` limits, and `sys.addaudithook` lockdown blocking network egress, host filesystem reads/writes, subprocess spawning and `ctypes`. Local `TF_CLASSIFIER` binaries run through `run_bounded_subprocess` with the same clean environment, scratch cwd, rlimits, process-group timeout kill and output byte caps without multi-threaded `preexec_fn`.
- **Host-bound action and approval separation (`tf_action_gate.py`):** `tokenfoundry-1` never grants approval, spends funds or executes writes. Separate host code binds an advisory `ToolProposal` to a host-assigned `ActionIntent` (`build_action_intent`), enforces read-only separation (`read_only_ids` cannot escalate into writes), requires an explicit human/operator `ApprovalGrant` matching the exact canonical payload, expiry timestamp, spending cap, currency, global stop control (`stop_file` / `enabled`) and durable cumulative SQLite budget before delegating single-dispatch reservation and independent readback reconciliation to `tf_actions.run`. Uncertain dispatches hold their budget reservation and reconcile via `reconcile()` with zero blind resubmission.

## Reviewed strategy reuse and frozen unseen evaluation

- **Versioned strategy registry (`tf_strategies.py`):** optional `TF_STRATEGY_STORE` (absolute path to a durable SQLite registry; relative or corrupt paths fail closed with HTTP 503) resolves the active reviewed forecast candidate pool per request (`forecast_baseline@1.0.0` by default: `persistence` + `linear_trend`). Registered versions are immutable, store only approved Core method IDs (`persistence`, `linear_trend`, `damped_trend`, `drift`, `moving_average_3`, `median_last_3`) and bounded scalar parameters (`damping`, `min_train_origins`), and reject customer inputs, raw prompts, series or arbitrary code.
- **Review, held-out gain gate and immediate rollback:** promotion requires an explicit non-model human approval (`record_review`) AND a matched `held_out` evaluation comparison (`compare_evaluations`) showing zero passing-case regressions, zero unsafe errors and strict held-out gain (replay or development splits are always blocked). `rollback()` atomically reverts the active strategy on the very next request without restart and records an immutable audit event.
- **Frozen unseen evaluation and cost accounting (`tf_eval.py`):** `python3 -m tf_eval` scores strictly disjoint replay vs held-out benchmarks (`assert_disjoint_splits`, canonical `manifest_sha256`), tracks callback attempts separately from confirmed provider completions, validates token sums, blocks cost claims whenever usage is unknown, and computes exact integer/`Fraction` `cost_per_verified_outcome` across inference, review and operating costs without counting referrals/abstentions as verified answers.

## Validated planning and defensive evidence handling

Requests pass through `tf_planner.py` before any model call or calculation:

- **Deterministic exact calculations:** percentage expressions (`17.5% of £2.4m`, `12.5% of 8`) run in exact `Decimal` arithmetic with zero model calls.
- **Explicit natural phrasing and structured series:** supports `Forecast|Predict <label> for <horizons> periods: <series>` as well as explicit natural phrasing across daily, weekly, monthly, quarterly and annual series with one to three distinct integer horizons (1 to 12) and optional uniform currency symbols (`£`, `$`, `€`).
- **Consecutive dated series:** accepts chronological ISO period pairs (`YYYY-MM-DD`, `YYYY-Www`, `YYYY-MM`, `YYYY-Q[1-4]`, `YYYY`), validates exact calendar continuity (including leap days and ISO week rollovers), checks target cadence consistency and reports the resolved target period label.
- **Defensive evidence checks:** refuses (HTTP 400) ambiguous or incomplete inputs instead of inventing data — including missing/placeholder tokens (`N/A`, `null`, `?`, empty comma slots), thousands separators (`1,200, 1,300`), mixed currencies or scale units, competing multiple series in one prompt, dated gaps/duplicates/out-of-order entries, unstated or mismatched cadences, vague horizons (`next few months`), and unsupplied research prompts.
- **Bounded one-call local planner:** when `TF_BINARY` is configured and an analytical prompt with numbers uses an unconventional layout not handled deterministically, Core invokes the local model at most once for a strict JSON plan (`intent`, `label`, `cadence`, `horizons`, `observations`, optional `period_labels`/`unit_prefix`) and independently verifies schema, bounds, explicit cadence/horizon grounding and verbatim chronological observation match against the user prompt. Hallucinated, altered, dropped or reordered inputs fail closed with HTTP 400.

Each horizon needs at least six more observations than the horizon, up to 240. Fit a trend and last-value baseline on successive prefixes starting at four observations; compare absolute errors at the requested horizon. Ties retain the baseline. Refit on all observations. Selection scores are not independent test accuracy. No causal, interval, seasonal or policy claims.
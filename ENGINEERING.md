# Core engineering notes

[Start with the current SDK demo](README.md) · [Current roadmap](ROADMAP.md)

Earlier evaluation records, CLI recipes and integration contracts. Historical milestones below are not current release claims.

## The call we stopped making

> How much rent was forgone between tenancies for two properties since 1 January 2024?

One property had two gaps totalling **18 days**. The other had conflicting rates. A conversational agent kept asking the service to reconsider the conflict. TokenFoundry returned **£991.23** for the first property and **review required** for the second. No invented zero. No misleading portfolio total. No further inference.

| Same question, same local model | Model calls | Total tokens | Elapsed | Outcome |
|:---|---:|---:|---:|:---|
| Guided tool loop | 5 | 7,611 | 17.94 s | Stopped after repeating a refused request |
| **TokenFoundry** | **1** | **294** | **1.78 s** | Checked estimate and correct referral |

On a second pair with different dates, rents and the review case first, one call used 293 tokens in 1.42 s. The check returned 21 days and £1,364.25 for the eligible property.

**Scope:** synthetic integration tests on NVIDIA DGX Spark with MiniCPM5-15B-A2.5B BF16 and a separate commercial property module. Times exclude model start-up. The first plan used 250 input and 44 output tokens. No cloud inference in these worker runs. The loop failed, so this is a failure analysis, not a like-for-like cost saving or a general speed guarantee.

## Business question trials

**The most useful result came after a perfect score.** Version 9 matched all 20 reference outcomes twice. We froze the code and gave it 20 unfamiliar questions. It matched 10. The difference showed us what the first test could not: the system could repeat known work more reliably than it could handle new work.

These are internal tests of an experimental business application using Core’s local gateway, not scores for Core alone. Unlike the one-call example above, this application can make several model calls per question.

| Checkpoint | Reference matches | What changed |
|:---|---:|:---|
| Baseline · set A | 10/20 | Eight supported answers and two justified refusals. Nine questions had no usable response; one answer was wrong. |
| v9 · set A | 20/20 twice | Two complete runs of the same version on familiar questions. |
| v9 · set B, first exposure | **10/20** | Same code, new questions and records. This is the first-pass result for B. |
| v12 · set B, after revision | 19/20 | One answer treated an explicit policy exception as missing information. |
| v13 · sets A and B, after revision | **40/40** | Both sets now served as regression tests. No unseen score for v13 yet. |

**Why we score outcomes, not responses.** On set A, v1 returned 9 drafts, v2 returned 19 and v3 dropped to 14. In one early trial, the application combined two production lines when the question asked whether either line breached its own limit. The arithmetic was sound, but it answered the wrong question. By v12, the application returned all 20 drafts on set B and still missed one decision.

Across **13 development versions**, we logged **17 complete batches** of 20 questions, including repeat runs. That is 340 executions of **40 distinct questions**, not 340 independent examples. The initial baseline is separate. The final two batches used **55 local model calls and 8,513 recorded tokens**. These counts cover those batches only, not development, grading or a comparison with another provider.

### How we scored the trials

- **Inputs.** Synthetic business records covered finance, procurement, operations and policy decisions. Some questions deliberately lacked enough evidence. No customer database was connected.
- **Execution.** MiniCPM5-15B-A2.5B ran locally on NVIDIA DGX Spark through Core, with up to four questions in flight. Workers received no answer key or mid-run coaching. We revised the software between runs, not the model weights.
- **Scoring.** We compared the conclusion and supporting evidence with a reference prepared before each set ran. A justified refusal counted only when the evidence was insufficient. Wrong, contradictory and missing answers stayed in the denominator.
- **Limits.** The same team prepared and assessed the cases. Once we examined a failure, that set became development material. We retained the first-pass score rather than replacing it with a later run. These are internal results, not an independent audit or a production accuracy estimate.

The [offline checks](#quick-start) below exercise Core’s contracts. They do not reproduce the private application trials. We publish aggregate results without the underlying records, prompts or business logic.

## How we got here

| Milestone | Question we tested | Evidence in Core |
|:---|:---|:---|
| 01 · Offline prototype | Can we check a result before connecting a model and still count a failed attempt? | [Replay tests](tests/cli.rs) |
| 02 · Local inference | Can we identify the serving model and reject incomplete usage reports? | Gateway · Metering |
| 03 · Concurrent work | Can we keep results in order and isolate failed requests? | Worker pool |
| 04 · Read-only integration | Can a connector stay within authorised records and detect incomplete reads? | [Connector tests](tests/test_reader.py) |
| 05 · One-call planning | Can a local agent complete a batch without retrying a decision that needs review? | Runner · [Worked example](#the-call-we-stopped-making) |
| 06 · Capability registration | Can the host reject ambiguous operations before use? | [Registry tests](tests/test_registry.py) |
| 07 · Broader evaluation | Does success on familiar tasks carry over to new ones? | [Application trials](#business-question-trials) |

## Spend inference on intent

```mermaid
flowchart LR
    Q[Question + operation directory] --> M[Local model: one plan]
    M --> G{Entire batch authorised?}
    G -->|No| S[Stop before reading records]
    G -->|Yes| R[1 to 8 independent reads]
    R --> V{Host checks evidence}
    V -->|Pass| A[Checked result]
    V -->|Conflict| H[Review without retry]
```

Use this when you know how to verify the answer but want people to ask in ordinary language. If the inputs are already structured, skip the model. If the next action depends on the last result, use a different workflow.

## Quick start

With Python 3.12+, exercise the [planner contract](tests/test_local.py) and connector offline. The tests use controlled responses, not a live model.

```sh
python3 -B -m unittest discover -s tests -v
```

With stable Rust 1.88+ and Cargo, replay a failed attempt followed by a correction. This separate demo needs no GPU, API key or commercial module.

![Candidate log, arithmetic check, cost receipt](docs/assets/architecture.svg)

```sh
cargo fetch --locked
cargo test --locked --offline
cargo run --quiet --locked --offline < example.txt
```

```text
v1 invoice-A pass 1000 200 2
v1 invoice-B pass 500 100 1
```

### Why the first receipt costs 200

The [sample](example.txt) records a total of 5,000 and a payment of 800. The first attempt returns the original total. The second correctly returns 4,200. Both costs, 75 and 125, travel with the result. Cost units are independent of invoice units.

![Validate, accumulate, compare and decide](docs/assets/gates.svg)

| Condition | Response |
|---|---|
| Exact balance | `pass` including earlier attempt costs |
| No correct attempt | `review`, never an invented answer |
| Duplicate, malformed, over budget or trailing attempt after success | Exit 2, no receipts for the batch |

## Connect a local model

With a trusted server listening, replace `8080` and `sample` with its port and exact model ID. Read the [gateway contract](okf/gateway.md) before setting credentials.

```sh
printf 'Say blue' | cargo run -q --locked --offline -- infer 8080 sample
```

The Rust gateway returns the answer, served model, prompt, completion and total token counts, and elapsed milliseconds. Missing or inconsistent usage blocks the answer. A valid response does not establish accuracy.

### Local pool


`printf '%s' '["Reply A","Reply B"]' | cargo run -q -- pool 8080 local 4`

Use a trusted [loopback gateway](okf/gateway.md). Supply 1 to 64 nonblank prompts within 1 MiB. Concurrency is the minimum of requested width (1 to 4), available CPUs, jobs and TF_SLOTS (default 4). Ordered index, worker and attempt accompany each result. **Null means unknown usage, not zero cost.** No retry or fallback. Run `cargo build && python3 tests/pool.py` for isolation checks.

## Marketplace

**65 read-only tools across 36 applications.** Check an invoice balance, look up a support ticket, inspect a pull request or check a calendar event. Search locally without credentials. The host decides which records can be read.

[Browse the directory](marketplace/DIRECTORY.md) · [Connect an account](marketplace/README.md) · [Offline browser](marketplace/index.html) (open locally)

| Collection | Tools | Examples |
|---|---:|---|
| Microsoft 365 | 11 | Outlook, Teams, OneDrive, SharePoint, Planner |
| Google Workspace | 8 | Gmail, Calendar, Sheets, Docs, Drive |
| Projects and collaboration | 13 | Slack, Jira, Notion, Asana, Trello |
| Customers and commerce | 13 | EspoCRM, HubSpot, Zendesk, Stripe, Airtable |
| Finance and retail | 6 | QuickBooks Online, Square, PayPal |
| Development | 14 | GitHub, GitLab, Docker Hub, npm, PyPI |

```sh
python3 -m marketplace invoice
python3 -m marketplace outlook_message --json
python3 -m marketplace --public-demo github_repo
```

The last command makes a live public GET. All tools have offline tests. Eleven public examples have also been checked against live APIs. Private integrations need host credentials and account-specific verification. No write actions or third-party installers.

### Find a tool from a question

```sh
python3 -B -m marketplace.suggest "How much is due on the Stripe invoice?" --allow stripe_invoice quickbooks_invoice
```

The host supplies the eligible tools. Local search returns `stripe_invoice` here, but asks for clarification if you omit the provider. It makes no model or network calls. [Discovery contract and limits](marketplace/README.md#shortlist-tools).

### EspoCRM relationship reader

[Manifest](marketplace/espocrm.json) · [Connector](connectors/espocrm.py)

Python 3.12+, no dependencies. From the repository root:

```python
from connectors.espocrm import bind
read = bind(authorised_get, "Group", "members", ["label"], ["group1"])
rows = read("group1")
```

The host supplies a single-origin, authenticated, timeout-bounded GET callable `(relative_path, params=...)` returning parsed JSON. Bind only operator-approved IDs and scalar fields. Never take the binding from an agent. The reader requests ordered pages, projects fields including id, and rejects uncertain totals, duplicate IDs or incomplete reads (10 pages of 25 maximum). Not snapshot isolation. The manifest describes a local extension, not a remote installer. No customer rules, stored keys or write path.

Test: `python3 -B -m unittest discover -s tests -p test_reader.py`.

## Local agent runner

[Python runner](local_agent.py) uses one Rust `infer` call via `gateway`, then no further inference. `execute(question, allowed, infer, http, approve, verify)` reads the authenticated root directory. The model sees the advertised operations, never credentials. Bind `allowed` to exact read-only ID/path pairs; bind `http` to one trusted local service. `approve` must validate the complete batch against authorised user intent before any operation. `verify` must check each response and render or reject it. Only 1–8 distinct reads, no redirects from the host transport, no retries, no cloud fallback. A terminal review is not a zero result. Keep model and service keys separate. A failed inference may incur unknown spend.

Run `python3 -B -m unittest discover -s tests` for the planning and connector tests. The runner is an optional host library, not a general-purpose network agent.

### Register a read capability

Use [`tf_registry.index`](tf_registry.py) on the directory’s `operations` list. It returns unique ID/path pairs and rejects ambiguous routes. Intersect exact pairs with a host-owned read allowlist before binding the runner. Discovery never grants permission.

## Release status

Developer alpha. See [licence](LICENSE) and [security boundaries](SECURITY.md).

## Actions sandbox

[Decision and journal](tf_actions.py) · [Browser fixture](tf_browser.py) · [Tests](tests/test_actions.py)

Run `python3 -B -m unittest discover -s tests -p test_actions.py -v`. The optional browser check needs Playwright (tested with 1.55.0) and installed Microsoft Edge. Use a separate environment without customer credentials. Without Playwright that check skips. No external website or live checkout is supported.

1. `decide(options, scorer)` accepts a single eligible option or asks an optional host-supplied classifier for a normalised distribution. A weak or invalid answer means abstain. A score is not approval. No hosted model required.
2. `prepare(items, selected)` checks a unique radio control and reads back its value in a fresh offline Edge context with scripts disabled. It accepts text, never external markup or URLs.
3. `run(path, key, payload, approval, enabled, submit, observe)` accepts canonical text, a stable host intent key and a dedicated persistent SQLite path. The trusted host looks up exact text and integer expiry by key and supplies a stop check. Only the host owns callbacks. Replay reads the independently observed state without resubmission, even after expiry. `uncertain` requires reconciliation, not a fresh key.

Only use synthetic payloads: the journal stores them in plain text. One local journal is not distributed exactly-once delivery. The target must enforce its own uniqueness, limits and approval at commit. Deleting the journal loses replay protection. No live executor, payment credentials or automatic marketplace writes.
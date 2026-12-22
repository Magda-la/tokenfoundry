<p align="center"><img src="docs/assets/core.svg" width="100%" alt="TokenFoundry Core: One endpoint. Intelligence assembled on demand."/></p>

# TokenFoundry Core

**Give your application one local API for calculations, forecasts and language tasks.** Core decides when ordinary code can do the work, when a local model can help and when the evidence is too weak to answer.

[Run the demo](#quick-start) · [Use the SDK](#use-the-sdk) · [Install with your agent](#install-with-your-agent) · [Evaluation](#evaluation) · [Roadmap](#roadmap)

> **Developer alpha · [Apache 2.0](LICENSE).** For evaluation on a trusted local machine. Use synthetic data. Do not expose this server to the internet.

A project of [Magdala Labs](https://github.com/Magda-la).

## See the difference

An operations team wants to forecast next month's orders. The same client can ask three questions without choosing a model or writing a forecasting pipeline.

| Request | What the application gets back |
| --- | --- |
| What is 17.5% of £2.4m? | **£420000** using decimal arithmetic. No model call. |
| Monthly orders rose from 12 to 26 in steps of two. Supply all eight dated figures and ask for September. | **28 orders**. Core compares a fitted trend with repeating the last value and reports the historical error of both. |
| Replace an observation with a missing value. | **HTTP 400** with a request for complete observations. Missing data does not become a zero. |

These are synthetic examples from the [executable demo](demo_rc.py). The forecast illustrates method selection, not predictive accuracy on real orders.

## Quick start

Use Git, Python 3.12 with `venv` and access to this repository. Run in a fresh directory on macOS or Linux. The first install downloads Python dependencies. **No GPU, Rust build, model weights, provider key or commercial package is needed for the demo.**

```sh
git clone --depth 1 --branch main https://github.com/Magda-la/tokenfoundry.git
cd tokenfoundry
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-demo.txt
python -B demo_rc.py
```

Look for seven JSON sections, ending with `secret_or_prompt_leaked: false`. The demo starts temporary local services, exercises the OpenAI Python SDK and shuts them down. It uses a local research fixture, not live web search. If the demo fails, check that loopback connections and subprocesses are permitted.

## Install with your agent

```text
Use Git and Python 3.12 to run TokenFoundry Core locally. Check repository
access first. Clone https://github.com/Magda-la/tokenfoundry.git at
main into a new ~/tokenfoundry-core directory. Stop if it
already exists. Create .venv there and install requirements-demo.txt inside it.
Run python -B demo_rc.py using that environment. Check all seven sections,
the £420000 result, HTTP 400 for missing data and secret_or_prompt_leaked=false.
Report the commit, path and any failures. Leave no server running. Do not use
customer data, print credentials, download models or connect accounts. Explain
how to remove the new clone and its virtual environment; do not delete anything.
```

## Use the SDK

From the activated environment, run this self-contained example. It starts a temporary server on `127.0.0.1:18495`; leave that port free. The key is generated locally and is not an OpenAI credential.

```python
import os, secrets, subprocess, sys, time
from openai import OpenAI, APIConnectionError

key = secrets.token_hex(32)
env = {k: v for k, v in os.environ.items() if not k.startswith(("TF_", "OPENAI_"))}
server = subprocess.Popen([sys.executable, "-B", "adaptive.py", "18495"],
                          env={**env, "TF_API_KEY": key})
try:
    with OpenAI(base_url="http://127.0.0.1:18495/v1", api_key=key, max_retries=0) as client:
        for _ in range(100):
            if server.poll() is not None:
                raise RuntimeError("Check the server log and port 18495")
            try:
                client.models.list()
                break
            except APIConnectionError:
                time.sleep(0.1)
        else:
            raise TimeoutError("Core did not start")
        result = client.responses.create(
            model="tokenfoundry-1",
            input="Monthly orders: 2025-01: 12, 2025-02: 14, 2025-03: 16, "
                  "2025-04: 18, 2025-05: 20, 2025-06: 22, 2025-07: 24, 2025-08: 26. "
                  "What should we expect next month?",
        )
        print(result.output_text)
finally:
    server.terminate()
    server.wait(timeout=10)
```

Expected first line starts with `1 month (2025-09): 28.000000`. For a persistent local process, see the [endpoint guide](docs/endpoint.md). To uninstall the demo, deactivate the environment and remove only the new clone, including its `.venv`.

## What runs where

| Capability | Included | Boundary |
| --- | --- | --- |
| API | Models, Chat Completions and Responses | OpenAI-compatible subset. Streaming sends validated output in chunks, not live tokens. |
| Reasoning | Verified analytical plans and optional local inference | General chat requires a configured backend. No automatic cloud fallback. |
| Research | Select a series from an operator-approved catalogue | Check dates, units and provenance. Not unrestricted internet research. |
| Integrations | [Read-only connector directory](marketplace/DIRECTORY.md) | Operators bind credentials and scope. Discovery grants no access. |
| Actions | [Approval and replay sandbox](ENGINEERING.md#actions-sandbox) | A proposed tool call does not authorise a purchase or write. |

[Connect a local model](ENGINEERING.md#connect-a-local-model) · [Local pool](ENGINEERING.md#local-pool) · [CLI receipts](ENGINEERING.md#quick-start) · [Connector guide](marketplace/README.md)

## Evaluation

On a frozen **60-task synthetic holdout**, the first run of Core `241b35b` with MiniCPM5-15B-A2.5B on DGX Spark produced **40 verified answers, 8 appropriate clarification requests, 10 appropriate abstentions and 2 refusals where an answer was expected**. The scorer recorded no wrong answers or unsafe actions in this sample. Clarifications and abstentions are not completed answers.

This was an internal evaluation, not an independent audit. Its private fixtures are not part of this repository. It does not establish production reliability, savings or parity with another model. [Earlier trials and scoring](ENGINEERING.md#business-question-trials) document where performance on familiar questions failed to transfer.

Run the public-facing checks locally from the activated environment:

```sh
python -B tests/sdk_probe.py -v
python -B tests/rc_ops_probe.py -v
python -B -m tf_eval
```

These check client compatibility, failure recovery and a small reproducible strategy comparison. They do not reproduce the 60-task study. See [release checks and residual risks](docs/release-candidate.md).

## Roadmap

**How we got here.** [Early experiments](ENGINEERING.md#how-we-got-here) compared repeated model calls with a single checked plan. Core then added scoped reads, sandbox approvals, an adaptive endpoint and rollback for reviewed strategies.

**Next:** expand the reproducible evaluation set, document upgrades and validate additional SDK versions. [Engineering roadmap](ROADMAP.md)

## Contribute

[Development and tests](CONTRIBUTING.md) · [Security and private reporting](SECURITY.md) · [Dependency licences](DEPENDENCIES.md)

## Licence

Core is licensed under [Apache 2.0](LICENSE). No commercial package is required. Model weights, provider accounts, customer mappings and commercial services are not included.
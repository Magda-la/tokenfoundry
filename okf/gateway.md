---
type: Contract
title: Local gateway
description: Send a single prompt to a trusted local model.
---

# Local gateway

`infer PORT MODEL` accepts nonblank UTF-8 stdin up to 1 MiB. The CLI sends one non-streaming HTTP POST to `127.0.0.1:PORT/v1/chat/completions`, temperature zero, maximum 256 output tokens. Only target a trusted service. Optional `TF_KEY` is sent as a bearer token. The client disables proxies and redirects. It cannot prevent the local service itself from forwarding data.

Expect HTTP 200, the exact model ID, one choice, finish reason `stop` and nonblank content. Output is JSON with `model`, `answer`, `elapsed_ms` and `usage`. The monotonic timer includes HTTP transport, server work and decoding, not stdin or server startup. `prompt_tokens` and `completion_tokens` must be positive unsigned integers whose checked sum equals `total_tokens`. Missing or conflicting counts fail closed. No token estimation or tariff is applied. Unsuccessful calls may still cost money: reconcile them separately before using the [evaluation protocol](evaluation.md). Timeout is 90 seconds; body limit 1 MiB. Failure exits 2 without answer or server body. No automatic retries or alternative providers. Treat answers as data, not commands. This does not issue a [cost receipt](receipt.md).

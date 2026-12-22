---
type: Decision
title: Runtime boundary
description: Keep the verifier independent of model providers.
---

# Runtime boundary

Use Rust for the portable command line, checked costs and deterministic rules. Keep data experiments and provider clients outside the verifier. The opt-in [gateway](gateway.md) is a separate CLI path. No provider SDK, remote execution, persistent storage or secret is required. Rust is not a sandbox for untrusted code.

Next: build a read-only adapter for synthetic extraction. Capture provider usage and latency per attempt. Freeze expected fields before generation. Treat missing evidence as review, not as zero. Compare against a no-model parser as well as a single model.

Related: [Blind evaluation](evaluation.md)

# Contributing to Core

Use the [quick start](README.md#quick-start) in a fresh checkout. Target Python 3.12 on Linux or macOS and stable Rust 1.88 or later. Keep the commercial application, model weights, customer data and credentials outside this repository.

Start with an issue and a failing test. Run these checks from the repository root with the demo environment activated:

```sh
cargo test --locked
cargo build --locked
python -B -m unittest discover -s tests -q
python -B tests/sdk_probe.py -q
python -B tests/rc_ops_probe.py -q
python -B demo_rc.py
```

The browser test requires an optional browser setup. Report skips, platform, exact commands and evidence in a focused pull request. Use synthetic local fixtures. Document compatibility changes and failure paths. No silent external fallback or automatic approval of actions. See [security reporting](SECURITY.md). Contributions are under Apache-2.0; submit only work you have the right to contribute.

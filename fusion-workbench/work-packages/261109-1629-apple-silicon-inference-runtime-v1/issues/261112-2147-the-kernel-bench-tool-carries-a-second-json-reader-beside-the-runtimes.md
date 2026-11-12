The kernel-bench tool carries a second JSON reader beside the runtime's
---
`tools/kernel-bench/src/json.rs` (step 23) holds its own JSON value, reader and writer, written before the runtime had a reader. Step 26 added `runtime/src/json.rs`, and the tool depends on the `asima` crate already, so the workspace now holds two readers of the same format with different answers: the tool holds every number as `f64`, the runtime keeps an integer lexeme as `i64`; the tool's handling of lone surrogates and duplicate keys is its own. One source of truth is the rule (`HYG-SOT`); the writer the tool needs has no counterpart in the runtime and stays.
---
**Filed by:** code-implementer, Kai Stalmann <ks@qantr.com>

Evidence: `cargo test --offline json` runs `json::tests::*` in both crates (`runtime/src/json.rs` and `tools/kernel-bench/src/json.rs`), as the output of the plan step 26 verification shows.

Acceptance: `tools/kernel-bench/src/json.rs` reads through `asima::json::Value` and keeps only the writer, or a comment in its header states why the tool keeps a reader of its own; `make lint`, `make test` and `make audit-own-code` stay green, and the tool's own tests still pass.

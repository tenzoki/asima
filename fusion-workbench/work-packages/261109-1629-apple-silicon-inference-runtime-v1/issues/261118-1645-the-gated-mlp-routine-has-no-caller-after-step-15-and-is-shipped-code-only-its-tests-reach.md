The `gated_mlp` routine has no caller after layer step 15 and is shipped code only its tests reach
---
Layer step 15 (`261115-1524-plan-asirl-three-backend-layer-v1.md`) removed the own Qwen3 decoder path. Its executor reported that `gated_mlp` (`runtime/src/gpu/routines/mlp.rs`, `runtime/gpu/kernels/mlp.metal`, `MLP_SOURCE` in `runtime/src/gpu/mod.rs`) was called only by that path: the GTE encoder's gated feed-forward runs over `linear` and `gate.rs` (`encoder_gte.rs`, the feed-forward block), not over `gated_mlp`. The routine is still compiled into the shipped library and is exercised only by the trimmed `runtime/tests/kernel_decoder.rs`. The executor did not delete the three files because they were not named in the step's file list. The same step left `groups` and `write_sum` in `norm.rs`/`norm.metal`, whose comments still name the Qwen3 head norm and the decoders. Comments in `linear.rs` and `gpu/mod.rs` refer to `gated_mlp`.
---
**Filed by:** orchestrator, Kai Stalmann <ks@qantr.com>

Evidence: step 15's report, 2026-11-18; `grep -rn gated_mlp runtime/src` after step 15 (comments in `linear.rs`, `gpu/mod.rs`; no call site outside `mlp.rs`).

Acceptance: either `gated_mlp` is removed with `mlp.rs`, `mlp.metal`, `MLP_SOURCE` and the tests in `kernel_decoder.rs` that hold it (a destructive removal, so on the user's approval), or it is named as kept test code with a stated reason; `norm.rs`'s `groups`/`write_sum` either have a caller or are removed the same way; no comment names the removed decoder as a user. `make build && make test && make lint && make audit-own-code && make closeness PART=encoders` exit 0. To be taken up before the closing review of the work package.

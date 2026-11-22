Qwen3-Embedding-0.6B's asirl compare record names no llama.cpp version, and its budget estimate is sized for n_ctx 32 768
---
Layer step 18's report (`261122-1605-asirl-encoder-part-comparison.md`) found two things on Qwen3-Embedding-0.6B, the one encoder routed to llama.cpp:

1. **The record names no llama.cpp version.** `bench/results/compare-encoders/Qwen3-Embedding-0.6B/20261122T142447Z-asirl.json` carries neither llama.cpp's version nor its commit; only the routing entry does. The MLX-routed records name `mlx_c_version` and `mlx_version`. Spec C2.4 asks every record to name the backend's versions.
2. **The budget estimate is 8.080 GiB against a reading of 4.838 GiB**, because the estimate's activation term is sized for `n_ctx` 32 768 (6 752 829 440 bytes). The layer plan's `## Approach` item 3 sets llama.cpp's `n_ctx = n_batch` to `R = max(T, L)` (T the token bound 8 192, L the load's maximum length), "not the model's 32 768 where L is smaller". If the estimate uses 32 768 where the load uses R, the estimate and the load disagree. The report's inference: on a device whose available amount lies under 8.080 GiB the budget refuses the model before load (C5.5), although its reading fits the 5 GiB tier (C8.3).
---
**Filed by:** orchestrator, Kai Stalmann <ks@qantr.com>

Evidence: layer step 18's report, 2026-11-22, lines 141, 157 and 216 and its finding on C2.4; the record above; `bench/harness/adapters/asirl.py`; `runtime/src/weights/budget.rs`.

Acceptance: the asirl adapter records llama.cpp's version and commit on llama.cpp-routed records, as it does MLX's; the llama.cpp budget estimate sizes its activation term with the `n_ctx` the load actually sets, or the reason it does not is stated against the plan's item 3; a test holds the estimate's `n_ctx` equal to the load's. `make build && make test && make lint && make bench-selftest` exit 0. To be taken up with issue 261122-1600, before companion step 37 and before the layer plan's closing review.

Resolved: 2026-11-22 — (1) the asirl adapter records llama_cpp_version and llama_cpp_commit on llama.cpp-routed records from the newest built llama.cpp build record (v0.9.0, cd959bae); the new Qwen3 memory record carries them. (2) The estimate's n_ctx already equals the load's: both are R = max(8192, L) with L = 32 768 (max_position_embeddings; no max_seq_length), so the plan's "where L is smaller" does not apply; LlamaLoad::prepare now refuses a load whose estimate is sized for another context, and unit and integration tests hold them equal. Whether L should be capped at T (spec C8 vs the plan's R = max(T, L)) is filed as a decision for the user.

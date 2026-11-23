Is Qwen3-Embedding-0.6B's llama.cpp context capped at the token bound, or sized to its maximum length?
---
The spec of the three-backend layer (`261115-1226-spec-asirl-three-backend-layer-v1.md`, C8, and the user's ruling of 2026-11-14, item 6, option 1) sets "the llama.cpp context from the pipeline's token bound rather than the model's maximum". The layer plan (`261115-1524-plan-asirl-three-backend-layer-v1.md`, `## Approach` item 3) sets `n_ctx = n_batch = R = max(T, L)`, T the token bound 8 192 and L the load's maximum length, "not the model's 32 768 where L is smaller". For Qwen3-Embedding-0.6B, L is 32 768 (`max_position_embeddings`, no `max_seq_length`), so R is 32 768: the model's maximum, which the spec's wording excludes.

Measured on the M2 Max (issue `261122-1607-…`, memory record `bench/results/memory/Qwen3-Embedding-0.6B/20261122T214918Z-asirl-llamacpp-f16.json`): the budget estimate at n_ctx 32 768 is 8 676 193 312 bytes (8.08 GiB) against a reading of 5 195 838 344. The estimate and the load agree on the context; a runtime check now holds them equal. At 8.08 GiB the budget would refuse the model on a device whose available amount lies below that, although its reading fits the 8 GB tier (C8.3).

Options:
1. Keep R = max(T, L): context 32 768. Texts up to the model's 32 768 tokens are embedded whole; the estimate stays about 8.1 GiB. The spec's C8 wording is amended to name max(T, L).
2. Cap the context at T: n_ctx = 8 192. The activation term and the estimate fall by roughly three quarters of that term; a text over 8 192 tokens is truncated (or refused) at load-time limits, so Qwen3's usable length drops from 32 768 to 8 192. The plan's item 3 is amended; closeness and memory records of Qwen3 are measured again.
3. Something else the user names.
---
**Filed by:** orchestrator, Kai Stalmann <ks@qantr.com>

Evidence: spec C8 (line 284) and its round-2 ruling (line 44); layer plan `## Approach` item 3; issue `261122-1607-…` and its `Resolved:` line; the memory record above.
---
Answered: this record, option 1 — the llama.cpp context stays R = max(T, L), 32 768 for Qwen3-Embedding-0.6B; the ruling of 2026-11-14 (spec round 2, item 6, option 1: context from the token bound) is revoked, and spec C8 is amended to name max(T, L); ruled by user, Kai Stalmann <ks@qantr.com>
---
Implemented: spec `261115-1226-spec-asirl-three-backend-layer-v1.md`, `## Decisions the user made` (row of 2026-11-23), C8 and `## Open for Planner` — the llama.cpp context is named R = max(T, L); the runtime already sizes estimate and load at R and holds them equal (`runtime/src/weights/budget.rs`, `LlamaLoad::prepare`)

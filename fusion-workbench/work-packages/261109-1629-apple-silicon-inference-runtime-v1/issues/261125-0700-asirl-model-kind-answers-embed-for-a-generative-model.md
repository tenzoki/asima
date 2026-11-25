`asirl_model_kind` answers `ASIRL_KIND_EMBED` for a generative model
---
Layer step 21 (`261115-1524-plan-asirl-three-backend-layer-v1.md`) made `mlx.qwen3_5` and `mlx.mistral3` loadable. The C API's `kind_of` (`runtime/src/capi/mod.rs:101`) maps a model's kind from its head alone: `Head::None` answers `ASIRL_KIND_EMBED`, and the header defines no kind for a generative model. A generative model has no classification head, so `asirl_model_kind` (`runtime/src/capi/mod.rs:437`) on a loaded qwen3.5-9b or ministral-3-14b answers "embed", and a C or Go caller that dispatches on the kind would call the embedding entry point on it. Step 21's executor reported the gap and left it, because `runtime/src/capi/` was not in the step's file list.
---
**Filed by:** orchestrator, Kai Stalmann <ks@qantr.com>

Evidence: step 21's report, 2026-11-25; `runtime/src/capi/mod.rs` lines 51-57 (the three `ASIRL_KIND_*` constants) and 101-107 (`kind_of`).

Acceptance: the header and `capi/mod.rs` carry a kind for a generative model, `kind_of` answers it for a model whose configuration is generative rather than reading the head alone, and a unit or model-walk test holds both generative models to it; an embedding call on a generative handle is refused with a stated reason. `make build && make test && make lint && make audit-own-code` exit 0. To be taken up no later than the step that brings generation to the C API.

Resolved: 2026-11-25, main plan step 53: `ASIRL_KIND_GENERATE` (4) in the header and `capi/mod.rs`; `kind_of` answers from the configuration (`is_generative`); a unit test over both models' `config.json` and the Go tests hold both models to `KindGenerate`; an embedding or label call on a generative model and a generation or scoring call on an encoder fail with `ASIRL_ERROR_ARGUMENT` naming the call the model takes. `make build && make test && make lint && make audit-own-code` exit 0.

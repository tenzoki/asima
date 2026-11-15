# Where does the MLX path's seam lie: per-backend model code at the forward, or an operation-level trait over the own stage order?

---
**Domain:** code
**Filed by:** implementation-planner, Kai Stalmann <ks@qantr.com>
**Cross-references:** `261115-1226-spec-asirl-three-backend-layer-v1.md` (`## Open for Planner`, first bullet); `261114-0922-asirl-three-backend-forecast.md` (finding 3); `261114-1749-asirl-experiment-multilingual-e5-base.md` (findings 4 and 7); `261114-1033-plan-asirl-experiment-multilingual-e5-base-over-mlx-c.md` (`## Approach`, "The seam is above the forward, provisionally"); `261115-1524-plan-asirl-three-backend-layer-v1.md`; `261109-1644-plan-apple-silicon-inference-runtime-v1.md`

---

## Question

asirl runs the XLM-RoBERTa body over two backends (the own Metal routines for all-MiniLM-L6-v2 and bge-small-en-v1.5, mlx-c for five models), and the Qwen3 embedder and possibly both generative models over llama.cpp. The spec leaves to the planner where the MLX path meets the rest of the runtime. The experiment built the MLX path provisionally as a model path of its own (`runtime/src/mlx/encoder_bert_mlx.rs`, the variant `ModelPath::EncoderBertMlx`) that repeats the stage order of `runtime/src/model/encoder_bert.rs`. The remaining four MLX models need the three label heads over MLX, so the choice decides whether the heads and the stage order are written a second time or abstracted once. It must be made now because the layer plan's step that brings the four models up builds on one shape or the other.

## Options

1. **Per-backend model code at the forward.** Each backend has its own model path behind the one closed enum `ModelPath`, and the seam is "a packed batch of token ids and extents in, pooled rows, token scores or pair scores out". This is the shape the experiment measured and the shape llama.cpp forces, because `llama_decode` owns the whole graph and exposes no operation.
   - Pros: the shape exists and is measured (4.192 s against MLX's 4.493 s, inside the spread; C7 at 0.9999603). Each backend keeps its own memory model: the own path records eagerly into one command buffer per batch against a preallocated workspace, while MLX builds a lazy graph of immutable arrays and its scheduler owns the command buffers. All three backends meet at one seam. The closed enum makes the dispatch exhaustive, so a backend added without a match arm does not compile.
   - Cons: the stage order of the BERT family exists twice, once over Metal routines and once over mlx-c, and so do the three heads (one linear map for the two token-label heads; dense, tanh, dense and softmax for the pair head). A change to the family's stage order is made in two files and checked by two closeness runs.
2. **An operation-level trait.** The stage order is written once over a trait with `linear`, `attention`, `norm`, `embed`, `pool` and `head`, and implemented by the Metal routines and by mlx-c.
   - Pros: one stage order, one binding by tensor name, one heads module.
   - Cons: one of the two backends would have to speak the other's memory model. A trait over buffer-plus-offset operands has no natural MLX implementation. A trait over values (array in, array out) makes the own path allocate per stage, and steps 23 to 44 moved the own path away from that design on measured grounds. The trait also does not reach llama.cpp, so the runtime would still need option 1's seam for the third backend and would carry two seams instead of one.

## Constraints

- The own path's measured shape (one command buffer per batch, preallocated workspace, weights read where they lie) is what its leads on three models rest on, and it must not change.
- llama.cpp exposes no operation, so its seam lies at the forward whatever is chosen here.
- No fourth backend is in scope (spec `## Out of Scope`).

## Recommendation

Option 1. It is the measured shape, it gives the runtime one seam for all three backends instead of two, and it leaves each backend's memory model intact. The duplicated part is bounded and named: the stage order of one family and three small heads, held to the reference by `make closeness` and by the harness's closeness record of each routed configuration. The layer plan `261115-1524-plan-asirl-three-backend-layer-v1.md` proceeds under this recommendation. Its step 9 writes the heads over MLX as functions of the MLX model path, and the seam stays the variant of `ModelPath`.

Answered: 261109-1629-apple-silicon-inference-runtime-v1.md, `## The user's words`, 2026-11-15 "2a" — option 1: per-backend model code at the forward behind the one closed enum, the seam a packed batch in and pooled rows, token scores or pair scores out; ruled by user, Kai Stalmann <ks@qantr.com>

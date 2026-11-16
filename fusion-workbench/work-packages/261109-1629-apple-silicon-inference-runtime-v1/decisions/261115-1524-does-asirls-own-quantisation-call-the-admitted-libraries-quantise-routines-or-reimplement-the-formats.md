# Does asirl's own quantisation call the admitted libraries' quantise routines, or re-implement the formats in Rust?

---
**Domain:** code
**Filed by:** implementation-planner, Kai Stalmann <ks@qantr.com>
**Cross-references:** `261115-1226-spec-asirl-three-backend-layer-v1.md` (C3.1, C5, item 4 "P4:1", "ii:1", 2c); `261114-2125-item-8-four-answers-cost-and-support.md` (C2, C10); `261115-1524-plan-asirl-three-backend-layer-v1.md` (steps 21 and 22); work item `261109-1629-apple-silicon-inference-runtime-v1.md`, `## The user's words` ("Modellkonvertierung […] eigener Code, aber nicht Python sondern Rust, C, oder C++"; "1" on the second input of 2026-11-14)

---

## Question

The spec rules that asirl quantises the generative models itself, from the published weights, in its own code ("ii:1", "P4:1"). It also rules that no pre-quantised file of a foreign project is a model file of the set. Both admitted libraries ship the quantise routine of their own formats: mlx-c exports `mlx_quantize(res, w, group_size, bits, mode, global_scale, s)` with the modes affine, mxfp4, mxfp8 and nvfp4, and ggml exports `ggml_quantize_chunk` for Q8_0 and the K-quants. These ship in the archives the spec admits. Is a call to these routines, made from asirl's own converter on the published weights following asirl's own recipe (which tensor, which mode, which group size, which per-tensor global scale), "own code"? Or do the formats have to be re-implemented in Rust? The answer decides the size of the layer plan's steps 21 and 22. It is the user's, because it reads a ruling the user gave.

## Options

1. **Call the admitted libraries' routines, under asirl's own recipe.** On the MLX path the weights are quantised at load, on the GPU, through `mlx_quantize`. The recipe (uniform nvfp4, or Ollama's mixed recipe with per-tensor global scales) is asirl's code. For llama.cpp the own converter writes the GGUF and calls `ggml_quantize_chunk` per tensor for Q8_0 or Q5_K_M, with the per-tensor type choice of the `_M` mix as asirl's code.
   - Pros: the quantised bytes are those of the format's reference routine, so the kernels that read them see exactly what they expect. The code is small. No pre-quantised foreign file is used, and no Python runs. This is the same reading the layer already takes for its model code: asirl's own code over the admitted libraries' kernels.
   - Cons: the arithmetic of the quantisation is the library's, not code written in this project.
2. **Re-implement the formats in Rust.** nvfp4 with its block and global scales, affine, Q8_0 and Q5_K with its super-block search (`make_qkx2_quants`), each tested byte for byte against the library's routine.
   - Pros: every line that quantises is written in this project.
   - Cons: several formats re-derived from reference code, and the K-quant search above all, for bytes the tests then require to equal the library's own output. The library's routine is still needed as the test oracle.

## Constraints

- No pre-quantised or pre-converted file of a foreign project is a model file (C5.1, the user's "1" of 2026-11-14).
- No Python at load or in the shipped runtime (C10.5).
- The quantised configuration's closeness record passes the ruled bar through asirl's adapter (C5.3, C7.3).

## Recommendation

Option 1, as the reading the layer plan proceeds under. If the user rules option 2, steps 21 and 22 of the layer plan each gain a quantiser module in Rust, with a test holding its output byte-equal to the library's routine on every tensor of the routed models, and nothing else in the plan changes. The first step that needs the ruling is step 21 of `261115-1524-plan-asirl-three-backend-layer-v1.md`. No step before it depends on the answer.

Answered: 2026-11-16, by the user, on the closed discussion `261115-1705-own-quantisation-library-routines-or-rust-reimplementation.md` and the measured rung of L1c (`de439e7`): "2:1 3:1", then "3" on the follow-up question. Neither option as worded: nvfp4 is quantised by asirl's own Metal kernel (ModelOpt's rule: full 126-code block-scale search, fused-pair global-scale sharing, export recast for qkv/z) on asirl's own Metal path, with only the quantised matmul staying the library's; mxfp8, affine, Q8_0 and Q5_K go through the libraries' quantise calls (option 1, `mlx_quantize` and `ggml_quantize_chunk`), on the llama.cpp path under asirl's own per-tensor `_M` recipe; on the MLX path the quantised file is written once into a caller-named cache with source-hash invalidation, not quantised at every load, which amends spec C5.

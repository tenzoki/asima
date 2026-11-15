# Own quantisation: the admitted libraries' quantise routines under asirl's recipe, or the formats re-implemented in Rust — including the performance view

---
**Domain:** code
**Partners:** orchestrator and consultant
**Rounds:** 3
**Ceiling:** 8
**Outcome:** did not converge after 3 rounds — closed by the user before the ceiling with C16 undecidable, which round 3 found no longer bears on the choice
**Cross-references:** `261115-1524-*_does-asirls-own-quantisation-call-the-admitted-libraries-quantise-routines-or-reimplement-the-formats.md`; `261115-1226-*_spec-asirl-three-backend-layer-v1.md`; `261115-1524-*_plan-asirl-three-backend-layer-v1.md`; `261114-2125-*_item-8-four-answers-cost-and-support.md`; `261115-1058-*_round-3-open-items-mlx-language-onnx-common-metallib.md`; `261114-1749-*_asirl-experiment-multilingual-e5-base.md`; `261109-1629-*_apple-silicon-inference-runtime-v1.md`

---

## Question

The decision record `261115-1524-does-asirls-own-quantisation-call-the-admitted-libraries-quantise-routines-or-reimplement-the-formats.md`, filed open by the implementation-planner in the seventh plan revision: option 1, asirl's converter calls `mlx_quantize` (MLX path, at load on the GPU) and `ggml_quantize_chunk` (llama.cpp path, into the cached GGUF) under asirl's own recipe; option 2, nvfp4, affine, Q8_0 and Q5_K are re-implemented in Rust and tested byte for byte against the libraries. The user, on 2026-11-15, answering the orchestrator's summary of the revision: "1 diskutieren auch mit blick auf performanz" — the decision goes to a bounded discussion before the user rules, with performance (load time, quantise-at-load against an offline cached file, the speed of the kernels that read the bytes, cache behaviour) as one of its axes.

## What held up

### C1 — Under both options the generation speed is the same: the kernels that read the quantised weights are the libraries' own and read the format's bytes, so a byte-equal Rust quantiser cannot make tokens per second faster or slower.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** `bench/vendor/mlx-c/mlx/c/ops.h:925-935` (the quantised matmul takes arrays, scales, mode, group size, bits); ggml selects its kernel by tensor type; kernel time does not depend on weight values, so it holds even for a non-byte-equal quantiser; `bench/harness/protocol.py:50-57` (every counted request stops at exactly `max_tokens`). What moves the timed figure is the format, mode and recipe, asirl's under either option.

### C2 — Option 1 as the decision record words it quantises the 9B at every load on the GPU; a quantised file written once into the caller-named cache would load faster on every load after the first, so "at load" is the slower of the two placements and the placement is a separate choice from option 1 versus option 2.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** decision record option 1 ("at load, on the GPU"); layer plan step 21 (`:318,323`); MLX baseline load times of the 9B: bf16 6.97 s (17 GB), q8_g64 4.18 s (8.9 GB), q4_g64 3.61 s (4.7 GB) (`bench/results/baseline/qwen3.5-9b/20261111T130659Z-mlx.json`, `…130649Z…`, `…130644Z…`); quantise-at-load reads every bf16 byte, floor about 7 s, a cached nvfp4 file loads near 3.6 s (inference); `mlx_save_safetensors` / `mlx_load_safetensors` at `bench/vendor/mlx-c/mlx/c/io.h:44,57`. Caveat: spec C5 (`:199`) copies the MLX path's parameters at load and gives a cache directory only to the llama.cpp path (`:203`), so a cached MLX file is a spec amendment.

### C3 — Whether quantising at load costs time in the figures the success criterion is read against depends on whether the comparison protocol times model load; under the protocol as it stands the timed figure excludes the load, so the placement in C2 is a load-latency question, not a criterion question.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** `bench/harness/protocol.py:290-291` (`_load` records loading time apart), `:376-383` (timed run after `fresh_start`), `:347-349` and docstring `:20-22` (`load_per_round` loads and sends the first untimed request before the timed run), `:35` (the recorded loading time is the first load's).

### C6 — `ggml_quantize_chunk` is an exported symbol of the admitted llama.cpp build and quantises one tensor to Q8_0 or Q5_K; the `_M` mix lives in libllama's `llama_model_quantize`, not in `ggml_quantize_chunk`, so under option 1 asirl writes that per-tensor choice itself.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** `T _ggml_quantize_chunk` in `bench/vendor/llama.cpp/install/lib/*.a`; switch covers Q8_0, Q5_K, Q6_K (`ggml/src/ggml.c:8229`); declaration `ggml/include/ggml.h:3007` (f32 rows, so bf16 is cast first); the `_M` type rules at `src/llama-quant.cpp:646,713,750`. Correction to the "so": `llama_model_quantize` is itself exported (`include/llama.h:681`), so asirl need not re-implement the mix (C10); the record's option 1 re-implementing the `_M` rules carries the same upstream-tracking burden option 2 is criticised for.

### C8 — The user's ruling "Modellkonvertierung […] eigener Code, aber nicht Python sondern Rust, C, oder C++" was given against Python converters and pre-quantised foreign files, and does not by its words require the quantisation arithmetic itself to be written in this project.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** work item `## The user's words` line 36, spec `:36` — the sentence contrasts with Python, not with library arithmetic; the same message says "eigener Modellcode über fremde Kernel". Narrowed: the exclusion of pre-quantised foreign files comes from "ii:1" (work item line 41; spec `:21`, `:211`), not from this sentence. Spec C5's acceptance "produced by asirl's own code from the published weights" (`:204`) is the reading the user decides. The elided text and the option wording of ii are carried as C14 and C15.

### C9 — Under the protocol, option 1 against option 2 is performance-neutral on every timed figure; the performance difference lies in the placement of the quantisation, in `loading_seconds` and in peak memory at load.

- **Advanced by:** consultant
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** C1 and C3. Inference: quantising the 14B at load passes 26 GB of bf16 (`du models/ministral-3-14b`) through memory; spec C5's "every parameter copied as fp16 at load" (`:199`) cannot be met literally on the 16 GB tier for the 14B, so quantise-at-load must stream per tensor, or the tier needs a cached quantised file.

### C10 — For llama.cpp a hybrid is available that the record misses: asirl's converter writes an f16/bf16 GGUF and `llama_model_quantize` produces Q5_K_M or Q8_0 into the cache, so step 22's byte test against `llama-quantize` passes by construction.

- **Advanced by:** consultant
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** `include/llama.h:681`, `T _llama_model_quantize`. Cost: one intermediate GGUF (about 26 GB for the 14B) once per source hash. libllama then reads only a file asirl wrote (spec C5's last criterion); whether this is "own conversion" is the user's reading (C8).

### C11 — The nvfp4 global scale costs one extra element-wise operation per linear layer on the MLX path, identically under options 1 and 2.

- **Advanced by:** consultant
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** `ops.h:925-935` (no global-scale input to the quantised matmul); `ScaledQuantizedLinear` in `bench/mlx/gen.py`. Its cost in a decode step is not measured; L1's ladder measures the Python equivalent.

### C12 — The decision is reversible at no performance cost: option 1 now and a Rust replacement later, under a byte-equality test, changes no timed figure, and option 2's test oracle is option 1's call.

- **Advanced by:** consultant
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** C1; decision record, option 2 cons. Changed in round 3: the reversibility holds, but for nvfp4 the test oracle is no longer `mlx_quantize` — it is the ModelOpt file Ollama imports, which C24's search reproduces in 99.999 % of blocks.

### C13 — A cached quantised MLX file needs no foreign writer: asirl's own writer pattern (layer plan item 4, cache key with source-hash invalidation) carries over, with mlx-c's safetensors save/load available; either way it needs the spec amendment noted under C2.

- **Advanced by:** consultant
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** layer plan item 4; `bench/vendor/mlx-c/mlx/c/io.h:44,57`; spec C5 `:199,203`.

### C14 — The full sentence the work item elides reads "Modellkonvertierung für bge-m3, zwei Token-Label-Modelle und Zeroshot-Klassifikator laden: eigener Code, aber nicht Python sondern Rust, C, oder C++." followed by "Ziel: maximale Performance und möglichst breite Modell-Kompatibilität."; it concerns converting the encoder models' files, not quantising the generative models, and the performance goal does not separate option 1 from option 2 (C9).

- **Advanced by:** orchestrator
- **Entered:** round 2
- **Last moved:** round 2
- **Evidence:** the session transcript holds the sentence word for word, written in reply to an assistant bullet on converting bge-m3, the two token-label models and the zeroshot classifier into safetensors copies for MLX (code then in `bench/mlx/enc.py`); "Ziel: …" is a paragraph of its own, the overall goal of the pasted text. Work item line 36 elides the sentence with "[…]" and quotes it as a general ruling on own code.

### C15 — The "ii" question the user answered "1" asked whether an asirl build may load Ollama's own pre-quantised file instead of one quantised from the published weights; it ruled out foreign files, and its wording does not settle whose arithmetic quantises.

- **Advanced by:** orchestrator
- **Entered:** round 2
- **Last moved:** round 2
- **Evidence:** the explanation the user asked for ("ii:nicht verstanden, erläutern", 2026-11-14T20:18) offered "1. C5 bleibt — asirl quantisiert selbst aus den Originalen; ob das die Latte erreicht, wird gemessen", "2. Regel ändern — vorquantisierte Fremddateien … zugelassen", "3. Zurückstellen"; the user answered "1" at 20:23; its "selbst" stands against loading a foreign pre-quantised file. Discussion `261114-2043` line 137 input (ii); work item line 41.

### C17 — Given C9, C12 and C2, the performance-relevant decision is the placement of the MLX quantisation (at every load vs a cached quantised file in a caller-named cache, which needs a spec amendment), independent of option 1 vs option 2; on the 16 GB tier the 14B on the MLX path cannot be quantised at load without per-tensor streaming.

- **Advanced by:** orchestrator
- **Entered:** round 2
- **Last moved:** round 2
- **Evidence:** checked and extended: the spec routes the 14B to llama.cpp (spec `:138`), so its MLX half is hypothetical; the 9B, MLX-routed, has the same constraint — bf16 weights 17 GB, spec C5 copies every parameter at load (`:199`), the 16 GB tier's budget is 12 GiB (`:23`, `:250`), so quantise-at-load must stream per tensor for the 9B too, or the tier needs the cached file.

### C18 — The user's ruling "P4:1" accepted an option text that already stated the reading too strongly: item 4's option 1 (shown 2026-11-15T08:24) said "Durch „kein Python" und ii:1 muss er für die generativen Modelle auch quantisieren (Q8_0, Q5_K_M selbst schreiben)", and by C14 and C15 neither ruling carries "selbst schreiben" in the arithmetic sense; the user should be told so when asked to rule.

- **Advanced by:** consultant
- **Entered:** round 2
- **Last moved:** round 2
- **Evidence:** the item-4 option text in the session transcript, 2026-11-15T08:24; work item line 43; C14, C15.

### C19 — C10's hybrid fits spec C5's wording worse than option 1: `llama_model_quantize` runs the `llama-quantize` tool's whole conversion step in process, while `ggml_quantize_chunk` and `mlx_quantize` encode one tensor each under asirl's recipe and asirl writes the file.

- **Advanced by:** consultant
- **Entered:** round 2
- **Last moved:** round 2
- **Evidence:** spec C5 first acceptance criterion (`:202`, "no conversion step runs through another project's tools"); `include/llama.h:681` (whole GGUF in, whole GGUF out, llama.cpp's `_M` recipe). Inference: option 1 admissible, C10 borderline and needs the user's explicit reading before the plan relies on it.

### C20 — The own nvfp4 rungs miss the bar because of the block-scale choice, not the format or the global scale: the reference file's nvfp4 block scales were picked by a per-block error-minimising search.

- **Advanced by:** orchestrator
- **Entered:** round 3
- **Last moved:** round 3
- **Evidence:** checked and sharpened by CPU-only numpy over `models/qwen3.5-9b/` and the Ollama blobs (scripts `/Users/kai/.fusion-tmp/c73c0e62/scripts/{scales,mx}.py`, outside the project). The reference file is NVIDIA ModelOpt output (`hf_quant_config.json`, blob `sha256-cca523f5…`: `producer: modelopt 0.47.0.dev75`, `MIXED_PRECISION`, `W4A16_NVFP4` group 16, `MXFP8` group 32), imported by Ollama (`create/prequant.go`, `modelopt-nvfp4`, `.weight_scale_2`); Ollama's own `create/quantize.go:187` passes no global scale. Its global scale × 2688 equals amax of the bf16 source exactly (layer 0 `down_proj`, layer 20 `gate_proj`); codes are round-to-nearest at its block scales for 99.95 %/99.96 % of elements; its block scales against RNE-e4m3(blockamax/6): 32.5 % equal, 20.0 % below, 47.5 % above (ratio quantiles 1 % 0.878, 50 % 1.034, 90 % 1.539, 99 % 1.632). A ±8-step e4m3 search per block of 16 by smallest SSE reproduces the file in 99.99905 % of blocks, relative RMS 0.0812963 against 0.0812963 (`down_proj`) and 0.0813303 against 0.0813303 (`gate_proj`); the own amax recipe gives 0.0949 and 0.0948. A "four over six" pick gives 0.0869 and agrees on 54.8 % of blocks.

### C21 — `mlx_quantize` sets each block's scale from the block's amax and offers no search parameter, so a better block-scale choice cannot be made through option 1's call alone.

- **Advanced by:** orchestrator
- **Entered:** round 3
- **Last moved:** round 3
- **Evidence:** `fp_quantized.h:2236-2268` (scale = `simd_max(|w|)/6 * scale_enc`, RNE to e4m3, saturating at 448, `fp8.h:5-30`; codes `fp4_e2m1(w * scale_enc / s)`); `ops.cpp:5262-5290`; `ops.h:917-924`. Scales below amax/6 are reachable by clipping each block before the call (simulated: 82 % of the search's blocks, relative RMS 0.0889); scales above amax/6 (47.5 % of the reference's blocks) are unreachable, because the kernel always maps the block maximum to the top code. The hybrid "own scale search, library packing" is therefore not available: asirl computes scales and codes and packs them itself; only the matmul kernel stays the library's.

### C23 — If no own 4-bit rung of the 9B reaches the bar, its admitted MLX rung is q8_g64, whose decode speed against Ollama's nvfp4 decides the criterion, so the scale choice is a performance question for the 9B.

- **Advanced by:** orchestrator
- **Entered:** round 3
- **Last moved:** round 3
- **Evidence:** checked as a conditional: MLX q8_g64 222.425 s against 169.718 + 18.502 (discussion `261114-2043`, C4). Its condition is now unlikely by C24 (inference); whether the searched rung lands at or above the bar is not knowable without measuring.

### C24 — The next 9B rung: per nvfp4 tensor of the `ollama-mixed` predicate, g = amax(W) in float32, enc = 2688/g; per block of 16, from i0 = RNE-e4m3 index of blockamax/6·enc try s = e4m3[i0+k] for k in −8…+8 (positive, ≤ 448), q = fp4 round-to-nearest of w·enc/s with MLX's thresholds (`fp4.h:16-31`), keep the s of smallest Σ(q·s/enc − w)²; write codes as nibbles (low first, little-endian uint32), scales as e4m3 bits in uint8, `global_scale` = g/2688, the layout `quantise_with_global_scales` already writes; mxfp8 and bf16 layers unchanged.

- **Advanced by:** consultant
- **Entered:** round 3
- **Last moved:** round 3
- **Evidence:** checked against the reference file on two tensors (C20). Implementation in `bench/mlx/gen.py` with mx element-wise ops, looping the 17 candidates with one running best array; engineering check before the closeness run: layer 0 `down_proj` and layer 20 `gate_proj` identical to the blobs in 99.999 % of blocks. Cost not measured. Expected (inference): closeness near the reference's own 0.94873; a few positions either way.

### C25 — For nvfp4 the option 1 versus option 2 question is settled by the data: a quantiser that reaches the bar chooses block scales and packs codes itself; `mlx_quantize` stays usable for mxfp8 only. That arithmetic is own, either in Rust (option 2) or composed from generic MLX element-wise ops — whether the latter counts as own code is the user's reading (C8). The user should be told the reference file is NVIDIA ModelOpt output imported by Ollama.

- **Advanced by:** consultant
- **Entered:** round 3
- **Last moved:** round 3
- **Evidence:** inference from C20, C21, C24.

## What fell

### C5 — mlx-c v0.8.0 over MLX v0.32.4 exposes `mlx_quantize` with `mode` nvfp4 and mxfp8 and a `global_scale` argument, so Ollama's mixed recipe is expressible under option 1 with asirl computing only the per-tensor global scale and the per-tensor mode choice.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 3
- **Evidence:** round 1: the call's signature and modes hold (`ops.h:917-924`, `primitives.cpp:3575-3579`, `ops.cpp:4909-4930`); `mlx_quantized_matmul` takes no global scale (`ops.h:925-935`), so asirl scales each nvfp4 layer's output itself (C11). Round 3, refuted in its quantise half for nvfp4: the reference file's block scales are unreachable through the call (C20, C21). Holds for mxfp8: in all 1 048 576 blocks of layer 3 `q_proj` the e8m0 exponent equals ceil(log2(blockamax/448)), as MLX's `mx_scale_round_up` computes it (`fp8.h:85-91`); relative RMS 0.0266; scales checked, codes not byte by byte.

### C22 — Under option 1 a better choice is possible through the call's parameters: the per-tensor `global_scale` (searched rather than amax), and pre-conditioning the weights; whether that closes the 13-position gap needs measuring.

- **Advanced by:** orchestrator
- **Entered:** round 3
- **Last moved:** round 3
- **Evidence:** refuted: on `down_proj` `global_scale` = amax × {1, 0.9, 0.75, 0.5, 0.25, 0.1} gives relative RMS 0.0949, 0.0950, 0.0950, 0.0955, 0.0988, 0.1078 — the reference's own global scale is exactly amax; per-block clipping, the best case of pre-conditioning, closes about 45 % of the gap (0.0949 → 0.0889) and cannot reach 0.0813. Whether 0.0889 suffices for the 13 positions is unmeasured.

### C7 — Option 2's byte-for-byte test is achievable for Q8_0 and affine but not guaranteed for nvfp4 with a global scale or for Q5_K's search, because GPU and CPU paths round in float differently.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** refuted in its reasoning. Q5_K's library routine is CPU C (`ggml-quants.c:1654`, `make_qkx2_quants` at `:808`), so there is no GPU/CPU split; the obstacle is clang's FMA contraction of `sum_x += w * x[i]` (`:826`) on arm64, which a Rust port must reproduce with `mul_add` — achievable but fragile. nvfp4's Metal kernel uses max, one division, multiplications and fp8/fp4 conversion (`mlx/backend/metal/kernels/fp_quantized.h:2225-2275`), compiled `-fno-fast-math` (`kernels/CMakeLists.txt:18`); byte equality turns on whether Metal's non-fast division is correctly rounded (undecided, see C4's sibling C16). MLX's own CPU fallback for fp modes is a different arithmetic (`ops.cpp:5296ff`), so an option-2 oracle must be the GPU kernel.

### C4 — A Rust quantiser (option 2) runs on the CPU unless it is also written as a Metal kernel; for a 9B model it is markedly slower than `mlx_quantize` on the GPU when quantising at load, and the difference vanishes when the quantised file is cached.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 2
- **Evidence:** round 1, not decidable: no record holds a Rust or CPU nvfp4 quantise time. The cited "38 to 54 s per 9B rung" is a ladder measurement cost, not a quantise time; for llama.cpp `ggml_quantize_chunk` is CPU C (`ggml-quants.c:1861-1875`), so the premise does not apply there; asirl has its own Metal path, so a Rust quantiser need not stay on the CPU. Second half holds by construction.
- **Conceded:** orchestrator, round 2 — the claim's evidence was misapplied (layer plan step 1 `:141`, "Cost per the records", is ladder cost) and its premise fails on the llama.cpp path (`ggml-quants.c:1861-1875`); "markedly slower" rested on nothing measured, and the reading floor of about 7 s for the bf16 bytes (C2) bounds the difference whatever the quantiser costs.

## What could not be decided

### C16 — A Rust nvfp4 quantiser can be byte-equal to MLX's Metal kernel.

- **Advanced by:** consultant
- **Entered:** round 1
- **Last moved:** round 2
- **Evidence:** narrowed in round 2: Metal Shading Language Specification v4.1 §8.4 Table 8.1 (fast math disabled) gives "x / y Correctly rounded", likewise `1.0 / x`, `x * y`, `fma`; the linked AOT build compiles its metallib with `-fno-fast-math` (`runtime/build.rs:72`, `Makefile:143`, `bench/vendor/mlx-c/build/CMakeCache.txt:467` `MLX_METAL_JIT:BOOL=OFF`, `kernels/CMakeLists.txt:18`); the kernel (`fp_quantized.h:2225-2275`) is reproducible step by step in f32 under correct rounding. Still open: §8.2 allows round-to-nearest-even or round-toward-zero, and §8.1 allows flushing denormals (inference: harmless to fp8 scales, could touch subnormal weights). Missing input: the Apple GPU's rounding mode, or a byte-comparison test on the device. Bears only on option 2. Round 3: moot for the rung that matters — the recipe that reaches the bar is not `mlx_quantize`'s (C21, C24), so byte equality to MLX's Metal kernel is no longer the question.

## Open dissent

## Recommendation

This recommendation binds nothing; the decision record `261115-1524-*_does-asirls-own-quantisation-call-the-admitted-libraries-quantise-routines-or-reimplement-the-formats.md` stays the user's to rule. It rests on the register above and on one measurement taken after round 3, outside the register and unchecked by the consultant: task L1c (commit `de439e7`) built the 9B rung `nvfp4mo_mxfp8` by ModelOpt's rule (the full 126-code block-scale search, gate/up sharing max(amax) before the search, qkv/z recast to the shared scale at export, per analysis `261115-1928-*_modelopt-nvfp4-global-scale-of-fused-groups.md`), matched the reference blobs in 0.99995 of blocks, and measured equal share 0.94873046875, the bar itself, which passes under the user's ruling that equality suffices. Its build took 386 s, 379 s of it the search, on the GPU through MLX element-wise ops.

1. **nvfp4 is asirl's own arithmetic, whichever option is ruled.** The quantiser that reaches the bar chooses block scales and packs codes itself; `mlx_quantize` cannot reach those scales (C21, C25). Option 1 as the record words it does not reach the bar for nvfp4; the choice left is whether that arithmetic is Rust (option 2) or generic MLX element-wise ops called through mlx-c. Both give the same generation speed (C1, C9, C11); the user's reading of "own code" decides (C8, C25). Keep the library's quantised matmul either way.
2. **mxfp8, affine and Q8 through the libraries' own quantise calls (option 1).** For mxfp8 the call reproduces the reference's scale rule (C5's mxfp8 half); the timed figures do not separate the options (C9), and the reversal to Rust later costs no timed figure (C12).
3. **llama.cpp: option 1 with `ggml_quantize_chunk` and asirl's own per-tensor `_M` recipe.** The hybrid through `llama_model_quantize` (C10) fits spec C5's first criterion worse (C19) and should be used only on the user's explicit reading.
4. **Placement: a cached quantised file, not quantise-at-load, for the MLX path.** Load time is outside the timed criterion (C3), but the faithful nvfp4 search costs about 6.5 min per 9B build (L1c), against about 3.6 s to load a cached file (C2, inference), and quantise-at-load of the 9B on the 16 GB tier must stream per tensor anyway (C17). This needs a spec amendment to C5 giving the MLX path a caller-named cache with source-hash invalidation (C2, C13). If the user keeps quantise-at-load, the ±8 search window (rung `nvfp4s_mxfp8`, about 57 s, three positions under the bar) does not pass; the faithful rule is then the cost to pay at every load.
5. **When the user rules, say plainly** that ruling "P4:1" accepted an option text that stated "selbst schreiben" more strongly than the user's own sentences carry (C14, C15, C18), and that the reference 9B file is NVIDIA ModelOpt output imported by Ollama (C20, C25).

C16, byte equality of a Rust quantiser to MLX's Metal kernel, stays undecided and no longer bears on the choice (C16, round 3).

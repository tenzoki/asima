# Does asirl route the generative models as it routes the encoders, build its own generative path, or defer Phase F?

---
**Domain:** data
**Partners:** orchestrator and consultant
**Rounds:** 3
**Ceiling:** 8
**Outcome:** converged
**Cross-references:** 261114-1033-plan-asirl-experiment-multilingual-e5-base-over-mlx-c.md (step 8); 261114-1749-asirl-experiment-multilingual-e5-base.md (finding 8, Recommendations item 5); 261114-0922-asirl-three-backend-forecast.md (finding 6, item 8); 261109-1644-plan-apple-silicon-inference-runtime-v1.md (Phase F, steps 46 to 58; `## Where this work stops`); 261112-0706-baseline-of-the-comparison-projects.md; 261112-1144-is-a-lead-reachable.md; 261113-2347-encoder-part-comparison.md; 261109-1629-apple-silicon-inference-runtime-v1.md (`## The user's words`)

---

## Question

Item 8 of the spec revision (the forecast's finding 6; experiment plan step 8, clarification round 2 of 3, 2026-11-14): what becomes of Phase F, steps 46 to 58 of the parent plan, for qwen3.5:9b and ministral-3:14b under asirl. The requirements-designer put three options: (1) route as the encoders are routed, the own decoder kernels, decoder paths and 4-bit compression (steps 49 to 52 and 54) dropped; (2) build the own generative path as planned, routing only the encoder part; (3) defer Phase F past version 1. The user answered the round's other items (7:1, 6:1, 5:1, 7b and 6b in free text), first tended to option 2 and asked the orchestrator to question his proposals, then withdrew the preference without choosing. The orchestrator offered a fourth answer, a deferral with a measurement order: the unmeasured 4-bit rungs of the two backends against the closeness bar first. The user then invoked `/fusion:discuss` on this exchange. The discussion checks the claims the orchestrator's challenge rested on, so that the user rules on item 8 with the claims that held and no others.

## What held up

### C1 — The encoder gate found the speed gap on six of nine encoder models to lie in the own fp16 product kernel at widths 768 and 1024, with the pipeline within 1.4 to 8.6 percent of its own bound.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** 261113-2347-encoder-part-comparison.md `### 1` lines 33–45 (the six no-leads), `### 5` lines 121–131 (pipeline ratios 1.014 to 1.086; the shipped kernels' GPU-only bound above the competitor's median on all six, measured; the products 79 to 89 percent of GPU time). The consultant carries one label: the report states the kernel location as **measured** and the attribution to the fp16 product kernel's rate as **labelled inference** (line 131, `## Open Questions`); the register's "found … to lie in the fp16 product kernel" overstates the evidence class by one notch.

### C4 — On qwen3.5:9b, no rung of llama.cpp or MLX that passes the generative closeness bar comes within variation of Ollama's nvfp4 figure of 169.718 s; only the q8 and bf16 rungs pass, and the fastest passing rung, MLX q8, is 31 percent behind.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** bar 0.94873046875 (`bench/results/closeness/qwen3.5-9b/20261111T073431Z-ollama-default.json`); passing: llama.cpp q8_0 0.99243, llama.cpp bf16 0.99683, MLX q8_g64 0.98901, MLX bf16 0.99365; failing: llama.cpp q4_k_m 0.94385, MLX q4_g64 0.92236. Ollama 169.718 s spread 13.499 (`bench/results/baseline/qwen3.5-9b/20261112T190949Z-ollama.json`); MLX q8_g64 222.425 s spread 18.502 (`…/20261111T130649Z-mlx.json`), gap 52.7 s above both spreads, 1.311.

### C5 — On ministral-3:14b, llama.cpp q8_0 at 202.868 s (spread 1.188) equals Ollama at 203.333 s (spread 30.344) within variation under the lead rule, and q8_0 passes the closeness bar.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** `bench/results/baseline/ministral-3-14b/20261111T182007Z-llamacpp.json`, `…/20261112T194400Z-ollama.json` (the repeated Ollama record of record, not the retired cached one `…T181959Z-ollama.json` at 142.762 s; gap 0.465 s < 30.344; `bench/harness/stats.py` `lead_test`); `bench/results/closeness/ministral-3-14b/20261110T180948Z-llamacpp-q8_0.json` 0.992919921875 against the bar 0.943603515625.

### C6 — Steps 49 to 55 of the parent plan are the largest block of unstarted work in the plan, measured by the plan's own step text and file lists.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** 261109-1644-plan-apple-silicon-inference-runtime-v1.md: steps 49–55 19 711 characters and 48 `Files:` entries, 63 percent of Phase F+G's 31 428 characters; steps 46–48 4 883 / 15; steps 56–58 6 834 / 11; step 54 alone 8 007 characters, the largest unstarted step; all of 46–58 open and suspended (line 1030). The range includes step 53 (generation loop and C/Go interface), which option 1 of item 8 keeps.

### C10 — Ollama's 9B figure and the 9B closeness bar are MLX figures: Ollama runs qwen3.5:9b through its `mlx` runner on an nvfp4 file, and the bar was measured through mlx-lm's quantised layers over Ollama's blobs.

- **Advanced by:** consultant
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** `bench/results/baseline/qwen3.5-9b/20261112T190949Z-ollama.json` (`project_details.runner: "mlx"`, `settings.show` `quantization nvfp4`); the 14B runs through `llama-server` (`…/ministral-3-14b/20261112T194400Z-ollama.json`); `bench/mlx/gen.py:52–70`, `bench/README.md:110`; the closeness record's `measured_through: {project: mlx, candidate: ollama-nvfp4}`. Consequence, labelled speculation by the consultant: an asirl path over mlx-c at nvfp4 runs the kernels Ollama's runner runs, so criterion 1:1 is reachable on the 9B by construction, subject to whether an own nvfp4 quantisation of the published bf16 weights reaches 0.94873 (Ollama's file may be calibrated) and to the runner-versus-library overhead.

### C11 — Under option 1 the 14B has no measured configuration that both passes the bar and fits the 16 GB tier: every passing rung is at 8.5 bits per weight or more (12.70 GiB of weights), every fitting rung is 4-bit and fails.

- **Advanced by:** consultant
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** `bench/results/kernel-bounds/generation.json` `models[1].sizes` (13 638 389 760 bytes at 8.5 bpw; 7 221 104 640 at 4.5 bpw); C5 and `bench/results/closeness/ministral-3-14b/`. Computed from 13 945M parameters and `quantize.cpp`'s labels: Q5_K_M about 8.7 GiB, Q6_K about 9.9 GiB, IQ4_NL 7.3 GiB, MLX affine 4-bit g32 8.1 GiB, each under 12 GiB with the 1.75 GiB cache. Inference: the unmeasured rungs of C7 are the only route by which option 1 keeps the tier for the 14B; option 2 keeps it only through step 54.

### C12 — Five quantisation rungs exist at the pinned versions and have no closeness record for either generative model: llama.cpp IQ4_NL, Q5_K_M, Q6_K; MLX affine 4-bit at group size 32; MLX nvfp4 and mxfp4. Each would fit the 14B's weights under the 12 GiB budget with the 1.75 GiB cache; nvfp4 is the mode Ollama's 9B file is in.

- **Advanced by:** orchestrator
- **Entered:** round 2
- **Last moved:** round 2
- **Evidence:** `bench/vendor/llama.cpp/tools/quantize/quantize.cpp:60,67,68`; `mlx/ops.cpp:4839–4847, 5269–5276` (nvfp4 group 16, mxfp4 group 32); `mlx_lm/convert.py:215–219`; `bench/results/closeness/{qwen3.5-9b,ministral-3-14b}/` hold exactly the six measured rungs and the Ollama stand-in. Bits per weight: IQ4_NL 4.5, Q5_K_M about 5.3, Q6_K about 6.1, affine g32 5.0, nvfp4 4.5, mxfp4 4.25; weights of the 14B text model (12.84 G parameters, `bench/results/kernel-bounds/generation.json` `models[1].sizes`) at those rungs 6.3 to 9.1 GiB, each under 12 GiB with the cache, before activations. Two qualifications the consultant carries: Ollama's 9B file is **mixed** (nvfp4 g16 with a per-tensor global scale on 168 linear layers, mxfp8 g32 on `lm_head`, the embeddings and the attention projections of the eight full-attention layers, the rest bf16; `bench/mlx/gen.py:52–61`), and `mlx_lm.convert --q-mode nvfp4` quantises every layer uniformly without a global scale, so the listed nvfp4 rung is not Ollama's recipe and, by inference, the less favourable of the two; reproducing the recipe is a callable predicate in `gen.py`'s `prepare`, a sixth rung. And the 12 GiB fit bears on the 16 GB tier (C11), not on criterion 1:1: the user ruled on 2026-11-09 that the timed configuration is the fastest passing one without regard to the budget (`261109-1629-apple-silicon-inference-runtime-v1.md` line 25).

### C15 — The generative closeness verdict is not implemented; under option 1 it has to be written whichever rungs are measured, and it is harness work.

- **Advanced by:** consultant
- **Entered:** round 2
- **Last moved:** round 2
- **Evidence:** `bench/harness/closeness.py:48–49, 142, 476–479, 542` ("No threshold and the verdict `none`, until the user has ruled (plan step 54)"); all 14 generative closeness records carry `verdict: none`, `thresholds: {}`; `bench/README.md:84, 94` ("Generated text has no verdict yet, so the selection record selects every rung"); plan step 54 (lines 1100–1112) assigns the verdict to `bench/harness/closeness_generation.py`, a file that does not exist. Consequence for item 8: option 1 drops step 54 as own 4-bit compression, but the bar-reading half of step 54 is needed by option 1 as much as by option 2, or `make configurations` selects every rung and `make baseline` times failing 4-bit rungs; it belongs in the reworded steps whatever the user rules.

### C16 — An asirl build that loads a generative model file from Ollama's store is outside the project's rules as written; admitting it is a rule change the user rules on, not a measurement.

- **Advanced by:** orchestrator
- **Entered:** round 3
- **Last moved:** round 3
- **Evidence:** the conclusion holds, the ground corrected by the consultant on two points. The binding text is the spec, not the `CLAUDE.md` models bullet: spec C5 (`261109-1521-spec-apple-silicon-inference-runtime-v1.md:190`, "the starting point is the original weights; where asima compresses weights it does so itself from those originals"), its first acceptance criterion (`:194`, "loads from the files its publisher provides, without a conversion step through another project's tools" — Ollama's file is NVIDIA ModelOpt's conversion), the Phase F criterion (`:164`, "each generative model loads from its original published files"); ruling 3.1 presupposes the same (`261109-1629-…md:25`: the bar "binds asima's own configurations at step 54, whose 4-bit scheme must then reach Ollama's file's quality"). `bench/models.toml:831–835, 939–946` names Ollama's files as the competitor's configuration (tag, digest, runner, quantisation), not as model files: no `[[models.files]]` entry, nothing fetched into `models/`, and no publisher revision recorded for either file, so whether Ollama's file derives from the pinned revision is established nowhere in the project. Stand-in status confirmed: `bench/harness/closeness.py:93–94, 100`; `bench/README.md` (the candidate `ollama-nvfp4` "stands in for the project `ollama`; it is never timed"); `bench/mlx/gen.py:288–370` reads the blobs in place from `~/.ollama/models/blobs/` after a digest check. Consequence the consultant adds, inference: loading Ollama's file makes the shipped runtime depend on an Ollama installation's store at load time, which spec C5's "a caller names a directory with a model's published files" does not contemplate.

## What fell

### C2 — The timed runs of the two generative models are dominated by decoding, i.e. by matrix-vector products against the weights at hidden widths of 4096 or more.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** 261112-0706-baseline-of-the-comparison-projects.md lines 221–247: 9B prefill 2.9 to 8.2 percent (decode 92 to 97), 14B prefill 33.4 to 60.9 percent, Ollama 51.4, MLX q4_g64 60.9, llama.cpp q8_0 44.3 (shares inferred from first-piece times, not measured); 261112-1144-is-a-lead-reachable.md `### 2` line 115: "The prompt pass of the 14B is the decisive stage"; hidden sizes 4096 and 5120 (`models/*/config.json`). Holds for the 9B, falls for the 14B, whose regime is the matrix-matrix one of the encoder part.
- **Conceded:** orchestrator, round 1 — the baseline report's prefill shares for the 14B, which the orchestrator had not reread; "generation is bandwidth-bound matvec" applies to the 9B alone.

### C3 — The three encoder models the own path leads on are the smallest of the nine; the two generative models are the largest models of the set.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** parameter counts from the safetensors headers under `models/`: all-MiniLM-L6-v2 22.7M (width 384), bge-small-en-v1.5 33.4M (384), snowflake-arctic-embed-m-v2.0 305.4M (768), multilingual-e5-base 278.0M (768), sat-3l-sm 213.7M (768), bge-m3-zeroshot-v2.0-c 567.8M (1024), Qwen3-Embedding-0.6B 595.8M (1024); generative 9 653M and 13 945M. Snowflake is mid-sized and leads because its only competitor is ONNX Runtime on the CPU (261113-2347 `### 6`), not because it is small. The generative half holds.
- **Conceded:** orchestrator, round 1 — the parameter counts; the own path's lead on the two smallest models is the fact that survives, snowflake's lead has another cause.

### C8 — MLX 0.32.4 offers no quantisation mode of the nvfp4 kind in its quantized matmul; its 4-bit modes are affine integer modes.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** MLX v0.32.4 `mlx/primitives.h:155` `enum class QuantizationMode { Affine, Mxfp4, Mxfp8, Nvfp4 }`; `mlx/ops.h:1608–1647` (`quantize`, `dequantize`, `quantized_matmul`, `qqmm` with a `mode` string, `qqmm` defaulting to "nvfp4"); `mlx/ops.cpp:4914–4916, 5269–5308` (group size 16, fp8 scales, optional global scale); mlx-c `mlx/c/ops.h:905–935` (`mlx_quantize`, `mlx_quantized_matmul`, `mlx_qqmm` carry `const char* mode`); `mlx_lm.convert --q-mode {affine, mxfp4, nvfp4, mxfp8}` in the pinned wheel; the project already ran Ollama's nvfp4 blobs through these layers (`bench/mlx/gen.py:52–70`).
- **Conceded:** orchestrator, round 1 — the MLX source; the orchestrator had flagged the claim as the one it expected refuted. The premise that option 1 cannot reach Ollama's 9B figure without own code falls with it (see C10).

### C9 — The compiled-in metallib path of the experiment build is the absolute path under `bench/vendor/mlx-c/build/`, so a library built this way loads no MLX model on a machine where that path does not exist; 2a:2 and 7:1 therefore require the spec to state which path is compiled into a shipped build.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** the fact holds (`bench/results/mlxc-build/20261114T140400Z.json` `configure.release` `-DMLX_METAL_PATH=…/bench/vendor/mlx-c/build`; `mlx/backend/metal/CMakeLists.txt:160–167`; `device.cpp:35` `default_mtllib_path`). The consequence falls: `default_mtllib_path` is the last of six lookups in `load_default_library` (`device.cpp:195–253`); before it MLX tries an explicit override (`set_metallib_path`, mlx-c `mlx_metal_set_metallib_path`, `mlx/c/metal.h:33`), `mlx.metallib` beside the running binary (`load_colocated_library`, `device.cpp:150–159`), `Resources/mlx.metallib`, a SwiftPM bundle and `Resources/default.metallib`. A shipped build loads where the metallib sits beside the executable or the host sets the path before the first GPU operation; 2a:2 is one of three workable mechanisms, not the only one.
- **Conceded:** orchestrator, round 1 — `device.cpp:195–253`; what survives is that the spec's 2a answer has to name the mechanism, and "the compiled-in path" alone is not a shipping mechanism.

### C7 — There are 4-bit rungs of the two backends that the baseline did not measure and that could pass the closeness bar: MLX affine 4-bit with group size 32, and llama.cpp's q5_k, q6_k and iq4_nl types; each is a supported quantisation of the pinned versions.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 2
- **Evidence:** `bench/vendor/llama.cpp/tools/quantize/quantize.cpp:60,67,68` (IQ4_NL 4.50 bpw; Q5_K_M about 5.3; Q6_K about 6.1); MLX affine group 32 is 5.0 bits per weight by the layout `bench/mlx/gen.py:30–33` states; the two unmeasured modes that are 4-bit in the bar's sense, MLX `nvfp4` and `mxfp4` (`mlx/ops.cpp:4839–4847`), were missing from the list. The types exist and are unmeasured (carried into C12); whether any passes the bar is a measurement to run, not a claim about the inputs at hand (C13), and the harness writes no verdict for generated text (C15), so a run yields a share the reader compares to the bar by hand, as `261112-0706` line 331 did.
- **Conceded:** orchestrator, round 2 — `quantize.cpp:60,67,68` and the g32 layout: three of the four named rungs are not 4-bit, and the two that are were not named; the operative question moved to the recommendation.

### C13 — Whether any of C12's rungs passes the generative closeness bar is decidable by one `make configurations PROJECT=<llamacpp|mlx> PART=generation` run per backend once the rungs are added to the two ladders, without a change to the runtime; the harness already measures and records `most_likely_equal_share` per candidate and holds it to Ollama's file's figure.

- **Advanced by:** orchestrator
- **Entered:** round 2
- **Last moved:** round 2
- **Evidence:** the core holds: `Makefile:350–353` passes `--part`, `closeness.py:528, 750–751` writes `figures.most_likely_equal_share` per candidate, nothing under `runtime/` is touched. Two clauses fall: the harness **holds nothing** to the bar (verdict `none`, C15; the bar is applied in reports, `261112-0706` lines 331, 338); and the rungs are enumerated in four places, two of which refuse any other name (`bench/harness/adapters/llamacpp.py:147–148, 213, 297–298`; `bench/harness/adapters/mlx_gen.py:129–132, 217–218`; `bench/mlx/gen.py:137–140`; `bench/tools/build_llamacpp.sh:82`), and `bench/harness/tests/` names them sixteen times. Cost, not a refutation: under verdict `none` every rung passes screening, so `make configurations` runs one warm-up and three timed runs per candidate at 140 to 360 s per run per model, plus three conversions per model per backend from a 26 GiB bf16 source — a session of hours per backend.
- **Conceded:** orchestrator, round 2 — `closeness.py:48–49` and the four rung tables; what survives is that the measurement is harness-only and decides the question, at a cost of hours and a harness change.

### C14 — Under option 1 with criterion 1:1, the 14B already meets the criterion on the measured rungs (C5) and the 9B meets it only if an own nvfp4 quantisation through mlx-c reaches the bar or a C12 rung passes; under option 2 neither model has a measured figure at all, and the encoder gate's finding (C1) is the only evidence about own kernels against these competitors.

- **Advanced by:** orchestrator
- **Entered:** round 2
- **Last moved:** round 2
- **Evidence:** what holds: the 9B meets 1:1 only through an unmeasured rung (MLX q8_g64 222.425 s against 169.718 + 18.502 = 188.220 s, C4); under option 2 neither model has a measured figure (`bench/results/baseline/{qwen3.5-9b,ministral-3-14b}/` hold llamacpp, mlx, ollama, ort only; no `compare-generation/`; no generative memory record). What falls: "the only evidence" — `bench/results/kernel-bounds/generation.json` (step 24, commit `3667b1b`) is own-kernel evidence on exactly these two models, read by `261112-1144` `### 2` lines 87–116: the own routines' set bound over the baseline median 1.374 (14B bf16 vs MLX bf16), 1.363 (q8 vs llama.cpp q8_0), 1.449 (q4 vs MLX q4_g64); 9B 1.042, 0.953, 1.033; the 14B prompt pass takes the routines 175 to 178 s at every weight size against the competitors' 81 to 107 s — synthetic passes with random weights, a lower bound, pointing the same way as C1 and more decisively on the 14B. Two inputs the consultant names for the user, not decidable here: (i) whether criterion 1:1's "fastest competitor" excludes a competitor rung that fails the closeness bar — the baseline report (line 338) and plan steps 54/56 read ruling 3.1 so ("fastest admitted configuration"), under which the 14B meets 1:1 on llama.cpp q8_0; under the other reading the fastest 14B competitor is MLX q4_g64 at 175.571 s (spread 6.703), which fails the bar at 0.91748, and q8_0 at 202.868 s is 20.6 s outside the larger spread; (ii) a third route for the 9B exists in the material: `gen.py:288–370` already loads Ollama's own nvfp4/mxfp8 blobs through MLX 0.32.4's quantised layers, and that file meets the bar by definition — whether an asirl build may load a file from Ollama's store rather than one quantised from the published weights at the pinned revision is a rule question (`CLAUDE.md`, models at the pinned revisions of `bench/models.toml`), to be ruled in or out.
- **Conceded:** orchestrator, round 2 — `kernel-bounds/generation.json` and `261112-1144` `### 2`: the own-kernel bounds on these two models exist and the orchestrator had not cited them; the direction of the claim survives with stronger evidence than it named.

## What could not be decided

## Recommendation

Written at `--close`, after convergence in round 3. **This recommendation binds nothing**: item 8 is the user's to rule in the spec revision, and a decision record may rest on this discussion without being decided by it.

What held narrows the choice this way. For ministral-3:14b, option 1 (route as the encoders are routed) meets criterion 1:1 today on llama.cpp q8_0 (C5) under the reading the user gave when closing — a competitor rung that fails the closeness bar does not count as the fastest competitor (C14 (i), answered "Nein" on 2026-11-14) — while the own-kernel bounds of step 24 put the own routines at 1.36 to 1.45 times the competitors on this model and the 14B is a prompt-pass problem in the matrix-matrix regime the encoder gate already lost (C2's surviving half, C14). For qwen3.5:9b, Ollama's figure and bar are MLX nvfp4 figures (C10), so an asirl path over mlx-c at nvfp4 runs the kernels Ollama runs; whether an own nvfp4 quantisation of the published weights reaches the bar is unmeasured, and Ollama's file is a mixed recipe (nvfp4 plus mxfp8 on the head, embeddings and full-attention projections) that `mlx_lm.convert` does not reproduce as listed (C12), while loading Ollama's file itself is outside spec C5 (C16). Under option 1 the 16 GB tier for the 14B rests on an intermediate rung nobody has measured (C11, C12), and the generative closeness verdict has to be implemented whichever option is chosen, because the harness holds no generated-text record to the bar today (C15); a measurement of the unmeasured rungs is a session of hours per backend and a harness change, not a check (C13).

Read together: the records support option 1 for the shape of Phase F, with three pieces of work in front of its planning rather than its building — the bar-reading half of step 54 in the harness (C15); a closeness run of an own nvfp4 quantisation of the 9B through MLX, in Ollama's mixed recipe as a sixth rung and in the uniform mode as the fifth (C10, C12); and one intermediate rung of the 14B against the bar for the tier (C11). Option 2 has no measured figure in its favour and two bounds against it (C1, C14); option 3 stays the honest scoping answer if version 1 is to ship the encoder part alone, and under 3b:2 it then needs the sentence that asirl generates no text from a caller's GGUF. Nothing here decides between 1 and 3; that is the user's.

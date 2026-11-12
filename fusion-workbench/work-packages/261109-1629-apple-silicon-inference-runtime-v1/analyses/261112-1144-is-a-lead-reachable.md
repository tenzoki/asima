# Analysis: is a lead reachable

**Date:** 2026-11-12 11:44
**Type:** Feasibility
**Status:** Complete
**Requested by:** orchestrator, plan step 25 of `261109-1644-plan-apple-silicon-inference-runtime-v1.md`; the report goes to the user, who decides at this gate
**Cross-references:** `261112-0706-baseline-of-the-comparison-projects.md` (step 19: the baseline figures, the prefill shares, the cache-free bounds, the agreement tables, the 12 GiB-fit table); `261109-1831-request-sets-and-comparison-protocol.md` (`### (e)` last paragraph, `### Disagreements and defects` item 11); `261109-1521-spec-apple-silicon-inference-runtime-v1.md` (`## Measurement protocol` step 7, C3.5, C7, C8, `## User Decisions Pending` item 3); `261109-1629-apple-silicon-inference-runtime-v1.md` (`## The user's words`: the ruling of 2026-11-09 on the 12 GiB budget against the 64 GB operating size, the review points of 2026-11-12); `261112-0706-ollamas-timed-figures-carry-a-prompt-cache-hit-on-every-run-which-the-request-design-was-meant-to-prevent.md` (open)

## Question

Can asima, with the GPU routines of steps 21 to 24, still reach the lead the spec demands over the fastest comparison project, model by model? The records of steps 23 and 24 give a bound per model: the time a synthetic forward pass takes with these kernels and no CPU stage. A bound above the fastest baseline rules a lead out with these routines. A bound below it proves nothing, because tokenisation, sorting, packing, the result copy and the real weights are missing from it. The report also puts three rulings to the user that later steps wait for: the closeness bar for generated text (spec, `## User Decisions Pending`, item 3; step 54 waits), the memory reading held against the budgets of C8 (plan, `## Open Questions`; step 43 waits), and whether Ollama's cached figures stand (the open issue; step 56 is where it bites).

## Scope

Records read by script, each figure cited by file: `bench/results/kernel-bounds/encoders.json` (step 23, written at commit `b9a31bd`), `bench/results/kernel-bounds/generation.json` (step 24, written at `3667b1b`), the 14 timed generative and 24 timed encoder records under `bench/results/baseline/`, the 14 generative records under `bench/results/closeness/`, `bench/results/probes/readers.json` (step 4) and `bench/results/probes/mapped_buffer.json` (step 20). The derived figures of the step-19 report (prefill bounds, generation-only rates, warm-up bounds) are taken as that report derived them; the step-24 record carries the same derivation per rung and the two agree. File sizes of the converted model files under `bench/vendor/gguf/` and `bench/vendor/mlx/` were read with `os.path.getsize`. Nothing under `models/`, `~/.ollama/` or ax-k2-1 was read.

Git tree read: `/System/Volumes/Data/Projects/productive/F11-asima/asima` at HEAD `7807b67` (2026-11-12 11:35:12 +0100, "feat(runtime): qlinear on group-quantised weights, and the decoding and prompt bounds"), branch `main`, 37 commits ahead of `origin/main`, working tree with one modified workbench file and untracked workbench state. Every present-tense claim is dated by that commit.

Scripts, read-only, stdlib only, under `/Users/kai/.fusion-tmp/c73c0e62/step25/`: `extract_bounds.py` (both kernel-bound records, with the ratios recomputed), `extract_closeness_gen.py` (the generative agreement figures and which rungs each candidate bar admits), `extract_memory.py` (both probes, the baseline memory figures under four readings), `gate_figures.py` (headroom under the lead rule, set times at the memory ceiling, asima's layout per weight size), `linear_rate.py` (the arithmetic rate of the encoder bounds' linear stage). Their outputs lie beside them as `bounds.txt`, `closeness_gen.txt`, `memory.txt`, `gate.txt`, `linear_rate.txt`.

**The lead rule, as applied here.** The spec counts a lead when asima's median is lower and the gap exceeds the larger of the two spreads (`## Measurement protocol`, step 7). asima's spread is unknown and at least zero, so a lead beyond variation needs asima's time below the baseline median minus the baseline spread. We call that margin the headroom: baseline median, minus baseline spread, minus the bound. Headroom at or below zero means a lead beyond variation is ruled out with these routines. Headroom above zero means not ruled out, and the CPU stages the bound leaves out must fit inside it.

How the three rulings feed the steps that wait:

```mermaid
flowchart LR
    subgraph rulings["Rulings asked for at this gate"]
        Q3["closeness bar for generated text"]
        Q4["memory reading for C8"]
        Q5["Ollama's cached figures"]
    end
    subgraph fixes["What each ruling fixes"]
        A["admitted rungs of llama.cpp and MLX,\nasima's own passing configurations"]
        B["the figure asima has to beat\nper generative model"]
        C["which configurations lie within 12 GiB"]
    end
    subgraph steps["Plan steps that wait"]
        S43["step 43: encoder memory"]
        S54["step 54: asima's compression"]
        S56["step 56: generation comparison"]
    end
    Q3 -->|decides| A
    A -->|narrows| B
    Q5 -->|decides| B
    Q4 -->|decides| C
    A --> S54
    C --> S43
    C --> S56
    B --> S56
```

## Findings

### 1. Encoders: the bound of step 23 against the fastest baseline

The bound lies above the fastest baseline median for seven of the nine encoder models, by factors of 1.13 to 1.50, and below it for two. The bound is the median of five passes of a synthetic forward pass with random weights at the published precision and fp32 activations, over the token lengths of the frozen request set, packed without padding; the record is `bench/results/kernel-bounds/encoders.json`, and every baseline figure is the record the bound names.

| Model | Bound (spread) | Fastest baseline (spread) | Bound over baseline | Headroom | Statement |
|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | 0.932 s (0.003) | MLX f16-sorted-s16 1.018 s (0.053), repeat session `20261111T124522Z` | 0.92 | +0.033 s | **not ruled out**; proves nothing, see below |
| bge-small-en-v1.5 | 2.022 s (0.026) | MLX f16-sorted-s16 1.789 s (0.078) | 1.13 | −0.311 s | ruled out with these routines |
| multilingual-e5-base | 7.188 s (0.060) | MLX f16-sorted-s16 5.156 s (1.331) | 1.39 | −3.363 s | ruled out with these routines |
| bge-m3 | 24.599 s (0.108) | MLX f16-sorted-s16 16.390 s (0.769) | 1.50 | −8.978 s | ruled out with these routines |
| snowflake-arctic-embed-m-v2.0 | 7.086 s (0.039) | ONNX Runtime, CPU, int8, 32.947 s (0.232) | 0.22 | +25.630 s | **not ruled out**; the only competitor runs on the CPU, see below |
| Qwen3-Embedding-0.6B | 35.571 s (0.118) | MLX f16-sorted-s16 23.703 s (5.245) | 1.50 | −17.114 s | ruled out with these routines |
| sat-3l-sm | 2.193 s (0.279) | MLX f16-whole 1.661 s (0.228) | 1.32 | −0.759 s | ruled out with these routines |
| xlm-roberta-base-mapa_coarse-ner | 7.189 s (0.020) | MLX f16-whole 5.068 s (0.382) | 1.42 | −2.503 s | ruled out with these routines |
| bge-m3-zeroshot-v2.0-c | 6.951 s (0.027) | MLX f16-sorted-s16 5.134 s (0.397) | 1.35 | −2.214 s | ruled out with these routines |

Records: the bound and the baseline reference in `encoders.json`, `models[*].bound` and `models[*].baseline_fastest`; the baseline records are `bench/results/baseline/<model>/<session>-mlx.json` and, for snowflake, `…/20261111T115642Z-ort.json`.

**all-MiniLM-L6-v2, apart.** The bound takes the lowest median of every timed record, which is the repeat session (1.018 s). The step-19 report's table names the first session, 1.071 s with a spread of 0.060 s; against it the headroom is 0.079 s. Either way the headroom is 3 to 8 percent of the bound, and tokenising 179 386 tokens, sorting, packing and reading 1 456 vectors back must fit inside it. The step-19 report measured 4.2 and 4.9 percent of movement between the two sessions of this model (its finding 5). "Not ruled out" here means that the GPU work alone leaves a few hundredths of a second, which is the size of the session-to-session drift. It proves nothing about a lead.

**snowflake-arctic-embed-m-v2.0, apart.** The one competitor is ONNX Runtime on the CPU with int8 weights, at 32.947 s; llama.cpp and MLX cannot load the model (step-19 report, finding 1). The bound of 7.086 s leaves 25.6 s of headroom. A lead over this figure is a lead over compressed CPU inference and says nothing about GPU parity; the protocol report anticipated that reading. The bound of this model is of the same size as multilingual-e5-base's (same width and depth), whose GPU competitor runs it in 5.156 s, so the GPU projects would beat asima's fp32 bound here as well if they could load the model.

**What the bound leaves out, and what it proves.** The record names it per model (`leaves_out`): tokenisation and every other CPU stage, random weights at the published precision, and for Qwen3-Embedding-0.6B the rotary positions, the causal mask and the gated product (each replaced by a stand-in that costs more, not less). The bound is a lower bound on asima's time with these kernels. Where it lies above the baseline, asima cannot beat the baseline with these kernels, whatever the CPU stages cost. Where it lies below, nothing follows until the real path is timed.

**Where the time goes, and what the levers are.** The linear products take 73 to 92 percent of the GPU time (`stages` in the record: all-MiniLM 76.8 %, bge-small 78.0 %, e5 83.9 %, bge-m3 87.4 %, snowflake 84.0 %, Qwen3-Embedding 85.9 %, sat-3l-sm 73.1 %, the named-entity model 72.8 %, the classifier 92.3 %); attention takes 6 to 25 percent, most on the two token-label models with their 512-token windows. The linear stage runs at 4.8 to 5.5 TFLOP/s on every model (`linear_rate.py`, from the shapes and token counts of the record), against the 5.8 TFLOP/s the tile measurement of step 21 reached on the best shape (commit `51f7ab0`, `runtime/src/gpu/routines/linear.rs` header). The fp32 kernel is therefore within 83 to 94 percent of its own measured peak: there is no 1.5× left in the fp32 path by tiling alone. Two levers remain, both already in the plan:

- **fp16 activations, step 32.** The comparison projects run every encoder in f16 (step-19 report, finding 2: every selected candidate is `f16-*`). The plan starts activations in fp32 and switches to fp16 per model where C7 still passes (`### GPU routines`). What that switch is worth is not measured for asima. inference, from the comparison projects' own candidates in the step-19 report (finding 3): MLX's f16 candidate beat its f32 candidate by 1.19 to 1.26 times on the four models that have both (all-MiniLM 1.186 against 0.981 s, bge-small 2.297 against 1.820 s, e5 6.326 against 5.333 s, bge-m3 f16-whole 18.617 against f32-whole 22.202 s), llama.cpp's by 1.02 to 1.11. A gain of that size closes bge-small's gap (1.13) and not the 1.32 to 1.50 of the other six.
- **The throughput of `linear` itself.** MLX processes bge-m3's set in 16.390 s. That set is 1.06 × 10^14 floating-point operations in the products alone (`linear_rate.py`); over the whole run that is at least 6.5 TFLOP/s, and since the products cannot be the whole of MLX's time, its f16 products run above 7 TFLOP/s. inference: a lead on bge-m3 needs asima's products at that rate or better, which the fp32 tile does not reach (5.8 TFLOP/s at its best shape); whether the fp16 SIMD-group matrix path on this GPU reaches it is exactly what step 32 measures and this report cannot settle.

The attention sweep in the record supports the executor's rule (streaming form everywhere) with one correction to the commit's wording: the streaming form was faster at every length on seven models, but at length 64 the tiled form won on snowflake (0.47 of the streaming time) and on the named-entity model (0.56), two of 56 sweep points; the rule takes the tiled form only from an unbroken run of wins starting at the shortest length, so the rule is unchanged. The tiled-over-streaming ratios where the streaming form won run from 1.02 to 2.17, not 1.2 to 2.2.

### 2. Generative models: the bounds of step 24 against the baselines

The record is `bench/results/kernel-bounds/generation.json`. Per model and weight size it holds a decoding bound (the median rate of a synthetic step that reads every weight once per token, random weights, 32 tokens per pass, five passes), a memory ceiling (the bytes per token over the 369.6 GB/s a streaming read reached on this machine, `machine.memory_bandwidth.streaming_read_probe`), a prompt pass over every request of the set, and a set bound (prompt passes plus the generated tokens at the decoding bound). Beside each stands the baseline rung at the same bits per weight with the generation-only figures the step-19 report derived. The weight layout is MLX's affine form, groups of 64 with one fp16 scale and offset, at 16, 8.5 and 4.5 bits per weight (`weight_layout`).

**The generation-only rate of a baseline** is the step-19 derivation: the median minus the sum of the per-request times to the first piece, which bounds the prefill from above. Where the baseline is Ollama, that sum is a cache hit (6.4 s on the 14B, 0.4 s on the 9B), so its generation-only rate and its prefill are not comparable with the rest; the rows say so and carry the step-19 cache-free bound (the warm-up run, the one run without cached prompts: 207.992 s for the 14B, 173.146 s for the 9B).

**qwen3.5:9b** (4 requests, prompts of 1 163 to 1 186 tokens, 6 344 generated tokens per run). Agreement is the share of 4 096 positions where the configuration's most likely token equals the original's (`bench/results/closeness/qwen3.5-9b/`).

| Weight size | Decode bound (spread) | Memory ceiling | Baseline generation-only at this size | Prompt pass vs. baseline prefill | Set bound vs. baseline median (spread) | Agreement of the comparison files at this size | Statement |
|---|---|---|---|---|---|---|---|
| bf16 (14.78 GiB) | 18.96 tok/s (0.83) | 23.23 tok/s | MLX bf16 19.56; llama.cpp bf16 18.2 | 13.199 s vs. 9.596 s (1.38×) | 347.861 s vs. MLX bf16 333.884 s (33.036) | llama.cpp 0.99683, MLX 0.99365 | ruled out with these routines; at the ceiling 286.3 s, 14.6 s inside what a lead needs (300.8 s) |
| q8 (7.85 GiB) | 31.99 tok/s (6.07) | 43.63 tok/s | MLX q8_g64 30.12; llama.cpp q8_0 24.7 | 13.760 s vs. 11.797 s (1.17×) | 212.066 s vs. MLX q8_g64 222.425 s (18.502) | llama.cpp 0.99243, MLX 0.98901 | ruled out with these routines (a lead needs under 203.9 s); at the ceiling 159.2 s against MLX q8_g64, but ruled out against Ollama's cached 156.016 s (needs under 142.5 s) |
| q4 (4.16 GiB) | 47.75 tok/s (3.85) | 82.07 tok/s | MLX q4_g64 48.93; llama.cpp q4_k_m 33.0; Ollama nvfp4 40.8 **on cached prompts** | 13.094 s vs. 11.588 s (1.13×) | 145.943 s vs. MLX q4_g64 141.235 s (5.261) | llama.cpp 0.94385, MLX 0.92236, **Ollama's file 0.94873** | ruled out with these routines (needs under 136.0 s); at the ceiling 90.4 s, 45.6 s inside |

Records: `generation.json` `models[0].sizes[*]`; baselines `bench/results/baseline/qwen3.5-9b/20261111T130659Z-mlx.json` (bf16), `…T130649Z-mlx.json` (q8_g64), `…T130644Z-mlx.json` (q4_g64), `…T130644Z-ollama.json`.

**ministral-3:14b** (2 requests, prompts of 11 456 and 11 431 tokens, 1 714 generated tokens per run).

| Weight size | Decode bound (spread) | Memory ceiling | Baseline generation-only at this size | Prompt pass vs. baseline prefill | Set bound vs. baseline median (spread) | Agreement of the comparison files at this size | Statement |
|---|---|---|---|---|---|---|---|
| bf16 (23.91 GiB) | 10.90 tok/s (0.96) | 13.42 tok/s | MLX bf16 10.64 (load per round); llama.cpp bf16 10.3 | 175.017 s vs. 80.808 s (2.17×) | 332.329 s vs. MLX bf16 241.942 s (50.256) | llama.cpp 0.99756, MLX 0.99219 | ruled out with these routines and at the ceiling (302.8 s against the 191.7 s a lead needs) |
| q8 (12.70 GiB) | 17.23 tok/s (2.04) | 23.82 tok/s | llama.cpp q8_0 15.17; MLX q8_g64 17.0 | 177.030 s vs. 89.848 s (1.97×) | 276.515 s vs. llama.cpp q8_0 202.868 s (1.188) | llama.cpp 0.99292, MLX 0.98901 | ruled out with these routines and at the ceiling (249.0 s against 201.7 s) |
| q4 (6.73 GiB) | 22.47 tok/s (8.97; passes 29.4, 28.9, 20.5, 22.5, 22.0) | 40.63 tok/s | **Ollama Q4_K_M 12.6 on cached prompts**; MLX q4_g64 25.0; llama.cpp q4_k_m 18.4 | 178.048 s vs. MLX 107.006 s (1.66×), llama.cpp 99.086 s (1.80×); Ollama's 6.445 s is a cache hit | 254.339 s vs. Ollama 142.762 s (39.952) as measured, cache-free bound 207.992 s; vs. MLX q4_g64 175.571 s (6.703) | llama.cpp 0.94336, MLX 0.91748, **Ollama's file 0.94360** | ruled out with these routines at every size; at the decode ceiling with this prompt pass 220.2 s, still above the 168.9 s a lead over MLX q4_g64 needs and the 102.8 s a lead over Ollama's cached figure needs |

Records: `generation.json` `models[1].sizes[*]`; baselines `bench/results/baseline/ministral-3-14b/20261111T182021Z-mlx.json` (bf16), `…T182007Z-llamacpp.json` (q8_0), `…T181959Z-ollama.json`, `…T181959Z-mlx.json` (q4_g64), `…T181959Z-llamacpp.json` (q4_k_m).

**The bf16 finding, plainly.** At bf16 the decoding bound equals the fastest baseline's generation-only rate on both models: 18.96 against MLX's 19.56 tokens per second on the 9B, 10.90 against MLX's 10.64 on the 14B. The kernel already reads the weights at 300 GB/s, 81 to 82 percent of what a streaming read reaches on this machine. The memory ceiling lies 19 percent above the baseline's rate on the 9B (23.23 against 19.56) and 26 percent above on the 14B (13.42 against 10.64). That is the whole room a perfect bf16 kernel would have, before any CPU stage, and before the prompt pass, which at bf16 takes 1.4 times the baseline's prefill on the 9B and 2.2 times on the 14B. On the 14B, even the ceiling rules a bf16 lead out against every rung but llama.cpp's own bf16. On the 9B, the ceiling would leave 14.6 s of 334 s against MLX bf16. The step-24 commit's "bf16 rules a decoding lead out on bandwidth alone" is the right conclusion for the 14B and slightly too strong for the 9B; with these routines it holds for both.

**Where the time goes at 4 bits.** The 9B's 4-bit decode reaches 215 GB/s, 58 percent of the probe's bandwidth, against 82 percent at bf16; the gap is the 371 dispatches per token (443 on the 14B), whose overhead stays fixed while the bytes per token shrink (`decode.dispatches_per_token`, `decode.share_of_probe_bandwidth`). Fusing the dispatches is step 55's work. The 14B's 4-bit decode spread of 8.97 tokens per second comes from two passes at 29 and three at 20 to 22; the record gives no cause, and the median is the figure of record.

**The prompt pass of the 14B is the decisive stage.** Its two prompts of 11 400 tokens take the kernels 175 to 178 s at every weight size, because the matrix form dequantises into the tile and the products run at fp32 whatever the weight size (`prompt_pass.requests[*].stages`: products 115 to 117 s, attention 64.5 to 65.5 s, of 180 to 183 s of GPU time). The competitors' prefill of the same prompts is bounded at 81 to 107 s (step-19 report, finding 4). The attention runs without the causal mask, every query against every key, which is twice the causal work (step 35's kernel); the products run at fp32 (step 32's switch). Both levers are in the plan; what they yield is not measured.

**Per model.** qwen3.5:9b: not ruled out. At 4 bits the memory ceiling leaves 45.6 s against MLX q4_g64 and 52.1 s against Ollama's cached figure, and the gap between bound and ceiling is dispatch overhead, which step 55 addresses. At 8 bits a lead over Ollama's measured figure is ruled out even at the ceiling (159.2 s against 142.5 s), so the 9B lead depends on a 4-bit configuration of asima's that passes the closeness bar (finding 3). ministral-3:14b: ruled out with these routines at every weight size, and at the decoding ceiling with this prompt pass. inference: a lead needs the prompt pass roughly halved (causal attention and fp16 products) and decoding near the 4-bit ceiling; that reaches about 130 s, below the 168.9 s a lead over MLX q4_g64 needs and the 190.1 s over llama.cpp q4_k_m, and not the 102.8 s a lead over Ollama's cached 142.762 s with its 39.952 s spread needs. No project that processes the prompts can reach that last figure: the competitors' prefill of the two prompts alone takes 81 to 107 s. The 14B's fate therefore rests on the cache ruling (finding 5, question 5) more than on any kernel.

### 3. The closeness bar for generated text

The spec proposes: accept a compressed configuration when its share of positions whose most likely next token equals the original's is at least the share reached by the files ax-k2-1 runs through Ollama (`## User Decisions Pending`, item 3). Both figures the bar needs are measured. The gap the protocol report foresaw for the 9B (item 11: mlx-lm might not load Ollama's nvfp4 blobs) did not occur: the record `bench/results/closeness/qwen3.5-9b/20261111T073431Z-ollama-default.json` carries `status: measured` through MLX's candidate `ollama-nvfp4`, and the 14B's Ollama blob is measured through llama.cpp's candidate `ollama-q4_k_m` (`…/ministral-3-14b/20261110T180948Z-ollama-default.json`). Nothing is unmeasurable, and the plan's clause for that case does not apply.

The figures, over 16 prompts and 4 096 positions per model; "outside ties" leaves out the positions where the reference's own bf16 rounding tied its two highest scores (59 on the 14B, 41 on the 9B):

| Model | Configuration | Equal share (positions) | Margin to Ollama's file | Outside ties | In top five | Prompts never differing of 16 |
|---|---|---|---|---|---|---|
| ministral-3:14b | **Ollama's file, Q4_K_M** | **0.94360** (3 865) | the bar | 0.95095 | 0.99951 | 0 |
| | llama.cpp q4_k_m | 0.94336 (3 864) | −1 position | 0.95046 | 0.99927 | 0 |
| | MLX q4_g64 | 0.91748 (3 758) | −107 | 0.92420 | 0.99756 | 0 |
| | MLX q8_g64 | 0.98901 (4 051) | +186 | 0.99455 | 1.00000 | 0 |
| | llama.cpp q8_0 | 0.99292 (4 067) | +202 | 0.99752 | 1.00000 | 4 |
| | MLX bf16 | 0.99219 (4 064) | +199 | 0.99728 | 1.00000 | 1 |
| | llama.cpp bf16 | 0.99756 (4 086) | +221 | 0.99950 | 1.00000 | 9 |
| qwen3.5:9b | **Ollama's file, nvfp4** | **0.94873** (3 886) | the bar | 0.95314 | 0.99951 | 0 |
| | llama.cpp q4_k_m | 0.94385 (3 866) | −20 | 0.94895 | 0.99927 | 0 |
| | MLX q4_g64 | 0.92236 (3 778) | −108 | 0.92700 | 0.99683 | 0 |
| | MLX q8_g64 | 0.98901 (4 051) | +165 | 0.99236 | 1.00000 | 3 |
| | llama.cpp q8_0 | 0.99243 (4 065) | +179 | 0.99630 | 1.00000 | 5 |
| | MLX bf16 | 0.99365 (4 070) | +184 | 0.99729 | 1.00000 | 4 |
| | llama.cpp bf16 | 0.99683 (4 083) | +197 | 0.99877 | 1.00000 | 4 |

Records: `bench/results/closeness/ministral-3-14b/20261110T180948Z-llamacpp-{bf16,q8_0,q4_k_m}.json`, `…T180948Z-ollama-default.json`, `…/20261111T073729Z-mlx-{bf16,q8_g64,q4_g64}.json`; `bench/results/closeness/qwen3.5-9b/20261110T175206Z-llamacpp-*.json`, `…/20261111T073431Z-mlx-*.json`, `…T073431Z-ollama-default.json`. The 14B's "prompts never differing" for llama.cpp bf16 is 9 by the records' `first_differing_position` (the step-19 report wrote 10).

**Tie treatment.** The reference's tie positions move every figure by 0.3 to 0.7 percentage points and change the order of the rungs in no case; the margins outside ties have the same signs. Whether the bar is read with or without ties changes which rungs pass in no case either.

**The candidate bars, numbered, with what each admits and what asima then has to beat.** Ollama takes part whatever its closeness (spec, `## Measurement protocol`, step 4), so its figure is in the comparison under every bar. The figure to beat is the lowest median among Ollama and the admitted rungs of llama.cpp and MLX; the second column of each pair is the figure if the user rules that the cache is defeated and Ollama's sessions are repeated (finding 5), where Ollama's cache-free time is only bounded (≤ 207.992 s and ≤ 173.146 s) and a repeat would measure it.

| Bar | Admits (both models unless stated) | 9B: figure to beat, cache stands / defeated | 14B: figure to beat, cache stands / defeated |
|---|---|---|---|
| **1. As proposed:** equal share at least Ollama's file's (0.94360 / 0.94873) | both projects' 8-bit and bf16 rungs; no 4-bit rung (llama.cpp q4_k_m misses by 1 position on the 14B, 20 on the 9B) | Ollama 156.016 s / Ollama ≤ 173.146 s (MLX q8_g64 222.425 s is the fastest admitted ladder rung either way) | Ollama 142.762 s / llama.cpp q8_0 202.868 s, or Ollama if its cache-free time is lower |
| **2. As proposed with a tolerance** of half a percentage point (20 of 4 096 positions) | as 1, plus llama.cpp q4_k_m on both models; MLX q4_g64 stays out (−2.6 points) | Ollama 156.016 s / Ollama ≤ 173.146 s (llama.cpp q4_k_m 202.329 s is slower) | Ollama 142.762 s / llama.cpp q4_k_m 192.217 s, or Ollama |
| **3. As proposed, measured outside the tie positions** (0.95095 / 0.95314) | the same rungs as 1 | as 1 | as 1 |
| **4. A fixed bar of 0.99** (the published weights' own arithmetic lies at 0.992 to 0.998) | llama.cpp bf16 and q8_0, MLX bf16; MLX q8_g64 misses (0.98901) | Ollama 156.016 s / Ollama ≤ 173.146 s | Ollama 142.762 s / llama.cpp q8_0 202.868 s, or Ollama |
| **5. A bar every measured rung passes** (for example 0.90, or "in top five" at least 0.995) | every rung of both ladders | MLX q4_g64 141.235 s / the same | Ollama 142.762 s / MLX q4_g64 175.571 s, or Ollama |

**What the bar means for asima itself.** asima's own configurations must pass the same bar (step 54; spec C3 and C7). The step-24 kernel implements the affine group-64 layout that MLX's q4_g64 and q8_g64 rungs were measured with, chosen so that "their closeness figures predict what the conversion of step 54 reaches" (commit `7807b67`). Those figures are 0.91748 and 0.92236 at 4 bits and 0.98901 at 8 bits. Under bars 1 to 4, a 4-bit configuration of asima in that layout would not pass, and asima would run at 8 bits, where finding 2 rules the 9B lead out against Ollama's 4-bit figure even at the memory ceiling. A 4-bit configuration that passes bar 1 needs a quantisation at least as good as Ollama's files, which are llama.cpp's Q4_K_M (super-blocks with a second level of scales; about 5 bits per weight by its file size, 8.24 GB for the 14B against 25.67 GB at bf16) and NVIDIA's nvfp4 (fp4 codes with an 8-bit float scale per block of 16, by the format's public definition): both are own-code work for step 54 and both change `qlinear`'s data layout. Under bar 5 the affine 4-bit layout passes as it stands.

**What the bar means for the 16 GB tier.** The 14B's weights take 23.91 GiB at bf16, 12.70 GiB at 8.5 bits and 6.73 GiB at 4.5 bits, with a key-value cache of 1.75 GiB at the set's prompt length (`generation.json` `sizes[*].weights_bytes`, `kv_cache_bytes`). Within 12 GiB, only the 4-bit size fits (8.47 GiB before activations). inference, from those bytes: the budget admits at most about 6.5 bits per weight for the 14B. So under bars 1 to 4, the 14B has a configuration that both passes and fits only if step 54's 4- to 6-bit scheme reaches Ollama's figure; the spec foresaw exactly this ("the choice decides whether the 14B model can run on a 16 GB Mac at all"). Under bar 5 the fit is trivial. The 9B fits at 8 and at 4 bits under every bar.

**Recommendation, marked as such: bar 1, the proposal as written.** It states the one thing the user's pipeline can hold onto: asima's generated text is no further from the original than what ax-k2-1 ships today. It is measured, the tie question does not change it, and a tolerance (bar 2) changes the figure to beat in no case while weakening the statement. Bar 5 makes the closeness test say nothing: every measured rung passes, including ones where every prompt diverges from the original within the first 50 tokens. The cost of bar 1 is plain and is the user's to accept: step 54 has to build a 4-bit scheme at Q4_K_M or nvfp4 quality, not the affine form the kernel carries today, and until that exists the 9B lead and the 14B's 12 GiB fit are both open.

### 4. The memory reading

**What the probes measured.** Step 4 (`bench/results/probes/readers.json`, 2026-11-09) measured two readings of one process, the peak footprint (`ri_lifetime_max_phys_footprint`) and the resident size (`ri_resident_size`, peak from `ru_maxrss`): a GPU buffer of 512 MiB filled on the GPU raised the footprint by 512 MiB and the resident size by 128 KiB; a file of 256 MiB mapped read-only and read by the CPU raised the resident size by 256 MiB and the footprint by 128 KiB. Step 20 (`bench/results/probes/mapped_buffer.json`, 2026-11-12) measured asima's layout: a file of 1 GiB mapped read-only, wrapped as a GPU buffer without a copy (the wrap succeeded, `wrap_of_read_only_mapping.succeeded: true`) and read by the GPU, beside a Metal buffer of 1 GiB filled on the GPU. Known size 2.000 GiB.

| Reading | Growth in asima's layout (GPU alone has read both) | Verdict | Growth after the CPU read every word of both | Verdict |
|---|---|---|---|---|
| peak footprint | 1.005 GiB | undercounts by the mapping | 2.006 GiB | matches |
| resident size | 0.005 GiB | undercounts by both | 2.005 GiB | matches |
| the larger of the two | 1.005 GiB | undercounts | 2.006 GiB | matches |
| the sum of the two | 1.010 GiB | undercounts | 4.011 GiB | overcounts, counts both twice |

Record: `mapped_buffer.json` `asima_layout.readings` and `after_cpu_reads.readings`; the stage table `stages[*]` shows the footprint stepping up by 1.005 GiB at `gpu_fill` and by a further 1.0 GiB only at `cpu_read_mapping`.

**Which reading counts asima's layout in full: none of the per-process readings.** The weights the GPU alone reads appear in no counter of the process. The system tools work without `sudo` and confirm it: `vmmap --summary` lists the mapped file as 1.1 GiB virtual and 528 KiB resident, `footprint` lists the Metal buffer as 1 029 MB dirty under "IOAccelerator (graphics)" and the mapped file as 528 KB clean (`system_tools.vmmap_summary`, `system_tools.footprint`). The plan's second branch, "the footprint plus the file-backed resident pages", therefore also undercounts: 1.005 GiB plus 528 KiB. The reading that matches is the peak footprint plus the size of the mapped files: 1.005 + 1.000 = 2.005 GiB against 2.000 known. asima knows those sizes exactly, because it maps the files itself. inference: the pages the GPU reads are physically present while it reads them, so a 16 GB machine must hold them whether or not a per-process counter attributes them; the probe shows that no counter does.

**The options of `## Open Questions`, with what each reports for the probe's known 2.000 GiB, and what each says about the baseline's 12 GiB table** (step-19 report, finding 4; the sums and the file sizes are `extract_memory.py` and `gate_figures.py`):

| Option | Probe, asima's layout | Baseline 14B within 12 GiB | Baseline 9B within 12 GiB |
|---|---|---|---|
| **1. Peak footprint** | 1.005 GiB, undercounts | llama.cpp all three rungs (2.93 GiB, the mapped gguf is not counted), Ollama (9.93) | llama.cpp all three, MLX q4_g64 and q8_g64; Ollama misses by 0.11 GiB |
| **2. Resident size** | 0.005 GiB, undercounts | llama.cpp q4_k_m (10.51), MLX q4_g64 (7.78); Ollama misses (15.58) | every rung but llama.cpp bf16 (17.71); MLX bf16 reads 4.42 |
| **3. The larger of the two** (the session-mode rule of `protocol.py`, the plan's proposal until its second revision) | 1.005 GiB, undercounts | llama.cpp q4_k_m alone (10.51) | llama.cpp q4_k_m and q8_0, MLX q4_g64 and q8_g64 |
| **4. The sum of the two**, as an upper bound | 1.010 GiB, undercounts in asima's layout; overcounts once the CPU has read the weights | none (llama.cpp q4_k_m 13.44) | llama.cpp q4_k_m (6.89) and q8_0 (10.47), MLX q4_g64 (11.89) |
| **5. Footprint plus file-backed resident pages** (`vmmap`) | 1.006 GiB, undercounts | not recorded for the baseline | not recorded |
| **6. Peak footprint plus the bytes of the files mapped and wrapped as GPU buffers** | **2.005 GiB, matches** | llama.cpp q4_k_m 10.60 (2.93 + 7.67 GiB of gguf), q8_0 16.30, bf16 28.10; Ollama's blobs were not sized; MLX loads into Metal buffers the footprint already counts, so the file term is zero for it: as option 1 | llama.cpp q4_k_m 6.24, q8_0 9.97, bf16 18.00; MLX as option 1 |

Two readings corroborate option 6 against the records. For llama.cpp, which maps its file and touches it from the CPU, option 6 reproduces the resident size within 0.2 GiB on every rung (10.60 against 10.51, 16.30 against 16.12, 28.10 against 28.12 on the 14B; 6.24 against 6.04, 9.97 against 9.62, 18.00 against 17.71 on the 9B): the resident size counts the mapped weights there because the CPU read them, and option 6 counts them from the file. For asima the CPU never reads them, and the file term is the only way to count them. The step-19 warnings stand: llama.cpp's footprint ignores its mapped weights (2.93 GiB for 27 GB of bf16), and MLX's footprint carries a heap far above its weights (30.28 GiB for 25 GB of bf16 files).

**Recommendation, marked as such: option 6.** The reading held against the budgets of C8 is the peak footprint of the asima process plus the bytes of the files it has mapped and wrapped as GPU buffers for the model. It never undercounts asima's layout (the probe matches to 5 MiB), it overcounts nothing as long as the weights are used where they lie, which `### GPU routines` prescribes, and if a later configuration copies weights into Metal buffers those bytes move into the footprint and the file term drops, so the rule stays right. The harness has both halves: the readers of step 4 give the footprint, and asima's adapter records the model files (step 31). The comparison projects need no reading of their own; C8 asks for asima's peak memory, and their table stays informational under the three recorded readings. What the ruling fixes for the generative models, by weights and cache alone (`gate_figures.py`): the 9B fits at 8 bits (7.89 GiB) and 4 bits (4.19 GiB); the 14B fits at 4 bits only (8.47 GiB; 8 bits is 14.45 GiB).

### 5. The gate, model by model

| Model | Statement | Basis |
|---|---|---|
| all-MiniLM-L6-v2 | not ruled out; proves nothing | 0.033 to 0.079 s of headroom, the size of the session drift |
| bge-small-en-v1.5 | ruled out with these routines | bound 1.13× the baseline; the one encoder where an fp16 gain of the size MLX shows would close the gap |
| multilingual-e5-base | ruled out with these routines | 1.39× |
| bge-m3 | ruled out with these routines | 1.50×; MLX's f16 products run above 7 TFLOP/s on this set, the fp32 tile peaks at 5.8 |
| snowflake-arctic-embed-m-v2.0 | not ruled out; the only competitor is ONNX Runtime on the CPU | 25.6 s of headroom; proves nothing about GPU parity |
| Qwen3-Embedding-0.6B | ruled out with these routines | 1.50×; the bound carries three stand-ins that cost more than the real ops |
| sat-3l-sm | ruled out with these routines | 1.32×; attention is 24 % here, the 512-token windows |
| xlm-roberta-base-mapa_coarse-ner | ruled out with these routines | 1.42×; attention 25 % |
| bge-m3-zeroshot-v2.0-c | ruled out with these routines | 1.35×; products are 92 % of the time |
| qwen3.5:9b | not ruled out | at 4 bits the ceiling leaves 45.6 s against MLX q4_g64; needs a 4-bit configuration that passes the bar and the dispatch fusing of step 55 |
| ministral-3:14b | ruled out with these routines at every weight size | prompt pass 1.7 to 2.2× the competitors' prefill; against Ollama's cached figure no prompt-processing project can win |

"Ruled out with these routines" is a statement about the kernels of steps 21 to 24 at fp32 activations, not about asima. The spec's rule (`## User Decisions Pending`, item 8 and 9: a lead is required for every model of a part, and a missing lead on one halts the part) makes the encoder part's continuation a decision about all nine models together, which is why question 1 below is put per part and not per model.

## Implications

**The encoder part is not decided by these records, but the fp32 route is exhausted.** The products run at 83 to 94 percent of the fp32 tile's measured peak, so the 1.13 to 1.50 the seven models need cannot come from the fp32 path. It has to come from fp16 activations and from whatever the fp16 SIMD-group matrix path yields on this GPU, which step 32 is the first step to measure. The comparison projects' own f32-to-f16 gains (1.19 to 1.26 under MLX) are smaller than six of the seven gaps. We state that as the risk the user takes by continuing: step 32's interim comparison is the first real measurement, and if the fp16 path recovers less than the gap, the encoder part's lead is out of reach on six models and the spec's rule halts the part there.

**The generative part splits.** The 9B can be won at 4 bits if asima's 4-bit configuration passes the bar and the dispatch overhead falls; at 8 bits it cannot be won against Ollama's figure. The 14B cannot be won with these routines, and against Ollama's cached figure it cannot be won by any project that processes the prompts. The cache ruling decides whether the 14B is a kernel problem (prompt pass against MLX's 175.6 s) or a closed question.

**The closeness bar and the memory reading are linked through the 14B.** Under the bar as proposed, the 14B's only 12 GiB configuration is a 4- to 6-bit one at Ollama's quality, which step 54 has to build; under a bar every rung passes, the fit is trivial and the quality statement is empty. The memory reading does not change which weight sizes fit (the weights dominate), but without option 6 asima's budget record would undercount the weights by their whole size.

**The step-24 kernel layout is a consequence of the bar, not a given.** The affine group-64 layout was chosen because MLX's figures predict it; under bars 1 to 4 those figures fail at 4 bits. If the user rules for bar 1, step 54's scheme is a different layout, and `qlinear`'s staging changes with it. That is step 54's work by the plan's own wording ("to the ruling the user gave"); it is named here so that the ruling is taken with its cost in view.

## Recommendations

1. **User, at this gate:** answer the five questions under `## Open Questions`. Our recommendations stand beside each, marked.
2. **Orchestrator, after the rulings:** carry the closeness ruling into the spec's `## User Decisions Pending` item 3 and the plan's `## Open Questions`; carry the memory ruling into the plan's `## Open Questions` ("Which memory reading is held against the budgets of C8"); record both in the work item's `## The user's words`; move the Ollama issue by the ruling (its acceptance names both outcomes).
3. **Implementation-planner, if bar 1 is ruled:** step 54's scheme has to reach Ollama's figures at 4 to 6 bits, and `qlinear`'s layout follows it; the plan's `## Data Structures` and step 24's layout statement should say so before step 54 starts. If the cache is defeated, the two Ollama sessions are repeated under step 18's procedure (about 51 minutes of machine time, from the step-19 report's `gpu.wall_seconds`).
4. **Code-implementer, step 32, if the encoder part continues:** the stage timers should report the products' rate in TFLOP/s per model beside the fp16 switch, so that the interim comparison says whether the fp16 path reaches the rate MLX's products run at (above 7 TFLOP/s on bge-m3), not only whether the total moved.
5. **No action:** the two tiled wins at length 64 in the attention sweep and the bimodal 4-bit decode passes of the 14B are recorded here so that nobody re-investigates them; neither changes a figure of record.

## Filed Issues

None. The three rulings are tracked already (the spec's `## User Decisions Pending` item 3, the plan's `## Open Questions`, the open issue `261112-0706-ollamas-timed-figures-carry-a-prompt-cache-hit-on-every-run-which-the-request-design-was-meant-to-prevent.md`), so no decision record is filed beside them; the wording corrections to the step-23 and step-24 commit messages (finding 1, the sweep; finding 2, the bf16 statement) are corrections to messages, not defects in code or records.

## Sources

**Records read by script** (`/Users/kai/.fusion-tmp/c73c0e62/step25/`, see `## Scope`): `bench/results/kernel-bounds/encoders.json`; `bench/results/kernel-bounds/generation.json`; `bench/results/baseline/<model>/*.json` (the 38 timed records of the encoder and generative sessions, 24 and 14); `bench/results/closeness/ministral-3-14b/*.json` and `bench/results/closeness/qwen3.5-9b/*.json` (14 generative records); `bench/results/probes/readers.json`; `bench/results/probes/mapped_buffer.json`; the sizes of `bench/vendor/gguf/*.gguf` and `bench/vendor/mlx/*/*.safetensors`.

**Documents:** `261112-0706-baseline-of-the-comparison-projects.md` (findings 1 to 6, the prefill and cache-free derivations, the 12 GiB table); `261109-1831-request-sets-and-comparison-protocol.md` `### (e)` and `### Disagreements and defects` item 11; `261109-1521-spec-apple-silicon-inference-runtime-v1.md` `## Measurement protocol`, C3, C7, C8, `## User Decisions Pending`; `261109-1644-plan-apple-silicon-inference-runtime-v1.md` steps 20 to 25, 32, 43, 54 to 57, `### GPU routines`, `### Weight precision and compression`, `## Open Questions`; `261109-1629-apple-silicon-inference-runtime-v1.md` `## The user's words`; the open issue named above.

**Code and commits:** `bench/harness/readers.py` header (the probe findings as the readers record them); `runtime/src/gpu/routines/linear.rs` header (the tile measurement, 5.8 TFLOP/s at the best shape); `runtime/src/gpu/routines/qlinear.rs` header (the vector form at 374 to 386 GB/s on the lm-head shape, a figure of the module header and of no record under `bench/results/`); commit messages `51f7ab0` (step 21), `b9a31bd` (step 22), `3667b1b` (step 23), `7807b67` (step 24), for the executors' claims checked here.

**Figures in the commit messages that the records do not carry as stated:** step 23's "linear products take 77 to 88 percent" reads 73 to 92 percent in the record; step 23's "streaming wins at every length" has two tiled wins of 56 sweep points, and its "1.2 to 2.2 times" is 1.02 to 2.17 where the streaming form won; step 24's "ceiling only twenty percent above" is 19 percent on the 9B and 26 percent on the 14B; step 24's "bf16 rules a decoding lead out on bandwidth alone" holds at the ceiling for the 14B and leaves 14.6 s on the 9B; step 24's "374 to 386 GB/s on the lm head" is in the module header and in no result file.

## Open Questions

The five questions of this gate, for the user. Each carries its options; a recommendation is marked where we have one.

- [ ] **1. Encoder part: does the work continue, for all nine models?** The bound rules a lead out with the fp32 routines on seven of nine; the fp32 path is at its measured peak; the lever is step 32's fp16 switch, unmeasured for asima, and the comparison projects' own f16 gains are smaller than six of the seven gaps.
  1. Continue for all nine through step 32 and treat its interim comparison on all-MiniLM-L6-v2 and bge-small-en-v1.5 as the next gate, with the products' rate reported (**recommended**: it is the first measurement of the real path, and the two models it times include the one with the smallest gap and the one with no gap).
  2. Continue for all-MiniLM-L6-v2 and snowflake-arctic-embed-m-v2.0 alone (the two the bound does not rule out). Forecloses the encoder part as the spec defines it, since a missing lead on any model halts the part; it would be a change of the spec's model set.
  3. Stop the encoder part. Forecloses version 1's encoder half on an fp32 bound alone.
- [ ] **2. Generative part: does the work continue, for which models?** The 9B is not ruled out at 4 bits; the 14B is ruled out with these routines and, against Ollama's cached figure, for any project that processes the prompts.
  1. Continue for both; the 14B's prompt pass is re-judged at step 55 with the causal kernel and the fp16 products in place, and the cache ruling (question 5) decides what it has to beat (**recommended**, contingent on question 5 being ruled for option 2 there; under its option 1 the 14B's figure to beat is 102.8 s and we would then recommend option 2 here).
  2. Continue for the 9B alone; the 14B stays in the model set for C2 to C7 without a lead claim. Forecloses the 14B's C3.5 criterion for version 1.
  3. Stop the generative part. Forecloses version 1's generation half.
- [ ] **3. The closeness bar for generated text** (spec, `## User Decisions Pending`, item 3; needed before step 54). The measured figures are finding 3; the figure asima then has to beat is the table there.
  1. As proposed: equal share at least Ollama's file's, 0.94360 for the 14B and 0.94873 for the 9B (**recommended**). Admits 8-bit and bf16 rungs only; asima's 4-bit then needs a scheme at Q4_K_M or nvfp4 quality, and the 14B's 12 GiB fit depends on it.
  2. As proposed with a tolerance of half a percentage point. Also admits llama.cpp q4_k_m; changes the figure to beat in no case.
  3. As proposed, outside the reference's tie positions. Same admissions as 1.
  4. A fixed bar of 0.99. Admits llama.cpp bf16 and q8_0 and MLX bf16; forecloses every 4-bit configuration of asima's and so the 14B on 16 GB.
  5. A bar every measured rung passes (0.90, or top-five at least 0.995). The 9B's figure to beat becomes MLX q4_g64 at 141.235 s; the closeness test then excludes nothing that was measured.
- [ ] **4. The memory reading held against the budgets of C8** (plan, `## Open Questions`; needed before step 43). The probe figures are finding 4.
  1. Peak footprint. Undercounts asima's mapped weights by their whole size.
  2. Resident size. Counts neither the mapped weights the GPU reads nor the Metal buffers.
  3. The larger of the two. Undercounts asima's layout by the weights.
  4. The sum of the two, as an upper bound. Undercounts asima's layout; overcounts once the CPU has read the weights.
  5. Footprint plus the file-backed resident pages from `vmmap`. Undercounts: 528 KiB resident for a 1 GiB mapping the GPU read in full.
  6. Peak footprint plus the bytes of the files asima has mapped and wrapped as GPU buffers (**recommended**: matches the probe to 5 MiB, overcounts nothing while weights are used where they lie, and the harness holds both halves).
- [ ] **5. Ollama's cached figures** (issue `261112-0706-ollamas-timed-figures-carry-a-prompt-cache-hit-on-every-run-which-the-request-design-was-meant-to-prevent.md`; bites at step 56). Ollama's server served 11 869 of 11 870 prompt tokens from its cache in every timed run of the 14B, so its 142.762 s excludes the prompt processing every other row contains; the cache-free warm-up bounds are 207.992 s (14B) and 173.146 s (9B).
  1. The figures stand, as "as ax-k2-1 runs it" (spec, `## Measurement protocol`, step 4); `docs/measurement.md` states that Ollama's generative figures are cached-prompt figures. Forecloses the 14B's lead for every project that processes the prompts, asima included: a lead would need under 102.8 s against a prefill that alone takes the competitors 81 to 107 s.
  2. The adapter defeats the cache between rounds (a per-round nonce in the system message, or a server restart per round), the two Ollama sessions are repeated, and the new records show no cached prompt beyond the shared system message (**recommended**: it restores "same work for every project", spec step 3, and the request design's own intent; the cost is about 51 minutes of machine time and the question of whether a nonce is still "as ax-k2-1 runs it", which the user settles with this choice).

## Addendum after the ruling of 2026-11-12

The user ruled the five questions of `## Open Questions` on 2026-11-12 (work item `261109-1629-apple-silicon-inference-runtime-v1.md` `## The user's words`, the last bullet: "1:1 2:1 rest gemeinsam durchgehen, unklar", then "alle wie empfohlen"). The body above was the gate's input as it was ruled on and is not rewritten. This addendum records the five rulings and restates, with the figures the ruling of question 5 produced, what changes in findings 2, 3 and 5 and in the bar table of finding 3. Every figure is read from the record it names or computed from the named fields of one; the script is `/Users/kai/.fusion-tmp/c73c0e62/ollama-repeat/ollama_repeat.py` (stdlib only, read-only), with its output `figures.txt` beside it.

**The five rulings, one line each.**

- 1.1: the encoder part continues for all nine models through step 32, whose interim comparison is the next gate.
- 2.1: the generative part continues for both models; the 14B's prompt pass is re-judged at step 55 with the causal kernel and the fp16 products in place.
- 3.1: the closeness bar for generated text is bar 1 of finding 3, an equal share at least that of Ollama's file (0.94360 for ministral-3:14b, 0.94873 for qwen3.5:9b); it admits the 8-bit and bf16 rungs of llama.cpp and MLX and no 4-bit rung, and binds asima's own configurations at step 54.
- 4.6: the memory reading held against the budgets of C8 is the peak footprint plus the bytes of the files asima has mapped and wrapped as GPU buffers (option 6 of finding 4).
- 5.2: Ollama's cached figures do not stand; the adapter defeats the prompt cache between rounds and the two Ollama generative sessions are repeated (issue `261112-0706-ollamas-timed-figures-carry-a-prompt-cache-hit-on-every-run-which-the-request-design-was-meant-to-prevent.md`, branch (b), closed at commit `39dc823`).

**What the repeat measured.** Commit `39dc823` makes the Ollama adapter unload the runner (`keep_alive` 0) and load it again (`keep_alive` −1) before every timed run and before the streamed pass, outside the timed window, with the prompt bytes and the request body unchanged, and makes it refuse a run whose cached prompt tokens exceed the shared system message's (`settings.server.prompt_cache` of the repeated records). The repeated records: `bench/results/baseline/ministral-3-14b/20261112T194400Z-ollama.json`, median 203.333 s, spread 30.344 s, time to the first piece 52.255 s (51.173 s and 53.338 s per request), 0 and 30 cached prompt tokens in every timed run; `bench/results/baseline/qwen3.5-9b/20261112T190949Z-ollama.json`, median 169.718 s, spread 13.499 s, first piece 3.089 s (2.874 s to 3.165 s per request), 0, 0, 28 and 28 cached in every run. The cached figures the body cites (142.762 s with 39.952 s of spread and a first piece of 3.223 s; 156.016 s with 13.491 s and 0.076 s) are superseded; the step-19 report `261112-0706-baseline-of-the-comparison-projects.md` was revised the same day and carries the repeated figures in its finding 4. Two caveats of the repeated sessions, stated there and repeated here: each held Ollama alone, without alternation with llama.cpp and MLX (`session.projects: ["ollama"]`), and Ollama's runner enters every timed run cold, having served no request since its reload, where the other two projects' processes enter theirs warm; the probe of 2026-11-12 found no measurable first-request cost beyond the prompt processing itself (`bench/harness/adapters/ollama.py` header, "How the reload is treated"). The 14B's spread of 30.344 s is set by rounds 1, 2 and 10 (231.763 s, 217.377 s, 212.660 s; the other seven runs lie between 201.419 s and 206.052 s, `run_seconds`), which matters below because the lead rule subtracts the whole spread.

**Finding 2, restated.** Ollama's prefill and generation-only figures are now derived as for every other row (median minus the sum of `first_piece_seconds.per_request`): 14B prefill bound 104.511 s, 51.4 % of the median, generation-only 98.822 s, 17.3 tokens per second over 1 714 tokens; 9B prefill bound 12.216 s, 7.2 %, generation-only 157.503 s, 40.3 tokens per second over 6 344 tokens. The cache-free bounds the body carries (207.992 s and 173.146 s, from the warm-up runs) are withdrawn; both measured medians lie inside them. The rows of the two tables that named Ollama change as follows, the bounds and ceilings of `generation.json` unchanged; "needs under" is the baseline median minus its spread, as `## Scope` defines the lead rule.

qwen3.5:9b, against Ollama's repeated 169.718 s (a lead beyond variation needs under 156.219 s):

| Weight size | Set bound | Set at the ceiling | Against Ollama, as the body had it (cached, needs under 142.525 s) | Against Ollama, repeated |
|---|---|---|---|---|
| bf16 | 347.861 s | 286.292 s | ruled out at both | ruled out at both (by 191.642 s and 130.073 s) |
| q8 | 212.066 s | 159.161 s | ruled out at the ceiling by 16.6 s | ruled out with these routines (by 55.847 s); at the ceiling ruled out by 2.942 s |
| q4 | 145.943 s | 90.394 s | ruled out with these routines by 3.4 s; the ceiling 52.1 s inside | **not ruled out with these routines**: the bound is 10.276 s inside; the ceiling leaves 65.825 s |

The 9B's decode bound at 4 bits (47.75 tokens per second) is 1.19 times Ollama's measured generation-only rate (40.3), the ceiling 2.04 times; the prompt pass of 13.094 s is 1.07 times Ollama's prefill bound of 12.216 s. Against MLX q4_g64 (141.235 s, needs under 135.975 s) nothing changes, but MLX q4_g64 is a 4-bit rung the ruled bar does not admit, so under ruling 3.1 the 9B comparison is against Ollama's figure, and the "per model" statement reads: at 4 bits a lead is not ruled out with these routines (10.3 s of room against the bound, 65.8 s at the ceiling); at 8 bits it is ruled out even at the ceiling, by 2.9 s instead of the body's 16.7 s; so the 9B lead still depends on a 4-bit configuration of asima's that passes the bar (step 54) and on the dispatch fusing of step 55, and no longer on the cache.

ministral-3:14b, against Ollama's repeated 203.333 s (needs under 172.989 s) and llama.cpp q8_0's 202.868 s (needs under 201.680 s):

| Weight size | Set bound | Set at the ceiling | Against Ollama, as the body had it (cached, needs under 102.810 s) | Against Ollama, repeated | Against llama.cpp q8_0 |
|---|---|---|---|---|---|
| bf16 | 332.329 s | 302.761 s | ruled out at both | ruled out at both (by 159.339 s and 129.772 s) | ruled out at both (130.648 s, 101.080 s) |
| q8 | 276.515 s | 248.977 s | ruled out at both | ruled out at both (103.526 s, 75.988 s) | ruled out at both (74.835 s, 47.297 s) |
| q4 | 254.339 s | 220.238 s | ruled out at both; "no prompt-processing project can reach 102.8 s" | ruled out at both (81.350 s, 47.2 s) | ruled out at both (52.659 s, 18.6 s) |

The 14B's verdict sentence stands: ruled out with these routines at every weight size, and at the decoding ceiling with this prompt pass. What a lead needs changes. The body's inference, that a prompt pass roughly halved (causal attention, fp16 products) with decoding near the 4-bit ceiling reaches about 130 s, now lies below every target: 168.868 s against MLX q4_g64 (a 4-bit rung, not admitted), 172.989 s against Ollama's repeated figure with its spread, 190.106 s against llama.cpp q4_k_m (not admitted), 201.680 s against llama.cpp q8_0 (the lowest admitted median). The clause "no project that processes the prompts can reach that last figure" is withdrawn: Ollama processes the prompts and takes 203.333 s, with a prefill bound of 104.511 s against the kernels' prompt pass of 178.048 s (1.70 times). The 14B is therefore the kernel question the body named as the other branch (the prompt pass against a prefill of 81 to 107 s), and ruling 2.1 re-judges it at step 55. Under the ruled bar the figure to beat is llama.cpp q8_0's 202.868 s; the binding target under the lead rule is nevertheless Ollama's, 172.989 s, because Ollama's 30.344 s spread is subtracted whole, where llama.cpp q8_0's spread is 1.188 s.

**Finding 3, restated under ruling 3.1.** The figure asima has to beat per model is the lowest median among Ollama's repeated figure and the admitted rungs (the 8-bit and bf16 rungs of both projects):

- ministral-3:14b: **llama.cpp q8_0, 202.868 s** (spread 1.188 s; `bench/results/baseline/ministral-3-14b/20261111T182007Z-llamacpp.json`). Ollama's 203.333 s is 0.465 s behind it, within variation; the other admitted rungs are MLX q8_g64 206.299 s, MLX bf16 241.942 s (load per round) and llama.cpp bf16 265.593 s. A lead beyond variation needs under 201.680 s against llama.cpp q8_0 and under 172.989 s against Ollama.
- qwen3.5:9b: **Ollama, 169.718 s** (spread 13.499 s; rung `default`, the nvfp4 file under the `mlx` runner; `bench/results/baseline/qwen3.5-9b/20261112T190949Z-ollama.json`). The next admitted rung is MLX q8_g64 at 222.425 s, 52.706 s behind, beyond variation. A lead beyond variation needs under 156.219 s.

The bar table's two "cache defeated" entries of bar 1 resolve so: the 9B's "Ollama ≤ 173.146 s" is Ollama 169.718 s measured; the 14B's "llama.cpp q8_0 202.868 s, or Ollama if its cache-free time is lower" is llama.cpp q8_0 202.868 s, since Ollama's measured 203.333 s is not lower. For the record, the other bars' second columns resolve the same way from the same records: bar 2 gives Ollama 169.718 s and llama.cpp q4_k_m 192.217 s; bars 3 and 4 give what bar 1 gives; bar 5 gives MLX q4_g64 141.235 s and MLX q4_g64 175.571 s. What the bar means for asima's own 4-bit scheme and for the 16 GB tier is unchanged by the repeat.

**Finding 5, the two generative rows restated.**

| Model | Statement | Basis |
|---|---|---|
| qwen3.5:9b | not ruled out | under the ruled bar the figure to beat is Ollama's 169.718 s; at 4 bits the set bound of 145.943 s is 10.276 s inside the 156.219 s a lead needs and the ceiling leaves 65.825 s; at 8 bits the ceiling is 2.942 s outside; needs a 4-bit configuration that passes the bar and the dispatch fusing of step 55 |
| ministral-3:14b | ruled out with these routines at every weight size | prompt pass 1.7 to 2.2 times the competitors' prefill, Ollama's now among them (178.048 s against 104.511 s); the figure to beat is llama.cpp q8_0's 202.868 s, the lead-rule target 172.989 s set by Ollama's spread; the clause "against Ollama's cached figure no prompt-processing project can win" is withdrawn |

**Two consequences outside the three findings.** `## Implications` said the cache ruling decides whether the 14B is a kernel problem or a closed question: it is the kernel problem. Recommendation 3's cost estimate for the repeat (about 51 minutes) came out at 2 083.6 s and 1 689.2 s of wall time (`gpu.wall_seconds` of the two repeated records), about 63 minutes together. The memory figures of the repeated records differ from the superseded ones and are stated for completeness, since under ruling 4.6 the comparison projects' table in finding 4 is informational: the 9B's Ollama peak footprint reads 9.47 GiB (10 165 132 056 bytes) against 12.11 GiB before, so the option-1 cell "Ollama misses by 0.11 GiB" no longer holds and Ollama fits under options 1 and 3 for the 9B; the 14B's reads 7.98 GiB (8 567 026 288) against 9.93 GiB, its peak resident 15.70 GiB (16 860 135 424) against 15.58 GiB, so the 14B's cells stand.

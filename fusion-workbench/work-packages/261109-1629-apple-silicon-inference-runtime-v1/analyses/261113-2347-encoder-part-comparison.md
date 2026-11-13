# Analysis: Encoder part comparison, the second gate

**Date:** 2026-11-13 23:47
**Type:** Comparative (plan step 45, the second gate of `261109-1644-plan-apple-silicon-inference-runtime-v1.md`)
**Status:** Complete
**Requested by:** orchestrator, as plan step 45
**Cross-references:** `261109-1644-plan-apple-silicon-inference-runtime-v1.md` (steps 19, 25, 32, 43, 44, 45; `## Current State`), `261109-1521-spec-apple-silicon-inference-runtime-v1.md` (`## Measurement protocol`, C7, C8, `## Stops when`), `261109-1831-request-sets-and-comparison-protocol.md`, `261112-0706-baseline-of-the-comparison-projects.md` (finding 5, the step-19 caveat), `261112-1144-is-a-lead-reachable.md` (the first gate), `261113-1030-does-bge-m3-run-with-fp16-activations-on-the-closeness-bar-alone-or-in-fp32-where-the-layer-test-passes.md`, `261113-1110-bge-m3-fp16-closeness-bar-alone.md`, `261113-1751-does-the-pipeline-bound-a-packed-batch-so-that-the-budget-admits-the-long-position-encoders-on-a-16-gb-mac.md`, `261113-1251-the-closeness-run-of-a-capped-model-shortens-texts-the-reference-answered-in-full-so-asima-is-not-timed-on-snowflake.md`, `261109-1629-apple-silicon-inference-runtime-v1.md` (`## Directive`, `## The user's words`)

## Question

For each of the nine models of the encoder part, does asima lead the fastest comparison project by the spec's rule (protocol step 7: a lower median, and a gap larger than the larger of the two spreads), while its results pass the closeness test of C7 and its peak memory stays inside the budgets of C8? And, with the count of leads known, which of the three ways the spec's `## Stops when` names does the user take: continue, a thin layer over an existing project, or end.

## Scope

**Read, and nothing else is authoritative for a figure:** the nine sessions under `bench/results/compare-encoders/<model>/` (five project records each, 45 files); the newest asima closeness record per model under `bench/results/closeness/<model>/`; the selection records under `bench/results/selection/`; the newest memory record per model under `bench/results/memory/<model>/20261113T22*-asima-default.json`; `bench/results/kernel-bounds/encoders.json`; commit `9df3b6d` (step 44); the protocol analysis `261109-1831-request-sets-and-comparison-protocol.md`; the spec's `## Measurement protocol`, C7, C8 and `## Stops when`; `bench/harness/stats.py` for the lead rule as implemented; `docs/cpu-steps.md`; `runtime/src/model/encoder_bert.rs` and `runtime/src/model/decoder_qwen3.rs` for the path asima ran; the `Makefile` targets `closeness`, `compare` and `compare-check`; the decision record `261113-1030-…` and the work item's `## The user's words`.

**Git state of this tree:** HEAD `9df3b6d01148ee13f0affdc19f56072d5bfa6623`, dated 2026-11-13 23:42:23 +0100, branch `main`, 64 commits ahead of `origin/main` (`git status -sb`: `## main...origin/main [voraus 64]`), one tracked workbench file modified and untracked workbench state files. Every present-tense claim below is dated by that commit. Nothing outside this report was written.

**Which build the records carry.** Every asima record read here names `project_version` `0.1.0+cb783f2f7f2c.dirty` and `build` "commit cb783f2f7f2c7079b82acf119e324094168d2407; the library's inputs differ from the commit": the step-44 working tree before it was committed as `9df3b6d`. The kernel-bound record names `runtime_commit` `cb783f2…` likewise. The comparison projects ran in the configurations of their selection records of 2026-11-10 (llama.cpp 0.9.0 at `cd959bae`, MLX 0.32.4 with mlx-embeddings 0.1.0, ONNX Runtime 1.25.0), unchanged since the baseline; `compare-check` passed over the nine sessions (commit message of `9df3b6d`).

**How the figures were checked.** Medians and spreads are the records' `median_seconds` and `spread_seconds`; no median was recomputed. The lead test was run once more over the 45 records with `bench.harness.stats.lead_test`, the harness's own implementation, and every verdict below is that function's. Gaps, percentages, byte-to-GiB conversions and the two product rates in `### Where the time is` were computed from the record fields named beside them; the inputs are shown.

**A note on the dispatch text.** The dispatch located the C7.5 figure in "`bench/results/compare-encoders/<model>/<session>-asima.json` and its closeness fields" and called `bench/results/closeness/<model>/` the runtime's own bring-up check. The records say otherwise, and this report follows the records: a compare record carries no closeness field (its keys are `configuration`, `date`, `gpu`, `memory`, `median_seconds`, `run_seconds`, `spread_seconds`, `settings` and the rest, none named closeness), while `bench/results/closeness/<model>/<session>-asima-default.json` is the harness's record measured through asima's adapter (`measured_through: {project: asima, candidate: default}`; `settings.interface`: "the Go package go/asima over the C interface runtime/include/asima.h"), written by `make configurations PROJECT=asima`, which `make compare` runs first (`Makefile`, `compare`, comment). The runtime's own bring-up check is `make closeness` (`runtime/tests/layers_exact.rs` and `runtime/tests/closeness.rs`), and it "records nothing" (`Makefile`, `closeness`, comment). So the closeness records cited below are the C7.5 figure, and the layer-test figures the commit message quotes are the bring-up check.

**Evidence labels.** An unlabelled statement was read in the cited file. `inference:` marks a reasoned statement no record settles.

## Findings

### 1. The lead test, one line per model

Seconds; a spread is the slowest minus the fastest of the ten timed runs. "Fastest competitor" is the timed comparison project with the lowest median in the session (protocol step 8), named with its configuration. The verdict is `bench.harness.stats.lead_test` over the two records: a lead needs `gap > 0` and `gap > max(spread_asima, spread_competitor)`.

| Model | asima median (spread) | Fastest competitor, median (spread) | Gap | Larger spread | Verdict | Session |
|---|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | 0.867 (0.014) | MLX `f16-sorted-s16` 1.042 (0.049) | +0.174 | 0.049 | **lead** | `20261113T211715Z` |
| bge-small-en-v1.5 | 1.681 (0.029) | MLX `f16-sorted-s16` 1.797 (0.038) | +0.116 | 0.038 | **lead** (see `### 7`) | `20261113T211927Z` |
| multilingual-e5-base | 5.918 (0.106) | MLX `f16-sorted-s16` 5.079 (0.417) | −0.839 | 0.417 | **no lead**, behind beyond both spreads | `20261113T212306Z` |
| bge-m3 | 19.814 (0.667) | MLX `f16-sorted-s16` 16.108 (3.183) | −3.706 | 3.183 | **no lead**, behind beyond both spreads | `20261113T213158Z` |
| snowflake-arctic-embed-m-v2.0 | 7.639 (0.366) | ONNX Runtime `default` 32.464 (0.128) | +24.825 | 0.366 | **lead** (single competitor, `### 6`) | `20261113T214435Z` |
| Qwen3-Embedding-0.6B | 31.998 (0.622) | llama.cpp `f16-sorted-s16` 23.656 (0.774) | −8.342 | 0.774 | **no lead**, behind beyond both spreads | `20261113T215518Z` |
| sat-3l-sm | 1.774 (0.118) | MLX `f16-whole` 1.662 (0.080) | −0.112 | 0.118 | **no lead**, behind, inside asima's own spread | `20261113T221030Z` |
| xlm-roberta-base-mapa_coarse-ner | 5.797 (0.346) | MLX `f16-whole` 4.922 (0.391) | −0.876 | 0.391 | **no lead**, behind beyond both spreads | `20261113T221250Z` |
| bge-m3-zeroshot-v2.0-c | 6.309 (0.218) | MLX `f16-sorted-s16` 5.091 (0.482) | −1.218 | 0.482 | **no lead**, behind beyond both spreads | `20261113T222115Z` |

Three leads, six no leads. The record paths are `bench/results/compare-encoders/<model>/<session>-asima.json` and `<session>-<project>.json`.

The other timed projects of each session, medians in seconds, so that "fastest" is checkable: all-MiniLM-L6-v2 llama.cpp 1.880, ONNX Runtime 7.078; bge-small-en-v1.5 llama.cpp 2.835, ONNX Runtime 10.186; multilingual-e5-base llama.cpp 5.952, ONNX Runtime 24.392; bge-m3 llama.cpp 19.169; Qwen3-Embedding-0.6B MLX 25.320; sat-3l-sm ONNX Runtime 7.946; the named-entity model ONNX Runtime 26.789; the zero-shot classifier llama.cpp 5.340, ONNX Runtime 26.783. Ollama `does_not_take_part` on every encoder ("ax-k2-1 runs <model> not through Ollama"); ONNX Runtime `does_not_take_part` on bge-m3 and Qwen3-Embedding-0.6B ("ax-k2-1 configures no ONNX file"); llama.cpp `cannot_run` on sat-3l-sm and the named-entity model (no token-classification head, converter refuses `…ForTokenClassification`) and on snowflake (no GTE architecture); MLX `cannot_run` on snowflake (mlx-embeddings 0.1.0 has no GTE model code). The reasons are quoted in the `reason` field of each record.

**Two readings of the same session that the table folds.** On bge-m3 the fastest competitor by median is MLX at 16.108 s, but MLX's spread is 3.183 s because its first run took 19.081 s and the other nine lie between 15.898 and 16.397 s (`run_seconds` of `20261113T213158Z-mlx.json`). Against llama.cpp, the second competitor, asima is 0.644 s behind (19.169 − 19.814), inside both spreads (0.667 and 0.550): no lead either way. The protocol's step 8 names MLX, and the verdict stands on MLX. On sat-3l-sm asima is 0.112 s behind MLX and its own spread is 0.118 s, so by the rule asima neither leads nor is beaten beyond variation; the verdict is still no lead, which is the only thing the gate asks.

**Against the interim comparison of step 32** (plan, `## Current State`, the table): the fp16 path of step 44 moved bge-small-en-v1.5 from a tie (1.678 against MLX 1.698, inside the spread) to a lead, and the named-entity model's own spread from 0.798 to 0.346 s; it took 4.4 s off bge-m3 (24.183 to 19.814) and 4.8 s off Qwen3-Embedding-0.6B (36.780 to 31.998), and 0.87 s off the zero-shot classifier (7.175 to 6.309). No model changed side except bge-small.

### 2. Closeness, the figure of C7.5

The harness's record through asima's adapter, the newest per model, all `verdict: pass`. The check-set hash and the reference record's hash are carried in each file. The over-limit text each embedder set holds is excluded from the shares on both sides (`excluded`, state `shortened` for reference and configuration alike; the named-entity model windows it, `configuration_state: ok`).

| Model | Kind | Compared | Figure | Bar (C7) | Record |
|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | embed | 224 texts | min cos 0.999999140, p1 0.999999264, mean 0.999999636 | min cos ≥ 0.999 | `closeness/all-MiniLM-L6-v2/20261113T211715Z-asima-default.json` |
| bge-small-en-v1.5 | embed | 224 | min cos 0.999999280, p1 0.999999595, mean 0.999999756 | ≥ 0.999 | `…/bge-small-en-v1.5/20261113T211926Z-asima-default.json` |
| multilingual-e5-base | embed | 224 | min cos 0.999983723, p1 0.999984189, mean 0.999997061 | ≥ 0.999 | `…/multilingual-e5-base/20261113T212304Z-asima-default.json` |
| bge-m3 | embed | 254 | min cos 0.999957673, p1 0.999978843, mean 0.999998515 | ≥ 0.999 | `…/bge-m3/20261113T213136Z-asima-default.json` |
| snowflake-arctic-embed-m-v2.0 | embed | 254 | min cos 0.999999449, p1 0.999999536, mean 0.999999707 | ≥ 0.999 | `…/snowflake-arctic-embed-m-v2.0/20261113T214422Z-asima-default.json` |
| Qwen3-Embedding-0.6B | embed | 257 | min cos 0.999997187, p1 0.999997559, mean 0.999998548 | ≥ 0.999 | `…/Qwen3-Embedding-0.6B/20261113T215205Z-asima-default.json` |
| sat-3l-sm | label_tokens | 145 texts, 28 468 tokens | 28 467 identical, share 0.999964873 | ≥ 0.999 | `…/sat-3l-sm/20261113T221028Z-asima-default.json` |
| xlm-roberta-base-mapa_coarse-ner | label_tokens | 144 texts, 27 953 tokens | 27 953 identical, share 1.0 | ≥ 0.999 | `…/xlm-roberta-base-mapa_coarse-ner/20261113T221248Z-asima-default.json` |
| bge-m3-zeroshot-v2.0-c | label_pairs | 1 000 pairs | 1 000 identical, share 1.0; mean abs. probability difference 0.000252 | share ≥ 0.995, mean ≤ 0.01 | `…/bge-m3-zeroshot-v2.0-c/20261113T222101Z-asima-default.json` |

**The bring-up check, cited as such.** The runtime's own `make closeness` (`runtime/tests/layers_exact.rs`, then `runtime/tests/closeness.rs`) records nothing; the commit message of `9df3b6d` quotes its figures for the fp16 path: bge-m3 min cos 0.999957673 (equal to the harness figure above), the zero-shot head's largest per-pair |Δp| 0.008829 under 0.01 (a maximum; the harness's C7.5 figure is the mean, 0.000252), Qwen3-Embedding-0.6B 0.999997187. The layer test gates on the `f32,fuse` path and reports the fp16 maxima without gating, where bge-m3 (8.48e-1 at layer 16) and Qwen3 (1.31e1) lie outside the fp32 tolerance while their closeness holds (commit message; decision `261113-1030-…`).

**The snowflake record's `limit`** is 8 192 in the closeness run and 512 in the timed run (`settings.limit` of the two records), which is the fix of issue `261113-1251-…`: the closeness run answers every text the reference answered in full, the timed run keeps ax-k2-1's cap.

### 3. Peak memory, the ruled reading of step 43

The ruled reading (user, 2026-11-12, 4.6; `reading.rule` of every record) is the peak footprint of the asima process plus the bytes of the weight files it mapped and wrapped as GPU buffers. GiB = bytes / 2^30, computed here; the records hold bytes. The budgets are the records' `budget_bytes`: 12 884 901 888 (12 GiB) for the 16 GB tier and 5 368 709 120 (5 GiB) for the 8 GB tier.

| Model | Peak footprint | Peak resident | Mapped weight files | Ruled reading (bytes) | 16 GB tier | 8 GB tier | Record (`bench/results/memory/<model>/`) |
|---|---|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | 0.090 | 0.091 | 0.085 | 0.174 (187 191 016) | within | within | `20261113T222948Z-asima-default.json` |
| bge-small-en-v1.5 | 0.109 | 0.150 | 0.124 | 0.233 (250 678 568) | within | within | `20261113T223032Z-asima-default.json` |
| multilingual-e5-base | 0.294 | 0.537 | 1.036 | 1.330 (1 428 299 312) | within | within | `20261113T223038Z-asima-default.json` |
| bge-m3 | 0.727 | 1.752 | 2.115 | 2.842 (3 051 469 046) | within | within | `20261113T223054Z-asima-default.json` |
| snowflake-arctic-embed-m-v2.0 | 0.372 | 0.695 | 1.138 | 1.510 (1 621 160 704) | within | within | `20261113T223139Z-asima-default.json` |
| Qwen3-Embedding-0.6B | 0.177 | 0.089 | 1.110 | 1.286 (1 381 216 536) | within | within | `20261113T223159Z-asima-default.json` |
| sat-3l-sm | 0.232 | 0.174 | 0.796 | 1.028 (1 103 958 516) | within | within | `20261113T223307Z-asima-default.json` |
| xlm-roberta-base-mapa_coarse-ner | 0.365 | 0.380 | 0.517 | 0.882 (947 003 757) | within | within | `20261113T223315Z-asima-default.json` |
| bge-m3-zeroshot-v2.0-c | 0.652 | 1.191 | 1.058 | 1.710 (1 835 979 620) | within | within | `20261113T223330Z-asima-default.json` |

Every encoder is within both budgets; the largest reading is bge-m3 at 2.842 GiB, under a quarter of the 16 GB tier's budget. Each record also carries the runtime's own estimate (`estimate.bytes`, `runtime/src/weights/budget.rs`), and `above_reading` is true on all nine, so the estimate the loader admits a model by never lies under what the process then used. The memory run's `run.timed_seconds` lies within 0.3 s of the compare session's median on every model (for example bge-m3 19.522 against 19.814), so the readings were taken under the measured workload.

### 4. The GPU ratio and the path asima ran

The GPU ratio is `gpu.ratio` of the compare record: the process's accumulated GPU time over the summed wall time of the ten timed runs; 1 would mean the GPU never idled between command buffers.

| Model | asima GPU ratio | Fastest competitor's ratio | Path asima ran |
|---|---|---|---|
| all-MiniLM-L6-v2 | 0.960 | MLX 0.694 | fp16 activations, fp16 weight copy, fused QKV |
| bge-small-en-v1.5 | 0.976 | MLX 0.769 | same |
| multilingual-e5-base | 0.959 | MLX 0.894 | same |
| bge-m3 | 0.985 | MLX 0.928 | same; under decision `261113-1030-…` option 2, second variant (below) |
| snowflake-arctic-embed-m-v2.0 | 0.971 | ONNX Runtime 0.000 (CPU) | same |
| Qwen3-Embedding-0.6B | 0.988 | llama.cpp 0.966 | fp16 activations over the bf16 weights in place, three projections |
| sat-3l-sm | 0.881 | MLX 0.788 | fp16 activations, fp16 weight copy, fused QKV |
| xlm-roberta-base-mapa_coarse-ner | 0.962 | MLX 0.937 | same |
| bge-m3-zeroshot-v2.0-c | 0.978 | MLX 0.932 | same |

**The path, from the code.** `PathOptions::measured` lives in `runtime/src/model/encoder_bert.rs:351-354` (the dispatch named `runtime/src/model/mod.rs`, whose lines 71-72 only refer to it): it reads the shape and returns `activations: Precision::F16, weights: WeightCopy::F16, fuse_qkv: true` for every model, the width rule of step 32 removed at step 44. `DecoderQwen3::measured` (`runtime/src/model/decoder_qwen3.rs:246-252`) takes the same activation precision with `WeightCopy::None` and `fuse_qkv: false`: fp16 activations over the published bf16 weights, three projections. The kernel-bound record's `measured_path` agrees per model (`activations: f16`, `weights: f16`, `projections: fused`; Qwen3 `weights: bf16`, `projections: three`).

**bge-m3's ruling.** The decision `261113-1030-…` stands `answered` (control file; `Answered:` line in the narrative): on 2026-11-13 the user ruled "2:2 3:1" (work item, `## The user's words`), option 2 in the second variant the discussion `261113-1110-…` converged on. bge-m3's measured path runs fp16 on the closeness bar alone, the layer test gates on the `f32,fuse` path for every model and reports the fp16 maxima as a non-gating line, and issue `261113-1030-the-fp16-weight-copy-…` closed with the fp16-exactness note. The compare session of bge-m3 ran under that ruling: 19.814 s against the 24.183 s of the fp32 interim session and the 20.053 s the decision record measured for fp16 before the batch bound of step 44.

**The CPU share** (`docs/cpu-steps.md`, written at step 43 on the fp32 build): on every embedder the CPU stages together take under 3 percent of the wall time, the GPU section 97 to 99.9 percent; the three label models carry no timed call there, and their ratios above are the session's. The page says its figures change with step 44's work, which moved no stage; its GPU ratios are those of the interim sessions, the ones above are the compare sessions'.

### 5. The bound of the measured path beside the competitor's median

From `bench/results/kernel-bounds/encoders.json` (dated 2026-11-13T20:36:45Z, `runtime_commit` `cb783f2…`): `bound` is the fp32 path's median over five synthetic passes with random weights at the published precision, `bound_measured` the shipped path's, both without tokenisation or any other CPU stage, the faster of the layouts `sorted-s16` and `whole`. The competitor column is the compare session's fastest competitor from `### 1`, not the record's `interim_fastest`, which is given beside it. Ratios computed here.

| Model | fp32 bound | Shipped-path bound (layout) | Fastest competitor, compare session | Shipped bound / competitor | asima median / shipped bound | Record's `interim_fastest` (`bound_measured_over_interim`) |
|---|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | 1.024 | 0.830 (whole) | MLX 1.042 | 0.797 | 1.045 | MLX 0.992 (0.837) |
| bge-small-en-v1.5 | 2.037 | 1.653 (whole) | MLX 1.797 | 0.920 | 1.017 | MLX 1.698 (0.973) |
| multilingual-e5-base | 7.092 | 5.703 (whole) | MLX 5.079 | **1.123** | 1.038 | MLX 5.299 (1.076) |
| bge-m3 | 24.055 | 19.387 (sorted-s16) | MLX 16.108 | **1.204** | 1.022 | llama.cpp 19.439 (0.997) |
| snowflake-arctic-embed-m-v2.0 | 7.085 | 5.721 (sorted-s16) | ONNX Runtime 32.464 | 0.176 | 1.335 | ONNX Runtime 32.810 (0.174) |
| Qwen3-Embedding-0.6B | 35.434 | 30.418 (sorted-s16) | llama.cpp 23.656 | **1.286** | 1.052 | llama.cpp 23.927 (1.271) |
| sat-3l-sm | 2.181 | 1.705 (whole) | MLX 1.662 | **1.026** | 1.040 | MLX 1.651 (1.033) |
| xlm-roberta-base-mapa_coarse-ner | 7.191 | 5.718 (sorted-s16) | MLX 4.922 | **1.162** | 1.014 | MLX 5.139 (1.113) |
| bge-m3-zeroshot-v2.0-c | 6.923 | 5.812 (whole) | MLX 5.091 | **1.142** | 1.086 | MLX 5.106 (1.138) |

**What the table says.** On all six no-lead models the shipped path's GPU-only bound already lies above the fastest competitor's median: by 2.6 percent on sat-3l-sm and by 12 to 29 percent on the other five. asima's measured median sits 1.4 to 8.6 percent above its own bound on eight models (33.5 percent on snowflake, whose bound leaves out the rotary positions, `leaves_out`). So the pipeline is within a few percent of what these kernels can do, and no pipeline work closes a gap of the size measured: a lead on those six needs faster kernels, as step 44 reported before it built nothing ("the shipped path's bound lies on or above the competitor's median on seven of nine models", commit message of `9df3b6d`; the seventh is bge-m3 against the interim's llama.cpp at 0.997, which the compare session's MLX median turns into 1.204).

**Where the time is.** The products take 79 to 89 percent of the GPU time on the embedders (`docs/cpu-steps.md`; `stages_measured` of the record). From `stages_measured.linear` and the request set's token count, computed here with FLOP per token per layer = 2·(4·H² + 2·H·I): bge-m3 (H 1 024, I 4 096, 24 layers, 176 085 tokens) 1.064e14 FLOP in 17.755 s, about 6.0 TFLOP/s; multilingual-e5-base (768, 3 072, 12 layers, 176 604 tokens) 3.000e13 FLOP in 5.027 s, about 6.0 TFLOP/s. The step-25 report measured MLX's f16 products above 7 TFLOP/s on bge-m3's set (plan step 44, the e5 line) and asima's fp32 products at 4.8 to 5.5 TFLOP/s (`261112-1144-is-a-lead-reachable.md`, `### Where the time goes`). inference: the remaining gap on the five width-768 and width-1 024 models is the fp16 product kernel's rate against MLX's and llama.cpp's, of the order of 15 to 25 percent, and nothing in the records says whether own-code kernels reach it; the step-21 tile measurement is the only rate evidence asima holds for its own products.

### 6. The single-competitor model: snowflake-arctic-embed-m-v2.0

One project runs it beside asima: **ONNX Runtime 1.25.0, on the CPU** (`settings.execution_provider`: "CPU, the default", `session_options`: default, `threads`: the runtime's default; `gpu.ratio` 0.0, `process_time_ns` 0), with **the int8 ONNX file ax-k2-1 uses**, `codebase/go/models/snowflake-arctic-embed-m-v2.0.onnx`, SHA-256 `03d923bb1850ebdccb068e2f3abd8aa43fe81c50d07d037ef103fe3d0fb78e3b` (`model_files` of `20261113T214435Z-ort.json`), which the protocol analysis identifies as equal to the publisher's `onnx/model_int8.onnx` at `95c27414` (`261109-1831-…`, `### (d)`, model files) and the baseline report tabulates as "CPU, int8" (`261112-0706-…`, the participation table). One text per `Run`, tensor shape `[1, seq]`, cap 512, as ax-k2-1 runs it. The selection records of the other two GPU projects say why they are absent: llama.cpp's converter at `cd959bae` does not support `GteModel` and `src/llama-arch.cpp` names no GTE architecture (`selection/snowflake-arctic-embed-m-v2.0/20261110T160923Z-llamacpp.json`); mlx-embeddings 0.1.0 has no model code for `model_type gte` (`…/20261110T202624Z-mlx.json`). asima ran the model on the GPU in fp16 with a GPU ratio of 0.971 and a lead of 24.825 s, 76.5 percent of the competitor's median. The protocol analysis foresaw the reading this lead deserves: "a lead over a CPU project running compressed files is a different statement from a lead over a GPU project" (`261109-1831-…`, `## Implications`, second paragraph, the source of this step).

### 7. The step-19 caveat

The caveat (`261112-0706-…`, finding 5; plan step 19 and the risk table): two sessions thirteen minutes apart moved two medians by 4.2 and 4.9 percent, outside the within-session spreads, so "a lead of under about 5 percent on the fast encoders is a statement about one session".

- **bge-small-en-v1.5:** gap 0.116 s = 1.797 − 1.681; 0.116 / 1.797 = **6.5 percent** of the competitor's median (6.9 percent of asima's). Above the five-percent line, by under two percentage points, and of the same size as the drift the caveat measured. The interim session of this model thirteen hours earlier showed a tie (asima 1.678 against MLX 1.698, inside the spread, `20261113T000806Z`), and the fp16 path changed between the two sessions, so the two sessions do not measure the same build. The caveat applies in substance: the lead is real by the rule in this session, and a repeat session is what would make it a statement about the model rather than about the session.
- **all-MiniLM-L6-v2:** 0.174 / 1.042 = 16.7 percent; the interim session showed 12.9 percent (0.128 / 0.992). Outside the caveat.
- **snowflake-arctic-embed-m-v2.0:** 76.5 percent. Outside the caveat.
- **sat-3l-sm, the nearest no-lead:** asima behind by 0.112 s, 6.7 percent of the competitor's median and inside asima's own spread; the interim session showed 6.0 percent behind (0.099 / 1.651) beyond the spread. The same caveat says a repeat could move this gap either side of asima's spread; it would not move it to a lead, because the shipped-path bound (1.705 s) already lies above MLX's median (1.662 s).

### 8. Points of record

- **The MLX outlier on bge-m3** (`### 1`): one run at 19.081 s makes MLX's spread 3.183 s. The rule takes the spread as the slowest minus the fastest, so one slow run widens the band a competitor must be beaten by; here the gap of 3.706 s exceeds it anyway. On Qwen3-Embedding-0.6B MLX's spread is 4.324 s for the same reason (runs between 23.268 and 27.592 s), and llama.cpp at 23.656 s is the fastest competitor.
- **Ollama's absence** from every encoder session is by the user's ruling of 2026-11-09 (ONNX Runtime and Ollama take part only for the models ax-k2-1 configures for them); it is `does_not_take_part`, not `cannot_run`.
- **Every session ran behind the machine check** (`machine.checked: true`, `failures: []`, load bar 3.0, GPU bar 5 percent), in `all_loaded` mode, with AC power.

## Implications

The encoder part does not meet the directive's first clause. Three of nine models show a lead by the rule, six do not, and the spec's `## Stops when` names the consequence: "If the comparison of a finished part shows, for any model of that part, no lead beyond variation over the fastest comparison project, the work halts. The figures go to the user, who decides between continuing, rebuilding as a thin layer over an existing project, and ending."

What the records settle beyond the count:

1. **Closeness and memory are not the problem.** All nine pass C7 through the Go interface with margins of two to three orders, and all nine sit under a quarter of the 16 GB budget and under the 8 GB budget. The second half of the directive ("while its results stay close to those of the uncompressed originals") holds for the whole part.
2. **The gap is in the kernels, not in the pipeline.** On every no-lead model the GPU-only bound of the kernels asima ships lies above the competitor's median (`### 5`). Pipeline work of the kind steps 32 to 44 did (batch layout, command buffers, the token bound, the fp16 copy) has run its course: asima's measured median is within 1.4 to 8.6 percent of its own bound. A lead would need the product kernel to run 15 to 25 percent faster on the width-768 and width-1 024 shapes, which no record shows to be reachable in own code.
3. **The three leads are of three kinds.** all-MiniLM-L6-v2 leads a GPU project by 16.7 percent in two sessions. bge-small-en-v1.5 leads the same project by 6.5 percent in one session after a tie in the previous one. snowflake-arctic-embed-m-v2.0 leads a CPU project running an int8 file by 76.5 percent because no GPU project runs its architecture; the lead says that a GPU path exists for the model ax-k2-1 actually uses, not that asima's kernels beat anyone's.
4. **Where the parts differ.** inference: the generative part's decode step reads the whole weight set per generated token and is bound by memory bandwidth rather than by the product rate that decides the encoder part, so the encoder finding does not predict the generative gate of step 57; the step-25 report's bounds for the two generative models (`261112-1144-…`, `### 2`) are the evidence for that part, and the 14B's prompt pass is the one place the two parts share a regime.

## Recommendations

The decision is the user's; `## The gate` puts the three options with their consequences. What we recommend, with its grounds:

1. **Treat the encoder part as closed at this result and let the gate decide the item's course, rather than add an unplanned kernel step first.** Grounds: the bounds say what a further encoder step would have to deliver (a product kernel 15 to 25 percent faster than the one measured at about 6 TFLOP/s in fp16), and no evidence in the project says that it is reachable; a step without a stated, evidenced bar is the "premature solution" `critical-stance.md` §2 names.
2. **If the user continues (option 1), state the bar before any kernel work:** per model, the shipped-path bound of `bench/results/kernel-bounds/encoders.json` under the competitor's median by more than the larger spread of the compare session. The measurement exists (`make kernel-bench PART=encoders`) and decides before a session is spent. Executor of that record: code-implementer; the plan revision that adds the step: implementation-planner.
3. **If the user takes the thin layer (option 2), the spec changes first,** because the constraint "the shipped runtime takes no third-party package" (`CLAUDE.md`; spec `## Constraints`) excludes it by construction. Executor: requirements-designer, for a spec revision that names the project wrapped and what of asima stays (see `## The gate` for why no single project covers the set).
4. **Repeat the bge-small-en-v1.5 session once** if the count of leads matters to the ruling: a second session of one model under `make compare MODEL=bge-small-en-v1.5` costs minutes and either confirms the 6.5 percent lead or returns it to the tie the interim showed. Not needed for the gate as such, since the gate turns on the six, not on the three.

## The gate

**Count.** Three models show a lead: all-MiniLM-L6-v2, bge-small-en-v1.5, snowflake-arctic-embed-m-v2.0. Six show no lead: multilingual-e5-base, bge-m3, Qwen3-Embedding-0.6B, sat-3l-sm, xlm-roberta-base-mapa_coarse-ner, bge-m3-zeroshot-v2.0-c. By the step's Approval line and the spec's `## Stops when`, the work halts here and the user decides. The item's directive is reached "when … the runtime is faster than the fastest of ONNX Runtime, Ollama, llama.cpp and MLX for every model of the spec's model set while its results stay close to the uncompressed originals; or when a staged comparison shows no lead for a part and the user has decided what follows" (`261109-1629-apple-silicon-inference-runtime-v1.md`, `## Directive`). The first clause is not met for the encoder part; the second clause is what this gate opens.

**The three questions, as the Approval line puts them.**

**1. Continue.** Phase F (steps 46 to 58, the generative part) starts as planned; the encoder part stands as measured, with no lead on six models, unless a further step changes the kernels. What it means for the directive: the first clause stays unmet for version 1 unless such a step lands and a new part comparison shows a lead on all nine; without it, the item closes under the second clause with the user's decision recorded, which is what this gate is for. What it means for Phase F: its own gate is step 57; its lead targets are those of the first gate's addendum (`261112-1144-…`: under 172.989 s on the 14B against Ollama, under 156.219 s on the 9B), and inference: the decode regime differs from the encoder's, so this result does not decide that gate. Cost: a kernel step for the encoders, if the user wants one, is outside the plan and needs a plan revision with a stated bar (`## Recommendations`, 2).

**2. A thin layer over an existing project.** The runtime becomes a wrapper around a comparison project for the encoder part. What it means for the directive and the spec: the constraint that the shipped runtime holds own code and Apple's libraries only is dropped, the spec is revised, and the speed claim becomes the wrapped project's. What the records say about the shape of such a layer: no single project runs the set. MLX is the fastest competitor on seven models and cannot run snowflake-arctic-embed-m-v2.0; llama.cpp is the fastest on Qwen3-Embedding-0.6B and cannot run snowflake, sat-3l-sm or the named-entity model; ONNX Runtime is the only project that runs snowflake, on the CPU, where asima is 4.2 times faster. A layer that covers all nine therefore wraps two or three projects, or keeps asima's own path for snowflake beside a wrapper, which is a hybrid with per-model special cases (`critical-stance.md` §2, the thicket). What it means for Phase F: the generative part would wrap llama.cpp or MLX likewise, and the own-code generative runtime (steps 46 to 58) would not be built.

**3. End.** The item closes under the second clause of its directive with this report as the record. What stands: nine encoder models that load from their published files, run on the GPU, pass C7 through C and Go, fit the 16 GB and 8 GB budgets, and lead on three of nine; the harness, the frozen sets, the baseline and the reference records, repeatable by the written instructions. What it means for Phase F: not built; the generative baseline, reference records and bounds of steps 11, 18, 24 and 25 stay as evidence for a later item.

**Recommendation, marked as such.** We recommend option 1 in the bounded form of `## Recommendations` 1 and 2: close the encoder part at this result, start Phase F, and open an encoder kernel step only against a bar the bound record can decide before a session is spent. Grounds: the closeness and memory halves of the directive hold on all nine; the three leads include the model ax-k2-1 actually runs today; the six gaps are kernel-rate gaps the records size precisely, so the user can decide later, with the generative result in hand, whether a kernel step is worth its cost; and option 2 produces a hybrid by the records' own participation table. Against it: a continued item carries an encoder part that does not meet the directive's first clause, and nothing in the records promises that any kernel step will. The decision is the user's.

## Filed Issues

None. No defect was found in the records or the tree; the discrepancy between the dispatch text and the closeness records' location (`## Scope`) is a reading of the layout, not a defect in it, and is reported to the orchestrator in the handback.

## Sources

**Result records (all figures):** `bench/results/compare-encoders/<model>/<session>-{asima,ort,llamacpp,mlx,ollama}.json` for the nine sessions `20261113T211715Z` (all-MiniLM-L6-v2), `20261113T211927Z` (bge-small-en-v1.5), `20261113T212306Z` (multilingual-e5-base), `20261113T213158Z` (bge-m3), `20261113T214435Z` (snowflake-arctic-embed-m-v2.0), `20261113T215518Z` (Qwen3-Embedding-0.6B), `20261113T221030Z` (sat-3l-sm), `20261113T221250Z` (xlm-roberta-base-mapa_coarse-ner), `20261113T222115Z` (bge-m3-zeroshot-v2.0-c); the closeness records named in `### 2`; the memory records named in `### 3`; `bench/results/kernel-bounds/encoders.json`; `bench/results/selection/snowflake-arctic-embed-m-v2.0/20261110T160923Z-llamacpp.json` and `20261110T202624Z-mlx.json`, `bench/results/selection/all-MiniLM-L6-v2/20261110T195132Z-mlx.json`, `bench/results/selection/bge-m3/20261110T155411Z-llamacpp.json`.

**Code and documentation:** `bench/harness/stats.py` (`lead_test`, lines 62-67); `bench/harness/closeness.py` (`measured_through`, lines 91-93, 611-637); `runtime/src/model/encoder_bert.rs:351-354`; `runtime/src/model/decoder_qwen3.rs:246-252`; `runtime/src/model/mod.rs:71-72`; `Makefile` (`closeness` lines 173-180, `compare` 396-403, `compare-check` 412-419); `docs/cpu-steps.md`; `docs/measurement.md:34`; `bench/models.toml` (the snowflake `[models.ort]` entry, line 518).

**Git:** commit `9df3b6d` (`git show --stat`, the message); `git log --oneline -20`; `git status -sb`.

**Workbench records:** the plan (step 45 at line 1002, steps 19, 25, 32, 43, 44, `## Current State`, `## Open Questions`, the risk table at line 1383); the spec (`## Measurement protocol` lines 113-124, C7 lines 216-228, C8 lines 230-243, `## Stops when` lines 245-251); the protocol analysis; the baseline report (finding 5, line 344); the first-gate report; the decision `261113-1030-…` and the discussion `261113-1110-…`; the work item (`## Directive`, `## The user's words`).

**Computed here, inputs shown:** the gaps and percentages of `### 1` and `### 7` (from the records' medians); the GiB figures of `### 3` (bytes / 2^30); the ratios of `### 5` (record fields); the two product rates in `### 5` (from `stages_measured.linear`, `request_set.tokens` and the shapes in the kernel-bound record); the lead test, re-run with `bench.harness.stats.lead_test` over the 45 records.

## Open Questions

- [ ] **The user's ruling at the gate:** continue, a thin layer, or end (`## The gate`).
- [ ] If continue: does the user want an encoder kernel step with the bar of `## Recommendations` 2, and when, before or after Phase F?
- [ ] Whether a second session of bge-small-en-v1.5 is wanted before the ruling (`## Recommendations` 4).
- [ ] Not settled by any record: whether an own-code fp16 product kernel can reach the rate MLX's and llama.cpp's products show on the width-768 and width-1 024 shapes. The bound record would answer it per model once such a kernel exists; nothing answers it before.

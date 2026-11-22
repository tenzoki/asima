# Analysis: asirl's encoder part under the layer, on the M2 Max

**Date:** 2026-11-22 16:05
**Type:** Comparative (layer plan step 18)
**Status:** Complete
**Requested by:** orchestrator, as step 18 of `261115-1524-plan-asirl-three-backend-layer-v1.md`
**Cross-references:** `261115-1524-plan-asirl-three-backend-layer-v1.md` (steps 16, 17, 18, 23; `## Where this work stops`), `261115-1226-spec-asirl-three-backend-layer-v1.md` (`## Model set of version 1`, `## Measurement protocol` steps 7 to 11, C2, C7, C8, `## Stops when`), `261109-1521-spec-apple-silicon-inference-runtime-v1.md` (C8.3 wording of 2026-11-09), `261113-2347-encoder-part-comparison.md` (the 2026-11-13 figures), `261122-1600-the-memory-records-estimates-fall-below-the-reading-on-bge-m3-and-on-qwen3s-build-and-the-harness-copies-the-mlx-formula-without-the-head.md`, `261117-1311-the-asirl-adapter-refuses-default-under-asirl-backend-mlx-and-mlx-f16-without-it-so-an-asirl-session-over-both-stops-at-create.md`, `261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md` (step 38)

## Question

For each of the nine encoders, measured on the M2 Max: does asirl, over the backend its `m2` routing entry names, meet the criterion "not slower beyond variation than the fastest admitted comparison configuration" (spec protocol steps 7 and 8)? With that, the report states each model's closeness, its memory reading against 12 GiB and 5 GiB beside the estimate, its GPU ratio and its session mode. It names which models return to the user under the three stop clauses step 18 lists, and which models fall within 5 GiB for the 8 GB tier (C8.3). It decides nothing.

## Scope

**Records read.** Only the M2 Max's: every record named here carries `machine.id` `apple-m2-max-64gb`, or no machine at all (the legacy records of 2026-11-10 and 2026-11-13).

- Step 17's nine compare sessions under `bench/results/compare-encoders/<model>/`, five files each (`asirl`, `ort`, `ollama`, `llamacpp`, `mlx`): `20261122T134754Z` (all-MiniLM-L6-v2), `135009Z` (bge-small-en-v1.5), `135420Z` (multilingual-e5-base), `140439Z` (bge-m3), `141529Z` (snowflake-arctic-embed-m-v2.0), `142447Z` (Qwen3-Embedding-0.6B), `143856Z` (sat-3l-sm), `144114Z` (xlm-roberta-base-mapa_coarse-ner), `144911Z` (bge-m3-zeroshot-v2.0-c).
- asirl's closeness and selection records under `bench/results/closeness/` and `bench/results/selection/`: step 17's (written by the configurations run in front of each session, timestamps `20261122T1347–1449xxZ`, build `0.1.0+4fbec24c3ca2`) and step 16's (`20261122T1338–1341xxZ`, build `0.1.0+471264240f87`).
- Step 16's memory records `bench/results/memory/<model>/20261122T1341–1344xxZ-asirl-*.json`.
- The comparison projects' closeness records in force for each session: the newest record of the timed project and configuration at or before the session on the M2 Max. All of them are the legacy baseline records of 2026-11-10. The comparison records of 2026-11-20 to 2026-11-22 under `bench/results/closeness/` all name `apple-m3-max-128gb` and were excluded.
- The 2026-11-13 sessions of the three own-path models (`20261113T211715Z`, `211927Z`, `214435Z`), for the question whether that lead holds.
- `bench/harness/stats.py` (`summarise`, `lead_test`), `bench/models.toml` (`[models.routing.m2]`), `bench/harness/adapters/asirl.py` (module header on routed configurations).

**Tree.** HEAD `1c95eb3acefea6e23203bf7f5e9ba50e28796efc`, dated 2026-11-22 15:59:47 +0100, branch `main`, `git status -sb`: `## main...origin/main [voraus 8]`. Every present-tense claim below is dated by that commit.

**Builds.** Step 17's asirl records name build `4fbec24`. Step 16's memory records name `4712642`. `git diff --stat 4712642 4fbec24 -- runtime go bench/harness` is empty, so the two builds have the same runtime, Go and harness inputs; `4fbec24` only added records.

**How the figures were obtained.** Medians and spreads were recomputed from `run_seconds` with `stats.summarise` and match each record's `median_seconds` and `spread_seconds`. The lead test is `stats.lead_test`, applied in both directions over `run_seconds` by a read-only script outside the repository (`/Users/kai/.fusion-tmp/c73c0e62/s18/extract.py`, `extract2.py`). "Not slower beyond variation" is protocol step 7's first reading: asirl's median is at most the competitor's median plus the larger spread. "Admitted" means the competitor's closeness record in force carries `verdict` `pass` (protocol step 8). GiB is bytes / 2^30.

## Findings

### 1. The criterion per model

Seconds, median with the spread in parentheses; ten counted runs each. The gap is the competitor's median minus asirl's, positive when asirl is faster.

| Model | asirl configuration | asirl | Fastest admitted competitor | Gap | Larger spread | asirl leads | Competitor leads | Not slower beyond variation |
|---|---|---|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | `own-f16` | 0.8654 (0.0298) | MLX `f16-sorted-s16` 1.0637 (0.0333) | +0.1983 | 0.0333 | **yes** | no | met |
| bge-small-en-v1.5 | `own-f16` | 1.6806 (0.1010) | MLX `f16-sorted-s16` 1.7876 (0.0561) | +0.1070 | 0.1010 | **yes**, by 0.006 | no | met |
| multilingual-e5-base | `mlx-f16` | 4.5593 (0.2198) | MLX `f16-sorted-s16` 5.1291 (2.5866) | +0.5697 | 2.5866 | no | no | met |
| bge-m3 | `mlx-f16` | 15.0758 (1.7671) | MLX `f16-sorted-s16` 17.8203 (4.0689) | +2.7445 | 4.0689 | no | no | met |
| snowflake-arctic-embed-m-v2.0 | `own-f16` | 7.9101 (0.5805) | **none admitted** | n/a | n/a | n/a | n/a | cannot be evaluated |
| Qwen3-Embedding-0.6B | `llamacpp-f16` | 24.2160 (0.9128) | llama.cpp `f16-sorted-s16` 24.2638 (2.6255) | +0.0477 | 2.6255 | no | no | met |
| sat-3l-sm | `mlx-f16` | 1.3867 (0.0785) | MLX `f16-whole` 1.6654 (0.0551) | +0.2787 | 0.0785 | **yes** | no | met |
| xlm-roberta-base-mapa_coarse-ner | `mlx-f16` | 4.2481 (0.4425) | MLX `f16-whole` 4.9795 (0.3192) | +0.7314 | 0.4425 | **yes** | no | met |
| bge-m3-zeroshot-v2.0-c | `mlx-f16` | 4.7647 (0.4685) | MLX `f16-sorted-s16` 5.1072 (0.3380) | +0.3425 | 0.4685 | no | no | met |

asirl's median is the lower one on all eight models that have an admitted competitor. No competitor leads asirl on any model. asirl leads on four: all-MiniLM-L6-v2, bge-small-en-v1.5, sat-3l-sm and the named-entity model. On the other four the gap lies inside the larger spread.

**The other timed configurations of each session.** These show that the "fastest" column is the lowest admitted median.

| Model | Second admitted | asirl against it | Not admitted (closeness `fail`) | Not taking part |
|---|---|---|---|---|
| all-MiniLM-L6-v2 | llama.cpp `f16-sorted-s4` 1.8811 (0.0338) | lead | ORT `default` 7.2715 (0.3995) | Ollama |
| bge-small-en-v1.5 | llama.cpp `f16-sorted-s16` 2.8341 (0.0361) | lead | ORT 10.4874 (1.0590) | Ollama |
| multilingual-e5-base | llama.cpp `f16-sorted-s16` 5.9916 (0.5372) | lead | ORT 24.4457 (1.8089) | Ollama |
| bge-m3 | llama.cpp `f16-sorted-s16` 19.2046 (0.5775) | lead (gap 4.1288 > 1.7671) | none | Ollama, ORT (no ONNX file in ax-k2-1) |
| snowflake-arctic-embed-m-v2.0 | none | n/a | ORT 32.6436 (1.2843) | Ollama; llama.cpp and MLX `cannot_run` (GteModel) |
| Qwen3-Embedding-0.6B | MLX `f16-sorted-s16` 27.4807 (5.6706) | neither | none | Ollama, ORT (no ONNX file) |
| sat-3l-sm | ORT `default` 8.0450 (0.3370) | lead | none | Ollama; llama.cpp `cannot_run` (no token-classification head) |
| xlm-roberta-base-mapa_coarse-ner | none | n/a | ORT 26.4848 (0.5346) | Ollama; llama.cpp `cannot_run` |
| bge-m3-zeroshot-v2.0-c | llama.cpp `f16-sorted-s16` 5.4283 (0.3985) | lead (gap 0.6636 > 0.4685) | ORT 26.7863 (0.3810) | Ollama |

The ORT closeness records in force (all of 2026-11-10, each carrying `verdict_does_not_decide_participation: true`) read `fail` on seven of the eight models ORT runs: cosine minima of 0.9707, 0.9221, 0.9383 and 0.9425 on the four embedders (snowflake with 30 texts unanswered); 0.99728 identical tokens on the named-entity model; 933 of 1 000 pairs on the zero-shot classifier. On sat-3l-sm ORT reads `pass` at 0.99968 identical tokens, so ORT is admitted there and is the second admitted competitor. Every Ollama record has `status` `does_not_take_part`, reason "ax-k2-1 runs <model> not through Ollama".

**Where the spread decides.** Four readings rest on one run.

- On bge-small-en-v1.5, asirl's spread of 0.1010 comes from round 7 at 1.776 s. The other nine runs lie between 1.675 and 1.690 s. The lead stands by 0.006 s of gap over that spread. On 2026-11-13 the same model's spread was 0.029.
- On multilingual-e5-base, MLX's spread of 2.5866 comes from its first run at 7.314 s. The other nine lie between 4.728 and 5.234 s.
- On bge-m3 and on Qwen3-Embedding-0.6B, the MLX runs scatter across the whole range (bge-m3 16.07 to 20.14 s; Qwen3 23.04 to 28.71 s). On Qwen3 the fastest admitted competitor is llama.cpp, whose spread of 2.6255 comes from one run at 26.145 s.

### 2. The lead of 2026-11-13 on the three own-path models

C2.3 records the lead of 2026-11-13 as the ground on which these three stay on the own path. Here the 2026-11-13 sessions are re-read with `lead_test` and set beside step 17's.

| Model | 2026-11-13 (`asima` `default`) against the fastest admitted | 2026-11-22 (`asirl` `own-f16`) against the fastest admitted | Holds |
|---|---|---|---|
| all-MiniLM-L6-v2 | 0.8675 (0.0137) against MLX 1.0418 (0.0494): gap 0.1743 > 0.0494, lead | 0.8654 (0.0298) against MLX 1.0637 (0.0333): gap 0.1983 > 0.0333, lead | yes |
| bge-small-en-v1.5 | 1.6812 (0.0290) against MLX 1.7973 (0.0384): gap 0.1161 > 0.0384, lead | 1.6806 (0.1010) against MLX 1.7876 (0.0561): gap 0.1070 > 0.1010, lead | yes, narrowly |
| snowflake-arctic-embed-m-v2.0 | 7.6393 (0.3663) against ORT 32.4641 (0.1284), the only timed competitor, whose closeness fails | 7.9101 (0.5805) against ORT 32.6436 (1.2843), closeness fails | no admitted competitor in either session; asirl leads ORT by a factor of about 4 both times |

asirl's own medians are close to those of 2026-11-13 on the first two models (−0.002 s and −0.001 s). On snowflake asirl's median is 0.271 s higher and its spread wider.

Snowflake's 2026-11-13 lead was over ORT, which the 2026-11-13 analysis already called a CPU project on an int8 file, and the current spec says the same (`## Model set of version 1`). Under protocol step 8 as revised ("i:Nein"), a configuration that fails the bar does not count. Snowflake therefore has had no admitted competitor in either session.

**User ruling at this step's approval (2026-11-22, answer "1"), relayed by the orchestrator.** snowflake-arctic-embed-m-v2.0 is stated as "no admitted competitor"; its `m2` routing stays `own-f16`, the only path that runs it. This report records the ruling. It does not reach it.

### 3. Backend, versions, session mode, GPU ratio

| Model | Backend (`m2` entry) | Foreign versions | Session mode | Warm-up sum | asirl GPU ratio | Configuration = routing entry |
|---|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | own, f16, kernels all `m2` | none | `all_loaded` | 9.11 GiB | 0.956 | yes |
| bge-small-en-v1.5 | own, f16, kernels all `m2` | none | `all_loaded` | 15.08 GiB | 0.976 | yes |
| multilingual-e5-base | mlx, f16 | mlx-c v0.8.0, MLX v0.32.4 | `all_loaded` | 25.92 GiB | 0.898 | yes |
| bge-m3 | mlx, f16 | mlx-c v0.8.0, MLX v0.32.4 | `all_loaded` | 33.83 GiB | 0.894 | yes |
| snowflake-arctic-embed-m-v2.0 | own, f16, kernels all `m2` (gate included) | none | `all_loaded` | 1.49 GiB | 0.956 | yes |
| Qwen3-Embedding-0.6B | llamacpp, f16 (cache `hit`) | record names none; entry names llama.cpp 0.9.0 at `cd959bae` | `all_loaded` | 35.99 GiB | 0.960 | yes |
| sat-3l-sm | mlx, f16 | mlx-c v0.8.0, MLX v0.32.4 | `all_loaded` | 15.19 GiB | 0.753 | yes |
| xlm-roberta-base-mapa_coarse-ner | mlx, f16 | mlx-c v0.8.0, MLX v0.32.4 | `all_loaded` | 12.10 GiB | 0.900 | yes |
| bge-m3-zeroshot-v2.0-c | mlx, f16 | mlx-c v0.8.0, MLX v0.32.4 | `all_loaded` | 20.18 GiB | 0.940 | yes |

- **Session mode.** Every session ran `all_loaded`, with the warm-up sum under the 48 GiB limit the session records (`memory_limit_bytes` 51 539 607 552). No project was moved to `load_per_round`.
- **GPU ratio.** The ratio is the record's `gpu.ratio`: the process's GPU time over the wall time of the timed runs. ORT reads 0.0 everywhere, since it runs on the CPU.
- **Comparison versions.** These are the record's `project_version` values: MLX 0.32.4, llama.cpp 0.9.0, ONNX Runtime 1.25.0. Ollama 0.40.0 has no figure, as it does not take part.
- **Which backend the library took.** Every asirl record names `project_details.backend.route` `override`. The adapter passes the routing entry's backend and weights as the load options `backend` and `weights` (`bench/harness/adapters/asirl.py`, module header). So the configuration timed is the routed one, but it reached the runtime through the override rather than through the router's own lookup.
- **The routing entries' `session` fields** still name the 2026-11-13 and 2026-11-14 sessions. Step 23 replaces them.

**A gap in Qwen3's record against C2.4.** The MLX-path records carry `mlx_c_version` v0.8.0 and `mlx_version` v0.32.4. The Qwen3-Embedding-0.6B asirl record names no llama.cpp version or commit anywhere; only the routing entry does. C2.4 asks that the record of the final comparison name "the versions of the foreign libraries it was measured under". This report files nothing (dispatch scope); see `## Recommendations`.

### 4. Closeness of asirl's own records

These are step 17's records, measured through the Go interface in build `4fbec24`, all `verdict` `pass`, `measured_through` asirl itself. Step 16's records (build `4712642`) carry the same figures to every digit printed, on all nine models.

| Model | Kind | Record (`bench/results/closeness/<model>/`) | Figure | Bar |
|---|---|---|---|---|
| all-MiniLM-L6-v2 | embed | `20261122T134754Z-asirl-own-f16.json` | 224 texts, min cos 0.99999914, p1 0.99999926, mean 0.99999964 | min cos ≥ 0.999 |
| bge-small-en-v1.5 | embed | `20261122T135009Z-asirl-own-f16.json` | 224, min 0.99999928, p1 0.99999959, mean 0.99999976 | ≥ 0.999 |
| multilingual-e5-base | embed | `20261122T135417Z-asirl-mlx-f16.json` | 224, min 0.99996026, p1 0.99996615, mean 0.99999308 | ≥ 0.999 |
| bge-m3 | embed | `20261122T140423Z-asirl-mlx-f16.json` | 254, min 0.99963820, p1 0.99995315, mean 0.99999478 | ≥ 0.999 |
| snowflake-arctic-embed-m-v2.0 | embed | `20261122T141516Z-asirl-own-f16.json` | 254, min 0.99999945, p1 0.99999954, mean 0.99999971 | ≥ 0.999 |
| Qwen3-Embedding-0.6B | embed | `20261122T142305Z-asirl-llamacpp-f16.json` | 257, min 0.99999866, p1 0.99999918, mean 0.99999959 | ≥ 0.999 |
| sat-3l-sm | label_tokens | `20261122T143854Z-asirl-mlx-f16.json` | 28 467 of 28 468 tokens identical, 0.99996487 | ≥ 0.999 |
| xlm-roberta-base-mapa_coarse-ner | label_tokens | `20261122T144112Z-asirl-mlx-f16.json` | 27 953 of 27 953, 1.0 | ≥ 0.999 |
| bge-m3-zeroshot-v2.0-c | label_pairs | `20261122T144900Z-asirl-mlx-f16.json` | 999 of 1 000 pairs, 0.999; mean abs. probability difference 0.00046714 | share ≥ 0.995, mean ≤ 0.01 |

The narrowest margin is bge-m3's: 0.00064 above the bar. That is still wider than the MLX runner's 0.00050 of 2026-11-10 (0.99950477). The embedder sets exclude their one over-limit text on both sides (`excluded`, one entry each), as in earlier records.

**multilingual-e5-base and issue `261117-1311-…`.** No `own-f16` closeness record exists for this model under any timestamp. The model's records under the new names are `mlx-f16` only, and the own path's last record is `20261113T212304Z-asima-default.json`. The configurations run writes closeness for the routed candidate alone, so `make asirl-session MODEL=multilingual-e5-base CONFIGURATIONS=own-f16,mlx-f16` still cannot run (commit `1c95eb3`'s message). The `m2` routing of this model to MLX rests on the experiment's session of 2026-11-14 and on step 17's figures against the runners. There is no same-session comparison of asirl's own path against asirl's MLX path under the layer build. The issue stays open.

### 5. Memory against 12 GiB and 5 GiB, with the estimate

Step 16's records. The reading is the ruled reading: the footprint plus the mapped files on the own path and the llama.cpp path, the footprint alone on the MLX path, which copies its weights. The budgets are 12 884 901 888 bytes (12 GiB, 16 GB tier) and 5 368 709 120 bytes (5 GiB, 8 GB tier).

| Model | Configuration | Footprint | File term | Ruled reading (GiB) | Estimate (GiB) | Estimate − reading | 12 GiB | 5 GiB |
|---|---|---|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | own-f16 | 0.095 | 0.085 | 0.179 | 0.305 | +0.126 | within | within |
| bge-small-en-v1.5 | own-f16 | 0.111 | 0.124 | 0.235 | 0.365 | +0.130 | within | within |
| multilingual-e5-base | mlx-f16 | 2.393 | 0 | 2.393 | 2.568 | +0.174 | within | within |
| bge-m3 | mlx-f16 | 3.665 | 0 | 3.665 | 3.200 | **−0.464** (−498 668 376 bytes) | within | within |
| snowflake-arctic-embed-m-v2.0 | own-f16 | 0.379 | 1.138 | 1.516 | 1.993 | +0.477 | within | within |
| Qwen3-Embedding-0.6B (run) | llamacpp-f16 | 3.723 | 1.115 (GGUF) | 4.838 | 8.080 | +3.242 | within | within |
| Qwen3-Embedding-0.6B (build) | llamacpp-f16 | 3.683 | 0 | 3.683 | 0.329 (`estimate_build`) | **−3.355** | within | within |
| sat-3l-sm | mlx-f16 | 1.861 | 0 | 1.861 | 2.449 | +0.588 | within | within |
| xlm-roberta-base-mapa_coarse-ner | mlx-f16 | 2.555 | 0 | 2.555 | 2.568 | +0.013 | within | within |
| bge-m3-zeroshot-v2.0-c | mlx-f16 | 3.114 | 0 | 3.114 | 3.200 | +0.086 | within | within |

- **No model lacks a configuration within 12 GiB.** Every timed configuration passes C7 (finding 4) and reads within 12 GiB, so the timed configuration is each model's 16 GB evidence.
- **Two estimates lie below their reading.** The first is bge-m3's MLX estimate. The second is Qwen3's build estimate against its build reading, which is defined as the footprint of a whole load that built into an empty cache. C8.4 calls an estimate below a reading a defect of the estimate. Both are issue `261122-1600-…`, items 1 and 2, which also records the third finding behind these figures: the harness's Python `mlx_estimate` has no head term. That is why the named-entity and zero-shot records carry copies terms of 554 906 112 and 1 133 410 304 bytes, the pre-`4712642` figures. With the head term the runtime's figures would be higher by about 20 kB and 2.1 MB per the issue. On the named-entity model the estimate's margin over the reading is only 14 036 576 bytes (0.013 GiB). This report cites the issue and does not resolve it.
- **The session's own readings agree.** The asirl compare records' `memory.peak_footprint_bytes` lie within 0.25 GiB of the memory records' footprints on every model, for example bge-m3 3.655 against 3.665 GiB and Qwen3 3.791 against 3.723 GiB.

### 6. The 8 GB tier (C8.3)

**Within 5 GiB by the ruled reading: all nine models.** In order of reading: all-MiniLM-L6-v2 (0.179 GiB), bge-small-en-v1.5 (0.235), snowflake-arctic-embed-m-v2.0 (1.516), sat-3l-sm (1.861), multilingual-e5-base (2.393), xlm-roberta-base-mapa_coarse-ner (2.555), bge-m3-zeroshot-v2.0-c (3.114), bge-m3 (3.665), Qwen3-Embedding-0.6B (4.838 run, 3.683 build).

Two qualifications bear on the list without changing it.

- Qwen3-Embedding-0.6B is within 5 GiB by 0.162 GiB (173 640 800 bytes). Its budget estimate of 8.080 GiB is above 5 GiB, because the estimate's activation term is sized for `n_ctx` 32 768 (6 752 829 440 bytes). inference: on a device whose available amount lies under 8.080 GiB, the budget's refusal-before-load (C5.5) would refuse this model although its measured reading fits. Whether that happens on an 8 GB Mac depends on the available amount the budget compares against, which no record on this machine shows.
- bge-m3's estimate lies below its reading (finding 5). On an 8 GB Mac the budget would therefore admit it on a figure 0.464 GiB short of what it was measured to need, and the reading's own margin to 5 GiB is 1.335 GiB.

### 7. The stop clauses step 18 names

```mermaid
flowchart TD
    S[Step 17 sessions and step 16 records, M2 Max] --> A{Admitted competitor exists?}
    A -->|no: snowflake| N[Clause: no admitted competitor<br/>returned to the user; ruled 2026-11-22, answer 1]
    A -->|yes: eight models| B{asirl slower beyond variation?}
    B -->|no: all eight| C{Configuration within 12 GiB passing C7?}
    C -->|yes: all nine| I[Input to step 23; read at closure]
    B -.->|none| F[Clause: routed model fails its criterion]
    C -.->|none| G[Clause: no 16 GB evidence]
```

| Clause (plan `## Where this work stops`, spec `## Stops when`) | Models on the M2 Max |
|---|---|
| A routed model is slower beyond variation than the fastest admitted configuration | none |
| No admitted competitor | snowflake-arctic-embed-m-v2.0; returned to the user and ruled at this step's approval (finding 2) |
| No configuration within 12 GiB that passes C7 | none |

Because no routed model fails the criterion, the report has no candidate causes to give (port does more work, or layer overhead). Snowflake's case is the one approval condition present, and the user has answered it.

### 8. Where the criterion stands

The figures above are the M2 Max's alone. Spec protocol step 11 makes both machines measurement machines. It reads steps 7 and 8 per machine and says a model meets the criterion "only when it meets it on each machine against that machine's fastest admitted competitor"; C2.3 says the same for the encoder part. The criterion for the encoder part is therefore **not met by this report**. On the M2 Max, eight models meet it and one cannot be evaluated. The part as a whole is met only once step 38 (`261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md`) reads the M3 Max's sessions of record (step 37) by the same rule.

## Implications

- Step 23 can take step 17's sessions as the `m2` sessions of record for all nine encoders. No figure here returns a routed model to the user. Snowflake's routing stands on the user's ruling rather than on a comparison.
- The `m2` routing needs no change on these figures. Every routed configuration beats every admitted runner by median. The MLX-routed sat-3l-sm and named-entity model now lead the MLX runner itself, where the spec's table of 2026-11-15 listed them "to be measured".
- bge-small-en-v1.5's lead rests on a 0.006 s margin set by one slow run. A repeat session could read "no lead", which still meets the criterion "not slower beyond variation". Only C2.3's "the lead … is the ground on which they stay on the own path" turns on it, and that sentence names the lead of 2026-11-13, which holds.
- The memory side leaves two estimate defects open (issue `261122-1600-…`). Both matter for the budget's refusal before load. Neither changes a tier verdict, since those are taken on readings.

## Recommendations

- **orchestrator:** carry snowflake's ruling into step 23's routing comment for `snowflake-arctic-embed-m-v2.0`, citing this report.
- **orchestrator, to file:** the Qwen3-Embedding-0.6B asirl compare record names no llama.cpp version or commit (finding 3), against C2.4. This analysis was dispatched read-only except for the report, so it files no issue. The fix belongs to the asirl adapter's llama.cpp settings (code-implementer). The records of `20261122T142447Z` stay as written.
- **code-implementer:** issue `261122-1600-…` before step 37's M3 Max memory records, as the issue itself sets out.
- **code-implementer:** issue `261117-1311-…` when the e5-base own-against-MLX session is wanted. It needs an `own-f16` closeness record for multilingual-e5-base first.

## Filed Issues

None. The dispatch limited writes to this report.

## Sources

- `bench/results/compare-encoders/<model>/20261122T1347–1449xxZ-{asirl,ort,ollama,llamacpp,mlx}.json` (45 files) and `…/20261113T211715Z-*`, `…/20261113T211927Z-*`, `…/20261113T214435Z-*`
- `bench/results/closeness/<model>/20261122T*-asirl-*.json` (18 files); the comparison projects' records in force: `20261110T0926xxZ-ort-default.json`, `20261110T15xxxxZ-llamacpp-*.json`, `20261110T19–21xxxxZ-mlx-*.json`
- `bench/results/selection/<model>/20261122T*-asirl.json`
- `bench/results/memory/<model>/20261122T1341–1344xxZ-asirl-*.json`
- `bench/harness/stats.py` (`summarise`, `lead_test`); `bench/harness/compare.py` (module header); `bench/harness/adapters/asirl.py` (module header, configuration names); `bench/models.toml` (`[models.routing.m2]` of each encoder)
- commits `1c95eb3`, `4fbec24`, `4712642` (messages); `git diff --stat 4712642 4fbec24 -- runtime go bench/harness` (empty)
- `261115-1226-spec-asirl-three-backend-layer-v1.md` `## Measurement protocol`, C2, C7, C8, `## Stops when`; `261115-1524-plan-asirl-three-backend-layer-v1.md` step 18, `## Where this work stops`
- Extraction scripts, outside the repository: `/Users/kai/.fusion-tmp/c73c0e62/s18/extract.py`, `/Users/kai/.fusion-tmp/c73c0e62/s18/extract2.py`

## Open Questions

- [ ] Does the budget's 8.080 GiB estimate for Qwen3-Embedding-0.6B refuse the model on an 8 GB Mac although its reading is 4.838 GiB? This needs the available amount the budget compares against on such a device. The answer bears on whether listing it "expected to run on 8 GB" holds at load.

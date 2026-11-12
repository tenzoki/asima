# Analysis: baseline of the comparison projects

**Date:** 2026-11-12 07:06
**Type:** Document Study
**Status:** Complete
**Requested by:** orchestrator, plan step 19 of `261109-1644-plan-apple-silicon-inference-runtime-v1.md`
**Cross-references:** `261109-1831-request-sets-and-comparison-protocol.md`; `261109-1521-spec-apple-silicon-inference-runtime-v1.md` (C7, C8, `## Measurement protocol`, `## User Decisions Pending` item 3); `261109-1629-apple-silicon-inference-runtime-v1.md` (`## The user's words`, the ruling of 2026-11-09 on the timed configuration and the 12 GiB budget); `261110-1140-step-12-found-the-machine-check-refuses-under-ordinary-load-and-three-gaps-in-the-plan-and-analysis-text.md`; `261112-0706-ollamas-timed-figures-carry-a-prompt-cache-hit-on-every-run-which-the-request-design-was-meant-to-prevent.md` (closed at commit `39dc823`); `261112-1144-is-a-lead-reachable.md` (step 25, the first gate, ruled on 2026-11-12)

**Revised a second time on 2026-11-12**, after the user's ruling on question 5 of the first gate (`261112-1144-is-a-lead-reachable.md` `## Open Questions`; work item `261109-1629-apple-silicon-inference-runtime-v1.md` `## The user's words`, the last bullet, 5.2: Ollama's cached figures do not stand, the adapter defeats the prompt cache between rounds and the two Ollama generative sessions are repeated) and after commit `39dc823`, which carries the mechanism and the two repeated sessions. Every Ollama figure of the two generative models in this report is now read from the repeated records `bench/results/baseline/ministral-3-14b/20261112T194400Z-ollama.json` and `bench/results/baseline/qwen3.5-9b/20261112T190949Z-ollama.json`: medians, spreads, per-run times, time to the first piece, GPU ratio, loading, memory and cached tokens. The cached records of 2026-11-11 (`20261111T181959Z-ollama.json`, `20261111T130644Z-ollama.json`) stay in the directory, superseded: `make baseline-check` reads the newest session per pair. Finding 4 is rewritten as what was found and what was done; the cache-free bounds taken from the warm-up are replaced by the measured figures; the prefill shares are stated for Ollama as for the other projects; the ranking per model is rewritten from the records; the summary table, finding 6's reading 3, `## Implications`, `## Recommendations` and `## Open Questions` follow. The loading statement keeps its new caveat (Ollama's runner enters every timed run cold). The bf16 load-per-round marking stays. The encoder figures and every llama.cpp and MLX figure are unchanged.

**Revised 2026-11-12**, after the user read finding 4. The user's words, verbatim: "Zeit bis zum ersten Stück: 3 s gegen 40–54 s misst hier „Cache-Treffer gegen kompletten Prefill", nicht Ollama gegen MLX. Im Bericht sollte das so stehen und nicht als Geschwindigkeitsvorteil der Engine. Gesamtzeiten: Wenn sich die Runden denselben langen Prompt-Anfang teilen, profitiert Ollama auch bei den Gesamtzeiten vom Cache. Dann ist der MLX-Vorsprung bei qwen3.5:9b (141 s gegen 156 s) eher unterschätzt. Auch der 4-bit-„Sieg" von Ollama bei ministral-3:14b könnte zum Teil vom Cache kommen. Ich würde im Bericht prüfen oder ausweisen, welcher Anteil der Gesamtzeit Prefill ist." And: "Zum Keep-Alive-Fix. Dass er nur im Ladeaufruf des Adapters sitzt, ist sauber. Im Bericht sollte trotzdem kurz stehen, dass die Ladezeit jetzt bei allen drei Laufzeiten gleich behandelt wird. Die Ausnahme ist der bf16-Lauf, der wegen der 48-GiB-Grenze im Lade-pro-Runde-Modus lief und deshalb gesondert markiert werden sollte." The revision changes finding 4 (first-piece reading, prefill shares, the cache-free bound, loading and the load-per-round exception), the summary table of the fastest configurations and `## Implications`. The measured figures are unchanged and stay the figures of record (until the second revision above, which replaces the two Ollama generative figures by the repeated sessions').

## Question

What does asima have to beat, per model, and what do the records say about how close each comparison project's results are to the uncompressed originals? The report answers both from the records the baseline wrote, so that the user can rule on the one open closeness question, the closeness of generated text, with the figures in front of them.

## Scope

Every record under `bench/results/baseline/` (56 files at the first writing; 58 since commit `39dc823` added the two repeated Ollama sessions), `bench/results/closeness/` (129 files), `bench/results/selection/` (22 files) and the generative records under `bench/results/dry/` (52 files in all, 16 of them generative). Every figure below was read by a script from these files and is cited by the record's file name, so that it can be checked against the file. The three record checks pass on the whole corpus: `python3 -B -m bench.harness.records --check bench/results/baseline` (56 ok at the first writing, 58 ok at the second revision), `python3 -B -m bench.harness.closeness --check bench/results/closeness` (129 ok), `python3 -B -m bench.harness.configurations --check bench/results/selection` (22 ok). The dispatch named 58 baseline records; the directory held 56 at the first writing, which is the count the record check reported then. At the second revision `make baseline-check PART=generation` reads the newest session per pair, the two repeated Ollama sessions among them, and reports 16 passed, 0 failed.

Git tree read at the first writing: `/System/Volumes/Data/Projects/productive/F11-asima/asima` at HEAD `4a9226fcdf908ac6e597c0c965529064aa3d942e` (2026-11-12T00:53:47+01:00), branch `main`, 29 commits ahead of `origin/main`, working tree with two modified workbench files and untracked workbench state files, no change under `bench/`. At the second revision: HEAD `d6ca5e56bf7187e172d3207305ce1d16d7ed5d9c` (2026-11-12T22:10:28+01:00), branch `main`, 42 commits ahead of `origin/main`, working tree with one modified workbench file and untracked workbench state files, no change under `bench/`. Every present-tense claim about the Ollama figures of the generative models is dated by the second commit, every other by the first.

How a figure in this report is traced to the files:

```mermaid
flowchart LR
    subgraph selection["bench/results/selection/<model>/"]
        S["selection record\n(candidates, screening medians, the selected one)"]
    end
    subgraph closeness["bench/results/closeness/<model>/"]
        C["closeness record per candidate\n(figures, verdict, measured_through)"]
    end
    subgraph baseline["bench/results/baseline/<model>/"]
        B["result record per project and configuration\n(median, spread, runs, session, memory, token rule)"]
    end
    S -->|names| C
    S -->|"selects the configuration of"| B
    C -->|"same model, project, configuration"| B
```

A figure of speed comes from a baseline record; a figure of closeness from a closeness record; a screening median from a selection record. The three are joined on model, project and configuration, which is also what `make baseline-check` joins on.

**Conventions in the tables.** A median is the median of the ten counted runs in seconds; a spread is the slowest run minus the fastest. "CPU, int8" means ONNX Runtime's default execution provider on an int8 file, which is how ax-k2-1 runs it. "GPU, f16" means every parameter in 16-bit floats on the Metal device. A closeness verdict of `fail` on an ONNX Runtime record does not decide participation (`verdict_does_not_decide_participation: true`): the configuration is taken as ax-k2-1 runs it. The session id is the `session.id` field of the record, which is also the first part of its file name.

## Findings

### 1. Which projects run which model

Every model has at least one timed competitor, so there is no model that no project can run. One model has a single competitor.

| Model | ONNX Runtime | Ollama | llama.cpp | MLX |
|---|---|---|---|---|
| all-MiniLM-L6-v2 | timed, CPU, int8 | not configured in ax-k2-1 | timed, GPU, f16 | timed, GPU, f16 |
| bge-small-en-v1.5 | timed, CPU, int8 | not configured | timed, GPU, f16 | timed, GPU, f16 |
| multilingual-e5-base | timed, CPU, int8 | not configured | timed, GPU, f16 | timed, GPU, f16 |
| bge-m3 | no ONNX file in ax-k2-1 | not configured | timed, GPU, f16 | timed, GPU, f16 |
| snowflake-arctic-embed-m-v2.0 | timed, CPU, int8 | not configured | **cannot run** | **cannot run** |
| Qwen3-Embedding-0.6B | no ONNX file | not configured | timed, GPU, f16 | timed, GPU, f16 |
| sat-3l-sm | timed, CPU, int8 | not configured | **cannot run** | timed, GPU, f16 |
| xlm-roberta-base-mapa_coarse-ner | timed, CPU, int8 | not configured | **cannot run** | timed, GPU, f16 |
| bge-m3-zeroshot-v2.0-c | timed, CPU, int8 | not configured | timed, GPU, f16 | timed, GPU, f16 |
| qwen3.5:9b | no ONNX file | timed, nvfp4, runner `mlx` | timed, three rungs | timed, three rungs |
| ministral-3:14b | no ONNX file | timed, Q4_K_M, runner `llamacpp` | timed, three rungs | timed, three rungs |

**Projects that cannot load a model**, with the reason the record carries:

- llama.cpp, snowflake-arctic-embed-m-v2.0: the converter at commit `cd959bae` does not support the architecture `GteModel`, and `src/llama-arch.cpp` names no GTE architecture (`baseline/snowflake-arctic-embed-m-v2.0/20261111T115642Z-llamacpp.json`, status `cannot_run`).
- MLX, snowflake-arctic-embed-m-v2.0: mlx-embeddings 0.1.0 has no model code for `model_type gte` (`baseline/snowflake-arctic-embed-m-v2.0/20261111T115642Z-mlx.json`, `cannot_run`).
- llama.cpp, sat-3l-sm: the converter does not support `SubwordXLMForTokenClassification`, and the library has no token-classification head (`baseline/sat-3l-sm/20261111T121341Z-llamacpp.json`, `cannot_run`).
- llama.cpp, xlm-roberta-base-mapa_coarse-ner: the converter does not support `XLMRobertaForTokenClassification`, same missing head (`baseline/xlm-roberta-base-mapa_coarse-ner/20261111T121541Z-llamacpp.json`, `cannot_run`).

**Projects that ran a model and passed closeness in no candidate:** none. Every candidate of llama.cpp and MLX that was measured passed its C7 test (72 llama.cpp and 48 MLX encoder closeness records, all `pass`; the count is the record check's). The four `cannot_run` records above are the only non-participation beside the `does_not_take_part` records, which record that ax-k2-1 does not run the model through that project.

**The single-competitor model:** snowflake-arctic-embed-m-v2.0, the active embedder of ax-k2-1, is run by ONNX Runtime alone, on the CPU (`execution_provider: "CPU, the default"`), from the int8 file `snowflake-arctic-embed-m-v2.0.onnx` (`baseline/snowflake-arctic-embed-m-v2.0/20261111T115642Z-ort.json`). Its session held one project (`session.projects: ["ort"]`), so there was no alternation. A lead over this figure is a lead over a CPU project on compressed weights, which is the reading the protocol report anticipated (`261109-1831-request-sets-and-comparison-protocol.md`, `## Implications`).

### 2. Encoder models: medians, spreads, the fastest, and closeness

Nine encoder models. For each: every timed project's median and spread, the configuration, and the closeness figure of that configuration. The fastest project is marked. A lead counts under the spec's rule (`## Measurement protocol`, step 7) when the gap between two medians exceeds the larger of their spreads; where the fastest project's gap to the second does not, the row says so.

**all-MiniLM-L6-v2** (embed, 40 requests, cap 256; session `20261111T112938Z`, projects ort, llamacpp, mlx, all loaded)

| Project | Configuration | Median | Spread | Closeness (C7: cosine ≥ 0.999 on every text) | Records |
|---|---|---|---|---|---|
| ONNX Runtime | default, CPU, int8 | 7.463 s | 0.452 s | **fail**: min 0.9707, 1st pct 0.9715, mean 0.9875, 224 of 224 texts below; taken as ax-k2-1 runs it | `baseline/all-MiniLM-L6-v2/20261111T112938Z-ort.json`; `closeness/all-MiniLM-L6-v2/20261110T092634Z-ort-default.json` |
| llama.cpp | f16-sorted-s4, GPU | 1.874 s | 0.057 s | pass: min 0.999996, mean 0.999999 | `…T112938Z-llamacpp.json`; `closeness/…/20261110T154437Z-llamacpp-f16-sorted-s4.json` |
| **MLX** | f16-sorted-s16, GPU | **1.071 s** | 0.060 s | pass: min 0.999997, mean 0.999999 | `…T112938Z-mlx.json`; `closeness/…/20261110T195132Z-mlx-f16-sorted-s16.json` |

The lead of MLX over llama.cpp (0.803 s) exceeds both spreads. The repeat session of this model is in finding 5.

**bge-small-en-v1.5** (embed, cap 512; session `20261111T113142Z`, ort, llamacpp, mlx)

| Project | Configuration | Median | Spread | Closeness | Records |
|---|---|---|---|---|---|
| ONNX Runtime | default, CPU, int8 (`model_int8.onnx`, the configured file) | 10.680 s | 0.599 s | **fail**: min 0.9221, mean 0.9738, 224 of 224 below | `baseline/bge-small-en-v1.5/20261111T113142Z-ort.json`; `closeness/bge-small-en-v1.5/20261110T092635Z-ort-default.json` |
| llama.cpp | f16-sorted-s16, GPU | 2.842 s | 0.029 s | pass: min 0.999998 | `…T113142Z-llamacpp.json`; `closeness/…/20261110T154625Z-llamacpp-f16-sorted-s16.json` |
| **MLX** | f16-sorted-s16, GPU | **1.789 s** | 0.078 s | pass: min 0.999998 | `…T113142Z-mlx.json`; `closeness/…/20261110T195333Z-mlx-f16-sorted-s16.json` |

**multilingual-e5-base** (embed, cap 512; session `20261111T113600Z`, ort, llamacpp, mlx)

| Project | Configuration | Median | Spread | Closeness | Records |
|---|---|---|---|---|---|
| ONNX Runtime | default, CPU, int8 | 25.279 s | 40.681 s | **fail**: min 0.9383, mean 0.9719, 224 of 224 below | `baseline/multilingual-e5-base/20261111T113600Z-ort.json`; `closeness/multilingual-e5-base/20261110T092637Z-ort-default.json` |
| llama.cpp | f16-sorted-s16, GPU | 6.248 s | 1.944 s | pass: min 0.999971 | `…T113600Z-llamacpp.json`; `closeness/…/20261110T154911Z-llamacpp-f16-sorted-s16.json` |
| **MLX** | f16-sorted-s16, GPU | **5.156 s** | 1.331 s | pass: min 0.999947 | `…T113600Z-mlx.json`; `closeness/…/20261110T195706Z-mlx-f16-sorted-s16.json` |

The spreads of this session are inflated by external load in rounds 9 and 10 (finding 5). The MLX lead over llama.cpp (1.092 s) is smaller than llama.cpp's spread (1.944 s), so under the spec's rule the two are within variation in this session; without the two stretched rounds, every llama.cpp run lies between 6.015 s and 6.449 s and every MLX run between 4.788 s and 5.326 s.

**bge-m3** (embed, limit 8192; session `20261111T114516Z`, llamacpp and mlx only)

| Project | Configuration | Median | Spread | Closeness | Records |
|---|---|---|---|---|---|
| llama.cpp | f16-sorted-s16, GPU | 19.321 s | 1.539 s | pass: min 0.999467, 1st pct 0.999822 | `baseline/bge-m3/20261111T114516Z-llamacpp.json`; `closeness/bge-m3/20261110T155411Z-llamacpp-f16-sorted-s16.json` |
| **MLX** | f16-sorted-s16, GPU | **16.390 s** | 0.769 s | pass: min 0.999505, 1st pct 0.999925 | `…T114516Z-mlx.json`; `closeness/…/20261110T200222Z-mlx-f16-sorted-s16.json` |

ONNX Runtime and Ollama do not take part (`…T114516Z-ort.json`, `…T114516Z-ollama.json`, status `does_not_take_part`). Both f16 minima lie within 0.0006 of the 0.999 bar; the f32 candidates of both projects reach 1.000000 and were slower (finding 3).

**snowflake-arctic-embed-m-v2.0** (embed, cap 512, 768 dimensions; session `20261111T115642Z`, ort alone)

| Project | Configuration | Median | Spread | Closeness | Records |
|---|---|---|---|---|---|
| **ONNX Runtime** | default, CPU, int8 | **32.947 s** | 0.232 s | **fail**: min 0.9425, mean 0.9735, 224 of 224 below; 30 texts over the cap of 512 unanswered, because ax-k2-1 refuses them | `baseline/snowflake-arctic-embed-m-v2.0/20261111T115642Z-ort.json`; `closeness/snowflake-arctic-embed-m-v2.0/20261110T092641Z-ort-default.json` |

The only competitor. llama.cpp and MLX cannot run the model (finding 1).

**Qwen3-Embedding-0.6B** (embed, limit 32768, last-token pooling; session `20261111T120253Z`, llamacpp and mlx)

| Project | Configuration | Median | Spread | Closeness | Records |
|---|---|---|---|---|---|
| llama.cpp | f16-sorted-s16, GPU | 24.268 s | 0.859 s | pass: min 0.999999 | `baseline/Qwen3-Embedding-0.6B/20261111T120253Z-llamacpp.json`; `closeness/Qwen3-Embedding-0.6B/20261110T160923Z-llamacpp-f16-sorted-s16.json` |
| **MLX** | f16-sorted-s16, GPU | **23.703 s** | 5.245 s | pass: min 0.999994 | `…T120253Z-mlx.json`; `closeness/…/20261110T202624Z-mlx-f16-sorted-s16.json` |

The gap (0.565 s) is smaller than MLX's spread (5.245 s): the two projects are within variation. MLX's runs range from 23.110 s to 28.355 s; three runs above 26 s set the spread.

**sat-3l-sm** (token labels, windows of 510, stride 256; session `20261111T121341Z`, ort and mlx)

| Project | Configuration | Median | Spread | Closeness (C7: ≥ 99.9 % identical labels) | Records |
|---|---|---|---|---|---|
| ONNX Runtime | default, CPU, int8 | 8.187 s | 0.117 s | **pass**: 99.968 % (28 459 of 28 468 tokens) | `baseline/sat-3l-sm/20261111T121341Z-ort.json`; `closeness/sat-3l-sm/20261110T092647Z-ort-default.json` |
| **MLX** | f16-whole, GPU | **1.661 s** | 0.228 s | pass: 100 % (28 468 of 28 468) | `…T121341Z-mlx.json`; `closeness/sat-3l-sm/20261110T210607Z-mlx-f16-whole.json` |

sat-3l-sm is the one model whose ONNX Runtime file passes C7 as ax-k2-1 runs it.

**xlm-roberta-base-mapa_coarse-ner** (token labels, stride 128; session `20261111T121541Z`, ort and mlx)

| Project | Configuration | Median | Spread | Closeness | Records |
|---|---|---|---|---|---|
| ONNX Runtime | default, CPU, int8 | 26.693 s | 0.280 s | **fail**: 99.728 % (27 877 of 27 953) | `baseline/xlm-roberta-base-mapa_coarse-ner/20261111T121541Z-ort.json`; `closeness/xlm-roberta-base-mapa_coarse-ner/20261110T092649Z-ort-default.json` |
| **MLX** | f16-whole, GPU | **5.068 s** | 0.382 s | pass: 100 % (27 953 of 27 953) | `…T121541Z-mlx.json`; `closeness/…/20261110T211159Z-mlx-f16-whole.json` |

**bge-m3-zeroshot-v2.0-c** (pair labels, 1 000 pairs; session `20261111T122217Z`, ort, llamacpp, mlx)

| Project | Configuration | Median | Spread | Closeness (C7: ≥ 99.5 % identical, mean abs. probability difference ≤ 0.01) | Records |
|---|---|---|---|---|---|
| ONNX Runtime | default, CPU, int8 | 27.125 s | 0.290 s | **fail**: 93.3 % identical (933 of 1 000), mean abs. diff 0.0361 | `baseline/bge-m3-zeroshot-v2.0-c/20261111T122217Z-ort.json`; `closeness/bge-m3-zeroshot-v2.0-c/20261110T092654Z-ort-default.json` |
| llama.cpp | f16-sorted-s16, GPU | 5.411 s | 0.614 s | pass: 99.9 % (999), 0.00112 | `…T122217Z-llamacpp.json`; `closeness/…/20261110T164004Z-llamacpp-f16-sorted-s16.json` |
| **MLX** | f16-sorted-s16, GPU | **5.134 s** | 0.397 s | pass: 99.9 % (999), 0.00048 | `…T122217Z-mlx.json`; `closeness/…/20261110T212626Z-mlx-f16-sorted-s16.json` |

The gap (0.277 s) is smaller than llama.cpp's spread (0.614 s): within variation.

**Summary of the encoder part.** MLX is the fastest project on eight of the nine encoder models, llama.cpp second on the six it runs, and ONNX Runtime last wherever it takes part, by factors between 4.9 (sat-3l-sm, 8.187 s against 1.661 s) and 7.0 (all-MiniLM-L6-v2, 7.463 s against 1.071 s) over the fastest GPU project. On the ninth, snowflake-arctic-embed-m-v2.0, ONNX Runtime is the only figure. The ONNX Runtime files fail C7 on six of the seven models ax-k2-1 configures them for; sat-3l-sm passes. The seven ONNX files are all int8 (`bench/models.toml` and the protocol report's file table); their closeness verdict does not decide participation.

### 3. The candidates of llama.cpp and MLX, and how close the choice was

Each encoder model had eight candidates per project (`f16` and `f32`, or `bf16` where that is the published precision, each in the layouts `whole`, `sorted-s1`, `sorted-s4`, `sorted-s16`); the classifier under MLX had four (f16 only, its published precision). Every candidate passed closeness, so the choice fell to the screening medians (one warm-up, three runs). The tables name every candidate's closeness figure and screening median; the selected one is in bold. Records: `selection/<model>/<session>-<project>.json`, with the closeness figures from the per-candidate closeness records of the same session.

**all-MiniLM-L6-v2**, llama.cpp (`selection/all-MiniLM-L6-v2/20261110T154437Z-llamacpp.json`): f16-whole 2.368 s (cos min 0.999996); f16-sorted-s1 3.086 s (0.999996); **f16-sorted-s4 1.825 s** (0.999996); f16-sorted-s16 1.835 s (0.999996); f32-whole 2.420 s (0.999996); f32-sorted-s1 3.422 s (0.999996); f32-sorted-s4 1.925 s (0.999995); f32-sorted-s16 1.867 s (0.999995). The choice over f16-sorted-s16 was 0.010 s.

**all-MiniLM-L6-v2**, MLX (`…/20261110T195132Z-mlx.json`): f16-whole 1.031 s (0.999997); f16-sorted-s1 2.421 s (0.999997); f16-sorted-s4 1.239 s (0.999996); **f16-sorted-s16 0.981 s** (0.999997); f32-whole 1.445 s (1.000000); f32-sorted-s1 2.530 s (1.000000); f32-sorted-s4 1.407 s (1.000000); f32-sorted-s16 1.186 s (1.000000).

**bge-small-en-v1.5**, llama.cpp (`selection/bge-small-en-v1.5/20261110T154625Z-llamacpp.json`): f16-whole 3.417 s (0.999998); f16-sorted-s1 6.240 s; f16-sorted-s4 3.205 s; **f16-sorted-s16 2.812 s** (0.999998); f32-whole 3.469 s; f32-sorted-s1 6.581 s; f32-sorted-s4 3.305 s; f32-sorted-s16 2.888 s (every candidate cos min 0.999998).

**bge-small-en-v1.5**, MLX (`…/20261110T195333Z-mlx.json`): f16-whole 1.901 s (0.999998); f16-sorted-s1 4.310 s; f16-sorted-s4 2.279 s; **f16-sorted-s16 1.820 s** (0.999998); f32-whole 2.856 s (1.000000); f32-sorted-s1 4.690 s; f32-sorted-s4 2.659 s; f32-sorted-s16 2.297 s (f32 candidates all 1.000000). The choice over f16-whole was 0.081 s.

**multilingual-e5-base**, llama.cpp (`selection/multilingual-e5-base/20261110T154911Z-llamacpp.json`): f16-whole 7.044 s (0.999971); f16-sorted-s1 10.465 s (0.999965); f16-sorted-s4 6.894 s (0.999968); **f16-sorted-s16 6.503 s** (0.999971); f32-whole 7.779 s (0.999971); f32-sorted-s1 11.246 s; f32-sorted-s4 7.702 s; f32-sorted-s16 7.218 s.

**multilingual-e5-base**, MLX (`…/20261110T195706Z-mlx.json`): f16-whole 5.851 s (0.999947); f16-sorted-s1 8.556 s (0.999951); f16-sorted-s4 5.677 s (0.999947); **f16-sorted-s16 5.333 s** (0.999947); f32-whole 7.054 s (1.000000); f32-sorted-s1 10.242 s; f32-sorted-s4 6.585 s; f32-sorted-s16 6.326 s.

**bge-m3**, llama.cpp (`selection/bge-m3/20261110T155411Z-llamacpp.json`): f16-whole 19.786 s (0.999467); f16-sorted-s1 28.980 s; f16-sorted-s4 20.013 s; **f16-sorted-s16 18.998 s** (0.999467); f32-whole 20.862 s (0.999467); f32-sorted-s1 30.990 s; f32-sorted-s4 21.447 s; f32-sorted-s16 20.030 s. Every candidate, f32 included, has the minimum 0.999467, so the floor of this model's closeness lies in the converted file's tokenizer handling or in a single text, not in the precision.

**bge-m3**, MLX (`…/20261110T200222Z-mlx.json`): f16-whole 18.617 s (0.999505); f16-sorted-s1 24.908 s; f16-sorted-s4 16.873 s; **f16-sorted-s16 16.133 s** (0.999505); f32-whole 22.202 s (1.000000); f32-sorted-s1 29.582 s; f32-sorted-s4 60.554 s; f32-sorted-s16 65.343 s. The two f32 sorted candidates ran at three to four times their f32-whole time (runs 61.7/53.1/60.6 s and 31.1/65.5/65.3 s); the record gives no cause, and the time stamps (20:02 UTC on 2026-11-10) fall in the hours the executor reported load from elsewhere on the machine. The choice was not affected: f16-sorted-s16 leads f16-sorted-s4 by 0.740 s.

**Qwen3-Embedding-0.6B**, llama.cpp (`selection/Qwen3-Embedding-0.6B/20261110T160923Z-llamacpp.json`): f16-whole 25.379 s (0.999999); f16-sorted-s1 33.524 s; f16-sorted-s4 25.071 s (0.999998); **f16-sorted-s16 23.723 s** (0.999999); f32-whole 27.110 s; f32-sorted-s1 37.367 s; f32-sorted-s4 27.247 s; f32-sorted-s16 25.540 s.

**Qwen3-Embedding-0.6B**, MLX (`…/20261110T202624Z-mlx.json`): f16-whole 26.181 s (0.999994); f16-sorted-s1 39.897 s (0.999996); f16-sorted-s4 24.526 s (0.999993); **f16-sorted-s16 22.978 s** (0.999994); bf16-whole 29.665 s (0.999413); bf16-sorted-s1 44.023 s (0.999456); bf16-sorted-s4 27.110 s (0.999560); bf16-sorted-s16 25.781 s (0.999413). The published precision of this model is bf16, and its bf16 candidates pass the 0.999 bar by 0.0004 to 0.0006, the narrowest pass in the encoder part; the f16 cast is both closer and faster under MLX.

**sat-3l-sm**, MLX (`selection/sat-3l-sm/20261110T210607Z-mlx.json`; llama.cpp cannot run it): **f16-whole 1.611 s** (100 %); f16-sorted-s1 2.020 s; f16-sorted-s4 1.680 s; f16-sorted-s16 1.644 s; f32-whole 1.821 s; f32-sorted-s1 2.278 s; f32-sorted-s4 1.853 s; f32-sorted-s16 1.861 s (every candidate 100 % identical labels). The choice over f16-sorted-s16 was 0.033 s.

**xlm-roberta-base-mapa_coarse-ner**, MLX (`selection/xlm-roberta-base-mapa_coarse-ner/20261110T211159Z-mlx.json`): **f16-whole 5.154 s** (100 %); f16-sorted-s1 6.180 s (100 %); f16-sorted-s4 82.083 s (100 %); f16-sorted-s16 5.266 s (100 %); bf16-whole 6.011 s (99.986 %); bf16-sorted-s1 7.137 s (99.989 %); bf16-sorted-s4 88.561 s (99.982 %); bf16-sorted-s16 5.826 s (99.986 %). The two `sorted-s4` candidates ran at 82 s and 89 s against 5 to 7 s for the rest (runs 64.2/82.1/86.5 s and 53.1/88.6/111.1 s), the same unexplained pattern as bge-m3's f32 sorted candidates; the record gives no cause. The choice over f16-sorted-s16 was 0.112 s.

**bge-m3-zeroshot-v2.0-c**, llama.cpp (`selection/bge-m3-zeroshot-v2.0-c/20261110T164004Z-llamacpp.json`): f16-whole 5.789 s (99.8 %, 0.00111); f16-sorted-s1 15.141 s (99.8 %); f16-sorted-s4 7.148 s (99.8 %); **f16-sorted-s16 5.721 s** (99.9 %, 0.00112); f32-whole 6.155 s; f32-sorted-s1 16.070 s; f32-sorted-s4 7.762 s; f32-sorted-s16 6.147 s (99.9 %). The choice over f16-whole was 0.068 s.

**bge-m3-zeroshot-v2.0-c**, MLX (`…/20261110T212626Z-mlx.json`): f16-whole 6.253 s (99.9 %, 0.00049); f16-sorted-s1 11.892 s (100 %, 0.00047); f16-sorted-s4 7.138 s (99.8 %); **f16-sorted-s16 6.097 s** (99.9 %, 0.00048). The selected candidate's three runs were 5.043, 6.125 and 6.097 s; the median hides a first run 1.1 s faster than the other two.

Across the 14 selections, `sorted-s16` won eleven times and `whole` three times (sat-3l-sm and the named-entity model under MLX, both token-label models, and no other). The f32 and bf16 precisions never won. A closeness figure never decided a choice, because no candidate failed.

### 4. The generative models: one figure per project and rung, with the session

Both generative sets met the token rule in every timed run of every project: the 14 timed generative records of record (the newest session per pair of model and project, the two repeated Ollama sessions of 2026-11-12 among them; the two superseded Ollama records met it too), 140 timed runs, 0 misses (`token_rule.misses: 0`, `token_rule.met: true` in each), every request ending on the limit with exactly `max_tokens` tokens (857 for the 14B, 1 586 for the 9B). No project is reported as unable to meet the rule. The dry runs of step 13 found the same on the warm-up request of every project and rung (`dry/ministral-3-14b/*.json`, `dry/qwen3.5-9b/*.json`, `warmup.token_rule_met: true` in all 14 generative dry records that ran).

**ministral-3:14b** (2 requests, prompts of 11 456 and 11 431 reference tokens, 857 generated tokens each)

| Project | Rung | Session | Mode | Median | Spread | First piece (median) | Peak footprint | Peak resident | Record |
|---|---|---|---|---|---|---|---|---|---|
| Ollama | default: Q4_K_M, runner `llamacpp` | `20261112T194400Z` (repeated, cache defeated) | all loaded (Ollama alone, 15.58 GiB) | 203.333 s | 30.344 s | 52.255 s | 7.98 GiB | 15.70 GiB | `baseline/ministral-3-14b/20261112T194400Z-ollama.json` |
| llama.cpp | q4_k_m | `20261111T181959Z` | all loaded (3 projects, sum 38.25 GiB) | 192.217 s | 2.110 s | 49.543 s | 2.93 GiB | 10.51 GiB | `…T181959Z-llamacpp.json` |
| **MLX** | q4_g64 | `20261111T181959Z` | all loaded | **175.571 s** | 6.703 s | 53.503 s | 12.17 GiB | 7.78 GiB | `…T181959Z-mlx.json` |
| llama.cpp | q8_0 | `20261111T182007Z` | all loaded (2 projects, 34.57 GiB) | 202.868 s | 1.188 s | 44.924 s | 2.93 GiB | 16.12 GiB | `…T182007Z-llamacpp.json` |
| MLX | q8_g64 | `20261111T182007Z` | all loaded | 206.299 s | 1.785 s | 52.858 s | 18.45 GiB | 14.07 GiB | `…T182007Z-mlx.json` |
| llama.cpp | bf16 | `20261111T182021Z` | **load per round, see the caveat below** (sum 57.94 GiB > 48 GiB) | 265.593 s | 24.316 s | 49.754 s | 2.93 GiB | 28.12 GiB | `…T182021Z-llamacpp.json` |
| MLX | bf16 | `20261111T182021Z` | **load per round, see the caveat below** | 241.942 s | 50.256 s | 40.404 s | 30.28 GiB | 24.80 GiB | `…T182021Z-mlx.json` |

**Loading is treated alike for the three runtimes in an all-loaded session, with one caveat for Ollama since the repeat.** Each project loads once before its warm-up, and the load is recorded apart (`loading_seconds`: Ollama 4.813 s in the repeated session `20261112T194400Z`, llama.cpp q4_k_m 3.531 s and MLX q4_g64 4.326 s in session `20261111T181959Z`; Ollama 0.812 s in the repeated session `20261112T190949Z`, llama.cpp q4_k_m 2.474 s and MLX q4_g64 3.607 s in `20261111T130644Z`); no timed run contains a load. Since commit `4a9226f` the Ollama adapter's own load call sets `keep_alive` −1 and its unload call 0 (`settings.server.keep_alive: {load: -1, unload: 0}` in both Ollama records), so a runner is not dropped by the server's five-minute default between two of Ollama's turns in an alternating session. Since commit `39dc823` the adapter also unloads the runner and loads it again before every timed run and before the streamed pass, outside the timed window (`settings.server.prompt_cache.between_runs` in both repeated records), so that the prompt cache of the previous round is gone; the record names the runner of the session's first load (`project_details.runner_process.pid` 13562 for the 14B, 11829 for the 9B, with the note that every fresh start before a timed run replaces it) and an `expires_at` in the year 2319 (`settings.ps.api.expires_at`). **The caveat:** Ollama's runner therefore enters every timed run cold, having served no request since its reload, where llama.cpp's and MLX's processes enter their timed runs warm, after the warm-up run and the neighbouring rounds. The probe of 2026-11-12 found no measurable first-request cost beyond the prompt processing itself (`bench/harness/adapters/ollama.py` header, "How the reload is treated": on a fresh MLX runner a 15-token prompt took 0.207 s and the third short prompt on the same runner 0.207 s; on a fresh llama.cpp runner 601 tokens took 1.681 s, within the rate it processed the 11 870-token prompt at; commit `39dc823`), so the records are read as comparable, with the caveat stated. A second difference of the repeated sessions: each held Ollama alone (`session.projects: ["ollama"]`, warm-up memory 15.58 GiB and 9.47 GiB), so there was no alternation with llama.cpp and MLX, whose rows come from the three-project sessions of 2026-11-11.

**The one exception is the ministral-3:14b bf16 session `20261111T182021Z`**, marked in the table. Its warm-up memory sum of 57.94 GiB exceeded the 48 GiB limit, so it ran in `load_per_round` mode (`session.mode: "load_per_round"`, `session.warmup_memory_sum_bytes: 62216000728`): each round loaded one project, sent the first request once untimed, took the timed run and unloaded the project. What that does to its two rows: the timed run still excludes the load (the `loading_seconds` of 12.689 s and 11.983 s are outside it), but the process enters every timed run cold apart from that one untimed request, where an all-loaded process enters its runs after a full warm-up run and nine neighbouring rounds. The two bf16 rows therefore compare with the all-loaded rows only with that caveat, and their spreads (24 s and 50 s, the largest of the generative part) carry it; the 9B bf16 session stayed all loaded at 36.00 GiB and has spreads of 5 s and 33 s. The MLX bf16 warm-up of this session took 459.380 s against a median of 241.942 s (`warmup.seconds`); the record gives no cause, and no timed run of the session comes near it.

Ollama's 14B figure has one property the other rows do not, and had a second until the repeat:

- **Prompt tokens.** Ollama's prompts count 11 870 and 11 906 tokens against the reference's 11 456 and 11 431, a difference of +414 and +475 (`prompt_token_difference` in the warm-up and in every run of `…T194400Z-ollama.json`, the same in the superseded `…T181959Z-ollama.json`, and already in the step-13 dry record `dry/ministral-3-14b/20261110T131158Z-ollama.json`). The runner process the record carries explains it: Ollama starts `llama-server … --no-jinja --chat-template chatml` for this model (`project_details.runner_process.command`), so the prompt is rendered through the chatml template and not through the published Mistral template. llama.cpp and MLX count 11 457 and 11 432 tokens, one more than the reference on each request (`prompt_token_difference: 1`); the 9B prompts agree with the reference exactly under every project.
- **Prompt cache: what was found, and what was done.** Ollama's server runs with its prompt cache on, as ax-k2-1 runs it. In every timed run of the first 14B session (`…T181959Z-ollama.json`) the server reported 11 869 of 11 870 and 11 905 of 11 906 prompt tokens as cached (`details.cached_prompt_tokens` per request in `runs[*]`); only the warm-up saw 0 and 30. The 9B session of 2026-11-11 showed the same (1 170 to 1 185 of 1 175 to 1 186). The protocol report had assumed the request design would keep consecutive requests from sharing more than the system message (`### (d)`, "Ollama: invocation and settings"); it does within a round, but the ten rounds re-send the same prompts, and the cache held them across rounds, so those two medians excluded the prompt processing every other row contains. The issue `261112-0706-ollamas-timed-figures-carry-a-prompt-cache-hit-on-every-run-which-the-request-design-was-meant-to-prevent.md` put the choice to the user, and the user ruled on 2026-11-12 for its branch (b), protocol step 3, "same work for every project" (work item `## The user's words`, 5.2). Commit `39dc823` carries the fix: before every timed run and before the streamed pass the adapter unloads the runner (`keep_alive` 0) and loads it again (`keep_alive` −1), outside the timed window; the prompt bytes and the request body are unchanged; and the adapter stops a session in which a request reports more cached prompt tokens than the shared system message takes (`settings.server.prompt_cache` of the repeated records states all three). Both sessions were repeated with `make baseline PROJECT=ollama PART=generation`. **In the repeated records every timed run reports 0 and 30 cached prompt tokens on the 14B (`runs[*].requests[*].details.cached_prompt_tokens` in `…T194400Z-ollama.json`) and 0, 0, 28 and 28 on the 9B (`…T190949Z-ollama.json`), the shared system message under each runner's template and nothing more.** Ollama's time to the first piece is now a prompt-processing figure like every other row's: 52.255 s on the 14B (51.173 s and 53.338 s per request) against 44.9 to 53.8 s per request for the llama.cpp and MLX rungs, 3.089 s on the 9B (2.874 to 3.165 s) against 2.2 to 3.0 s. The cached figures of 2026-11-11 (14B median 142.762 s, first piece 3.223 s; 9B 156.016 s, 0.076 s) are superseded and appear in this report only as what was replaced.

**Prefill share and generation-only time, per row.** What the records hold: per project one streamed pass after the ten rounds with the time to the first non-empty piece per request (`first_piece_seconds.per_request`), the ten run times (`run_seconds`), the warm-up time as one figure (`warmup.seconds`) and the generated tokens per request. They hold no per-request time inside a timed run. The time to the first piece is the prefill plus one generated token, so the sum of the per-request first-piece times is an upper bound on the prefill time of a run, tight to within one token per request; dividing it by the run time gives the prefill share, and the remainder of the median is the generation-only time. Since the repeat the derivation applies to Ollama as to the others. **Everything in the next two tables beyond the first two columns is inferred from those figures, not measured.** The range of the share is over the ten runs; the generation-only time and the tokens per second are against the median.

ministral-3:14b, 2 requests, 1 714 generated tokens per run:

| Project, rung | First piece per request (s) | Prefill bound, sum (s) | Share of the median (range over runs) | Generation-only (s) | Tokens per second |
|---|---|---|---|---|---|
| Ollama, Q4_K_M (repeated, `…T194400Z-ollama.json`) | 51.173, 53.338 | 104.511 | 51.4 % (45.1 to 51.9) | 98.822 | 17.3 |
| llama.cpp q4_k_m | 50.024, 49.062 | 99.086 | 51.5 % (51.3 to 51.9) | 93.131 | 18.4 |
| MLX q4_g64 | 53.807, 53.199 | 107.006 | 60.9 % (58.9 to 61.1) | 68.564 | 25.0 |
| llama.cpp q8_0 | 44.858, 44.990 | 89.848 | 44.3 % (44.1 to 44.4) | 113.020 | 15.2 |
| MLX q8_g64 | 52.943, 52.773 | 105.715 | 51.2 % (50.9 to 51.4) | 100.583 | 17.0 |
| llama.cpp bf16, load per round | 49.846, 49.662 | 99.508 | 37.5 % (35.0 to 38.3) | 166.084 | 10.3 |
| MLX bf16, load per round | 40.438, 40.369 | 80.808 | 33.4 % (28.2 to 34.1) | 161.134 | 10.6 |

qwen3.5:9b, 4 requests, 6 344 generated tokens per run:

| Project, rung | First piece per request (s) | Prefill bound, sum (s) | Share of the median (range over runs) | Generation-only (s) | Tokens per second |
|---|---|---|---|---|---|
| Ollama, nvfp4 (repeated, `…T190949Z-ollama.json`) | 2.874, 3.142, 3.036, 3.165 | 12.216 | 7.2 % (6.9 to 7.5) | 157.503 | 40.3 |
| llama.cpp q4_k_m | 2.618, 2.498, 2.501, 2.549 | 10.166 | 5.0 % (4.8 to 5.1) | 192.163 | 33.0 |
| MLX q4_g64 | 2.967, 2.851, 2.854, 2.916 | 11.588 | 8.2 % (8.0 to 8.3) | 129.647 | 48.9 |
| llama.cpp q8_0 | 2.293, 2.206, 2.235, 2.277 | 9.011 | 3.4 % (3.3 to 3.7) | 256.437 | 24.7 |
| MLX q8_g64 | 2.967, 2.872, 2.910, 3.049 | 11.797 | 5.3 % (5.0 to 5.4) | 210.628 | 30.1 |
| llama.cpp bf16 | 2.607, 2.570, 2.612, 2.662 | 10.451 | 2.9 % (2.9 to 2.9) | 348.022 | 18.2 |
| MLX bf16 | 2.512, 2.335, 2.316, 2.433 | 9.596 | 2.9 % (2.6 to 2.9) | 324.289 | 19.6 |

On the 14B the prefill is a third to three fifths of every run, Ollama's 51.4 % among them, the same share as llama.cpp q4_k_m's (51.5 %) and MLX q8_g64's (51.2 %). On the 9B the prefill is 3 to 8 percent of a run, Ollama's 7.2 % among them.

**The repeat against the bound the first revision carried.** The first revision bounded Ollama's cache-free total from the warm-up run, the one run of each cached session without cached prompts (`warmup.seconds` of the superseded records: 207.992 s for the 14B, 173.146 s for the 9B), and inferred from it that Ollama processed the two 14B prompts in about 33 s each and the four 9B prompts in about 4.3 s each. The repeated sessions measured what the bound only bounded: the 14B median is 203.333 s, 4.659 s inside the bound; the 9B median is 169.718 s, 3.428 s inside it (both differences computed from `median_seconds` of the repeated records and `warmup.seconds` of the superseded ones). The inferred per-prompt times were wrong in opposite directions and are withdrawn: the measured first-piece times are 51.173 s and 53.338 s per 14B prompt (not 33 s) and 2.874 to 3.165 s per 9B prompt (not 4.3 s), in both cases of the size of llama.cpp's and MLX's. In the repeated sessions the warm-up lies at −2.935 s of the 14B median (200.398 s against 203.333 s) and at +11.102 s of the 9B median (180.820 s against 169.718 s); the 9B's ten runs fall from 172.287 s in round 1 to 162.787 s in round 10 with one rise to 176.286 s in round 4 (`run_seconds`), and the record gives no cause. The 14B's spread of 30.344 s is set by rounds 1 and 2 (231.763 s, 217.377 s) and round 10 (212.660 s); the other seven runs lie between 201.419 s and 206.052 s.

The comparison at 4 bits, cached figure against repeated figure, with the lead rule of the spec applied (a lead counts when the gap between two medians exceeds the larger of their spreads):

| Model | As first measured (cache serving Ollama's prompts; superseded) | As measured with the cache defeated (of record) | What changed |
|---|---|---|---|
| ministral-3:14b, 4-bit | Ollama 142.762 s, MLX q4_g64 175.571 s, llama.cpp q4_k_m 192.217 s | MLX q4_g64 175.571 s (spread 6.703 s), llama.cpp q4_k_m 192.217 s (2.110 s), Ollama 203.333 s (30.344 s) | Ollama no longer leads: MLX q4_g64's median is 27.762 s below Ollama's and llama.cpp q4_k_m's 11.116 s below it. Neither gap exceeds Ollama's spread of 30.344 s, so under the lead rule both 4-bit rungs are within variation of Ollama; MLX q4_g64's lead over llama.cpp q4_k_m (16.646 s against the larger spread 6.703 s) is beyond it |
| qwen3.5:9b, 4-bit | MLX q4_g64 141.235 s, Ollama 156.016 s, llama.cpp q4_k_m 202.329 s | MLX q4_g64 141.235 s (5.261 s), Ollama 169.718 s (13.499 s), llama.cpp q4_k_m 202.329 s (12.019 s) | The order is unchanged. MLX q4_g64's lead over Ollama grew from 14.781 s to 28.483 s and is beyond variation (larger spread 13.499 s); Ollama's lead over llama.cpp q4_k_m is 32.611 s, beyond variation |

**qwen3.5:9b** (4 requests, prompts of 1 163 to 1 186 reference tokens, 1 586 generated tokens each)

| Project | Rung | Session | Mode | Median | Spread | First piece (median) | Peak footprint | Peak resident | Record |
|---|---|---|---|---|---|---|---|---|---|
| Ollama | default: nvfp4, runner `mlx` | `20261112T190949Z` (repeated, cache defeated) | all loaded (Ollama alone, 9.47 GiB) | 169.718 s | 13.499 s | 3.089 s | 9.47 GiB | 6.64 GiB | `baseline/qwen3.5-9b/20261112T190949Z-ollama.json` |
| llama.cpp | q4_k_m | `20261111T130644Z` | all loaded (3 projects, 21.93 GiB) | 202.329 s | 12.019 s | 2.525 s | 0.85 GiB | 6.04 GiB | `…T130644Z-llamacpp.json` |
| **MLX** | q4_g64 | `20261111T130644Z` | all loaded | **141.235 s** | 5.261 s | 2.885 s | 6.48 GiB | 5.41 GiB | `…T130644Z-mlx.json` |
| llama.cpp | q8_0 | `20261111T130649Z` | all loaded (2 projects, 20.26 GiB) | 265.449 s | 29.969 s | 2.256 s | 0.86 GiB | 9.62 GiB | `…T130649Z-llamacpp.json` |
| MLX | q8_g64 | `20261111T130649Z` | all loaded | 222.425 s | 18.502 s | 2.938 s | 10.64 GiB | 9.60 GiB | `…T130649Z-mlx.json` |
| llama.cpp | bf16 | `20261111T130659Z` | all loaded (36.00 GiB) | 358.473 s | 5.388 s | 2.610 s | 0.86 GiB | 17.71 GiB | `…T130659Z-llamacpp.json` |
| MLX | bf16 | `20261111T130659Z` | all loaded | 333.884 s | 33.036 s | 2.384 s | 18.30 GiB | 4.42 GiB | `…T130659Z-mlx.json` |

Ollama's 9B prompts count exactly the reference tokens (difference 0 on all four). In the repeated session every timed run reports 0, 0, 28 and 28 cached prompt tokens (`details.cached_prompt_tokens`), the shared system message and nothing more; the superseded session had served 1 170 to 1 185 of 1 175 to 1 186 per request from the cache. Ollama's first piece of 3.089 s (2.874 to 3.165 s per request) is a full prefill of a 1 200-token prompt like the 2.3 to 2.9 s of the other rows; its generation-only rate of 40.3 tokens per second stands between MLX q4_g64's 48.9 and llama.cpp q4_k_m's 33.0. The cached median of 156.016 s had understated the figure by 13.702 s (169.718 s against 156.016 s, both from `median_seconds`); the first revision's warm-up bound had put the cache's share at up to 17.130 s.

**Which configuration is fastest, and which fits the 12 GiB budget.** The user ruled on 2026-11-09 that the comparison runs in the fastest configuration that passes the closeness test regardless of the budget, and that beside it every generative model needs one configuration within 12 GiB that passes, named apart (work item, `## The user's words`). At the first writing the closeness test for generated text was not ruled (finding 6); on 2026-11-12 the user ruled for the bar as proposed, an equal share at least that of Ollama's file (work item `## The user's words`, 3.1; step-25 report `261112-1144-is-a-lead-reachable.md`, finding 3, bar 1), which admits the 8-bit and bf16 rungs of llama.cpp and MLX and no 4-bit rung, so the second column is the one that now counts; the table keeps all three admissions as the record of what each gives. The memory reading was ruled the same day (4.6: the peak footprint plus the bytes of the files asima has mapped and wrapped as GPU buffers), a reading of asima's own process; the three readings below stay informational for the comparison projects. 12 GiB is 12 884 901 888 bytes.

| Model | Fastest, 4-bit rungs admitted | Fastest, 8-bit and bf16 only (the ruled bar) | Fastest, bf16 only | Fits 12 GiB by peak footprint | Fits by peak resident | Fits by the larger of the two |
|---|---|---|---|---|---|---|
| ministral-3:14b | MLX q4_g64 175.571 s. Ollama 203.333 s (takes part whatever its closeness) is 27.762 s behind, within variation under the lead rule, because Ollama's spread is 30.344 s; llama.cpp q4_k_m 192.217 s | llama.cpp q8_0 202.868 s, with Ollama 203.333 s 0.465 s behind it, within variation (Ollama's spread 30.344 s, llama.cpp q8_0's 1.188 s); MLX q8_g64 206.299 s | Ollama 203.333 s; among the two ladders MLX bf16 241.942 s, load per round, which is 38.609 s behind Ollama and within variation (MLX bf16's spread 50.256 s) | llama.cpp q4_k_m (2.93), q8_0 (2.93), bf16 (2.93), Ollama (7.98); MLX q4_g64 misses by 0.17 GiB (13 070 065 344 bytes) | llama.cpp q4_k_m (10.51), MLX q4_g64 (7.78); Ollama misses (15.70) | **llama.cpp q4_k_m alone (10.51 GiB)** |
| qwen3.5:9b | MLX q4_g64 141.235 s; its lead over Ollama's 169.718 s is 28.483 s, beyond variation (larger spread 13.499 s) | Ollama 169.718 s (MLX q8_g64 222.425 s is the fastest of the two ladders, 52.706 s behind, beyond variation) | Ollama 169.718 s (MLX bf16 333.884 s the fastest of the two ladders) | llama.cpp all three (0.85 to 0.86), MLX q4_g64 (6.48), q8_g64 (10.64), Ollama (9.47; the superseded session had read 12.11 GiB, 0.11 GiB over); MLX bf16 misses (18.30) | llama.cpp q4_k_m (6.04), q8_0 (9.62), MLX q4_g64 (5.41), q8_g64 (9.60), bf16 (4.42), Ollama (6.64) | llama.cpp q4_k_m (6.04), q8_0 (9.62), MLX q4_g64 (6.48), q8_g64 (10.64), Ollama (9.47) |

Two readings of the memory figures deserve a warning before any budget is held against them. First, llama.cpp's peak footprint is 2.93 GiB for every rung of the 14B, from 8 GB of Q4_K_M weights to 27 GB of bf16, and 0.85 GiB for the 9B: the footprint does not count the weights llama.cpp maps from the file, as the step-4 probe predicted for clean mapped pages (`bench/results/probes/readers.json`, cited in the plan's open question). Its resident size does (10.51, 16.12, 28.12 GiB for the three 14B rungs). Second, MLX's peak footprint runs far above its weights for the encoders: 8.77 GiB for all-MiniLM-L6-v2 (22.7 million parameters, resident 0.54 GiB), 27.99 GiB for bge-m3 (resident 3.15 GiB), 21.43 GiB for multilingual-e5-base (`baseline/all-MiniLM-L6-v2/20261111T112938Z-mlx.json`, `baseline/bge-m3/20261111T114516Z-mlx.json`, `baseline/multilingual-e5-base/20261111T113600Z-mlx.json`). inference: MLX's allocator keeps a large Metal heap and the footprint counts it; the figure measures the package's cache, not the model. The baseline's `warmup_memory_sum` used for the session mode is driven by it: the bge-m3 session summed to 29.16 GiB for two processes holding 1.1 GB of f16 weights each. Neither observation is new to the open memory question, but both put numbers on it, and the step-20 probe should settle which figure counts asima's layout before any C8 claim is made.

### 5. Findings on the measurement itself

**The repeat session of all-MiniLM-L6-v2** (`baseline/all-MiniLM-L6-v2/20261111T124522Z-*.json`, 13 minutes after the first) is the one check the plan asked for on session-to-session variation (step 18: "One model's baseline is run a second time to confirm that the medians fall within the recorded spread"). The medians moved as follows:

| Project | First session median, spread (range) | Repeat median, spread (range) | Change | Repeat median inside the first spread? |
|---|---|---|---|---|
| ONNX Runtime | 7.463 s, 0.452 (7.314 to 7.766) | 7.151 s, 0.322 (7.117 to 7.439) | −4.2 % | no, below it |
| llama.cpp | 1.874 s, 0.057 (1.833 to 1.890) | 1.878 s, 0.065 (1.825 to 1.890) | +0.2 % | yes |
| MLX | 1.071 s, 0.060 (1.029 to 1.088) | 1.018 s, 0.053 (0.995 to 1.049) | −4.9 % | no, below it |

Two of the three medians moved out of the first session's spread, by 4.2 and 4.9 percent. The executor's commit message for step 18 (`b6297da`) says the repeat "lands within two percent of the first session, below its ten-run spread for the two sub-second projects"; the records give 4.2 and 4.9 percent, and no project of this model runs under one second. The consequence for the lead rule is in `## Implications`.

**External load in the multilingual-e5-base session** (`20261111T113600Z`): rounds 9 and 10 ran long for every project in the session. ONNX Runtime's runs 9 and 10 took 55.296 s and 65.479 s against 24.8 to 25.8 s for the other eight, which puts its spread at 40.681 s with the median at 25.279 s unaffected; llama.cpp's runs 9 and 10 took 7.959 s and 7.922 s against 6.0 to 6.4 s, and MLX's run 10 took 6.119 s against 4.8 to 5.3 s (`run_seconds` of the three records). The machine check had passed before the session with a one-minute load of 2.98 against the bar of 3.0 (`machine.load_average_1m`, `machine.load_max`), the closest pass of the baseline. The ONNX Runtime median stands; the spreads of this session overstate the projects' own variation.

**Machine checks.** Every one of the 42 timed baseline records of the first writing, and both repeated Ollama records (waits of 3.2 s, one-minute loads of 1.23 and 1.58), carries `machine.checked: true`, `failures: []` and `wait.passed: true`, with waits between 2.1 s and 281.0 s (the bge-m3 session waited 281 s, Qwen3-Embedding-0.6B 101 s, bge-small-en-v1.5 84 s, multilingual-e5-base 71 s). Every session ran on mains power with the GPU idle at the check. The bars in force were `load_max: 3.0` and `gpu_max_percent: 5.0`, the user's ruling of 2026-11-10.

**GPU use.** The GPU projects ran at process GPU ratios of 0.67 to 0.99 (`gpu.ratio`), the lowest on the sub-two-second runs of all-MiniLM-L6-v2 (MLX 0.674 and 0.702, llama.cpp 0.782 and 0.791) where launch overhead weighs most, and 0.91 to 0.99 on every generative rung (the repeated Ollama sessions 0.939 for the 14B and 0.959 for the 9B, measured over the runner process the session's first load started and every fresh start after it; the superseded 14B session had read 0.832). ONNX Runtime's ratio is 0.000 in every record with `system_utilisation_mean_percent: 0.0`: it ran on the CPU alone, as configured.

### 6. The agreement figures of the generative ladders, for the open closeness decision

The spec leaves the closeness test for generated text to the user (`## User Decisions Pending`, item 3) and proposes a bar: accept a compressed configuration when its share of positions whose most likely next token equals the original's is at least the share reached by the files ax-k2-1 runs through Ollama. The figures that bar needs exist for both models; nothing is unmeasured. Each closeness record of the generation kind carries three figures over 16 prompts and 4 096 positions: the share of positions where the configuration's most likely token equals the original's (`most_likely_equal_share`), the share where it is among the original's five highest (`most_likely_in_top_five_share`), and per prompt the first differing position. Beside them stand the reference's tie positions, where the publisher's bf16 rounding would have tied the two highest scores (59 for the 14B, 41 for the 9B), how many of them the configuration differs on, and the equal share outside them.

**ministral-3:14b** (check set `bench/checksets/generation/ministral-3-14b.jsonl`, 4 096 positions, 59 tie positions)

| Project | Rung | Equal share | Equal share outside ties | In top five | Ties differing | Prompts never differing (of 16) | Record |
|---|---|---|---|---|---|---|---|
| llama.cpp | bf16 | **0.99756** (4 086 of 4 096) | 0.99951 | 1.00000 | 8 | 10 | `closeness/ministral-3-14b/20261110T180948Z-llamacpp-bf16.json` |
| llama.cpp | q8_0 | 0.99292 | 0.99752 | 1.00000 | 19 | 4 | `…-llamacpp-q8_0.json` |
| llama.cpp | q4_k_m | 0.94336 (3 864) | 0.95046 | 0.99927 | 32 | 0 | `…-llamacpp-q4_k_m.json` |
| **Ollama's file** (Q4_K_M blob, measured through llama.cpp's candidate `ollama-q4_k_m`) | default | **0.94360** (3 865) | 0.95095 | 0.99951 | 33 | 0 | `closeness/ministral-3-14b/20261110T180948Z-ollama-default.json` |
| MLX | bf16 | 0.99219 | 0.99728 | 1.00000 | 21 | 1 | `closeness/ministral-3-14b/20261111T073729Z-mlx-bf16.json` |
| MLX | q8_g64 | 0.98901 | 0.99455 | 1.00000 | 23 | 0 | `…-mlx-q8_g64.json` |
| MLX | q4_g64 | 0.91748 | 0.92420 | 0.99756 | 32 | 0 | `…-mlx-q4_g64.json` |

**qwen3.5:9b** (check set `bench/checksets/generation/qwen3.5-9b.jsonl`, 4 096 positions, 41 tie positions)

| Project | Rung | Equal share | Equal share outside ties | In top five | Ties differing | Prompts never differing | Record |
|---|---|---|---|---|---|---|---|
| llama.cpp | bf16 | **0.99683** (4 083) | 0.99877 | 1.00000 | 8 | 4 | `closeness/qwen3.5-9b/20261110T175206Z-llamacpp-bf16.json` |
| llama.cpp | q8_0 | 0.99243 | 0.99630 | 1.00000 | 16 | 5 | `…-llamacpp-q8_0.json` |
| llama.cpp | q4_k_m | 0.94385 (3 866) | 0.94895 | 0.99927 | 23 | 0 | `…-llamacpp-q4_k_m.json` |
| **Ollama's file** (nvfp4 blobs, measured through MLX's candidate `ollama-nvfp4`) | default | **0.94873** (3 886) | 0.95314 | 0.99951 | 20 | 0 | `closeness/qwen3.5-9b/20261111T073431Z-ollama-default.json` |
| MLX | bf16 | 0.99365 | 0.99729 | 1.00000 | 15 | 4 | `closeness/qwen3.5-9b/20261111T073431Z-mlx-bf16.json` |
| MLX | q8_g64 | 0.98901 | 0.99236 | 1.00000 | 14 | 3 | `…-mlx-q8_g64.json` |
| MLX | q4_g64 | 0.92236 | 0.92700 | 0.99683 | 22 | 0 | `…-mlx-q4_g64.json` |

Four readings of these tables:

1. **Nothing is unmeasurable.** The gap the protocol report feared (item 11 of `### Disagreements and defects`: mlx-lm might not load Ollama's nvfp4 file) did not materialise. The runner loads the 788 blobs itself into the package's model class, and the record carries the figure with `status: measured` (`closeness/qwen3.5-9b/20261111T073431Z-ollama-default.json`, `measured_through: mlx / ollama-nvfp4`). The 14B's Ollama blob is loaded by the llama.cpp runner (`measured_through: llamacpp / ollama-q4_k_m`). Both carry `verdict: none`, because no threshold exists yet, and `verdict_does_not_decide_participation: true`.
2. **MLX lies below llama.cpp on every rung of both models**: 14B bf16 0.99219 against 0.99756, q8 0.98901 against 0.99292, q4 0.91748 against 0.94336; 9B bf16 0.99365 against 0.99683, q8 0.98901 against 0.99243, q4 0.92236 against 0.94385. On bf16, where both projects hold the published weights unchanged, the gap (0.5 and 0.3 percentage points) measures the two projects' arithmetic against the reference's float32, not a weight compression. The reference computes in float32 (`### (e)` of the protocol report); llama.cpp's bf16 path is closer to it than MLX's.
3. **The spec's proposed bar, applied as written.** For the 14B the bar is 0.94360 (Ollama's file). llama.cpp q4_k_m reaches 0.94336, one position of 4 096 short (3 864 against 3 865); MLX q4_g64 reaches 0.91748 and is well short; every 8-bit and bf16 rung clears it. For the 9B the bar is 0.94873; llama.cpp q4_k_m (0.94385) and MLX q4_g64 (0.92236) fall short; every 8-bit and bf16 rung clears it. Under that bar, the fastest admitted configuration of llama.cpp or MLX would be llama.cpp q8_0 at 202.868 s for the 14B and MLX q8_g64 at 222.425 s for the 9B, and the 4-bit rungs, which are the fast ones, would be out; Ollama's own figures (203.333 s and 169.718 s since the repeat) stay in regardless, since Ollama is taken as ax-k2-1 runs it, so the lowest admitted median is llama.cpp q8_0's on the 14B (0.465 s below Ollama's) and Ollama's on the 9B. The user ruled for this bar on 2026-11-12 (work item `## The user's words`, 3.1). The user should know that the proposed bar is also the figure of a 4-bit file, so a bar set exactly at it admits no 4-bit rung of either project by the margin of a few positions out of 4 096: one position for llama.cpp's Q4_K_M of the 14B, which is a near-identical quantisation of the same weights.
4. **First differing positions.** On the 4-bit rungs, every one of the 16 prompts diverges from the original's continuation, most within the first 50 tokens (14B llama.cpp q4_k_m: first differences at positions 0 to 94; MLX q4_g64: 1 to 49). On bf16 under llama.cpp, 10 of 16 prompts of the 14B and 4 of 16 of the 9B never diverge over 256 tokens. The `in top five` share is at least 0.9968 on every rung, so where a 4-bit rung differs it almost always picks one of the original's five likeliest tokens.

## Implications

**What asima has to beat, encoder part.** On eight of nine encoder models the figure to beat is MLX on the GPU in f16, at medians between 1.071 s (all-MiniLM-L6-v2) and 23.703 s (Qwen3-Embedding-0.6B) for the frozen request sets, with llama.cpp between 0.2 s and 3 s behind on the six models it runs. On snowflake-arctic-embed-m-v2.0 the figure is ONNX Runtime on the CPU, 32.947 s with a spread of 0.232 s, and that lead will read as a lead over compressed CPU inference, as the protocol report anticipated. ONNX Runtime's figures (7.5 s to 33 s) are between 4.9 and 7.0 times the fastest GPU project's and set no bar for asima anywhere except on that one model.

**What asima has to beat, generative part, depends on the closeness ruling; the prompt cache no longer enters it.** With the repeated Ollama figures: for the 14B the lowest median is MLX q4_g64 at 175.571 s if 4-bit rungs are admitted and llama.cpp q8_0 at 202.868 s if not, with Ollama at 203.333 s 0.465 s behind the latter and within variation of both (its spread is 30.344 s). For the 9B the lowest median is MLX q4_g64 at 141.235 s if 4-bit rungs are admitted and Ollama at 169.718 s if not. The user ruled on 2026-11-12 for the bar that admits no 4-bit rung (3.1), so the figures that count are llama.cpp q8_0's 202.868 s on the 14B and Ollama's 169.718 s on the 9B; the step-25 report's addendum carries what that means for the lead rule and the kernel bounds.

**Ollama's two figures of 2026-11-11 were taken with the server's prompt cache serving all but the system message in every timed run; the sessions were repeated with the cache defeated, and the repeated figures are the figures of record.** The first revision had read Ollama's time to the first piece (3.2 s and 0.08 s) as a cache hit against the other projects' full prefill, bounded the cache-free totals from the warm-up runs at 207.992 s and 173.146 s, and inferred that without the cache Ollama would not lead the 14B at 4-bit. The ruling of 2026-11-12 (5.2) and commit `39dc823` replaced the bound by a measurement: Ollama's 14B median is 203.333 s (first piece 52.255 s, prefill share 51.4 %), its 9B median 169.718 s (first piece 3.089 s, share 7.2 %), both inside the bounds, and both with the shared system message as the only cached tokens. The inference held in its direction and not in its size: MLX q4_g64 leads Ollama by 27.762 s on the 14B (the bound had said about 32 s), but that lead is within Ollama's spread of 30.344 s under the lead rule; on the 9B MLX q4_g64 leads Ollama by 28.483 s (the bound had said about 32 s), beyond variation. The prefill is a third to three fifths of every 14B run and 3 to 8 percent of every 9B run, Ollama's included (finding 4).

**Loading and the load-per-round exception.** In every all-loaded session the three runtimes are treated alike: one load before the warm-up, recorded apart, no load inside a timed run, and since commit `4a9226f` Ollama's runner not dropped by the server between its turns. Since commit `39dc823` Ollama's runner is reloaded before every timed run, outside the timed window, so it enters every timed run cold where the other two processes enter theirs warm; the probe found no measurable first-request cost beyond the prompt processing (finding 4), and the repeated sessions held Ollama alone, without alternation. The ministral-3:14b bf16 session is the one exception of the other kind, marked in finding 4: it ran load per round because its warm-up sum exceeded the 48 GiB limit, so its two rows carry a cold process behind one untimed request and compare with the all-loaded rows only with that caveat.

**The lead rule's margin is narrower than the measured session-to-session variation.** The spec counts a lead when the gap between medians exceeds the larger within-session spread. Within a session the spreads of the sub-two-second runs are 3 to 6 percent of the median; between two sessions 13 minutes apart the medians of two of three projects moved 4.2 and 4.9 percent, outside those spreads. A lead of asima over MLX on all-MiniLM-L6-v2 of, say, 0.05 s would pass the rule in one session and could reverse in the next. For the slow models the within-session spreads are proportionally wider (Qwen3-Embedding-0.6B under MLX 22 percent, the 14B bf16 rungs 9 to 21 percent) and the rule is harder to pass but no less exposed to drift. The rule as written is still decidable from the records; what the repeat shows is that a lead of under about 5 percent on the fast encoders is a statement about one session.

**The budget proof for a 16 GB Mac is available from the comparison projects for both models**, under the reading that takes the larger of the two memory figures: llama.cpp q4_k_m fits for the 14B (10.51 GiB) and four rungs fit for the 9B. But that reading rests on llama.cpp's resident size counting its mapped weights, which the footprint does not (2.93 GiB for 27 GB of bf16 weights), and on MLX's footprint, which counts a heap far larger than the weights. The open memory question is not academic: under "footprint" every llama.cpp rung fits the budget and under "resident" Ollama's 14B does not. Step 20's probe should settle it before step 25 puts any budget figure to the user.

**The closeness of generated text.** The proposed bar (at least Ollama's file's share) is well defined and measured for both models, and it excludes every 4-bit rung of both projects, one of them by a single position of 4 096. If the intent of the bar is "no worse than what ax-k2-1 ships today", the measurement says that llama.cpp's Q4_K_M of the 14B is that file in all but one position, and MLX's 4-bit affine quantisation is clearly worse (0.917 and 0.922). The user has three ways to set the bar that the figures support: the proposal as written (admits 8-bit and bf16 only), the proposal with a tolerance of a few positions (admits llama.cpp q4_k_m for the 14B and nothing 4-bit for the 9B), or a bar on the equal share outside the reference's tie positions, which removes the positions where the reference's own bf16 rounding is ambiguous (the ranking of the rungs does not change under it). Which of these is wanted is a decision, not an analysis, and this report takes no side; it does note that the second and third options still exclude MLX's 4-bit rungs, so the 9B's fastest competitor would be Ollama under all three.

## Recommendations

1. **User:** rule on the closeness test for generated text with the two tables of finding 6 in hand; the choice decides whether the 4-bit rungs count and so whether the 9B figure to beat is 141.2 s or 169.7 s. Step 25 of the plan puts the question formally; nothing in this report need wait for it. **Ruled on 2026-11-12** for the bar as proposed (3.1): the 9B figure is Ollama's 169.718 s, the 14B's llama.cpp q8_0's 202.868 s.
2. **User, through the orchestrator:** decide whether Ollama's two figures stand with the prompt cache serving the repeated prompts, or whether the protocol defeats the cache between rounds (`## Filed Issues`). **Ruled on 2026-11-12** for the second (5.2), carried out at commit `39dc823`: the two sessions were repeated (the 14B session took 2 083.6 s of wall time, the 9B 1 689.2 s, `gpu.wall_seconds` of the repeated records), and this revision carries the figures.
3. **Orchestrator, before step 25:** carry the memory-figure observations of finding 4 (llama.cpp's footprint ignores mapped weights, MLX's footprint counts its heap) into the open question on the memory reading, so that the step-20 probe is read against them.
4. **Implementation-planner, when the lead rule is next touched:** the session-to-session movement of 4 to 5 percent on the fast encoders (finding 5) is larger than the within-session spreads the rule uses; a second session of each model, or a margin on top of the spread, would make a sub-5-percent lead on an encoder model defensible. No change is proposed here; the rule is the spec's proposal and the user's to confirm.
5. **No action:** the two unexplained slow screening candidates (bge-m3 f32-sorted under MLX, the named-entity model's sorted-s4 under MLX) did not affect any selection and are not timed configurations; they are recorded here so that nobody re-investigates them as a defect of the baseline.

## Filed Issues

- `261112-0706-ollamas-timed-figures-carry-a-prompt-cache-hit-on-every-run-which-the-request-design-was-meant-to-prevent.md`: Ollama's server reported 11 869 of 11 870 prompt tokens as cached in every timed run of the 14B session; the protocol's request design keeps prompts from sharing within a round but not across the ten rounds; the user decides whether the figure stands or the cache is defeated. Closed at commit `39dc823` on the user's ruling for branch (b); its `Resolved:` line names the mechanism and the repeated figures.

## Sources

**Records read by script** (`/Users/kai/.fusion-tmp/c73c0e62/step19/extract_baseline.py`, stdlib only, read-only; its four outputs `baseline.txt`, `closeness.txt`, `selection.txt`, `dry.txt` lie beside it; the prefill shares, generation-only times and warm-up bounds of finding 4 come from `/Users/kai/.fusion-tmp/c73c0e62/step19/prefill_shares.py` beside it, from the fields `first_piece_seconds.per_request`, `run_seconds`, `median_seconds`, `warmup.seconds`, `warmup.requests[*].details.cached_prompt_tokens` and `runs[*].requests[*].generated_tokens`): all 56 files under `bench/results/baseline/`, all 129 under `bench/results/closeness/`, all 22 under `bench/results/selection/`, the 16 generative files under `bench/results/dry/` (`ministral-3-14b/`, `qwen3.5-9b/`). Each figure above names its file.

**Records read at the second revision** (`/Users/kai/.fusion-tmp/c73c0e62/ollama-repeat/ollama_repeat.py`, stdlib only, read-only; its output `figures.txt` lies beside it): the repeated Ollama records `bench/results/baseline/ministral-3-14b/20261112T194400Z-ollama.json` and `bench/results/baseline/qwen3.5-9b/20261112T190949Z-ollama.json`, the superseded `…/20261111T181959Z-ollama.json` and `…/20261111T130644Z-ollama.json`, and the twelve llama.cpp and MLX generative records beside them, from the fields `median_seconds`, `spread_seconds`, `run_seconds`, `first_piece_seconds`, `warmup.seconds`, `warmup.requests[*].details.cached_prompt_tokens`, `runs[*].requests[*].details.cached_prompt_tokens`, `loading_seconds`, `gpu.ratio`, `gpu.wall_seconds`, `memory.peak_footprint_bytes`, `memory.peak_resident_bytes`, `session.*`, `settings.server.prompt_cache`, `settings.server.keep_alive`, `project_details.runner_process`, `machine.*` and `token_rule.*`; `bench/harness/adapters/ollama.py` header ("The prompt cache between runs", "How the reload is treated"); `docs/measurement.md` (the Ollama server paragraph); `bench/README.md` `## Ollama server`; the message of commit `39dc823`; the issue's `Resolved:` line.

**Record checks run:** `python3 -B -m bench.harness.records --check bench/results/baseline`; `python3 -B -m bench.harness.closeness --check bench/results/closeness`; `python3 -B -m bench.harness.configurations --check bench/results/selection`; all pass. At the second revision: the records check again (58 ok) and `make baseline-check PART=generation` (16 passed, 0 failed, the two repeated Ollama sessions read as the newest per pair).

**Documents:** `bench/README.md` (`## Configurations and closeness`, `## llama.cpp`, `## MLX`, `## Ollama server`); `bench/models.toml` line 178 (the all-MiniLM-L6-v2 ONNX file is int8); `261109-1644-plan-apple-silicon-inference-runtime-v1.md` steps 18 and 19 and `## Open Questions`; `261109-1831-request-sets-and-comparison-protocol.md` `### (c)`, `### (d)`, `### (e)`, `### Disagreements and defects` item 11, `## Implications`; `261109-1521-spec-apple-silicon-inference-runtime-v1.md` `## Measurement protocol`, `### C7`, `### C8`, `## User Decisions Pending`; `261109-1629-apple-silicon-inference-runtime-v1.md` `## The user's words`; commit `b6297da` (step 18, encoder half) and `50307db` (step 13) messages, for the executors' claims checked here.

## Open Questions

- [x] The closeness test for generated text (spec, `## User Decisions Pending` item 3): finding 6 holds the figures; the ruling is the user's and is needed before step 54. Ruled on 2026-11-12, the bar as proposed (work item `## The user's words`, 3.1).
- [x] Whether Ollama's generative figures stand with the prompt cache serving the repeated prompts (issue filed). Ruled on 2026-11-12 (5.2): the cache is defeated between rounds, both sessions were repeated at commit `39dc823`, and the repeated figures are in finding 4 of this revision. What the first revision could only bound is now measured.
- [ ] The MLX bf16 warm-up of the 14B load-per-round session took 459.380 s against a timed median of 241.942 s; the record gives no cause.
- [ ] The repeated 9B Ollama session's runs fall from 172.287 s in round 1 to 162.787 s in round 10 (`run_seconds` of `…T190949Z-ollama.json`), and its warm-up lies 11.102 s above the median; the 14B's first two runs lie 28 s and 14 s above the rest. Both records give no cause; neither moves a median, and no action is proposed.
- [x] Which memory figure is held against the 12 GiB budget (plan, `## Open Questions`): finding 4 adds that llama.cpp's footprint ignores its mapped weights and MLX's footprint counts a heap far above its weights; the step-20 probe decides. Ruled on 2026-11-12 (4.6): the peak footprint plus the bytes of the files asima has mapped and wrapped as GPU buffers.
- [ ] llama.cpp and MLX count one prompt token more than the reference on both 14B requests (11 457 against 11 456, 11 432 against 11 431) while the 9B prompts agree exactly; the README states that MLX's rendering reproduces the reference prompt counts of both request sets. The one-token difference is a finding under `### (c)` of the protocol report and no failure, but which side counts the extra token (a BOS token the reference count leaves out, or one the runners add) is not established by the records.
- [ ] Two screening candidates under MLX ran three to fifteen times slower than their neighbours (bge-m3 f32-sorted-s4 and -s16, the named-entity model's f16- and bf16-sorted-s4) with no cause in the record; not timed, not selected, no action proposed.

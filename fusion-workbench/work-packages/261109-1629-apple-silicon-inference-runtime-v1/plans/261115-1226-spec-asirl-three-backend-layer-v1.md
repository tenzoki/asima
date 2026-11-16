# Spec: Version 1 of asirl, the Apple Silicon inference runtime layer (revision of the spec of 2026-11-09)

**Date:** 2026-11-15
**Revised:** 2026-11-16, in place, to carry the user's quantisation ruling: the decision record `261115-1524-does-asirls-own-quantisation-call-the-admitted-libraries-quantise-routines-or-reimplement-the-formats.md` (answered 2026-11-16), after the closed discussion `261115-1705-own-quantisation-library-routines-or-rust-reimplementation.md` and the analysis `261115-1928-modelopt-nvfp4-global-scale-of-fused-groups.md`, with the measured rungs of commits `3e390f9` and `de439e7`; and the user's ruling of 2026-11-15 that the closeness bar is met at equality. The revision touches the position table, the diagram, the 9B's row of the model set, C3, C5, C6, C7 and C8, `## Stops when`, `## Out of Scope` and `## Open for Planner`; every other section stands as the user approved it on 2026-11-15. Revised again on 2026-11-16, in place, to carry the user's ruling of 2026-11-15 on the layer plan's open point "C5.6 against 3b:2" (answer 3, option 1): C5.6 is scoped to the model set, and a GGUF file a caller brings is admitted on the llama.cpp path. That revision touches the position table, the diagram, `## Decisions the user made`, C5 and `## Out of Scope`. Revised a third time on 2026-11-16, in place, to carry the user's "1 2 1" on that revision: a GGUF file a caller brings loads only with the model's `tokenizer.json` (and, for generation, its chat template) placed beside it, read by asirl's own tokenizer, and C5's memory refusal applies to it as written. That revision touches `## Decisions the user made`, C4, C5 and C9.
**Source:** The spec `261109-1521-spec-apple-silicon-inference-runtime-v1.md`, approved by the user on 2026-11-09; the user's ruling at the second gate on 2026-11-14 and the rulings that followed it in three clarification rounds (2026-11-14 and 2026-11-15) and three bounded discussions, all quoted verbatim in `## Decisions the user made` from the work item `261109-1629-apple-silicon-inference-runtime-v1.md`, `## The user's words`; the forecast `261114-0922-asirl-three-backend-forecast.md` (finding 6, the twelve decisions); the experiment report `261114-1749-asirl-experiment-multilingual-e5-base.md` (findings 1 to 9, the measured figures beside each decision); the discussions `261114-2043-phase-f-scope-under-asirl.md`, `261114-2125-item-8-four-answers-cost-and-support.md` and `261115-1058-round-3-open-items-mlx-language-onnx-common-metallib.md` (the facts their registers hold).
**Revises:** `261109-1521-spec-apple-silicon-inference-runtime-v1.md`. That record stays as the user approved it on 2026-11-09 and is not edited; this record is its successor and restates every section in the form the rulings leave it, so that a reader needs no second document. A section marked *unchanged* carries the text of 2026-11-09 in substance.

## Directive

Version 1 is asirl, a runtime layer written by this project for Apple Silicon Macs that runs a named set of encoder models and generative models on the GPU, takes text in and returns embeddings, labels or generated text, and is callable from C and from Go. Each model runs over one of three backends, chosen per model by measurement on the reference machine and fixed in the manifest at release: the project's own Metal path, MLX called through mlx-c with the project's own model code, or llama.cpp as a linked library. Version 1 succeeds when, on the reference machine, for every model of the set, asirl is not slower beyond run-to-run variation than the fastest comparison configuration that passes the same closeness test, while its own results stay close to those of the uncompressed original models; where the own path leads, it keeps the lead.

## Position this spec works from

The spec of 2026-11-09 stands wherever the table below does not name a change. Every change rests on a ruling of the user quoted in `## Decisions the user made`; the forecast's item numbers (finding 6) are given so that the twelve decisions can be followed from the forecast to this text.

| Spec of 2026-11-09 | Position in this spec | Basis |
|---|---|---|
| Own runtime with own GPU compute routines for every model | A layer with three backends, routed per model by measurement: the own Metal path for all-MiniLM-L6-v2, bge-small-en-v1.5 and snowflake-arctic-embed-m-v2.0; MLX through mlx-c with own model code for multilingual-e5-base, bge-m3, sat-3l-sm, xlm-roberta-base-mapa_coarse-ner and bge-m3-zeroshot-v2.0-c; llama.cpp as a library for Qwen3-Embedding-0.6B; the two generative models routed by the comparison that is still to run | Ruling of 2026-11-14 at the second gate; "Die Verschlechterung sollten wir nicht akzeptieren."; item 9 option 1; item 8 option 1 |
| Success: faster than the fastest comparison project for every model, a lead beyond variation | Success: not slower beyond variation than the fastest admitted comparison configuration, for every model; the measured leads of the own path stand and are the reason those three models stay on it | Item 1 option 1; "i:Nein" |
| Only code written in this project and Apple's system libraries ship | Own code, Apple's system libraries, and exactly two named projects at pinned versions, statically linked, licences recorded; the audit holds the link line to that list | Item 2 option 1 |
| The thin layer exists only as a choice when a part shows no lead | The layer is version 1 | Second gate, option 2 in the three-backend variant |
| No conversion step through another project's tools; safetensors the only weight format | Own converter in own code from the published safetensors into a GGUF the caller's cache directory holds; asirl quantises the generative models from the published weights, nvfp4 by its own Metal kernel under ModelOpt's rule and the other formats through the libraries' per-tensor quantise calls under asirl's recipe; a quantised MLX configuration is written once into the same caller-named cache; no pre-quantised foreign file is a model file of the set; outside the set a GGUF file a caller brings loads over llama.cpp as it is | Item 4 option 1; 4b option 1; "ii:1"; the quantisation ruling of 2026-11-16 ("2:1 3:1", then "3"); 3b:2 with the C5.6 ruling of 2026-11-15 ("3a") |
| Phase F: an own generative path with own decoding kernels and own 4-bit compression | The generative models are routed as the encoders are; tokenizers, chat templates, the generation loop and the C and Go interface stay own code; own kernels and own compression are dropped; the generative closeness verdict is built in the harness | Item 8 option 1; 2c option 1 |
| 16 GB tier: every model within 12 GB in a configuration that passes C7 | The timed configuration is the fastest that passes closeness, as ruled on 2026-11-09 for the generative models; one configuration within the budget stands beside it as the 16 GB evidence; the budget sets the foreign backends' limits | Item 6 option 1; 6b |
| Closeness proven through asima's own adapter for every timed configuration (plan, fourth revision) | The same, for every routed configuration, in the build that is timed | Item 5 option 1 |
| The name asima | asirl: library, header, symbol prefix, Go module path and the harness's project name follow; the harness maps the old name onto the new | Item 11 option 1 |
| Language: Rust, standard library, one Objective-C module | Unchanged; the MLX model code is Rust against mlx-c's C header, no C++ module | Item 10 option 1 |
| No ONNX format | Unchanged; ONNX Runtime is a comparison project and not a backend | Item 12 option 1 |
| Interfaces C and Go; Swift and Python deferred | Unchanged; the load options gain a backend override and a shader-library location | Item 3a options 1 and 3; 2a |
| Tokenizers, file readers and chat templates written by this project | Unchanged, for every backend; one tokenisation serves all three | 2c option 1; C4 |
| Reference machine M2 Max with 64 GB; floor M1 with 16 GB; 8 GB a conditional wish | Unchanged, with one precondition in front of the shipped build: the mlx-c archives must be rebuilt for the macOS 15 target | 2a, carried |

## Decisions the user made

The questions were put in German, in three clarification rounds with the measured figures of the experiment beside each item; three bounded discussions checked the facts between the rounds. The user's replies are verbatim, typos included; the chosen option is rendered in English. The forecast's finding 6 holds each item's options in full and is not repeated here.

**The ruling of 2026-11-14 at the second gate.** The user's pasted assumption: "wir entschieden dass asima die dünne Schicht wird. Das nennen wir ab jetzt asirl (apple silicon inference runtime layer)", with "Routing je Modell — sieben Modelle an MLX, Qwen3-Embedding an llama.cpp, snowflake / GTE über asimas eigenen GPU-Pfad", "MLX Problem: weder Python noch JSON über stdin/stdout. Wir schreiben die Modelle in C++ gegen mlx-c neu, also eigener Modellcode über fremde Kernel", "Modellkonvertierung […] eigener Code, aber nicht Python sondern Rust, C, oder C++", and "Ziel: maximale Performance und möglichst breite Modell-Kompatibilität." On keeping all-MiniLM-L6-v2 and bge-small-en-v1.5 on the own path: "ich denke das müssen wir tun." The ruling: "1, wir bauen das 3. backend auch wenn es 'nur' 7% sind, 7% ist schon ein signifikanter Unterschied. Wir wollen in alle Kategorien mindestens (nahezu) gleich oder besser sein und breit kompatibel sein." Later the same day, on the two models the own path leads on: "Die Verschlechterung sollten wir nicht akzeptieren."

**What "sieben Modelle an MLX" resolves to.** The pasted assumption named seven models for MLX; the ruling as recorded sends five, because the user kept all-MiniLM-L6-v2 and bge-small-en-v1.5 on the own path twice over ("ich denke das müssen wir tun", then "Die Verschlechterung sollten wir nicht akzeptieren"). This spec records five: multilingual-e5-base, bge-m3, sat-3l-sm, xlm-roberta-base-mapa_coarse-ner and bge-m3-zeroshot-v2.0-c. The own path keeps three, llama.cpp takes one, and the two generative models are routed by their comparison.

| Round, date | User's words | What it settles |
|---|---|---|
| Round 1, 2026-11-14 | "1:1 2:1 2a:2 2b:1 9:1 3a:1+3 3b:2" | Item 1, option 1: the success criterion for a routed model is "not slower beyond variation". Item 2, option 1: own code, Apple's system libraries and exactly the two named projects at pinned versions, statically linked, licences recorded, the audit holding the link line to that list. 2a, option 2, corrected in round 3 (below). 2b, option 1: the harness's Python wheel may serve as a development source of libmlx. Item 9, option 1: the llama.cpp path for Qwen3-Embedding-0.6B is built as ruled. Item 3a, options 1 and 3: the manifest names the backend per model, measured and fixed at release with the versions in the entry, and the caller may override per load. 3b, option 2: beyond the nine models the own path serves the architectures it implements, MLX every family asirl has model code for, llama.cpp every GGUF file a caller brings. |
| Round 2, 2026-11-14 | "7:1, 6:1, 5:1, 8:tendiere zu 2, hinterfrage meine vorschläge" | Item 7, option 1: a load whose assigned backend fails names the backend and the reason in the error; the caller chooses another path through the override. Item 6, option 1: the budget sets MLX's memory and cache limits from its own estimate, sizes the llama.cpp context by the pipeline's token bound, the estimate carries one term per backend, and the ruled memory reading is applied per path. Item 5, option 1: a closeness record of asirl's own, through its adapter, for every routed configuration in the build that is timed. Item 8 left open on request. |
| Round 2, 2026-11-14 | "8:ich ziehe meine präferenz zurück. 7b:immer den schnellsten verfügbaren weg, sonst den möglichen weg, 6b:Intension unklar, warum sollte das für \"MLX-Modelle\" anders sein?" | 7b, the rule for a model outside the nine whose family several paths serve, in the user's words; our reading, confirmed by "7b:korrekt" in round 3: the path that was fastest for the family's measured members, and where that path cannot load the model, the one that can; inside the nine the manifest and, on failure, the error. 6b: one rule for every path, as ruled on 2026-11-09 for the generative models: the fastest configuration that passes closeness is timed, the one within the budget stands beside it as the 16 GB evidence. |
| After discussion `261114-2043-…`, 2026-11-14 | "i:Nein" | Under the criterion of item 1, a comparison configuration that fails the closeness bar does not count as the fastest competitor; the figure asirl must not fall behind is the fastest **admitted** configuration's. |
| After discussion `261114-2043-…`, 2026-11-14 | "1" (on whether Ollama's model file may stand as asirl's) | C5 stands: asirl quantises the 9B itself from the published weights, in own code, Ollama's mixed recipe as a rung of its own, and whether that reaches the bar is measured; pre-quantised foreign files are not asirl's model files. |
| After discussion `261114-2125-…`, 2026-11-15 | "Punkt 8: op 1" | Item 8, option 1: the generative models are routed as the encoders are, the comparison deciding the backend per model. The own decoder kernels, the two own decoder paths and the own 4-bit compression (plan steps 49 to 52 and the compression half of 54) are dropped; tokenizer and chat templates (46 to 48), the generation loop with the C and Go interface (53) and measurement, comparison and gate (55 to 57) stay as own code and are reworded; the bar-reading half of step 54, the generative closeness verdict in the harness, stays. Under item 1 the generative goal reads "not slower than Ollama beyond variation". |
| Round 3, 2026-11-15 | "P4:1 P11:1 7b:korrekt — Rest mit /discuss diskutieren" | Item 4, option 1: an own converter in own code reads the published safetensors file with the project's reader and writes the GGUF file into a cache directory the caller names, the source file's hash invalidating the cache; it quantises the generative models' files itself. Item 11, option 1: library, header, symbol prefix, Go module path and the harness's project name follow the product to asirl, the harness mapping the old name onto the new. 7b's reading confirmed. |
| After discussion `261115-1058-…`, 2026-11-15 | "wie vorgeschlagen" | 4b, option 1: the converter writes f16 for Qwen3-Embedding-0.6B. Item 10, option 1: the MLX model code is Rust against mlx-c's C header, inside the language ruling of 2026-11-12, no C++ module. Item 12, option 1: ONNX Runtime is not a backend; it stays a comparison project, and "breit kompatibel" does not include ONNX files. 2c, option 1: the chat templates of both generative models are rendered by the project's own interpreter; llama.cpp's `common` library stays off the link list. 2a, option 2 with option 1 as its default: asirl sets the shader-library path through `mlx_metal_set_metallib_path` before the first GPU operation, from a location the caller names at load, defaulting to beside the caller's executable; a missing file is the error of item 7; the compiled-in path is not a shipping mechanism. Carried with 2a: the mlx-c archives of the experiment build carry a macOS 27.2 minimum against the macOS 15 target, and a recorded rebuild with `CMAKE_OSX_DEPLOYMENT_TARGET=15.0` stands in front of the shipped build. |
| On the analysis `261115-1928-…`, 2026-11-15 | "1 1" | 1, option 1: the next 9B rung reproduces ModelOpt's rule faithfully (gate/up share max(amax) before the block search; qkv/z are shared at export by re-rounding the block scales and requantising the codes), checked on the CPU against the reference blobs before a full ladder measures it. 2, option 1: the closeness bar is met at equality; a configuration whose equal share is at least the reference file's passes. The rung so built (`de439e7`, `nvfp4mo_mxfp8`) measured 0.94873046875, the bar itself. |
| On the quantisation decision `261115-1524-does-asirls-own-quantisation-call-…`, after discussion `261115-1705-…`, 2026-11-15 and 2026-11-16 | "1" (close the discussion); then "2:1 3:1" with the question "ist es wahrscheinlich, dass die Rust Rechnung die mlx-c Operationen schlägt? Pros und Cons nennen"; on the answer, which added an own Metal kernel as a third way, "3" | Neither of the record's options as worded. nvfp4 is quantised by asirl's own Metal kernel on asirl's own Metal path, under ModelOpt's rule (the full 126-code block-scale search, the global scale shared across fused pairs, the export recast for qkv/z); only the quantised matrix product stays the library's. mxfp8, affine, Q8_0 and Q5_K go through the libraries' quantise calls (`mlx_quantize`, `ggml_quantize_chunk`), on the llama.cpp path under asirl's own per-tensor `_M` recipe, not through `llama_model_quantize`. On the MLX path the quantised file is written once into a caller-named cache with source-hash invalidation and is not quantised at every load, which amends C5. |
| On the seventh plan revision's open points (the layer plan `261115-1524-plan-asirl-three-backend-layer-v1.md` and its three decision records), 2026-11-15 | "2a 3a 4a 1 diskutieren auch mit blick auf performanz" | Answer 3, option 1, on the plan's open question "C5.6 against 3b:2": C5.6 is scoped to the model set. On the llama.cpp path a GGUF file a caller brings is admitted (3b:2); only the model set's files come from asirl's own converter. The other answers of the same reply (2: the planner's rulings on the MLX path's seam and the router's key stand; 4: the work starts with layer step L1; 1: the quantisation decision goes to a bounded discussion) are the plan's and the quantisation row's above, and change no other section of this spec. |
| On the C5.6 revision of this spec, 2026-11-16 | "1 2 1" | 1: the C5.6 revision is approved as written. 2, option 2: for a GGUF file a caller brings, the caller places the model's `tokenizer.json`, and for generation its chat template, beside the GGUF; asirl's own tokenizer and template interpreter read them, so C4 holds for these files too; without them the load is refused. 3, option 1: C5's memory refusal before computation applies as written to a GGUF file a caller brings; no change. |

### The twelve decisions of the forecast, with the recorded answer

Numbered as in the forecast's finding 6; put to the user in the analyst's order 1, 2, 9, 3, 8, 7, 6, 5, 4, 10, 11, 12. None was deferred.

1. **The success criterion**: option 1, not slower beyond variation; with "i:Nein", against the fastest admitted configuration.
2. **The own-code rule's replacement**: option 1, a fixed list of two pinned projects, statically linked, licences recorded, the audit rewritten to that list. 2a: the shader library is located by a path asirl sets, default beside the caller's executable. 2b: the harness's wheel is an admissible development source of libmlx. 2c: llama.cpp's `common` library is not on the list.
3. **Routing authority and record**: 3a, the manifest at release with the versions, and a caller override per load; 3b, option 2, with the user's 7b rule for a family several paths serve.
4. **Model files for the llama.cpp path**: option 1, an own converter into a caller-named cache; 4b, f16 for Qwen3-Embedding-0.6B.
5. **Closeness for the routed paths**: option 1, a closeness record of asirl's own per routed configuration in the timed build.
6. **Memory across three allocators**: option 1, the budget sets the foreign backends' limits, one estimate term per backend, the ruled reading per path; 6b, one rule for every path.
7. **Fallback policy**: option 1, the load fails naming the backend and the reason; no silent fallback.
8. **Phase F's scope**: option 1, the generative models routed as the encoders are.
9. **The third backend's warrant**: option 1, the llama.cpp path is built.
10. **The language of the MLX model code**: option 1, Rust against mlx-c's C header.
11. **The name**: option 1, everything follows the product to asirl.
12. **ONNX Runtime as a backend**: option 1, not a backend.

## Shape of version 1

```mermaid
flowchart TB
  subgraph Callers["Callers"]
    GoApp["Go program, for example ax-k2-1"]
    CApp["C program"]
  end
  subgraph Asirl["asirl version 1, one static library"]
    direction TB
    Bind["Interfaces: C and Go, with a backend override and a shader-library location per load"]
    Tok["Tokenizers and chat templates, own code, one tokenisation for every backend"]
    Load["Model loading from the published files, own readers; own converter and quantisation into a caller-named cache for the llama.cpp path and the MLX path's quantised configurations"]
    Budget["Memory budget: admits a model and sets each backend's limits"]
    Route["Router: backend per model from the manifest, fixed at release with the versions"]
    Own["Own path: Metal routines and own model code"]
    Mlx["MLX path: own model code in Rust over mlx-c"]
    LL["llama.cpp path: libllama over a GGUF the own converter wrote, or outside the set one the caller brings"]
  end
  subgraph Foreign["Foreign libraries, pinned and statically linked"]
    LibMlx["libmlxc, libmlx, libjaccl, libgguflib (mlx-c v0.8.0, MLX v0.32.4) and mlx.metallib"]
    LibLlama["libllama and the libggml archives (llama.cpp 0.9.0, cd959bae)"]
  end
  subgraph Apple["Apple system libraries"]
    Metal["Metal, GPU"]
  end
  subgraph Check["Measurement and checking, outside the shipped library"]
    Harness["Comparison and closeness on the M2 Max with 64 GB; writes the routing"]
    Others["ONNX Runtime, Ollama, llama.cpp, MLX as comparison projects"]
    Ref["Uncompressed original models"]
  end
  GoApp -->|calls| Bind
  CApp -->|calls| Bind
  Bind -->|text| Tok
  Bind -->|loads through| Load
  Load -->|checks against| Budget
  Load -->|nvfp4 quantisation by the own kernel| Own
  Load -->|mxfp8 and affine quantise calls| LibMlx
  Load -->|Q8_0 and Q5_K quantise calls| LibLlama
  Budget -->|admits, limits| Route
  Tok -->|token ids| Route
  Route -->|three own-path models| Own
  Route -->|five MLX models| Mlx
  Route -->|Qwen3-Embedding and routed generative models| LL
  Own -->|command buffers| Metal
  Mlx -->|C calls| LibMlx
  LL -->|C calls| LibLlama
  LibMlx -->|kernels| Metal
  LibLlama -->|kernels| Metal
  Harness -->|times, through the Go interface| Bind
  Harness -->|times| Others
  Harness -->|compares results with| Ref
  Harness -.->|routing entries| Route
```

The diagram shows what version 1 consists of from the caller's side, where the three backends branch, which foreign code ships with it and what it is checked against. The router is the one branch point; the three paths meet again only at the GPU. Loading reaches into the paths in one other way: when a quantised file has to be built, the nvfp4 tensors are computed by a kernel of the own path and the other formats by the foreign libraries' quantise calls, and the result is written to the caller-named cache once, before the router hands the model to its backend. The dotted edge is the one relation that runs outside the shipped library: the harness measures and writes the routing the manifest carries. It is not a module design; where the MLX path's seam lies, how the router is built and how the budget's terms are computed are the implementation-planner's (`## Open for Planner`).

## Model set of version 1

The model set is unchanged from 2026-11-09. Each model now carries the backend the ruling assigns, the versions it was measured under, and the figure of record. Encoder figures are the compare sessions of 2026-11-13 under `bench/results/compare-encoders/<model>/` (seconds, median with the spread in parentheses, ten runs); the MLX path's figure for multilingual-e5-base is the experiment's session of 2026-11-14 under `bench/results/interim/multilingual-e5-base/`. The comparison projects ran as their selection records configure them: MLX 0.32.4, llama.cpp 0.9.0 at `cd959bae`, ONNX Runtime 1.25.0, Ollama 0.40.0. The foreign backends asirl links are mlx-c v0.8.0 at `a26f2d584a14ec619ae8db9a09be03becd47598a` with MLX v0.32.4 at `36969c094354086e15d2a327a9c50feb20b9cf11`, and llama.cpp 0.9.0 at `cd959bae99ff4bed22bef2604f45241c09bbb8c8`; every routing entry names them.

| Model | Result | Backend | Figure of record and what it rests on |
|---|---|---|---|
| all-MiniLM-L6-v2 | one vector per text | own path | own 0.867 (0.014) against MLX 1.042 (0.049): a lead by the rule, 16.7 percent |
| bge-small-en-v1.5 | one vector per text | own path | own 1.681 (0.029) against MLX 1.797 (0.038): a lead by the rule in this session, 6.5 percent, after a tie thirteen hours earlier |
| snowflake-arctic-embed-m-v2.0 | one vector per text | own path | own 7.639 (0.366) against ONNX Runtime on the CPU 32.464 (0.128), the only competitor; llama.cpp and MLX cannot run the architecture |
| multilingual-e5-base | one vector per text | MLX through mlx-c | asirl's MLX path 4.192 (0.680) against MLX 4.493 (0.675) in one session: neither leads, inside the spread; the central assumption of the forecast holds (experiment report, finding 2) |
| bge-m3 | one vector per text | MLX through mlx-c | MLX 16.108 (3.183) against own 19.814 (0.667); asirl's own figure over MLX is still to be measured |
| sat-3l-sm | labels per token | MLX through mlx-c | MLX 1.662 (0.080) against own 1.774 (0.118); to be measured |
| xlm-roberta-base-mapa_coarse-ner | labels per token | MLX through mlx-c | MLX 4.922 (0.391) against own 5.797 (0.346); to be measured |
| bge-m3-zeroshot-v2.0-c | a label per text pair | MLX through mlx-c | MLX 5.091 (0.482) against own 6.309 (0.218); to be measured |
| Qwen3-Embedding-0.6B | one vector per text | llama.cpp as a library | llama.cpp 23.656 (0.774) against MLX 25.320 (4.324) on 2026-11-13 and 24.473 (1.101) against 27.523 (4.649) on 2026-11-14: the same order in both sessions, neither leading by the rule, MLX's runs bimodal both times; own 31.998 (0.622). Built on the user's "9:1" |
| qwen3.5:9b | generated text | routed by the comparison of the generation part | Ollama 169.718 (13.499), which runs this model through its MLX runner on an nvfp4 file; the fastest admitted foreign rung MLX q8 222.425 (18.502); the harness's rung `nvfp4mo_mxfp8` (`de439e7`), Ollama's mixed recipe with the nvfp4 tensors quantised by ModelOpt's rule, measured an equal share of 0.94873046875, the bar itself, and passes under the ruling that equality suffices; asirl's own configuration of that recipe, its nvfp4 tensors from its own Metal kernel and loaded from the cache over MLX, is the measurement in front of the routing |
| ministral-3:14b | generated text | routed by the comparison of the generation part | Ollama 203.333 (30.344); llama.cpp q8_0 202.868 (1.188), admitted, equal within variation; routed to llama.cpp q8_0 the model meets the criterion on the measured figures, and the 16 GB evidence rests on an intermediate rung not yet measured (Q5_K_M) |

The encoder part is the nine encoders, the generation part the two generative models, as on 2026-11-09. Snowflake's lead is a lead over a CPU project on an int8 file and is recorded as such.

## Measurement protocol

Steps 1 to 6 are unchanged from 2026-11-09 (the machine, the frozen request sets, the same work for every project, the comparison projects in the fastest configuration that passes the closeness test, what is timed, ten runs per session with the projects alternating). Steps 7 and 8 change with item 1 and "i:Nein", and two steps are added.

7. **Not slower beyond variation.** For one model, asirl meets the criterion against a comparison configuration when its median total time is at most that configuration's median plus the larger of the two spreads, a spread being the slowest minus the fastest of the ten timed runs. asirl leads when its median is lower and the gap exceeds the larger spread; a lead is recorded where it occurs and is the reason a model stays on the own path. Both readings use the lead test of `bench/harness/stats.py` as it stands, the first with its inequality turned around.
8. **Fastest admitted competitor.** For each model the comparison configuration with the lowest median among those that pass the closeness test of C7 counts. A configuration that fails the bar does not count, whatever its speed ("i:Nein"); ONNX Runtime and Ollama are timed as ax-k2-1 runs them and their closeness is recorded, as before. A comparison project that cannot run a model does not take part for that model.
9. **Routing by measurement.** The backend a model runs over in asirl is the one whose asirl configuration measured fastest under steps 7 and 8, with the own path kept where it leads. The routing is a fact of the reference machine under the pinned versions and is written into the manifest at release with those versions; a version bump of a foreign backend re-measures the routing before it is released.
10. **One mode per session.** A compare session's two configurations under test run in the same session mode (every project loaded, or one project per round); figures from sessions in different modes are reported apart and never joined in a lead test. The experiment's session ran one project per round because the MLX path without a limit pushed the warm-up memory over 48 GiB; with the budget's limits set (C8) a session stays in the mode of the sessions of record.

## Capabilities

### C1: Baseline of the existing projects

*Unchanged, and done.* The baseline of 2026-11-10 to 2026-11-12 (`261112-0706-baseline-of-the-comparison-projects.md`) established the request sets, the closeness and selection records of every comparison project and the first figures. It remains the comparison the routed figures are read against; its records are frozen with the request sets.

### C2: Encoder results from text

**Description:** A caller hands over texts and the name of a loaded encoder model and receives the result that model produces: one vector per text for the embedders, with the pooling the model prescribes, the optional prefixes, normalisation and optional shortening of the vector; labels and scores per token or per text pair for the non-embedding encoders. Texts are tokenised, sorted and packed by asirl's own pipeline and run over the backend the manifest assigns, on the GPU. The caller sees one interface whatever the backend.

**Acceptance criteria:**
- [ ] Each model of the encoder part loads from its original published files and returns results for a batch of texts through the C interface and through the Go interface, over the backend the manifest assigns to it.
- [ ] Results pass the closeness test of C7 for every model of the encoder part, measured in the assigned backend through asirl's own adapter.
- [ ] For every model of the encoder part, asirl is not slower beyond variation than the fastest admitted comparison configuration under the measurement protocol; for all-MiniLM-L6-v2, bge-small-en-v1.5 and snowflake-arctic-embed-m-v2.0 the lead of 2026-11-13 is recorded and is the ground on which they stay on the own path.
- [ ] For every model of the encoder part the record of the final comparison names the backend, the versions of the foreign libraries it was measured under, the session mode, and the figures of all five projects.
- [ ] A text longer than the model's limit is shortened to the limit and the result says so; the caller can instead ask for an error (unchanged).
- [ ] During the timed runs the Mac's GPU load reading shows the asirl process using the GPU; any step kept on the CPU is listed with the measurement that justifies it (unchanged).

**Decisions made:**
- Three backends with the routing of `## Model set of version 1` (user, 2026-11-14, the ruling at the second gate and "Die Verschlechterung sollten wir nicht akzeptieren.").
- Success criterion "not slower beyond variation" against the fastest admitted configuration (user, "1:1", "i:Nein").
- The third backend is built on two Qwen3-Embedding-0.6B sessions that order llama.cpp before MLX both times (user, "9:1").

### C3: Text generation

**Description:** A caller hands over a prompt or a chat conversation and the name of a loaded generative model and receives generated text, complete or token by token. The caller controls temperature, top-k, top-p, repetition penalty, stop sequences and maximum length; chat conversations are turned into the model's prompt by the project's own interpreter of the template published with the model. The model's forward runs over the backend the generation part's comparison assigns; the tokenizer, the template interpreter, the generation loop with sampling and stop handling, the streaming and the C and Go interface are asirl's own code for every backend, because neither library provides them (llama.cpp leaves the decode loop to the caller and its built-in template function renders neither the 9B's `enable_thinking` variable nor jinja; mlx-c exports the sampling primitive and no loop). Image input is not part of version 1.

**Acceptance criteria:**
- [ ] Each generative model loads from its original published files, quantised by asirl from the published weights as C5 states where a quantised configuration is used, and generates text through the C interface and through the Go interface, complete and as a stream, over the backend the manifest assigns.
- [ ] Temperature, top-k, top-p, repetition penalty, stop sequences and maximum length each change the output as documented; at temperature 0 the same request returns the same text on every run (unchanged).
- [ ] For a set of chat conversations, the prompt asirl builds from the model's published template is identical, character for character, to the one the model's reference implementation builds, for both generative models (unchanged; 2c option 1 makes it hold for the llama.cpp-routed model too).
- [ ] Results pass the closeness test of C7 for each generative model, in the configuration that is timed, through asirl's own adapter; the bar is the ruled bar of 2026-11-12 (an equal share of the most likely next token at least that of Ollama's file: 0.94873046875 for qwen3.5:9b, 0.943603515625 for ministral-3:14b); a share equal to the bar passes, and the harness holds the record to it with a verdict.
- [ ] For each generative model, asirl is not slower beyond variation than Ollama as ax-k2-1 runs it, and than every other admitted comparison configuration, under the measurement protocol.
- [ ] During the timed runs the Mac's GPU load reading shows the asirl process using the GPU (unchanged).

**Decisions made:**
- Routed as the encoders are; own kernels and own compression dropped; tokenizer, templates, loop and interface kept as own code; the generative closeness verdict built in the harness (user, "Punkt 8: op 1").
- asirl quantises the 9B itself from the published weights, in own code; Ollama's pre-quantised file is a comparison configuration and not a model file of asirl (user, "1" on the second input of the first Phase F discussion, 2026-11-14).
- The chat templates of both generative models are rendered by the project's own interpreter; llama.cpp's `common` library is not linked (user, "wie vorgeschlagen", 2c option 1).
- Facts the routing rests on (discussions `261114-2043-…` and `261114-2125-…`): Ollama runs qwen3.5:9b through its MLX runner on an nvfp4 file, so Ollama's 9B figure and the 9B bar are MLX figures; MLX 0.32.4 offers the quantisation modes affine, mxfp4, mxfp8 and nvfp4, each reachable through mlx-c; Ollama's 9B file is a mixed recipe (nvfp4 on most linear layers, mxfp8 on the head, the embeddings and the full-attention projections, the rest bf16); on the 14B llama.cpp q8_0 equals Ollama within variation and passes the bar, and the harness's own Q4_K_M misses the bar by one position in 4 096 where the bar is itself Ollama's Q4_K_M file's figure.
- The bar is met at equality: a configuration whose equal share is at least the reference file's passes (user, 2026-11-15, "1 1" on the analysis `261115-1928-…`, its second item).
- Who quantises (user, 2026-11-16, "2:1 3:1", then "3", on the decision `261115-1524-does-asirls-own-quantisation-call-…`): nvfp4 by asirl's own Metal kernel under ModelOpt's rule, the other formats through the libraries' quantise calls under asirl's recipe; C5 states it. The reference 9B file Ollama runs is NVIDIA ModelOpt's output imported by Ollama, not a quantisation of Ollama's own (discussion `261115-1705-…`, C20 and C25).
- The 9B measurement of the item below has been taken in the harness (2026-11-15, commits `3e390f9` and `de439e7`): a block-scale search of ±8 steps (`nvfp4s_mxfp8`) measured 0.947998046875, three positions in 4 096 under the bar; ModelOpt's rule in full (`nvfp4mo_mxfp8`) matched the reference file in 0.999949 of blocks (minimum per tensor 0.999730, all 168 global scales equal) and measured 0.94873046875, the bar itself.
- Three measurements stand in front of Phase F's planning and are not decisions of this spec: an own nvfp4 quantisation of the 9B through MLX against the bar, uniform and in Ollama's mixed recipe; the 14B's first intermediate rung, Q5_K_M, against the bar for the 16 GB evidence; both as full-ladder closeness runs of the harness before the generative verdict turns the screening on, never with a `CANDIDATE=` restriction, whose selection record would narrow the next timed session silently.

### C4: Tokenizers written by this project

*Unchanged in substance.* asirl turns text into token ids and back with its own code for every model and every backend; the token ids a backend receives are asirl's, never the library's. The llama.cpp path is fed ids and does not call llama.cpp's tokenizer. The scope and the acceptance criteria of 2026-11-09 stand, including "the shipped runtime contains no tokenizer code from outside this project". This holds for a GGUF file a caller brings for a model outside the set as well: asirl tokenises it from the model's `tokenizer.json` the caller places beside the GGUF, never from the vocabulary inside the GGUF and never through llama.cpp (C5 states the criterion). Decision: the user, 2026-11-16, "1 2 1", answer 2, option 2.

### C5: Loading models from their original files

**Description:** A caller names a directory with a model's published files and asirl loads it with its own readers. The correctness reference is the uncompressed original, so the starting point is the original weights; where a backend needs another form, asirl produces it itself. For the own path the mapped files are used where they lie. For the MLX path, a model run without quantisation has every floating-point parameter copied into MLX's arrays as fp16 at load, the mapped file staying mapped; a model run in a quantised configuration is not quantised at load but loaded from a quantised file asirl writes once into the cache directory the caller names, the source file's hash invalidating it. For the llama.cpp path asirl's own converter reads the published safetensors file with the project's reader and writes a GGUF file into the same caller-named cache directory, and for a generative model it quantises the weights into the configuration the manifest names. On a cache miss the load builds the file from the published weights, one tensor at a time, and then loads from it; later loads read the cached file. Outside the model set, a caller may instead name a GGUF file it brings for the llama.cpp path (C9); asirl's converter does not touch it, so it is loaded as it is and nothing is written to the cache for it. Beside it the caller places the model's `tokenizer.json` and, for a generative model, its chat template; asirl's own tokenizer and template interpreter read them (C4), and without them the load is refused. Only the model set's files come from asirl's own converter.

Who computes the quantised weights is fixed per format. nvfp4 is computed by asirl's own Metal kernel on its own Metal path, under the rule NVIDIA's ModelOpt applied to the reference file, as the analysis `261115-1928-modelopt-nvfp4-global-scale-of-fused-groups.md` states it: every block of 16 takes, of all 126 positive e4m3 scales, the one with the smallest squared error; the members of a fused gate/up pair share the larger of their two global maxima before that search; the members of a qkv/z pair are searched at their own maximum and then recast at export to the pair's shared scale, the block scale re-rounded with ties going up and the codes requantised. mxfp8 and affine are computed by MLX's quantise call, Q8_0 and Q5_K by ggml's per-tensor quantise call, each under asirl's recipe; on the llama.cpp path the per-tensor type choice of a `_M` configuration is asirl's code, and llama.cpp's whole-file quantiser is not used. Only the quantised matrix products, which read these weights at run time, stay the libraries'. Loading a model that does not fit the machine's memory is refused with a clear message.

**Acceptance criteria:**
- [ ] Every model in the model set loads from the files its publisher provides; no conversion step runs through another project's tools, and no pre-quantised or pre-converted file of a foreign project is accepted as a model file of the set.
- [ ] For a model routed to llama.cpp, and for a model the MLX path runs in a quantised configuration, asirl writes the converted or quantised file once into the caller-named cache directory, names the source file's hash and the configuration in it, loads from it on every later load, and rewrites it when the source file changes or the manifest names another configuration; the converted Qwen3-Embedding-0.6B is an f16 file.
- [ ] For a generative model, the quantised configuration the manifest names is produced by asirl from the published weights, its nvfp4 tensors by asirl's own Metal kernel and its mxfp8, affine, Q8_0 and Q5_K tensors by the libraries' per-tensor quantise calls under asirl's recipe, and its closeness record passes the bar of C7, a share equal to the bar included.
- [ ] A missing, damaged or unsupported file produces an error that names the file and the reason; the calling program keeps running (unchanged).
- [ ] A model whose memory need exceeds what the machine can provide is refused before computation starts, with a message stating the need and the available amount, for every backend (unchanged in wording; C8 says how the need is computed per backend).
- [ ] The shipped runtime contains no file-reading code from outside this project for the published model files; for a model of the set, the GGUF reader inside libllama reads only files asirl's own converter wrote. A GGUF file a caller brings for a model outside the set is read by libllama as it is, with no speed or closeness claim (C9).
- [ ] A GGUF file a caller brings loads only when the model's `tokenizer.json` lies beside it, and, for a generative model, its chat template too; asirl tokenises and renders from those files with its own code and never calls llama.cpp's tokenizer. Where one of them is missing, the load is refused with an error that names the missing file and the location it was looked for in.
- [ ] For qwen3.5:9b, a check on the CPU compares every nvfp4 tensor asirl's own kernel writes with the reference file (the ModelOpt output Ollama runs): in each tensor at least 99.97 percent of the blocks of 16 carry the reference's block scale and all 16 of its codes, and every global scale is bit-equal to the reference's. The reference file is read by the check only, never by the shipped runtime.
- [ ] On a cache miss the load builds the file and then loads from it, and the load's result says the cache was built. On the 16 GB tier the building stays within the 12 GiB budget under the ruled reading although the 9B's bf16 weights (about 17 GB) do not fit in it: the published weights are read one tensor at a time. The record states the build's peak reading and its duration.
- [ ] Where a file must be built and the caller named no cache directory, or the directory cannot be written or has no room, the load fails with an error naming the location and the reason; it does not quantise into memory for this one load instead, and nothing is written outside the named directory. A cache hit in a directory that cannot be written loads normally. An interrupted build leaves no file that a later load accepts.
- [ ] The shipped runtime does not call llama.cpp's whole-file quantiser (`llama_model_quantize`): no object of asirl's own code references that symbol.

**Decisions made:**
- Own converter into a caller-named cache, invalidated by the source hash (user, "P4:1"); f16 for the embedder (user, "wie vorgeschlagen", 4b option 1: the measured, faster file, whose cast costs 1.4e-8 of cosine minimum against the f32 file; a bf16 GGUF's speed is unmeasured).
- Conversion and quantisation in own code, not Python (user, 2026-11-14, "eigener Code, aber nicht Python"; "ii:1").
- On the MLX path the quantised file is written once into a caller-named cache with source-hash invalidation, not quantised at every load (user, 2026-11-16, "3:1" within "2:1 3:1", on the decision `261115-1524-does-asirls-own-quantisation-call-…`). The reasons the discussion `261115-1705-…` gave: the load time is outside the timed figure (its claim C3), ModelOpt's full search took 386 s for the 9B in the harness (`de439e7`) against about 3.6 s to load a quantised 9B file, and quantising the bf16 9B at load on the 16 GB tier would have to stream per tensor anyway (C17).
- nvfp4 by asirl's own Metal kernel on its own Metal path, under ModelOpt's rule; only the quantised matrix product stays the library's (user, 2026-11-16, "3" on the follow-up question "ist es wahrscheinlich, dass die Rust Rechnung die mlx-c Operationen schlägt? Pros und Cons nennen", whose answer added the own kernel as a third way beside Rust and MLX's element-wise operations). Fact behind it: MLX's quantise call sets each block's scale from the block's maximum and cannot reach the reference's searched scales, 47.5 percent of which lie above that maximum's scale (discussion `261115-1705-…`, C20, C21, C25).
- mxfp8, affine, Q8_0 and Q5_K through the libraries' quantise calls, with asirl's own per-tensor `_M` recipe on the llama.cpp path and not llama.cpp's whole-file quantiser (user, 2026-11-16, "2:1"). This reads "own code" for those formats as asirl's recipe over the library's per-tensor routine; the option text the user accepted with "P4:1" said "selbst schreiben" more strongly than the user's own sentences carry (discussion `261115-1705-…`, C14, C15, C18).
- The bar is met at equality (user, 2026-11-15, "1 1", second item).
- Defaults set by this revision, not asked (the user may override in review): the cache directory is one load option serving the llama.cpp path and the MLX path; a needed build with no usable cache directory is a load error, not a quantisation into memory, in line with "7:1" (no silent fallback); the load's result says when it built the cache; 99.97 percent as the per-tensor block-equality floor, the level the analysis expected and `de439e7` measured (minimum 0.999730).
- C5.6 is scoped to the model set: on the llama.cpp path a GGUF file a caller brings is admitted (3b:2), and only the model set's files come from asirl's own converter (user, 2026-11-15, "3a" within "2a 3a 4a 1 diskutieren auch mit blick auf performanz", on the layer plan's open question "C5.6 against 3b:2"); approved as written (user, 2026-11-16, "1 2 1", answer 1).
- A GGUF file a caller brings comes with the model's `tokenizer.json`, and for generation its chat template, beside it; without them the load is refused (user, 2026-11-16, "1 2 1", answer 2, option 2). C5.5's refusal of a model that does not fit applies to it as written (answer 3, option 1).
- Default carried from 2026-11-09: safetensors as the published weight format, the PyTorch checkpoint archives of bge-m3 and the named-entity model read by the own reader (decision `261109-1644-two-models-publish-no-safetensors-…`, option 1).

### C6: Interfaces for C and Go

**Description:** The whole of C2, C3 and C5 is reachable from a C program and from a Go program, as on 2026-11-09. The load options gain two fields: a backend override, by which the caller names the backend a model runs over instead of the manifest's entry, and a shader-library location, from which asirl sets MLX's metallib path before the first GPU operation, defaulting to beside the caller's executable. The cache directory of C5 is a load option as well, one directory serving the llama.cpp path and the MLX path's quantised configurations. An error that arises in a backend names the backend and the reason.

**Acceptance criteria:**
- [ ] A C program and a Go program, each written only against the published interface description, load a model, compute encoder results, generate text as a stream and release the model (unchanged).
- [ ] Every error reaches the caller as a value the caller can inspect and, where a backend caused it, names that backend and the reason; no error ends the calling process, and an MLX error never aborts the process.
- [ ] A caller can override the backend per load; the override takes effect only where the named backend has model code for the model's architecture, and is otherwise refused with an error naming both.
- [ ] Calls on one loaded model from several threads or goroutines at once return correct results, on every backend (the MLX path's stream is bound per model, so a call from another thread does not fail).
- [ ] The Go interface builds with the standard Go toolchain on a Mac without downloading third-party Go modules; the static library and the pinned foreign archives are what the Go package links (unchanged in substance; the link line is C10's).

**Decisions made:**
- A caller override per load (user, "3a:1+3").
- The shader-library location as a load option with the default beside the caller's executable (user, "wie vorgeschlagen", 2a).
- The cache directory as one load option for the llama.cpp path and the MLX path's quantised configurations (default of the revision of 2026-11-16, following the user's "3:1"; C5 records it).
- The name: the library, the header with its symbol prefix and the Go module path are renamed to asirl (user, "P11:1"); `## The name` says what that covers.

### C7: Results close to the uncompressed original

**Description:** For every model and every backend, asirl's results are compared with those of the uncompressed original model on the fixed check sets. The thresholds of 2026-11-09 stand (cosine at least 0.999 for embeddings; 99.9 percent identical token labels; 99.5 percent identical sequence labels with a mean absolute probability difference of at most 0.01); the bar for generated text is the one the user ruled on 2026-11-12. The closeness of a routed path is proven by a record written through asirl's own adapter, in the configuration and build that is timed; the records of the foreign runners of 2026-11-10, which measured the same kernels under other model code, pooling and heads, are evidence about the comparison projects and not about asirl.

**Acceptance criteria:**
- [ ] For every model of the set and every configuration asirl times, a closeness record of asirl's own exists, measured through its adapter in the build the comparison records name, with the verdict `pass`; the comparison check pairs the two records by project, configuration and build.
- [ ] Embeddings, token labels and sequence labels: the thresholds of 2026-11-09 (unchanged).
- [ ] Generated text: the share of positions where asirl's most likely next token equals the original's, on the fixed prompts with the original's continuation given, is at least Ollama's file's share for the model, a share equal to it passing; the harness writes the verdict into the record, which it does not do today.
- [ ] The check sets, the reference results and the comparison figures are recorded so that a person who was not involved can repeat each test (unchanged).

**Decisions made:**
- C7 through asirl's own adapter per routed configuration (user, "5:1"). The figures that made this more than a formality: on multilingual-e5-base asirl's MLX path measures a cosine minimum of 0.9999603 through the Go interface, between the MLX runner's 0.9999466 and the own path's 0.9999837; on bge-m3 the MLX runner's margin to the bar (0.9995048 against 0.999) is about half the own path's (0.9999577), and asirl's own figure there is still to be written.
- The generative bar and its verdict (user, 2026-11-12, "alle wie empfohlen", 3.1; "Punkt 8: op 1" keeps the verdict's implementation).
- The bar is met at equality: the verdict compares with "at least", so a share equal to the bar passes (user, 2026-11-15, "1 1" on the analysis `261115-1928-…`, its second item). The ruling was asked because ModelOpt's rule reproduces the reference file's rounding and is expected to land on the bar rather than above it; `de439e7` measured exactly the bar.

### C8: Hardware coverage and memory

**Description:** Version 1 targets Apple Silicon Macs from the M1 with 16 GB upward and uses the GPU on all of them; speed targets hold on the reference machine only; the project has no M1, no 16 GB and no 8 GB Mac, so operation there is designed for and checked by the memory budget on the reference machine. The budget is one mechanism over three allocators: before any GPU memory exists it estimates a model's need with one term per backend, refuses a model that does not fit, and then sets each backend's limits from its figure: MLX's memory and cache limits through mlx-c, and the llama.cpp context from the pipeline's token bound rather than the model's maximum. The memory reading held against the budgets is the one the user ruled on 2026-11-12, applied per path: the peak footprint plus the mapped files wrapped as GPU buffers on the own path; the peak footprint alone on the MLX path, whose weights are copied; the peak footprint plus the mapped GGUF on the llama.cpp path; for an MLX configuration loaded from the cache, the peak footprint plus the cached file where the path maps it rather than copying it. Building a cached file is held to the same budget as running the model. One rule holds for every path: the configuration that is timed is the fastest that passes closeness, and one configuration within the budget stands beside it as the 16 GB evidence, with no speed claim attached.

**Acceptance criteria:**
- [ ] For every model and every configuration asirl times, the memory record states both raw readings, the file term with its rule, the ruled reading, the estimate, and whether the reading lies within the 12 GiB and the 5 GiB budget.
- [ ] 16 GB tier: for every model of the set one configuration exists whose ruled reading is at most 12 GiB and that passes C7; the record names it apart from the timed configuration where the two differ.
- [ ] 8 GB tier, conditional: every model with a configuration at most 5 GiB is listed as expected to run on 8 GB; the others are listed as not supported there (unchanged).
- [ ] The budget's estimate is at or above the ruled reading for every configuration asirl times; an estimate below a reading is a defect of the estimate, and the record says which term.
- [ ] A compare session of the encoder part runs with the budget's limits set, so that the session stays in the mode of the sessions of record.
- [ ] The runtime and the linked foreign archives are built for the macOS 15 target; the delivered documentation states that 16 GB, 8 GB and M1 operation were not tested on real hardware (the second half unchanged).

**Decisions made:**
- The budget sets the foreign backends' limits, one estimate term per backend, the ruled reading per path (user, "6:1"); one rule for the timed configuration on every path (user, "6b", read as the 2026-11-09 ruling extended: "die 16GB sind die eine Größe bei der asima noch laufen soll, es ist aber nicht die größe mit der wir asima betreiben werden. die liegt eher bei 64GB,").
- Measured facts this rests on (experiment report, finding 5): on multilingual-e5-base the MLX path without a limit reads 41.15 GiB on the 64 GB machine (the machine's figure, not the model's); with a cache limit of 10.26 GiB from the budget it reads 12.57 GiB, 0.57 GiB over the 12 GiB budget, at a cost of 0.180 s or 4.2 percent on a three-run screening median; under the limit 2.31 GiB of non-cache memory stand against an estimate of 1.74 GiB, because the MLX path copies every parameter to fp16 where the estimate's copy term bounds the product weights alone; MLX's memory limit (beside the cache limit) has not been set yet. The MLX runner's footprints on the other routed models were 28.1 GiB (bge-m3), 13.8 GiB (zero-shot), 12.2 GiB (sat-3l-sm) and 26.2 GiB (Qwen3); llama.cpp's on Qwen3 3.8 GiB at a context of 32 768.
- The memory reading for an MLX configuration loaded from the cache, and the budget held over building the cached file (revision of 2026-11-16, following the user's "3:1"): the cache moves the 9B's quantisation out of the load, and the bf16 9B, about 17 GB, does not fit in the 12 GiB budget, so the building has to stream per tensor to keep the 16 GB evidence possible (discussion `261115-1705-…`, C17).
- A precondition in front of the shipped build (discussion `261115-1058-…`, C18): the mlx-c archives of the experiment build carry a macOS 27.2 minimum, because the build script set no deployment target; a rebuild with `CMAKE_OSX_DEPLOYMENT_TARGET=15.0`, recorded in the build record, has to succeed before the deployment target or the tier claim of this spec is restated as met.

### C9: Routing

**Description:** Each model of the set runs over one backend named in the manifest's routing entry, measured on the reference machine under the pinned versions and fixed at release with those versions in the entry. A caller may override the backend per load. Beyond the nine models, asirl accepts a model whose architecture it implements on the own path, a model of any family it has MLX model code for, and any GGUF file a caller brings for the llama.cpp path, with the model's `tokenizer.json` (and, for generation, its chat template) beside it as C5 states; where a family is served by more than one path, the model takes the path that was fastest for the family's measured members, and where that path cannot load it, the one that can. A load whose assigned or chosen backend fails does not fall back: it fails with an error naming the backend and the reason, and the caller chooses another path through the override.

**Acceptance criteria:**
- [ ] The manifest carries, for every model of the set, the backend, the versions of the foreign libraries the routing was measured under, and the session that measured it; the runtime reads the backend from there and from nowhere else.
- [ ] A model outside the set loads over the path the rule above selects, or is refused with an error that names the architecture and the backends asirl has for it; nothing about its speed or closeness is claimed.
- [ ] A failing backend produces an error naming the backend and the reason (the shader library not found at the given location, a converter failure, a file the backend cannot read); no load silently takes another path.
- [ ] The comparison harness re-measures the routing of every routed model when a foreign backend's version changes, and no release names a routing measured under other versions.
- [ ] The harness's check of the encoder records does not turn red on a selection that names a configuration no session of record has timed (issue `261114-1631-…`): the selection in force for a part is the one its session names.

**Decisions made:**
- The manifest at release with the versions, and the caller's override (user, "3a:1+3").
- Compatibility beyond the nine (user, "3b:2"); the rule for a family several paths serve, in the user's words "immer den schnellsten verfügbaren weg, sonst den möglichen weg", read as above and confirmed "7b:korrekt".
- No silent fallback (user, "7:1"). Consequence: the own XLM-RoBERTa path stays shipped code for all-MiniLM-L6-v2, bge-small-en-v1.5 and for BERT-family models outside the set; the own Qwen3 decoder path and the own decoding kernels are no longer shipped paths and may be kept as test code or removed, which is the planner's.
- ONNX Runtime is not a backend; asirl loads no ONNX file (user, "wie vorgeschlagen", 12 option 1: no model would route to it by speed, factors 4.8 to 6.8 behind the fastest GPU project on every model it shares, and ax-k2-1's int8 files fail asirl's closeness condition on six of the seven models ONNX Runtime runs).

### C10: The foreign libraries and the shipped build

**Description:** asirl ships as one static library whose link line names the project's own objects, Apple's system libraries and frameworks, and the archives of exactly two foreign projects at pinned versions: mlx-c with the MLX it fetched (today `libmlxc.a`, `libmlx.a`, `libjaccl.a` and `libgguflib.a`, 38.1 MB together, mlx-c v0.8.0 with MLX v0.32.4) and llama.cpp (`libllama.a` and the `libggml` archives, llama.cpp 0.9.0 at `cd959bae`); the system frameworks and libraries their undefined symbols need (Metal, Foundation, Accelerate, libc++ with libc++abi, libobjc, libSystem; not QuartzCore). MLX's shader library `mlx.metallib` (216.0 MB from source, or 3.5 MB in a JIT build) is a file the caller places, by default beside the caller's executable; asirl names its location to MLX before the first GPU operation. The own-code audit holds the link line to this list. All three licences are MIT and are recorded with the versions.

**Acceptance criteria:**
- [ ] `make audit-own-code` passes on the shipped build and fails on any build whose link line names an archive outside the list; the list is written in one place the audit reads, and a change to it is a change to this spec.
- [ ] The versions and commits of mlx-c, MLX and llama.cpp, their licences, and the build record of the archives (sizes, what the build fetched, the deployment target) are recorded in the repository and named in the delivered documentation.
- [ ] The shipped archives are built for the macOS 15 target, and the build record says so.
- [ ] A caller who places `mlx.metallib` beside the executable, or names its location at load, runs every MLX-routed model; a caller who does neither receives the error of C9 before any GPU operation.
- [ ] No Python runs in the shipped runtime or at load; the harness's wheel of MLX serves at most as a development source of `libmlx`, and no release is built from it.
- [ ] The MLX model code is Rust against mlx-c's C header, with a hand-written binding held to the headers by a test; the runtime contains no C++ compilation unit.

**Decisions made:**
- The list of two pinned projects, statically linked, licences recorded, the audit rewritten (user, "2:1").
- The shader library located by a path asirl sets, default beside the caller's executable; the compiled-in path is not a shipping mechanism (user, "wie vorgeschlagen", 2a). Facts: MLX looks the file up in six places in order, an explicit path set through `mlx_metal_set_metallib_path` first, then beside the running binary, then bundle resources, then the compiled-in path last; the experiment build's compiled-in path is the absolute path of this checkout's `bench/vendor/mlx-c/build/`; a static library has no run-time location of its own, so "beside the library" resolves to beside the caller's executable.
- The harness's wheel as a development source (user, "2b:1").
- Rust against mlx-c, no C++ module (user, "wie vorgeschlagen", 10 option 1). Facts: the experiment's MLX path is 2 032 lines of Rust whose 55 declarations are held against the 680 of the headers by a test; mlx-c exports every operation a decoder over MLX needs (quantised products with their mode string and global scale, rope, RMS norm, causal attention, the gated delta update and custom Metal kernels for the 9B's linear attention, categorical sampling); a C++ module would have required C++20 under `-isystem` and a departure from the language ruling; mlx-c's tags follow MLX's at a slower cadence, and `MLX_C_USE_SYSTEM_MLX` allows a build against another MLX where that is wanted.
- llama.cpp's `common` library stays off the list (user, "wie vorgeschlagen", 2c option 1); it would have brought `libllama-common.a`, `libllama-common-base.a` and `libcpp-httplib.a` and reversed the 2026-11-09 answer that this project writes the chat templates.
- Facts of the build (experiment report, findings 6 and 7): `libjaccl.a` and `libgguflib.a` are referenced by `libmlx.a` and are on the link line; QuartzCore, which the wheel's dynamic library links, is needed by no symbol of the static archives; the build needs Xcode's Metal Toolchain, which this machine did not have before 2026-11-14; MLX's row gather is `mlx_take_axis`, not `mlx_take`.

## The name

asima becomes asirl, and the symbols follow the product: the library `libasirl.a`, the header `asirl.h` with the prefix `asirl_` on its entry points (32 today), the Go module path, the Makefile targets and the documentation. The harness's project name in every new record is `asirl`, and the harness maps `asima` onto `asirl` so that the records of 2026-11-10 to 2026-11-14 keep pairing with the new ones in the comparison check (user, "P11:1"). The rename is one act and is not done piecemeal; until it lands, every record is written under `asima`. The layer's name itself was ruled on 2026-11-14 and is not re-asked here.

## Stops when

- **No admitted competitor for a model.** If no comparison configuration passes the closeness test for a model, the criterion cannot be evaluated against a competitor; the work on that model records asirl's own figures and closeness and returns the decision whether it stays in version 1 to the user (the 2026-11-09 clause, with "i:Nein" folded in).
- **A routed model fails its criterion.** If, for a model routed to a foreign backend, asirl's configuration over that backend is slower beyond variation than the fastest admitted competitor in the same session, the port issues different or more work than the comparison runner, or the layer costs what the dispatch was meant to save; the figures and the candidate causes go to the user before the model's routing is fixed. (The antecedent is a measurement this work performs.)
- **No 16 GB evidence for a model.** If no configuration of a model both passes C7 and reads within 12 GiB under the ruled reading, the work on that model stops and the user decides between a looser bar, a higher memory floor for that model, or stating the model as not supported on 16 GB (the 2026-11-09 clause, extended to every backend). (The antecedent is a measurement this work performs.)
- **The archives do not build for macOS 15.** If mlx-c and MLX v0.32.4 do not build with `CMAKE_OSX_DEPLOYMENT_TARGET=15.0`, the shipped build cannot carry the macOS 15 target; the finding goes to the user, who decides between a higher target for version 1 and other versions of the libraries, before any deployment target or tier claim is restated. (The antecedent is a measurement this work performs.)
- **The own nvfp4 kernel matches the reference but misses the bar.** If asirl's 9B configuration meets the block-equality criterion of C5 and its equal share still lies below 0.94873046875, the work on the 9B's routing stops; the figures, the blocks that differ from the reference and the candidate causes go to the user before the routing is fixed. The harness's rung landed exactly on the bar, so a handful of differing roundings can decide the verdict either way. (The antecedent is a measurement this work performs.)
- **8 GB costs something.** Unchanged from 2026-11-09.
- **No usable original.** Unchanged from 2026-11-09.

## Constraints

- The shipped runtime and its C and Go interfaces contain code written in this project, calls into Apple's system libraries, and the statically linked archives of exactly two foreign projects at pinned versions, mlx-c with its MLX and llama.cpp, with licences recorded; nothing else. The compiler, the build tools and the standard library of Rust are tools, not third-party code; the Objective-C host module and the Metal Shading Language kernels are own code. Packages from other parties beyond the two (crates, Go modules, other C libraries, llama.cpp's `common`) are excluded. `CLAUDE.md`'s rule "the shipped runtime takes no third-party package" is reworded to this constraint by the plan revision that follows.
- The restriction covers what ships. The measurement harness and the correctness checks stand outside the runtime and use third-party software, namely the comparison projects, the publishers' reference implementations and the harness's Python environment; the harness's MLX wheel may serve as a development source of `libmlx` and is never a release source.
- The GPU is used for every model on every target machine.
- The runtime's language is Rust (stable, standard library), with one Objective-C module for the Metal host layer and Metal Shading Language for the own GPU routines; the MLX model code is Rust against mlx-c's C header; there is no C++ compilation unit (decision `261109-1644-which-language-…`, option 1, and item 10).
- Model architectures are implemented as fixed code paths configured per model, on each backend; there is no generic graph interpreter and no ONNX support.
- No SME-specific code paths and no use of the Neural Engine in version 1.
- The reference machine is the only machine for development and measurement. The routing is a fact of that machine under the pinned versions; no claim about speed or routing on any other machine may be made from version 1's figures.
- The request sets are frozen; a frozen set is never edited, and a result file is committed as the harness wrote it.
- The memory footprints of the MLX runner measured on 2026-11-13 (21.4 GiB on multilingual-e5-base, 28.1 GiB on bge-m3, 13.8 GiB on bge-m3-zeroshot-v2.0-c, 12.2 GiB on sat-3l-sm, 26.2 GiB on Qwen3-Embedding-0.6B) and of asirl's MLX path on multilingual-e5-base (41.15 GiB without a limit, 12.57 GiB with the cache limit from the budget) are measured facts: without the budget's limits no MLX configuration lies within the 16 GB tier on the reference machine.
- The build target is macOS 15; only macOS 27.2 is tested. The foreign archives are rebuilt for that target before the shipped build.
- ax-k2-1 is read as the source of the model list and the workload shape. Nothing in ax-k2-1 is changed by this work, and its `.secrets` files, `Axibra/route-access.json` and `Axibra/sessions/` are not read.

## Out of Scope

- Swift and Python interfaces; iPhone and iPad (deferred, unchanged).
- qwen3.6:35b, Qwen3.5-397B-A17B, image input, and the cloud models ax-k2-1 uses (unchanged).
- Agreement with the results ax-k2-1 produces today; switching ax-k2-1 over to asirl (unchanged).
- A network endpoint; output constrained to a format such as JSON (unchanged).
- A CPU-only mode, x86, Windows, CUDA, training (unchanged).
- ONNX Runtime as a backend, and loading ONNX files.
- A fourth backend of any kind; adding one is a change to this spec, not to a list.
- Own GPU decoding kernels, own decoder paths and own 4-bit compression for the generative models (plan steps 49 to 52 and the compression half of 54).
- Pre-quantised or pre-converted files of foreign projects as model files of the set (a GGUF file a caller brings for a model outside the set loads over llama.cpp, C5 and C9); the files Ollama runs are comparison configurations, and the 9B's file is in addition the reference the CPU check of C5 compares asirl's nvfp4 tensors with, never a model file.
- Quantising a model at every load on the MLX path; llama.cpp's whole-file quantiser; re-implementing in Rust the formats the libraries' quantise calls produce (mxfp8, affine, Q8_0, Q5_K).
- Dynamic linking of the foreign libraries; a JIT build of the MLX shader library as the shipped form (both were options and were not taken).
- A speed or closeness claim for any model outside the nine encoders and two generative models, and for any machine but the reference machine.
- Minimum speed-up, binary size, licence and embeddability as success measures (unchanged).

## Open for Planner

Technical decisions the implementation-planner makes in the seventh revision of `261109-1644-plan-apple-silicon-inference-runtime-v1.md`, which plans the layer against this spec and rules on Phase F's steps as item 8 directs. None changes what the user gets.

- The seam of the MLX path: per-backend model code above the forward (the experiment's provisional shape, the shape llama.cpp forces for its own path) or an operation-level trait over the own stage order with two implementations; the friction is the own eager recorder against MLX's lazy graph (forecast, finding 3; experiment plan, `## Open Questions`).
- The router's design: how the manifest's routing entry is read, how the override and the 7b rule are implemented, and where the family-to-backend table for models outside the set lives.
- The budget's terms per backend, MLX's memory limit beside the cache limit (unmeasured), the llama.cpp context from the token bound, and how the estimate learns the MLX path's fp16 copies of every parameter and MLX's runtime state (2.31 GiB measured against 1.74 GiB estimated on multilingual-e5-base).
- The own converter's design: the GGUF writer (through `gguf.h` or own), the tensor names and metadata keys of llama.cpp's `qwen3` and the generative architectures, the quantisation formats asirl writes (Q8_0 and Q5_K_M for llama.cpp, with asirl's per-tensor `_M` type choice over `ggml_quantize_chunk`; for the 9B Ollama's mixed recipe, its nvfp4 tensors by the own kernel and its mxfp8 tensors by `mlx_quantize`), the cache directory's layout, the cached MLX file's format and writer, the cache key and its invalidation, how a build is made safe against interruption and against two loads building at once, and whether the MLX path maps or copies the cached file.
- The own nvfp4 kernel: its Metal implementation of ModelOpt's rule (the full search, the fused-pair sharing and the qkv/z recast with ties up), how the fused pairs are recognised per architecture, how the per-tensor streaming of the build keeps within the budget, how the global scale reaches the library's quantised product (discussion `261115-1705-…`, C11), and the CPU check against the reference file with its test oracle.
- The audit's rewrite: where the list of admitted archives lives and how the link line is held to it; the build script's deployment target and the recorded rebuild.
- The shader-library location: the load option's shape, the default's resolution to the caller's executable, and the error's text.
- The harness: the generative closeness verdict; the mapping of `asima` onto `asirl` in the comparison check; the selection rule that keeps the encoder check green across experiment configurations (issue `261114-1631-…`); the compare session with the budget's limits set so that the mode stays `all_loaded`; the full-ladder closeness runs of the three preparatory measurements.
- Which of the remaining four MLX models and the llama.cpp path are measured in which order, and the one compare session over all nine encoders that becomes the record this spec's criterion is read against.
- What becomes of the own Qwen3 decoder path and the own decoding kernels (test code or removal), and the rewording or retirement of the suspended clauses of the parent plan's `## Where this work stops`.
- The rename's mechanics (files, symbols, module path, Makefile targets, documentation) as one change.

## User Decisions Pending

Nothing. Every one of the twelve decisions of the forecast carries a recorded answer above, and none was deferred; the quantisation decision of 2026-11-16 and the bar's equality ruling of 2026-11-15 are recorded too. The revision of 2026-11-16 sets four defaults the user may override in review, listed under C5's `**Decisions made:**`. Two statements are measurements this spec names rather than decisions, and each has a clause in `## Stops when`: whether the foreign archives build for the macOS 15 target, and whether a configuration within the 16 GB budget exists for every routed model.

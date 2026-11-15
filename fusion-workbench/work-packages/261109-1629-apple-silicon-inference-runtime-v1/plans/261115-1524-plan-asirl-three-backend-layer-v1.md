# Implementation Plan: asirl version 1, the three-backend layer

**Date:** 2026-11-15
**Spec:** `261115-1226-spec-asirl-three-backend-layer-v1.md`, approved by the user on 2026-11-15 ("1") and bound on the work item in the spec role. Its `## Open for Planner` lists the ten decisions this plan makes. They are answered in `## Approach`, and three of them are filed as decision records (`## Open Questions`).
**Parent plan:** `261109-1644-plan-apple-silicon-inference-runtime-v1.md`, whose seventh revision of the same date cites this plan. The parent stays the work item's bound plan and keeps its anchors 46 to 58. Its steps 46 to 48 and 53 to 58 are reworded in place for the generation part and the closing. Steps 49 to 52 are marked dropped and stay `open` in its control file, because the codec has no dropped step state. This plan is a record of its own because the codec adds no step anchor to a filed plan (`rules/fusion-workbench-conventions.md` `### Planning files`), and the layer's work does not fit into the thirteen anchors the parent has left without repurposing the numbers the spec cites as dropped ("plan steps 49 to 52 and the compression half of 54"). Progress on this plan's steps moves in its own control file. A step of the parent is written `P<n>` here.
**Decidability:** The load-bearing question is, per model of the set: "is asirl over the backend its routing entry names not slower beyond run-to-run variation than the fastest comparison configuration that passes the closeness bar, and does asirl's own closeness record of that configuration, written through its adapter in the build that is timed, pass?". Both halves are decidable from the records the harness writes. The speed half is the lead test of `bench/harness/stats.py` with its inequality turned around (spec, protocol step 7) over the ten runs of one compare session, against the lowest median among the configurations whose closeness verdict is `pass` (protocol step 8). The closeness half is the C7 verdict of the record, and for generated text the verdict `P54` gives the harness. Three further questions are decidable by a measurement this plan performs, and each has a stop clause: whether mlx-c and MLX v0.32.4 build for the macOS 15 target (step 5); whether each model has a configuration within 12 GiB that passes C7 (steps 8, 16 and `P55`); and which backend a generative model routes to (step 19, from the full-ladder closeness records and the screenings after the verdict). One question is not decidable from the inputs a static library has. The spec asks that the runtime "reads the backend from [the manifest] and from nowhere else", and a caller's program never sees `bench/models.toml`. The mechanism is changed rather than approximated: the router reads a table generated from the manifest, compiled into the library and held equal to the manifest by a check (decision `261115-1524-what-key-does-the-router-read-…`). Whether a model outside the set "can" be loaded by a path (7b) is decided by a predicate over its `config.json` before any load, never by trying a backend and falling back.

## Directive

Build the layer the approved spec describes, beginning from the experiment's tree. The layer comprises the own Metal path for three encoders, MLX through mlx-c with own model code in Rust for five encoders, llama.cpp as a linked library for Qwen3-Embedding-0.6B, and the two generative models routed by their comparison. One router reads a routing table generated from the manifest, and one budget sets each backend's limits. The foreign archives are pinned and statically linked, held by a rewritten audit and built for macOS 15. The product is renamed to asirl in one change. One compare session over all nine encoders becomes the record the spec's criterion is read against. The generation part's own code (tokenizer, templates, loop, interface, measurement) stays in the parent's anchors. This plan holds everything the layer adds around them.

## Current State

Read in the tree at HEAD `f284b7e` on 2026-11-15 and in the records cited. Where this section and a file differ, the file governs.

- **The experiment's MLX path is the layer's starting point.** `runtime/src/mlx/ffi.rs` (349 lines, 55 declarations held against the 680 of the mlx-c headers by `runtime/tests/mlx_layout.rs`), `runtime/src/mlx/mod.rs` (743 lines: owned `Array` and `Stream`, the error handler that turns an MLX error into `Code::Gpu`, one thread-unsafe stream per model), `runtime/src/mlx/encoder_bert_mlx.rs` (940 lines: the XLM-RoBERTa forward in fp16, the per-sequence mask form by default and the block-diagonal one selectable, pooling in fp32, the cache limit from `ASIMA_MLX_CACHE_LIMIT`), `runtime/tests/mlx_{layout,selftest,threads}.rs`. Everything sits behind the cargo feature `mlx-experiment`. `runtime/build.rs` links `mlxc`, `mlx`, `jaccl`, `gguflib`, Accelerate and `c++` under the feature. `go/asima/link_mlx.go` carries the same line under the Go tag `asima_mlx`. `Model::load` takes the variant `ModelPath::EncoderBertMlx` for `model_type` `bert` and `xlm-roberta` without a head when `ASIMA_BACKEND=mlx` or the `LoadOptions` field says so (`runtime/src/model/mod.rs`, lines 103 to 131 and 683 to 752). `bench/harness/adapters/asima.py` names the candidates `mlx-f16` and `mlx-f16-cache` under the variable. `bench/harness/memory.py` asks the adapter `wraps_weight_files(configuration)` and records a zero file term for the MLX configurations. `bench/tools/build_mlxc.sh` built mlx-c `v0.8.0` (`a26f2d58…`) with MLX `v0.32.4` (`36969c09…`) into `bench/vendor/mlx-c/build/`, with `MLX_METAL_PATH` compiled in and no deployment target, so the archives carry `minos 27.2` (discussion `261115-1058-…`, C13, C18). The build record is `bench/results/mlxc-build/20261114T140400Z.json`.
- **The figures the layer starts from** (experiment report `261114-1749-…`): multilingual-e5-base over MLX 4.192 s (0.680) against the MLX runner's 4.493 (0.675) in one session in `load_per_round` mode, neither leading; C7 at a minimum cosine of 0.9999603. Memory: 41.15 GiB without a limit, 12.57 GiB with a cache limit of 10.26 GiB, 2.31 GiB of non-cache memory against an estimate of 1.74 GiB, at a cost of 4.2 percent on a screening median. `mlx_set_memory_limit` is unmeasured. Qwen3-Embedding-0.6B: llama.cpp ahead of MLX in two sessions, inside MLX's spread both times. llama.cpp's runner footprint is 3.8 GiB at `n_ctx` 32 768.
- **llama.cpp** is built at `cd959bae` under `bench/vendor/llama.cpp` by `bench/tools/build_llamacpp.sh`, static, Metal with the embedded shader source, no deployment target. It provides the comparison runner `bench/llamacpp/` and the GGUF files the Python converter wrote under `bench/vendor/gguf/`. The runner names the in-process API: `llama_model_load_from_file`, `llama_init_from_model`, `llama_batch_init`, `llama_decode`, `llama_get_embeddings_seq`, `llama_memory_clear` (forecast, finding 2).
- **The router does not exist.** The backend is chosen by `model_type` and the experiment switch. `bench/models.toml` carries no routing entry, and `bench/harness/manifest.py` refuses a key it does not name.
- **The audit** (`runtime/audit_own_code.py`, 223 lines) holds the dependency tree to the workspace and the link line to the SDK and `target/`. It fails the experiment build by construction. `CLAUDE.md` carries the experiment exception in its first rule, and it still says "the implementation language of the runtime is an open decision", which has been stale since the ruling of 2026-11-12.
- **The harness** holds the comparison check's pairing of a result with the closeness record in force (`7b0839e`), but it pairs the newest selection record, which is issue `261114-1631-…`. The generative closeness kind has no verdict (`bench/harness/closeness.py`, `KINDS_WITH_VERDICT = ENCODER_KINDS`), so `make configurations PART=generation` measures closeness only and selects every remaining rung without a screening (discussion `261114-2125-…`, C3, C8). A `CANDIDATE=`-restricted run narrows the next timed session silently (C11, C12).
- **The own generative pieces that exist**: `runtime/src/model/decoder_qwen3.rs` (809 lines, the Qwen3 embedder over the own routines), `runtime/gpu/kernels/qlinear.metal` with `runtime/src/gpu/routines/qlinear.rs` and `runtime/tests/kernel_qlinear.rs` (the affine-compressed product of step 24, used by no model path), and `tools/kernel-bench/src/generation.rs` (the decoding bounds of step 24). The generative models load to `Code::Unsupported`. Their tokenizer split patterns are load errors naming `P46`.
- **Two issues are open**: `261114-1631-…` (taken by step 2) and `261112-2147-…` (the kernel-bench JSON reader, taken by `P58`).

## Approach

### The ten decisions of `## Open for Planner`

1. **The seam of the MLX path: per-backend model code at the forward**, the shape the experiment built and measured, behind the closed enum `ModelPath`. The seam is "a packed batch of ids and extents in, pooled rows, token scores or pair scores out", and llama.cpp forces the same seam. An operation-level trait would make one backend speak the other's memory model, and it would still need this seam for llama.cpp. Filed as decision `261115-1524-where-does-the-mlx-paths-seam-lie-…`. The exhaustive `match` over `ModelPath` makes the case split complete by construction (`rules/critical-stance.md` §4).
2. **The router: one family table generated from the manifest.** A family is `config.json`'s `model_type`. Each family has a preference order: first the backend its measured members route to, then the other backends with model code for it. A capability predicate per backend decides over the parsed configuration whether that backend can load the model (head kind, activation, position scheme, file form), before any load. The caller's override wins where set and is refused where the named backend's predicate refuses. A load that fails names its backend and the reason (7:1). The table lives in `runtime/routing.json`, written by `bench/harness/routing.py` from the manifest's `[models.routing]` entries, embedded with `include_str!` and parsed by `runtime/src/json.rs`, and held equal to the manifest by `make routing-check`. The family-to-backend table for models outside the set is the same file, so there is no second mechanism. A caller-brought GGUF file (a path ending in `.gguf` rather than a directory) is the one input with no `config.json`. It goes to llama.cpp alone, because llama.cpp is the only backend that reads that form. Filed as decision `261115-1524-what-key-does-the-router-read-…`.
3. **The budget's terms per backend.** `Need` gains a backend dimension. The own path keeps its four terms. On the MLX path the weight-file term is zero (the weights are copied), the copy term counts every floating-point parameter at 2 bytes (554 906 112 bytes on multilingual-e5-base, not the 169 869 312 of the product weights alone), and a runtime-state constant is measured once on the reference machine. On the llama.cpp path the term is the GGUF's size (mapped and wrapped, so the file term applies), plus the key-value cache of `n_ctx` tokens, plus the compute buffer llama.cpp reports after `llama_init_from_model`. The limits follow from one rule. `mlx_set_memory_limit` is the budget's available amount (the machine's figure lowered by the caller's `memory_limit`). `mlx_set_cache_limit` is set by a rule over the model's own activation term, chosen in step 8 by measurement as the smallest multiple whose screening median stays inside the no-limit configuration's spread, so that the footprint follows the model and not the machine. llama.cpp's `n_ctx = n_batch` is `R = max(T, L)`, the rows of the largest batch the pipeline can pack (T the token bound 8 192, L the load's maximum length), not the model's 32 768 where L is smaller. Because the limits are model-relative, the timed configuration and the 16 GB evidence are one configuration wherever its reading lies within 12 GiB, and the two are named apart only where it does not (6b).
4. **The own converter: an own GGUF writer in Rust**, streaming from the mapped safetensors through the bf16-to-f16 cast without holding the model in memory. It does not write through `gguf.h`, whose writer needs every tensor resident in a ggml context. The writer is tested against `gguf.h`'s reader and byte for byte against the GGUF the Python converter wrote at `cd959bae` (`bench/vendor/gguf/Qwen3-Embedding-0.6B-f16.gguf`): the same metadata keys and values, the same tensor names, shapes and types, and the same tensor bytes. The `qwen3` names and keys are read from `convert_hf_to_gguf.py` and `gguf-py/gguf/constants.py` at the pinned commit. Cache layout: `<cache_dir>/<model name>-<weights>-<source sha256 prefix>.gguf`, with the full source hash and the converter version in GGUF metadata keys under an `asirl.` prefix. A load hashes the source file with the runtime's own SHA-256 and rewrites the file when the hash differs (C5.2). Quantisation for the generative models follows decision `261115-1524-does-asirls-own-quantisation-…` (proposal: the admitted libraries' quantise routines under asirl's own recipe).
5. **The audit's rewrite.** One file lists what may be linked: `runtime/foreign-libraries.json` (build configuration, so code-implementer's), naming per project the version, tag and commit, the licence and its copied text under `LICENSES/`, and the archives, plus the system frameworks and libraries the archives need. The audit reads it and fails on any linked archive or library outside it. The build scripts read their pins from it and refuse a checkout at another commit. `bench/tools/build_mlxc.sh` gains `-DCMAKE_OSX_DEPLOYMENT_TARGET=15.0`, drops the compiled-in `MLX_METAL_PATH`, and writes the deployment target and `otool -l`'s `minos` per archive into the build record.
6. **The shader-library location.** The load option `shader_library` is the path of `mlx.metallib`. Unset, it resolves to `mlx.metallib` beside `std::env::current_exe()`. Before the first MLX operation of the process, asirl checks that the file exists and is readable, then calls `mlx_metal_set_metallib_path` once. A missing file is `Code::Missing` naming the backend `mlx`, the path tried and the option that sets it, before any GPU operation. A later load that names a different file from the one in force is `Code::Argument` naming both, because MLX takes the path once per process. The rebuilt archives carry no compiled-in path, so no lookup can succeed by accident on the reference machine.
7. **The harness.** The generative closeness verdict is the reworded `P54`. The name mapping is one alias table, `PROJECT_ALIASES = {"asima": "asirl"}` in `bench/harness/records.py`, applied wherever a reader joins on the project name (step 3). The selection rule is the closeness rule of `7b0839e` applied to selection records: the selection in force for a result is the newest one not later than its session (step 2, issue `261114-1631-…`, option 1). The session mode under the budget's limits is measured and reported as the protocol says, and the plan does not promise it (`## Risks & Mitigations`). The preparatory measurements are full-ladder runs before the verdict (step 1).
8. **Order of measurement.** The remaining MLX models are brought up together over the heads (step 9) and measured with Qwen3 over llama.cpp in one records step (step 16), after the router is wired, so that every record belongs to the build that is timed. Then one session over all nine encoders, `make compare PART=encoders`, writes the new session of record under `bench/results/compare-encoders/` (step 17).
9. **The own Qwen3 decoder path and the own decoding kernels are removed**, not kept as test code (step 15). They serve no shipped path once Qwen3 routes to llama.cpp (spec C9), the closeness of the llama.cpp path is proven by the harness's record against the reference rather than against the own path, and test code nothing ships against has no reader. The records they produced stay as machine output. The GTE path keeps its rotary and gated kernels.
10. **The rename** is one commit over files, symbols, the Go module path, the Makefile targets, the environment variables, the documentation and `CLAUDE.md`, with the harness's alias table in the same commit (step 3). It comes before any new layer code, so nothing written after it carries the old name.

### Configuration names

asirl's configuration name in every new record is `<backend>-<weights>`: `own-f16`, `mlx-f16`, `llamacpp-f16` for the encoders; for a generative model, the scheme it is timed in, for example `mlx-nvfp4` or `llamacpp-q8_0`, and its 16 GB evidence where that differs. The manifest's routing entry carries `backend` and `weights`, and the adapter's candidate is that configuration, so the record names the backend it measured. The records of 2026-11-10 to 2026-11-14 keep their names (`default`, `mlx-f16`, `mlx-f16-cache`) as machine output. They pair with each other through the alias table.

### Shape and order

```mermaid
flowchart TB
  subgraph Interface["Interface: C and Go"]
    Opt["asirl_load_options: memory_limit, backend, weights, shader_library, cache_dir"]
  end
  subgraph Shared["Shared layer, own code"]
    Tok["Tokenizers and templates"]
    Read["Readers: safetensors, PyTorch archive, config"]
    Route["Router: routing.json (generated from bench/models.toml), capability predicates, override"]
    Budget["Budget: Need per backend; sets MLX limits and n_ctx"]
    Pipe["Pipelines: pack, unsort, generation loop"]
  end
  subgraph Paths["ModelPath, one closed enum"]
    Own["Own: encoder_bert, encoder_gte over Metal routines"]
    Mlx["MLX: encoder_bert_mlx with heads; generative model code"]
    LL["llama.cpp: converter to a cached GGUF; embedder and decoder over llama.h"]
  end
  Opt -->|load| Route
  Read -->|config| Route
  Route -->|backend chosen| Budget
  Budget -->|admits, limits| Own
  Budget -->|admits, limits| Mlx
  Budget -->|admits, n_ctx| LL
  Tok -->|token ids| Pipe
  Pipe -->|packed batch or decode step| Own
  Pipe -->|packed batch or decode step| Mlx
  Pipe -->|packed batch or decode step| LL
```

The router is the one branch point. The three paths share one seam with the pipeline and meet nothing else. The graph has no cycle.

The order of the steps of both plans, with the parent's anchors as `P<n>`. Each edge is a dependency a step's `Dependencies:` line declares.

```mermaid
flowchart TD
  L1["1 preparatory generative rungs"] --> P54["P54 generative verdict"]
  P54 --> L19["19 generative routing report"]
  L1 --> L2["2 selection rule in force"]
  L2 --> L3["3 rename to asirl"]
  L3 --> L4["4 admitted list, audit, CLAUDE.md rule"]
  L4 --> L5["5 mlx-c for macOS 15"]
  L4 --> L6["6 llama.cpp library for macOS 15"]
  L5 --> L7["7 MLX path shipped, load options"]
  L7 --> L8["8 budget for MLX, limits"]
  L7 --> L9["9 heads over MLX, four models"]
  L3 --> L10["10 SHA-256, GGUF writer, qwen3 converter"]
  L6 --> L11["11 llama.cpp embedder path"]
  L8 --> L11
  L10 --> L11
  L7 --> L12["12 router code"]
  L12 --> L13["13 routing entries, nine encoders"]
  L9 --> L14["14 router wired"]
  L11 --> L14
  L13 --> L14
  L14 --> L15["15 own Qwen3 path and decoding kernels removed"]
  L15 --> L16["16 closeness and memory records, nine encoders"]
  L8 --> L16
  L16 --> L17["17 compare session, nine encoders"]
  L2 --> L17
  L17 --> L18["18 report, encoder part"]
  L19 --> L20["20 generative routing entries"]
  L13 --> L20
  L20 --> L21["21 generative models over MLX"]
  L20 --> L22["22 generative models over llama.cpp"]
  P46["P46 BPE"] --> L21
  P46 --> L22
  L8 --> L21
  L11 --> L22
  L14 --> L21
  L14 --> L22
  P47["P47 templates 1"] --> P48["P48 templates 2"]
  P48 --> P53["P53 loop and interface"]
  L21 --> P53
  L22 --> P53
  P53 --> P55["P55 memory, 16 GB evidence"]
  P55 --> P56["P56 generation comparison"]
  P56 --> P57["P57 report, third gate"]
  L18 --> L23["23 routing entries name the sessions of record"]
  P56 --> L23
  P57 --> P58["P58 documentation and closing audit"]
  L23 --> P58
  L18 --> P58
```

Read as a critic would: the graph is a DAG. Its widest fan-out is step 7 (four successors: budget, heads, router, and through the budget the llama.cpp path), which is the MLX path becoming shipped, and every later step builds on it. The parent's generative chain `P53` to `P58` enters only through steps 21 and 22 and leaves only into `P58`. Edges not drawn because they are implied (step 3 before everything after it) are declared in the steps.

## Implementation Steps

Every step follows the parent's step shape. Every timed run (a screening, a compare session, a memory run) starts behind the machine check on an otherwise idle machine on mains power with the bars the record carries (load average 3.0, GPU 5 percent). A command is one line. Steps 1 and 2 are written under the old names and run before the rename; every step from 3 on uses `asirl`.

1. **The three preparatory generative rungs, measured by full-ladder closeness runs before the verdict**
    - Executor: code-implementer
    - Approval: none. No package is installed and nothing is fetched: the rungs are quantised by the harness's MLX in `bench/.venv` and by `llama-quantize` of the existing build, from the published weights and the existing bf16 GGUF. The step checks free disk space before each rung and stops below 30 GiB free, as steps 15 and 17 of the parent did.
    - Source: spec C3, "Three measurements stand in front of Phase F's planning"; discussion `261114-2125-…`, C2, C3, C8, C9, C11, C12; work item, the user's "Punkt 8: op 1"
    - Files: `bench/mlx/gen.py`, `bench/harness/adapters/mlx_gen.py`, `bench/harness/adapters/llamacpp.py`, `bench/harness/tests/test_configurations.py` (or the adapters' test files), `bench/results/closeness/qwen3.5-9b/`, `bench/results/closeness/ministral-3-14b/`, `bench/results/selection/` (generated)
    - Changes: Three rungs are added to the adapters' ladders, so that the next `make configurations` measures them with the others. (a) **9B, nvfp4 uniform**: every linear layer through MLX 0.32.4's `nvfp4` mode with its global scale. (b) **9B, Ollama's mixed recipe** (C2): nvfp4 on most linear layers, mxfp8 on the head, the embeddings and the full-attention projections, the rest bf16, as a per-layer `quant_predicate` returning a parameter dict. The per-tensor global scale is computed at quantisation time, passed to the op and written beside the arrays, which is the code C2 says the predicate alone does not cover. The loading side is `ScaledQuantizedLinear` (`bench/mlx/gen.py`). (c) **14B, Q5_K_M**, quantised by `llama-quantize` from the existing bf16 GGUF. Then, before `P54` turns the screening on, `make configurations PROJECT=mlx MODEL=qwen3.5-9b` and `make configurations PROJECT=llamacpp MODEL=ministral-3-14b` run the full ladders. Neither run uses `CANDIDATE=`, whose selection record would narrow the next timed session silently (C11). Cost per the records: 38 to 54 s per 9B rung, about four minutes per 14B rung. The step states per rung the equal share against the bar (0.94873046875 for the 9B, 0.943603515625 for the 14B), the share outside the reference's tie positions, the file size, and whether it passes, and decides nothing.
    - Verification: `make bench-selftest && make configurations PROJECT=mlx MODEL=qwen3.5-9b && make configurations PROJECT=llamacpp MODEL=ministral-3-14b && python3 -B -m bench.harness.closeness --check bench/results/closeness/qwen3.5-9b && python3 -B -m bench.harness.closeness --check bench/results/closeness/ministral-3-14b` (the newest selection record of each lists every rung of the ladder, the three new ones among them, with `screening` null)
    - Dependencies: none inside this plan; must be done before `P54`

2. **The selection in force: the comparison check pairs a result with the newest selection record not later than its session**
    - Executor: code-implementer
    - Approval: none
    - Source: issue `261114-1631-the-encoders-check-takes-the-newest-selection-record-so-an-experiment-configuration-selected-by-an-interim-run-turns-it-red.md` (option 1); spec C9.5 ("the selection in force for a part is the one its session names"); `7b0839e` (the same rule for closeness records)
    - Files: `bench/harness/baseline_check.py`, `bench/harness/tests/test_baseline_check.py`, the issue's narrative (its `Resolved:` line)
    - Changes: `_read_selection` takes, for each result record, the newest selection record of its model and project whose session id is not later than the result's session id, with the in-force rule `7b0839e` gave the closeness records. One rule now covers both kinds, and old and new records alike, with no new field in any record. The two tests that pin "a newer selection turns an older comparison red" are rewritten to the ruled property, and a test is added for the issue's case: an interim selection naming a configuration no session under the part's directory has timed leaves the part's check green. A selection newer than every session of the part is reported as a line the check prints and does not fail on. The executor appends the `Resolved:` line to the issue.
    - Verification: `make bench-selftest && make compare-check PART=encoders` (45 of 45 with the experiment's selection records in place and no record moved or deleted, the issue's acceptance)
    - Dependencies: 1 (sequencing only: both edit the harness's tests)

3. **The rename to asirl, as one change, with the harness's alias table**
    - Executor: code-implementer
    - Approval: **yes.** The rename rewrites the library name, the header, every exported symbol, the Go module path, Makefile targets and environment variables, and `CLAUDE.md`. It is one commit and is not done piecemeal (spec `## The name`).
    - Source: spec `## The name`, item 11 ("P11:1"), C6
    - Files: `runtime/Cargo.toml` (package and library `asirl`), `Cargo.lock`, `runtime/include/asima.h` → `runtime/include/asirl.h`, `runtime/src/**` (the `asima_` prefix of every C entry point and `ASIMA_*` constant, 32 entry points), `runtime/build.rs`, `runtime/audit_own_code.py`, `runtime/tests/**`, `go/asima/` → `go/asirl/` (module `asirl.local/go/asirl`), `bench/asima-go/` → `bench/asirl-go/` (module `asirl.local/bench/asirl-go`), `examples/**`, `tools/kernel-bench/**` (its dependency on the crate), `bench/harness/adapters/asima.py` → `bench/harness/adapters/asirl.py`, `bench/harness/records.py` (the alias table), `bench/harness/{protocol,compare,baseline_check,configurations,closeness,memory}.py` and their tests, `Makefile`, `README.md`, `bench/README.md`, `docs/*.md`, `CLAUDE.md`
    - CLAUDE.md: the file's opening paragraph names the product ("asima is an inference runtime …"), and its `## Validating a change` names `make asima-go` nowhere but its rules name `ASIMA_*` nowhere either; every session reads the product's name there first, and a name the tree no longer carries sends a session searching for `asima.h`, `libasima.a` and `go/asima`. The step renames the product in that paragraph and in any command the file names, and changes nothing else in the file.
    - Changes: Every occurrence of the product's name in code, build files and documentation becomes `asirl`. That covers the crate and `libasirl.a`, `asirl.h` with `asirl_` and `ASIRL_`, the Go package `asirl`, the runner `build/asirl-go/asirl-runner`, the Makefile target `asirl-go`, `PROJECT=asirl`, and the environment variables `ASIRL_PATH`, `ASIRL_MODELS`, `ASIRL_MODEL`, `ASIRL_BACKEND`, `ASIRL_MLX_CACHE_LIMIT`, `ASIRL_MLX_MASK_FORM`, `ASIRL_MLXC_DIR` and `ASIRL_BENCH_LOAD_MAX`. The Go tag becomes `asirl_mlx`. Not renamed: the repository directory, the work item and every record under `bench/results/` and `bench/reference/`, which are machine output and are never edited. `bench/harness/records.py` gains `PROJECT_ALIASES = {"asima": "asirl"}` and one function that every reader joining on a project name calls (the comparison check, the selection and closeness pairing, the memory check). A record written under `asima` therefore pairs with one written under `asirl`, and every new record names `asirl`. The adapter's project name is `asirl`. The tests gain one case per reader: an `asima` closeness record pairing with an `asirl` result. `grep -rIl 'asima' --exclude-dir=fusion-workbench --exclude-dir=bench/results --exclude-dir=bench/reference --exclude-dir=models --exclude-dir=target --exclude-dir=build .` lists afterwards only the alias table, the files that cite record paths, and the module headers that state the old name as history. The step's report lists them.
    - Verification: `make build && make test && make lint && make audit-own-code && make examples && make test-go && make bench-selftest && make compare-check PART=encoders && test -f target/release/libasirl.a && ! test -e runtime/include/asima.h` (the existing comparison under `compare-encoders/`, written under `asima`, still checks green through the alias table)
    - Dependencies: 2

4. **The list of admitted foreign archives, the audit's rewrite, the licences, and `CLAUDE.md`'s rule reworded**
    - Executor: code-implementer
    - Approval: **yes**, for the `CLAUDE.md` edit, which replaces a rule binding every edit
    - Source: spec C10, `## Constraints` (first bullet: "`CLAUDE.md`'s rule … is reworded to this constraint by the plan revision that follows"), item 2 ("2:1"), 2c; experiment report, finding 6; decision `261109-1644-which-language-is-the-runtime-written-in-now-that-third-party-packages-are-excluded.md`
    - Files: `runtime/foreign-libraries.json` (new), `LICENSES/mlx.txt`, `LICENSES/mlx-c.txt`, `LICENSES/llama.cpp.txt` (copied from the pinned checkouts), `runtime/audit_own_code.py`, `runtime/tests/` or `bench/harness/tests/` (the audit's own test, wherever it lives today), `Makefile` (the audit's `##` line), `CLAUDE.md`
    - CLAUDE.md: the first rule under `## Rules that bind every edit` is the own-code rule every session applies before it adds a dependency or a link line. As written it forbids what the spec now requires, linking mlx-c with MLX and llama.cpp into the shipped runtime, and it calls the language an open decision, which has been false since 2026-11-12. A session that obeys the stale rule refuses or undoes the layer, and one that ignores it ignores the list too. The step replaces that bullet with two sentences and changes nothing else. First: the shipped runtime contains code written in this project, Apple's system libraries and frameworks, and the static archives of exactly the two foreign projects `runtime/foreign-libraries.json` lists at their pinned versions, with licences under `LICENSES/`, and nothing else; `make audit-own-code` holds the link line to that list, a change to the list is a change to the spec, and other third-party software runs only inside `bench/.venv/`, `bench/.uv-cache/` and `bench/vendor/`. Second: the runtime is Rust on the stable toolchain with the standard library, one Objective-C module and Metal Shading Language, and the code over mlx-c and llama.cpp is Rust against their C headers with no C++ compilation unit. The experiment sentence goes with the bullet, because step 7 retires the feature it names.
    - Changes: `runtime/foreign-libraries.json` names `mlx-c` (`v0.8.0`, `a26f2d584a14ec619ae8db9a09be03becd47598a`, MIT, archive `libmlxc.a`) with `mlx` (`v0.32.4`, `36969c094354086e15d2a327a9c50feb20b9cf11`, MIT, archives `libmlx.a`, `libjaccl.a`, `libgguflib.a`), and `llama.cpp` (`0.9.0`, `cd959bae99ff4bed22bef2604f45241c09bbb8c8`, MIT, archives `libllama.a`, `libggml.a`, `libggml-base.a`, `libggml-cpu.a`, `libggml-blas.a`, `libggml-metal.a`). It also names the system frameworks and libraries those archives need (Metal, Foundation, Accelerate, `c++`, `c++abi`, `objc`, `System`), and for each project the build script that builds it and the build-record directory. The licence texts are copied from the checkouts at the pinned commits, with the commit in the file's first line. The audit keeps its first check (no external Cargo package) and rewrites its second: every `-l`, `-framework` and archive on the link line is a system library or framework of the SDK, an archive the workspace wrote under `target/`, or an archive the list names, found under the list's build directory for that project. The audit fails naming any other. It runs on the default build, which from step 7 on links mlx-c and from step 11 on llama.cpp. Until then it passes as before, because the default build links neither. Its test gains a fake link line with an unlisted archive (fails), a listed one (passes) and a listed one at another directory (fails).
    - Verification: `make build && make audit-own-code && make bench-selftest && make test && python3 -B -c "import json;d=json.load(open('runtime/foreign-libraries.json'));print(sorted(p['name'] for p in d['projects']))" && grep -q 'foreign-libraries.json' CLAUDE.md && ! grep -q 'open decision' CLAUDE.md` (the audit's own test command is named in the step's report if it is not under `make bench-selftest` or `make test`)
    - Dependencies: 3

5. **mlx-c and MLX rebuilt for macOS 15 without a compiled-in shader path, and recorded**
    - Executor: code-implementer
    - Approval: **yes.** A third-party build is re-run, and it fetches MLX and its dependencies again through CMake's `FetchContent`, as the experiment plan's step 1 did with the user's approval.
    - Source: spec C8 (`## Decisions made`, the precondition), C10.3, `## Stops when` ("The archives do not build for macOS 15"); discussion `261115-1058-…`, C11 to C13, C18
    - Files: `bench/tools/build_mlxc.sh`, `bench/results/mlxc-build/<session id>.json` (generated)
    - Changes: The script reads its pins from `runtime/foreign-libraries.json` and refuses another commit. It configures the release build with `-DCMAKE_OSX_DEPLOYMENT_TARGET=15.0` and without `MLX_METAL_PATH`, so `libmlx.a` carries no compiled-in path and the shader library is found only where asirl names it (decision 6 of `## Approach`). The JIT build is not repeated: it was built for its sizes, the spec did not take it, and its record stands. The build record gains the deployment target passed, `otool -l`'s `minos` for every member of each archive, and the metallib's size. The script refuses to write a record whose archives carry a `minos` other than 15.0. If the build fails at the target, the step stops, writes a record with the failure, and returns to the user under the stop clause. Nothing else in this plan that links mlx-c starts until the user decides between a higher target and other versions.
    - Verification: `make mlxc && python3 -B -c "import json,glob;r=json.load(open(sorted(glob.glob('bench/results/mlxc-build/*.json'))[-1]));assert r['deployment_target']=='15.0' and all(m=='15.0' for a in r['archives'] for m in a['minos']) and not r.get('metal_path');print(r['metallib']['bytes'])"` (field names as the script writes them, stated in the step's report)
    - Dependencies: 4

6. **llama.cpp's library build for macOS 15, beside the comparison build, and recorded**
    - Executor: code-implementer
    - Approval: **yes.** A third-party build in a second tree of the existing checkout. No new fetch: the checkout at `cd959bae` is on disk.
    - Source: spec C10.1 to C10.3, 2c (`common` off the list); forecast, finding 2 (`#### llama.cpp`)
    - Files: `bench/tools/build_llamacpp.sh`, `Makefile` (the `llamacpp` target's `##` line), `bench/results/llamacpp-build/<session id>.json` (generated)
    - Changes: The script reads its pin from `runtime/foreign-libraries.json` and gains a second build tree, `bench/vendor/llama.cpp/build-lib/`, installed to `install-lib/`. It is configured with the existing static, Metal and embedded-library flags, `-DCMAKE_OSX_DEPLOYMENT_TARGET=15.0`, `-DLLAMA_BUILD_COMMON=OFF` and no tools, so `libllama-common` is never built there. The comparison build that the runner and the converter use is left as it is, so the comparison project's figures keep their build. The step writes a build record in the shape of the mlx-c one: the commit, the archives with sizes and `minos`, the configure flags, the compiler and SDK. The headers `llama.h`, `ggml.h` and `gguf.h` are read from `install-lib/include/`.
    - Verification: `make llamacpp && ls bench/vendor/llama.cpp/install-lib/lib/libllama.a && python3 -B -c "import json,glob;r=json.load(open(sorted(glob.glob('bench/results/llamacpp-build/*.json'))[-1]));assert r['deployment_target']=='15.0' and all(m=='15.0' for a in r['archives'] for m in a['minos']);print([a['name'] for a in r['archives']])"`
    - Dependencies: 4

7. **The MLX path in the shipped build; the load options gain a backend override and the shader-library location**
    - Executor: code-implementer
    - Approval: none. The link line this step adds is the one the spec admits and step 4's audit holds.
    - Source: spec C6 (description, criteria 2 to 4), C10.4 to C10.6, 2a, 3a, 7; decision 6 of `## Approach`
    - Files: `runtime/Cargo.toml` (the feature removed), `runtime/build.rs`, `runtime/src/lib.rs`, `runtime/src/mlx/*.rs` (every `cfg(feature)` removed; the shader-library resolution), `runtime/src/model/mod.rs` (`LoadOptions`, `Backend`), `runtime/src/capi/mod.rs`, `runtime/include/asirl.h`, `go/asirl/asirl.go`, `go/asirl/link_mlx.go` (folded into the package's one cgo line and removed), `runtime/tests/capi_layout.rs`, `runtime/tests/mlx_*.rs`, `bench/asirl-go/main.go`, `bench/harness/adapters/asirl.py`, `Makefile` (`FEATURES` and the Go tag removed; `ASIRL_LINK_LIBS` carries the archives; the metallib placed beside every binary the Makefile builds and runs, by a symbolic link), `docs/interface.md`
    - Changes: The feature `mlx-experiment` and the Go tag `asirl_mlx` are retired. `build.rs` links the archives step 5 built from the directory `runtime/foreign-libraries.json` names, and fails at build time naming `make mlxc` when they are missing. `asirl_load_options` gains `int32_t backend` (`ASIRL_BACKEND_ROUTED` 0, `OWN` 1, `MLX` 2, `LLAMACPP` 3) and `const char *shader_library`, both mirrored in Go. Until step 14 wires the router, `ROUTED` keeps today's choice: the own path, unless `ASIRL_BACKEND` names another. An override naming a backend without model code for the configuration is `Code::Unsupported` naming the backend and the architecture (C6.3). The shader library is resolved and checked as decision 6 states, once per process, before the first MLX operation. The tests and the harness runner set it from `bench/vendor/mlx-c/build/mlx.metallib` through the option or the symbolic link `make` places beside each binary. `docs/interface.md` documents the two fields, the default, the errors and the macOS 15 target, and that `mlx.metallib` ships beside the caller's executable. The layout test holds the new fields, and a test loads with a `shader_library` that does not exist and gets the error before any GPU operation.
    - Verification: `make build && make test && make lint && make audit-own-code && make examples && make test-go && make bench-selftest && ASIRL_BACKEND=mlx make closeness MODEL=multilingual-e5-base` (the audit passes with mlx-c on the default build's link line; the MLX path passes C7 without any feature)
    - Dependencies: 5, 4

8. **The budget's term for the MLX path, MLX's memory limit, and the cache-limit rule chosen by measurement**
    - Executor: code-implementer
    - Approval: none; the memory runs and screenings are timed runs behind the machine check
    - Source: spec C8, item 6 ("6:1"), 6b; experiment report, finding 5 and its `## Open Questions` (the memory limit, the 2.31 GiB); decision 3 of `## Approach`
    - Files: `runtime/src/weights/budget.rs`, `runtime/src/mlx/encoder_bert_mlx.rs`, `runtime/src/mlx/mod.rs`, `runtime/src/model/mod.rs`, `bench/harness/memory.py`, `bench/harness/adapters/asirl.py`, `bench/harness/tests/test_memory.py`, `bench/results/memory/multilingual-e5-base/` and `bench/results/selection/multilingual-e5-base/` (generated)
    - Changes: `Need` gains the backend. For MLX the terms are: weights 0; copies, every floating-point parameter at 2 bytes; tables as the own path; activations of the largest batch at 2 bytes; and an MLX runtime constant. The constant is measured here as the non-cache footprint under a tight cache limit minus the other terms on multilingual-e5-base, and rounded up. `memory.py`'s transcription of the formula follows. At load the MLX path calls `mlx_set_memory_limit` with the budget's available amount and `mlx_set_cache_limit` with the rule below, both before the first array, and reports both to the runner's `info`. **The rule, by measurement**: candidates `mlx-f16` with the cache limit at 1, 2 and 4 times the model's MLX activation term and with no cache limit (the memory limit set in every one), each screened over three runs and given a memory record. The rule taken is the smallest multiple whose screening median lies inside the no-limit candidate's runs. If none does, the rule is the one with the lowest median among those within 12 GiB, and the step reports the cost. The `ASIRL_MLX_CACHE_LIMIT` switch of the experiment is retired. The rule is fixed in `budget.rs` with the date and the figures. The record states the estimate beside the reading, and an estimate below the reading is a defect fixed in this step, as step 43 ruled.
    - Verification: `make bench-selftest && make test && ASIRL_BACKEND=mlx make mem MODEL=multilingual-e5-base && python3 -B -m bench.harness.memory --check bench/results/memory/multilingual-e5-base && ASIRL_BACKEND=mlx make configurations PROJECT=asirl MODEL=multilingual-e5-base` (the newest MLX memory record of the rule taken lies within 12 GiB, or the step reports it does not and the stop clause on 16 GB evidence applies; its estimate is at or above its reading)
    - Dependencies: 7

9. **The heads over MLX, and the four remaining MLX models brought up**
    - Executor: code-implementer
    - Approval: none
    - Source: spec C2, model set (bge-m3, sat-3l-sm, xlm-roberta-base-mapa_coarse-ner, bge-m3-zeroshot-v2.0-c over MLX); decision `261115-1524-where-does-the-mlx-paths-seam-lie-…`; forecast, finding 2 ("Which ops the five models need"); `runtime/src/model/heads.rs` (the own heads, the reference for the MLX ones)
    - Files: `runtime/src/mlx/encoder_bert_mlx.rs` (or `runtime/src/mlx/heads.rs`, new, if the file passes about 1 200 lines), `runtime/src/mlx/ffi.rs` (the declarations the heads need: `mlx_tanh`, `mlx_softmax`, `mlx_sigmoid`, read from the headers), `runtime/src/model/mod.rs` (the capability predicate of the MLX path widened to the three head kinds and `model_type` `xlm-token`), `runtime/src/pipeline/label_tokens.rs`, `runtime/src/pipeline/label_pairs.rs`, `runtime/tests/mlx_layout.rs`, `runtime/tests/layers_exact.rs`, `runtime/tests/closeness.rs`
    - Changes: The MLX model path gains the three heads the own path has: the token-label head (one product over every row, sat-3l-sm's one-score form with its sigmoid and the named-entity model's thirteen labels), and the pair head of the zero-shot classifier (CLS row, dense, tanh, out-projection, softmax in fp32). Each takes the same tensor names `heads.rs` binds. The label pipelines hand the MLX path the windows they hand the own path, with ax-k2-1's geometry unchanged, and take scores back through the same seam. bge-m3 needs no head. It is read from its PyTorch checkpoint archive by the own reader and copied into MLX as the other weights are. The forward is unchanged except for the width and depth the configuration names. Each model passes the layer test's per-level report (not gating) and `make closeness` through the MLX path.
    - Verification: `make build && make test && make lint && ASIRL_BACKEND=mlx make closeness MODEL=bge-m3 && ASIRL_BACKEND=mlx make closeness MODEL=sat-3l-sm && ASIRL_BACKEND=mlx make closeness MODEL=xlm-roberta-base-mapa_coarse-ner && ASIRL_BACKEND=mlx make closeness MODEL=bge-m3-zeroshot-v2.0-c && make closeness PART=encoders` (the last command holds the own path unchanged on every model)
    - Dependencies: 7, 8 (sequencing: both edit `encoder_bert_mlx.rs`)

10. **The runtime's own SHA-256, the GGUF writer, and the converter for `qwen3` with its cache directory**
    - Executor: code-implementer
    - Approval: none
    - Source: spec C5 (description, criteria 2 and 6), item 4 ("P4:1"), 4b; forecast, finding 2 (`#### llama.cpp`, "Which GGUF the Qwen3 run used"); decision 4 of `## Approach`
    - Files: `runtime/src/sha256.rs` (new; the code of `tools/kernel-bench/src/sha256.rs` moved here, so the workspace keeps one), `tools/kernel-bench/src/sha256.rs` (removed; the tool calls the runtime's), `runtime/src/gguf/mod.rs` (new: the writer), `runtime/src/gguf/qwen3.rs` (new: tensor names and metadata), `runtime/src/gguf/cache.rs` (new), `runtime/tests/gguf.rs` (new), `Makefile` (the test's ignored part needs `models/` and `bench/vendor/gguf/`)
    - Changes: **SHA-256**: one implementation, with the test vectors of FIPS 180-4 and the kernel-bench tool's existing tests. It uses the ARMv8 SHA-2 instructions where the stable intrinsics allow, and the step reports the throughput over Qwen3's 1.19 GB file, because every load of a llama.cpp-routed model pays it once. **The writer**: GGUF version 3, the header, metadata in key order, tensor infos, data aligned to `general.alignment` (32 by default), streamed tensor by tensor from the mapped safetensors through the cast. The cast to f16 goes through f32 with round-to-nearest-even, as numpy's `astype` does. **`qwen3`**: the tensor names (`token_embd`, `blk.N.attn_q`, `attn_k`, `attn_v`, `attn_output`, `attn_q_norm`, `attn_k_norm`, `attn_norm`, `ffn_gate`, `ffn_up`, `ffn_down`, `ffn_norm`, `output_norm`), the architecture keys, and the tokenizer keys (`tokenizer.ggml.model`, `tokens`, `token_type`, `merges`, the special ids), read from the pinned `convert_hf_to_gguf.py` and `gguf-py`, with `tokenizer.json` read by the runtime's own reader. **The cache**: decision 4's layout and keys. A file whose `asirl.source_sha256` differs from the source's hash is written again to a temporary name and renamed into place, so a reader never sees half a file. **The tests**: the unit tests write a small synthetic model and read it back with an own reader of the header. The ignored test converts `models/Qwen3-Embedding-0.6B` and compares with `bench/vendor/gguf/Qwen3-Embedding-0.6B-f16.gguf`: every metadata key the Python file holds is present with the same value (the `asirl.` keys and `general.*` provenance keys are listed as expected differences), and every tensor has the same name, shape, type and bytes. Step 11's test then loads the file through `libllama`.
    - Verification: `make build && make test && make lint && cargo test --offline --release --test gguf -- --ignored && cargo test --offline -p kernel-bench` (the ignored test reports zero differing tensors and lists the expected metadata differences)
    - Dependencies: 3

11. **The llama.cpp path for Qwen3-Embedding-0.6B**
    - Executor: code-implementer
    - Approval: none. The link line gains the llama.cpp archives step 4's list admits.
    - Source: spec C2, C5.6, C6, C8 (the context from the token bound), model set (Qwen3 over llama.cpp); forecast, finding 2 (the runner's API); `bench/llamacpp/runner.cpp` (the embedder loop, read, not linked)
    - Files: `runtime/src/llama/ffi.rs` (new), `runtime/src/llama/mod.rs` (new), `runtime/src/llama/embedder.rs` (new), `runtime/tests/llama_layout.rs` (new, in the style of `mlx_layout.rs`, against `install-lib/include/llama.h`), `runtime/tests/llama_threads.rs` (new), `runtime/build.rs`, `runtime/src/model/mod.rs` (the variant `ModelPath::EmbedderLlama`, its capability predicate, `LoadOptions.cache_dir`), `runtime/src/weights/budget.rs` (the llama.cpp term), `runtime/src/capi/mod.rs`, `runtime/include/asirl.h`, `go/asirl/asirl.go`, `bench/asirl-go/main.go`, `bench/harness/adapters/asirl.py`, `bench/harness/memory.py` (the file term of a llama.cpp configuration is the GGUF), `docs/interface.md`, `Makefile`
    - Changes: Hand-written declarations for the functions the embedder needs and no more, read from the pinned header: backend init and free, model load and free with `n_gpu_layers` 999 and mmap on, context init with `embeddings`, `kv_unified`, pooling LAST, `n_ctx`, `n_batch`, `n_ubatch` and `n_seq_max`, batch init and free, decode, `llama_get_embeddings_seq`, `llama_memory_clear`, and the log callback routed into the runtime's error text. The path takes asirl's own token ids (C4) and never calls `llama_tokenize`. Per packed batch it sets sequence ids and positions per token, decodes, reads one vector per sequence and normalises to unit length in Rust. Calls are serialised by the model's lock, because a context is not thread-safe, and `llama_threads.rs` holds sixteen threads to the bytes of one. `n_ctx = n_batch = R` as the budget computes it. `n_ubatch` is chosen by a screening of two values (`R` and 2 048), and the faster is recorded in the module header. The budget's llama.cpp term (decision 3) is checked against the memory record of step 16. `asirl_load_options` gains `const char *cache_dir`. A llama.cpp-routed load without it is `Code::Argument` naming the option, and the converter of step 10 runs at load into that directory. A path ending in `.gguf` is loaded by this path alone, with no conversion. A llama.cpp error is a value naming `llama.cpp` and the reason, never an abort. `build.rs` links the archives of `install-lib/`.
    - Verification: `make build && make test && make lint && make audit-own-code && make test-go && make bench-selftest && ASIRL_BACKEND=llamacpp make closeness MODEL=Qwen3-Embedding-0.6B` (the audit passes with both projects' archives on the link line; the path passes C7)
    - Dependencies: 6, 8, 10

12. **The router: routing entries in the manifest format, the generator, and the route module**
    - Executor: code-implementer
    - Approval: none
    - Source: spec C9, 3a, 3b, 7, 7b; decision `261115-1524-what-key-does-the-router-read-…`
    - Files: `bench/harness/manifest.py` (the header's format and the reader: `[models.routing]` with `backend`, `weights`, `versions`, `session`), `bench/harness/routing.py` (new: `--write runtime/routing.json`, `--check`, `--release`), `bench/harness/tests/test_manifest.py`, `bench/harness/tests/test_routing.py` (new), `runtime/src/route.rs` (new), `runtime/routing.json` (generated from a fixture until step 13), `Makefile` (targets `routing` and `routing-check`, the latter in `make test`'s prerequisites)
    - Changes: **The format**: `backend` is one of `own`, `mlx` and `llamacpp`. `weights` names the configuration's weights (`f16`, or a generative scheme). `versions` is a table naming, for the foreign backend the entry uses, the project, the version and the commit. `session` is the id of the compare session that measured the routing, or empty while none has. `manifest.py --check` refuses an unknown backend, a `versions` table that differs from `runtime/foreign-libraries.json`, and an entry on a model whose `kind` the backend cannot answer. **The generator** reads the entries through `manifest.py` and writes `runtime/routing.json`. It holds, per `model_type`, the measured members with their backend and weights, and the preference order of the family: the members' backend first, then the backends with model code for the family, from a static capability list in the generator that `route.rs`'s predicates are tested against. It refuses two measured members of one family on different backends, naming both. `--check` holds the committed file to the manifest. `--release` also refuses an entry with an empty `session` or with versions other than the pinned ones (C9.4). **The route module**: it parses the embedded file once and chooses for a parsed configuration. The caller's `backend` wins, and is refused where its predicate refuses. Otherwise the router takes the first backend in the family's order whose predicate admits the configuration. A family absent from the table is refused, naming the architecture and the backends asirl has for it (C9.2). The `weights` option, new in `asirl_load_options` as `const char *weights`, overrides the entry's weights where the backend offers them. The choice and its reason (routed, family rule, override) are readable after load through `asirl_model_backend` and `asirl_model_weights` for the harness's records. The module is not yet called by `Model::load` (step 14).
    - Verification: `make bench-selftest && make test && make lint && make routing-check && python3 -B -m bench.harness.manifest --check bench/models.toml`
    - Dependencies: 7, 11 (sequencing: the predicate list names the llama.cpp path)

13. **Routing entries for the nine encoders**
    - Executor: data-implementer
    - Approval: none
    - Source: spec `## Model set of version 1` (the backend per model and the versions), protocol step 9; experiment report, findings 1 and 8 (the sessions)
    - Files: `bench/models.toml` (one `[models.routing]` table per encoder model), `runtime/routing.json` (regenerated by `make routing`)
    - Changes: all-MiniLM-L6-v2, bge-small-en-v1.5 and snowflake-arctic-embed-m-v2.0: `own`, `f16`, no foreign versions, session `20261113T…` of each model's session of record under `bench/results/compare-encoders/` (the session ids read from the directory). multilingual-e5-base, bge-m3, sat-3l-sm, xlm-roberta-base-mapa_coarse-ner and bge-m3-zeroshot-v2.0-c: `mlx`, `f16`, mlx-c and MLX at the pinned versions; session: the e5 experiment's `20261114T155941Z` for multilingual-e5-base, and the MLX runner's session of record on 2026-11-13 for the other four. Qwen3-Embedding-0.6B: `llamacpp`, `f16`, llama.cpp at `cd959bae`, the session of record `20261113T215518Z`. The comment above each table names the figures it rests on. Step 23 replaces the sessions with those of the session of record of step 17. `make routing` regenerates `runtime/routing.json`, and the generator refuses nothing: every family's measured members route alike.
    - Verification: `python3 -B -m bench.harness.manifest --check bench/models.toml && make routing && make routing-check && git diff --stat runtime/routing.json`
    - Dependencies: 12

14. **The router wired into the load; the experiment switch retired; asirl's candidates named by backend**
    - Executor: code-implementer
    - Approval: none
    - Source: spec C9.1 to C9.3, C6.3; `## Approach`, "Configuration names"
    - Files: `runtime/src/model/mod.rs` (`Model::load` calls `route.rs`; the variable `ASIRL_BACKEND` removed, the tests set the option), `runtime/tests/**` (where they set the backend), `runtime/tests/capi_models.rs`, `bench/harness/adapters/asirl.py` (`candidates` names `<backend>-<weights>` of the routing entry, read from the manifest; `create` passes `--backend` and `--weights` to the runner), `bench/asirl-go/main.go`, `bench/harness/tests/test_asirl_adapter.py`, `Makefile`, `docs/interface.md`
    - Changes: `Model::load` parses the configuration, asks the router, runs the budget for the chosen backend, and loads that `ModelPath` variant. The variable `ASIRL_BACKEND` is gone, and the override is the load option alone. A routed load that fails names its backend and the reason, with no second attempt, which a test holds with a missing shader library on an MLX-routed model. `capi_models.rs` walks every fetched encoder over its routed backend and once over each backend with an override that admits it. The adapter names one candidate per model, the routed configuration, so `make configurations PROJECT=asirl` measures the configuration the router loads. The experiment's names `mlx-f16-cache` and `default` are no longer produced. `docs/interface.md` states the routing rule, the override, `asirl_model_backend` and the error.
    - Verification: `make build && make test && make lint && make audit-own-code && make examples && make test-go && make bench-selftest && make closeness PART=encoders` (every encoder passes C7 over its routed backend with no variable set)
    - Dependencies: 9, 11, 13

15. **The own Qwen3 decoder path and the own decoding kernels removed**
    - Executor: code-implementer
    - Approval: **yes.** A destructive removal of shipped code: `decoder_qwen3.rs`, the Qwen3 instantiations of the attention routine, `qlinear`, and the kernel-bench generation bounds.
    - Source: spec C9, `## Decisions made` ("the own Qwen3 decoder path and the own decoding kernels are no longer shipped paths and may be kept as test code or removed, which is the planner's"), `## Out of Scope`; decision 9 of `## Approach`
    - Files: `runtime/src/model/decoder_qwen3.rs` (removed), `runtime/src/model/mod.rs`, `runtime/src/gpu/routines/qlinear.rs`, `runtime/gpu/kernels/qlinear.metal`, `runtime/tests/kernel_qlinear.rs` (removed), `runtime/src/gpu/routines/{attention,embed,mlp}.rs`, `runtime/gpu/kernels/attention.metal` (the Qwen3-only function constants, wherever `encoder_gte.rs` does not use them), `runtime/src/pipeline/timers.rs`, `runtime/src/weights/budget.rs` (the Qwen3 encoder row and the Mistral and Qwen3.5 starting rows of the own path), `runtime/src/gpu/reference.rs`, `runtime/tests/layers_exact.rs`, `tools/kernel-bench/src/generation.rs` (removed), `tools/kernel-bench/src/main.rs`, `tools/kernel-bench/src/encoders.rs` (its Qwen3 row), `Makefile` (`kernel-bench PART=generation` removed), `docs/cpu-steps.md`
    - Changes: Every line that served only the own Qwen3 path or the own generative kernels is removed. What the GTE path shares (rotary positions, the gated feed-forward) stays and is tested by the GTE model's closeness run. The own path's capability predicate no longer admits `qwen3`, so the family order of `qwen3` holds `llamacpp` alone, which `make routing-check` confirms unchanged. The records under `bench/results/kernel-bounds/` and every record of the own Qwen3 path stay as machine output. The step lists the files and line counts removed.
    - Verification: `make build && make test && make lint && make audit-own-code && make closeness PART=encoders && make routing-check && cargo test --offline -p kernel-bench && ! grep -rn 'decoder_qwen3\|qlinear' runtime/src tools`
    - Dependencies: 14

16. **Closeness and memory records of the nine encoders through the adapter, in the build that is timed**
    - Executor: code-implementer
    - Approval: none; the screenings and memory runs are timed runs behind the machine check
    - Source: spec C7.1 (a closeness record of asirl's own per routed configuration), C8.1 to C8.4; item 5 ("5:1")
    - Files: `bench/results/closeness/<model>/`, `bench/results/selection/<model>/`, `bench/results/memory/<model>/` (generated, nine models)
    - Changes: No code. `make configurations PROJECT=asirl PART=encoders` writes, per model, the closeness record of the routed configuration (`own-f16`, `mlx-f16`, `llamacpp-f16`) through the Go interface and the selection record. `make mem PART=encoders` writes the memory records under the reading ruled per path: the footprint plus the mapped files on the own path, the footprint alone on MLX, and the footprint plus the mapped GGUF on llama.cpp. The step states, per model, the closeness figures beside the C7 bar and beside the MLX runner's or llama.cpp runner's record of 2026-11-10. On bge-m3 the runner's margin was 0.0005, about half the own path's. It also states both raw readings, the reading against 12 and 5 GiB, and the estimate against the reading. A `fail` stops the step for that model, and the model returns to step 9 or 11. A reading above 12 GiB is the stop clause on 16 GB evidence.
    - Verification: `python3 -B -m bench.harness.closeness --check bench/results/closeness && python3 -B -m bench.harness.configurations --check bench/results/selection && python3 -B -m bench.harness.memory --check bench/results/memory`
    - Dependencies: 15, 8

17. **The compare session over all nine encoders: the record the spec's criterion is read against**
    - Executor: code-implementer
    - Approval: none. The comparison projects are not rebuilt or updated (llama.cpp at `cd959bae`, MLX 0.32.4, ONNX Runtime 1.25.0, Ollama 0.40.0), so no version bump arises. A bump would need approval and a re-measured routing (C9.4).
    - Source: spec C2.3, C2.4 (the record names backend, versions, session mode and all five projects' figures), protocol steps 7 to 10, C8.5
    - Files: `bench/results/compare-encoders/<model>/` (generated, nine sessions)
    - Changes: No code. `make compare PART=encoders` runs `configurations PROJECT=asirl` for each model and one session of ten rounds over asirl and the four comparison projects in their selected configurations, alternating, into `bench/results/compare-encoders/`. The session mode is the protocol's to decide from the warm-up sum. The step reports it per model, and where it is not `all_loaded` it names the projects whose warm-up readings put the sum over 48 GiB. `make compare-check PART=encoders` checks the directory. The step reports, per model: asirl's configuration and median with spread, the fastest admitted comparison configuration's, the lead test in both directions, the session mode, the GPU ratio, and whether the configuration is the one the routing entry names. It decides nothing.
    - Verification: `make compare PART=encoders && make compare-check PART=encoders`
    - Dependencies: 16, 2

18. **Report: the encoder part under the layer**
    - Executor: analyst
    - Approval: **yes, by its purpose, where the report finds a routed model slower beyond variation than the fastest admitted configuration, or a model with no admitted competitor, or one with no configuration within 12 GiB.** Each is a clause of `## Where this work stops` that returns the model to the user before its routing is fixed. With none of the three, the report is input to step 23 and the user reads it at closure.
    - Source: spec C2, C7, C8, `## Stops when`; the records of steps 16 and 17
    - Files: one analysis report in the work item's analysis store, topic `asirl-encoder-part-comparison`
    - Changes: Per model: the backend and its versions; asirl's median and spread; the fastest admitted configuration's; the criterion "not slower beyond variation" applied, and for the three own-path models whether the lead of 2026-11-13 holds; the session mode; the closeness figures of asirl's record; the memory reading against both budgets with the estimate beside it; the GPU ratio. Where a routed model fails the criterion, the report gives the figures and the candidate causes (the port issues different or more work than the runner, or the layer's own cost), and decides nothing. It lists the models within 5 GiB for the 8 GB tier (C8.3).
    - Verification: no command exists. The orchestrator checks every figure against `bench/results/compare-encoders/`, `bench/results/closeness/` and `bench/results/memory/`.
    - Dependencies: 17

19. **Report: the generative routing, from the full-ladder records and the screenings after the verdict**
    - Executor: analyst
    - Approval: none. The routing the report reads off is input to step 20. A generative model whose routed configuration later fails its criterion returns to the user through `P57` under the clause "A routed model fails its criterion".
    - Source: spec protocol step 9, model set (the two generative rows), C3; discussions `261114-2043-…` (C4, C5, C10 to C12) and `261114-2125-…` (C4, C9); the records of step 1 and of `P54`
    - Files: one analysis report in the work item's analysis store, topic `asirl-generative-routing`
    - Changes: Per generative model: every rung of llama.cpp and MLX with its closeness share, its verdict and, where `P54`'s rerun of `make configurations` screened it, its screening median; Ollama's figure of record; the baseline medians of the rungs the baseline timed. The rule the report applies: the backend of the fastest admitted foreign configuration over llama.cpp and MLX, with Ollama's backend counted as its runner's (MLX for the 9B, llama.cpp's engine for the 14B). The configuration asirl reproduces is that rung's scheme. The 16 GB evidence is the passing rung with the lowest weight size within 12 GiB by the files' sizes plus the cache, named apart where it differs. Expected from the records, and stated as such: the 9B to MLX, in the faster passing nvfp4 recipe if one passes, else MLX q8 with the criterion against Ollama already out of reach; the 14B to llama.cpp q8_0, with Q5_K_M as the 16 GB evidence if it passes. A model with no passing rung under 12 GiB is named under the stop clause on 16 GB evidence.
    - Verification: no command exists. The orchestrator checks every figure against `bench/results/closeness/`, `bench/results/selection/` and `bench/results/baseline/` (or wherever the generative baseline records lie).
    - Dependencies: `P54`, 1

20. **Routing entries for the two generative models**
    - Executor: data-implementer
    - Approval: none
    - Source: the report of step 19; spec protocol step 9
    - Files: `bench/models.toml` (two `[models.routing]` tables), `runtime/routing.json` (regenerated)
    - Changes: For qwen3.5-9b and ministral-3-14b: the backend and the `weights` the report names, the foreign versions, and the session the report names as having measured it (the baseline or screening session); the 16 GB evidence scheme in the table's comment. `make routing` regenerates the table. The generator refuses nothing (`qwen3_5` and `mistral3` each have one member).
    - Verification: `python3 -B -m bench.harness.manifest --check bench/models.toml && make routing && make routing-check`
    - Dependencies: 19, 13

21. **The generative models the routing sends to MLX: model code in Rust over mlx-c, quantised at load**
    - Executor: code-implementer
    - Approval: none
    - Source: spec C3, C5.3, item 8 ("Punkt 8: op 1"), item 10; discussion `261115-1058-…`, C4 (mlx-c covers rope, RMS norm, causal SDPA, the gated delta update, custom kernels, categorical sampling); decision `261115-1524-does-asirls-own-quantisation-…` (proceeds under its option 1, the first step that needs the ruling); the parent's `### Model facts read from the publishers' files` and step 11's records (the 14B's untied head; the 9B's `layer_types`)
    - Files: `runtime/src/mlx/decoder_qwen35.rs` and/or `runtime/src/mlx/decoder_mistral.rs` (new, for each model routed to MLX), `runtime/src/mlx/quantize.rs` (new: the recipes), `runtime/src/mlx/ffi.rs`, `runtime/src/model/mod.rs` (the variant and the predicate), `runtime/src/weights/budget.rs` (the generative MLX terms: the quantised weights, the key-value cache, the recurrent state), `runtime/tests/mlx_layout.rs`, `runtime/tests/next_token.rs` (new), `Makefile` (`next-token-check` gets its rule)
    - Changes: For each generative model whose routing entry names `mlx`, and only those: the text model's forward over mlx-c in a prompt form and a one-token form, with the key-value cache by concatenation. The 9B is the hybrid stack in `layer_types`' order: the linear-attention layers with the causal convolution (`mlx_conv1d`) and `mlx_fast_gated_delta_update` with their state, and the full-attention layers with the output gate and partial rotary positions. The 14B is the Mistral stack with its scaled rotary positions and the untied output head bound as its own tensor. Weights are read from the published shards by the own reader and quantised at load into the scheme the entry's `weights` names, under asirl's recipe: uniform nvfp4, Ollama's mixed recipe with per-tensor global scales, or affine. The vision towers stay unmapped. The path offers `prompt(ids) → most likely token per position` for scoring and `step(id) → logits` for the loop of `P53`. Engineering check, not the C7 criterion: `make next-token-check MODEL=<m>` holds the most likely token under the reference continuation at 99 percent of positions or more, with the reference's tie positions reported apart (41 on the 9B, 59 on the 14B). A model the routing sends elsewhere is not built here, and the step says which models it built.
    - Verification: `make build && make test && make lint && make audit-own-code && make next-token-check MODEL=<each model routed to mlx>` (the step's report names the models)
    - Dependencies: 20, `P46`, 8, 14

22. **The generative models the routing sends to llama.cpp: the converter's architectures, the own quantisation, and the decode step**
    - Executor: code-implementer
    - Approval: none
    - Source: spec C3, C5.2 to C5.3, item 4, 2c; decision `261115-1524-does-asirls-own-quantisation-…`; forecast, finding 2 (`#### llama.cpp`); discussion `261114-2125-…`, C1 (the loop and the template are the caller's)
    - Files: `runtime/src/gguf/mistral3.rs` and/or `runtime/src/gguf/qwen35.rs` (new, for each model routed to llama.cpp: tensor names and metadata from the pinned `convert_hf_to_gguf.py`), `runtime/src/gguf/quantize.rs` (new: Q8_0 and the `_M` mixes over `ggml_quantize_chunk`), `runtime/src/llama/ffi.rs`, `runtime/src/llama/decoder.rs` (new), `runtime/src/model/mod.rs`, `runtime/src/weights/budget.rs`, `runtime/tests/gguf.rs`, `runtime/tests/llama_layout.rs`, `runtime/tests/next_token.rs`
    - Changes: For each generative model whose routing entry names `llamacpp`, and only those: the converter writes the text model from the published shards into the cache directory in the type the entry's `weights` names. Per tensor the type is chosen as the `_M` mix chooses it, and `ggml_quantize_chunk` quantises it. The test compares the written file with the one `llama-quantize` wrote for the harness's rung of the same type: metadata, tensor names, types and bytes. A difference is reported per tensor with its share, because the harness's rung was quantised from a bf16 GGUF the Python converter wrote. The decoder path offers the same two calls as step 21's: a prompt pass with logits at every position for scoring, and a one-token step for the loop, both over `llama_decode` with the model's context sized from the request's prompt plus `max_tokens`, held to the budget. It is fed asirl's ids, and neither `llama_tokenize` nor `llama_chat_apply_template` is called. The same engineering check as step 21.
    - Verification: `make build && make test && make lint && make audit-own-code && cargo test --offline --release --test gguf -- --ignored && make next-token-check MODEL=<each model routed to llamacpp>`
    - Dependencies: 20, `P46`, 10, 11, 14

23. **The routing entries name the sessions of record of both parts**
    - Executor: data-implementer
    - Approval: none
    - Source: spec C9.1, C9.4, protocol step 9; the reports of step 18 and `P57`
    - Files: `bench/models.toml`, `runtime/routing.json` (regenerated)
    - Changes: Each entry's `session` becomes the compare session of record its part's report read: step 17's for the nine encoders, `P56`'s for the two generative models. `weights` is confirmed or corrected to the configuration those sessions timed. An entry whose model returned to the user under a stop clause carries the routing the user ruled, or is left as it stands with the report's reference in its comment until the user rules. `make routing` regenerates the table, and `routing.py --release` passes.
    - Verification: `python3 -B -m bench.harness.manifest --check bench/models.toml && make routing && make routing-check && python3 -B -m bench.harness.routing --check --release`
    - Dependencies: 18, `P56`

## Where this work stops

Each clause is answered yes or no when this plan closes. A "no" on a clause that names the user's decision means the work item cannot close. The parent's `## Where this work stops` carries the clauses its closure reader answers about the layer, and it cites this section.

- Did the user approve steps 3, 4, 5, 6 and 15 before each ran, and the `CLAUDE.md` edits of steps 3 and 4 in particular?
- Do mlx-c and MLX v0.32.4 build with `CMAKE_OSX_DEPLOYMENT_TARGET=15.0`, every archive member reading `minos 15.0` in the build record of step 5? If not: did the work that links mlx-c stop, and did the user decide between a higher target for version 1 and other versions of the libraries before any deployment target or tier claim was restated? (The antecedent is a measurement this plan performs.)
- Does llama.cpp at `cd959bae` build for the same target in step 6? If not: the same question to the user. (The antecedent is a measurement this plan performs.)
- For every model of the set: does one configuration exist whose ruled reading is at most 12 GiB and that passes C7 (steps 8, 16, `P55`)? If not: did the work on that model stop, and did the user decide between a looser bar, a higher memory floor for that model, and stating it as not supported on 16 GB? (The antecedent is a measurement this plan performs.)
- For every routed model: is asirl's configuration not slower beyond variation than the fastest admitted comparison configuration in the session of record (steps 17 and 18, `P56` and `P57`)? If not: did the figures and the candidate causes go to the user before the model's routing entry was fixed in step 23? (The antecedent is a measurement this plan performs.)
- For every model: did at least one comparison configuration pass the closeness bar? If not: did the work on that model record asirl's own figures and closeness, and did the user decide whether it stays in version 1?
- Did the rename land as one commit (step 3), so that no record after it was written under `asima` and every record before it pairs through the alias table?
- Does `make audit-own-code` fail on an archive the list does not name and pass on the shipped build, with both projects' archives on its link line (steps 4, 7, 11)?
- Was issue `261114-1631-…` closed by step 2 with `make compare-check PART=encoders` green and no record moved or deleted?
- Did the generative preparatory rungs of step 1 run as full ladders before `P54`'s verdict, and did no generative `make configurations` run in this plan use `CANDIDATE=`?
- Was decision `261115-1524-does-asirls-own-quantisation-…` answered by the user before step 21 or step 22 started? (If it was answered with option 2, did those steps carry the Rust quantisers with their byte-equality tests?)
- Does `routing.py --check --release` pass at the end (step 23), with every entry naming the pinned versions and a session of record?

This plan tags and releases nothing.

## Data Structures

**Routing entry** (`bench/models.toml`, per model), defined by `bench/harness/manifest.py`'s header from step 12:

```toml
[models.routing]
backend = "mlx"            # own | mlx | llamacpp
weights = "f16"            # or a generative scheme: nvfp4, nvfp4-mixed, q8_0, q5_k_m, ...
session = "20261114T155941Z"   # the compare session that measured it; "" while none has
[models.routing.versions]
mlx-c = "a26f2d584a14ec619ae8db9a09be03becd47598a"
mlx = "36969c094354086e15d2a327a9c50feb20b9cf11"
```

**Routing table** (`runtime/routing.json`, generated, embedded): `{"generated_from": "<sha256 of bench/models.toml>", "families": {"<model_type>": {"order": ["mlx", "own"], "members": [{"model": "...", "backend": "mlx", "weights": "f16"}]}}}`.

**Admitted list** (`runtime/foreign-libraries.json`): `{"projects": [{"name": "mlx-c", "version": "0.8.0", "tag": "v0.8.0", "commit": "…", "licence": "MIT", "licence_file": "LICENSES/mlx-c.txt", "archives": ["libmlxc.a"], "build_script": "bench/tools/build_mlxc.sh", "build_dir": "bench/vendor/mlx-c/build"}, …], "system": {"frameworks": ["Metal", "Foundation", "Accelerate"], "libraries": ["c++", "c++abi", "objc", "System"]}}`.

**GGUF cache file**: `<cache_dir>/<model name>-<weights>-<first 12 hex of the source sha256>.gguf`, GGUF v3, with metadata `asirl.source_sha256`, `asirl.source_files`, `asirl.converter_version` and `asirl.weights` beside llama.cpp's own keys.

## API Changes

`asirl_load_options` (C and Go):

```c
typedef struct asirl_load_options {
    uint64_t memory_limit;          /* unchanged */
    int32_t backend;                /* ASIRL_BACKEND_ROUTED 0, OWN 1, MLX 2, LLAMACPP 3 (steps 7, 14) */
    const char *weights;            /* NULL: the routing entry's (step 12) */
    const char *shader_library;     /* path of mlx.metallib; NULL: beside the caller's executable (step 7) */
    const char *cache_dir;          /* the GGUF cache; required for a llama.cpp-routed load (step 11) */
} asirl_load_options;

int32_t     asirl_model_backend(const asirl_model *m);   /* the backend the load took (step 12) */
const char *asirl_model_weights(const asirl_model *m);   /* the weights configuration it took (step 12) */
```

A path ending in `.gguf` passed to `asirl_model_load` is a caller-brought GGUF and loads over llama.cpp alone. Every symbol of `## API Changes` of the parent is renamed `asirl_` by step 3. The generation half is `P53`'s.

## Testing Strategy

- **Layout tests**: `mlx_layout.rs` and `llama_layout.rs` hold every hand-written declaration to the pinned headers. `capi_layout.rs` holds the published header, the load options among it.
- **Closeness, twice**: the runtime's `make closeness` (bring-up, per backend through the option until step 14, then routed) and the harness's record through the adapter (the figure of C7.1). A disagreement is a defect.
- **Byte equality**: the GGUF writer against the Python converter's file, and the quantised generative GGUF against `llama-quantize`'s, with the expected differences listed.
- **Routing**: the generator against fixtures (a split family refused, an unknown backend refused, a version mismatch refused under `--release`), and the route module's choice per family, override and refusal.
- **The audit**: fake link lines, listed and unlisted.
- **Threads**: `mlx_threads.rs` and `llama_threads.rs`, sixteen threads to one thread's bytes.
- `make bench-selftest` on every step whose `Files:` names a Python file below `bench/harness/`: steps 1, 2, 3, 4, 8, 11, 12 and 14.

## Risks & Mitigations

| Risk | Mitigation |
|---|---|
| MLX v0.32.4 or metal-cpp does not build for macOS 15 | Step 5 records the failure and stops; the stop clause returns the choice to the user before anything that links mlx-c proceeds |
| The session mode of step 17 is `load_per_round` on models where the MLX runner alone reads 21 to 28 GiB, whatever asirl's limits | asirl's model-relative limits remove asirl's share of the sum; the protocol reports a different mode apart (step 10 of the spec's protocol), and step 17 names the projects that set the sum; the plan does not promise the mode |
| A cache limit small enough for 12 GiB costs more than the run-to-run spread | Step 8 measures the rule by screening and reports the cost; where no multiple stays inside the spread, the timed configuration and the 16 GB evidence are named apart (6b) |
| bge-m3's closeness over MLX lands under the bar (the runner's margin was 0.0005) | Step 16 stops for the model on `fail`; the layer test's per-level report names the first deviating level; the own path stays a backend with code for `xlm-roberta`, reachable by the override, but the routing changes only by the user's word |
| The own GGUF writer differs from the Python converter in a key the loader needs | Step 10's byte-equality test against the Python file, and step 11's load through `libllama`, before any routing depends on it |
| Hashing the source on every llama.cpp load is slow | Step 10 measures the throughput and reports it; load time is recorded and does not decide (spec protocol) |
| The generative routing sends a model to a backend whose rung turns out slower than Ollama | Step 19 states the expectation from the records; `P57` returns a failing model to the user under the clause on routed models |
| The rename misses an occurrence, or breaks a record's pairing | Step 3's `grep` list in the report; the alias table with a test per reader; `make compare-check` over the records written under `asima` |

## Open Questions

Decision records, cited and not held here:

- [ ] The seam of the MLX path: `261115-1524-where-does-the-mlx-paths-seam-lie-per-backend-model-code-at-the-forward-or-an-operation-level-trait.md`. The spec gives this decision to the planner. The plan proceeds under option 1, the experiment's shape, and the record is open until the orchestrator records the plan's approval as its answer.
- [ ] The router's key and the shipped routing: `261115-1524-what-key-does-the-router-read-a-models-backend-under-and-where-does-the-shipped-library-hold-the-routing.md`. The spec gives this decision to the planner. The plan proceeds under option 1 (the family key, a generated table). It also states this plan's reading of C9.1's "from nowhere else".
- [ ] Own quantisation through the admitted libraries' routines: `261115-1524-does-asirls-own-quantisation-call-the-admitted-libraries-quantise-routines-or-reimplement-the-formats.md`. **The user's**, because it reads the user's ruling "own code". The plan proceeds under option 1. The first step that needs the ruling is step 21, and no earlier step depends on it.

Questions this plan states and does not decide:

- [ ] **C5.6 against 3b:2.** The spec admits "any GGUF file a caller brings" for the llama.cpp path (3b:2, C9). It also states that "the GGUF reader inside libllama reads only files asirl's own converter wrote" (C5.6). The plan reads C5.6 as scoped to the model set's published files, which is its first clause, and loads a caller-brought `.gguf` file over llama.cpp (step 11). If the user reads C5.6 as binding outside the set too, step 11 drops the `.gguf` input and C9.2 loses that branch. Nothing before step 11 depends on the reading.
- [ ] **The cache directory has no default.** The spec says "a cache directory the caller names" (C5). A llama.cpp-routed load without `cache_dir` is an argument error (step 11). A default would be a change to the spec.
- [ ] **The 8 GB tier** is listed from the memory records (step 18, `P55`) and is not otherwise worked on, as on 2026-11-09.

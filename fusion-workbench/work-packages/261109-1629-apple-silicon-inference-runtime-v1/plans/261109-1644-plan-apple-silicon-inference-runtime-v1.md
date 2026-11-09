# Implementation Plan: asima version 1, an own inference runtime for Apple Silicon

**Date:** 2026-11-09
**Spec:** `261109-1521-spec-apple-silicon-inference-runtime-v1.md`, approved by the user on 2026-11-09 with all its proposals. Analysis: `261109-1311-prior-art-and-rust-sme-status.md`. Work item: `261109-1629-apple-silicon-inference-runtime-v1.md`.
**Revised:** 2026-11-09, in place, after steps 1 and 2 were done. The 58 step numbers, their order and their executors are unchanged. The revision brings the plan into line with the report of step 1, `261109-1831-request-sets-and-comparison-protocol.md`, corrects four verification lines, records the user's answer on the checkpoint reader and adds the report's four questions. `## Revision record` at the end lists every change with the finding that caused it.
**Revised again:** 2026-11-09, in place, after steps 4 and 5 were done. Numbers, order and executors are unchanged again. The second revision works in two issues and the findings of steps 4 and 5. Step 37 gains the label entry points its comparisons run through. The plan carries the contracts the harness core fixed. The approval of step 7 names the program code of a publisher that the step fetches and step 10 executes. A probe in step 20 gives the open question on the memory reading a measured basis. `## Revision record` lists every change under "Second revision".
**Revised a third time:** 2026-11-09, in place, after step 6 was done. Numbers, order and executors are unchanged once more. The third revision works in issue `261109-2000-steps-12-to-18-rely-on-three-things-the-harness-of-step-4-does-not-offer-and-no-step-builds.md`. Step 12 extends the harness core: an adapter returns the results of a check set, a module turns them into a closeness record, a result record names the configuration that ran, and a screening of three runs chooses among candidates. Steps 13 to 18 use the extension, and `baseline-check` gains its closeness half. One question is added for the user: which rungs of the generative ladders are timed at the baseline. `### Configurations, closeness and screening` holds the design, and `## Revision record` lists every change under "Third revision".
**Revised a fourth time:** 2026-11-09, in place, after steps 7, 8 and 9 were done. Numbers, order and executors are unchanged once more. The fourth revision records the user's rulings of 2026-11-09 on every open plan question, works in issue `261109-2030-plan-gaps-beside-the-harness-items-third-party-imports-below-the-harness-compare-check-and-asimas-timed-configuration.md`, and carries the findings of steps 7, 8 and 9. Code that imports a third-party package lives outside `bench/harness/` from now on: the reference runners under `bench/tools/reference/`, the MLX children under `bench/mlx/`. asima takes part in the harness as a project like the four others: its adapter returns results and scores, its closeness records lie beside theirs, and `compare-check` is `baseline-check` over a comparison directory. One question is added for the user: whether asima's timed configuration for a generative model has to be within the 12 GiB budget. `### What steps 7, 8 and 9 built, and what later steps fit` holds the findings, and `## Revision record` lists every change under "Fourth revision".
**Decidability:** The load-bearing question is, per model, "is asima faster than the fastest comparison project beyond run-to-run variation, with results close to the uncompressed original?". The speed half is decidable: it is arithmetic on ten recorded runs per project under the spec's protocol. The closeness half is decidable for the models of the encoder part, whose thresholds the spec fixes. For the generative models it is not decidable today, because the closeness threshold is an open user decision (spec, `## User Decisions Pending`, item 3). The plan therefore measures the proposed quantity without a verdict (steps 15, 17) and makes the one step that needs the verdict (step 54) wait for the user's ruling. The bar the spec proposes there is itself measurable only where llama.cpp or mlx-lm can load the file Ollama runs, which is uncertain for the 9B model; step 17 establishes it and step 25 puts the case to the user. Two further questions are answered by a changed mechanism, which the spec already chose: operation on M1, 16 GB and 8 GB machines is not decidable on the reference machine and is replaced by a measured memory budget and a feature list. The early question "is a lead reachable at all" is decidable in one direction only: a synthetic forward pass that is already slower than the competitor rules a lead out, while a faster one proves nothing (steps 23 to 25).
**Language proposal (needs the user's ruling, decision `261109-1644-which-language-is-the-runtime-written-in-now-that-third-party-packages-are-excluded.md`):** Rust on the stable toolchain with the standard library only for the runtime; one Objective-C module as the Metal host layer; Metal Shading Language for the GPU routines, compiled at run time; a hand-written C header as the published interface; a Go package over that header through cgo. Reasoning and what the choice forecloses are in `## Language proposal`.

## Directive

We plan the implementation of the approved spec and do not restate it. Version 1 is an own runtime for Apple Silicon Macs that runs the models of the spec's model set on the GPU, takes text and returns embeddings, labels or generated text, and is callable from C and Go. It succeeds only if it is faster than the fastest of ONNX Runtime, Ollama, llama.cpp and MLX for every model on the reference machine while its results stay close to the uncompressed originals. The comparison is staged, and a part without a lead halts the work.

The order of the steps follows one rule: evidence about whether a lead is reachable is bought before the work it would make worthless.

## Language proposal

We propose Rust for the runtime, with an Objective-C module for Metal and shader source in the Metal Shading Language. The choice is the user's and is filed as an open decision record; no runtime step starts before it is answered. Steps 1 to 19 do not depend on it.

Speed does not separate the candidates. The GPU routines are shader source under every option, and the CPU work inside the timed region compiles to equivalent machine code from Rust, C and C++. The exclusion of third-party packages removed the grounds the sketch gave for Rust (the `tokenizers`, `minijinja`, `objc2-metal` and PyO3 crates). What remains is the nature of the code version 1 has to write itself.

| Need of version 1 | Rust, standard library only | C | C++ |
|---|---|---|---|
| Metal and shader source | Through an own Objective-C module with a flat C interface; needed because Metal has no C interface | Same module, same compiler | Objective-C++ in place |
| Accelerate, `mmap` | Hand-declared `extern "C"` functions, few | Direct | Direct |
| C interface | `extern "C"` functions; header written by hand, checked by a test | The header is the implementation's own | `extern "C"`; exceptions stopped at each function |
| Go binding without third-party modules | cgo over the header and a static library; verified | Same | Same |
| Three tokenizer families, JSON reader, checkpoint reader, template interpreter | UTF-8 strings, `char`, maps, vectors, slices from the standard library; memory errors excluded by the compiler | Containers, UTF-8 decoding and a dynamic value type written first; memory errors found by sanitizers and tests only | Standard containers; memory errors found by sanitizers and tests only |
| Concurrent calls on one model | Sharing rules checked by the compiler | By discipline | By discipline |
| CPU vector routines | FP16 and `dotprod` intrinsics stable; `i8mm` and BF16 are not (analysis B.1) | All intrinsics | All intrinsics |

Most of version 1's own code outside the shaders is string and data-structure code under an exactness requirement: token ids must be identical to the reference for every script ax-k2-1 declares, for emoji and for control characters. Rust removes the class of error that this code produces in C, and its standard library supplies what C would have us write first. The part where C is the more natural language, the Metal host layer, is about twenty functions and is Objective-C under every option. We therefore see no ground on which C is better suited. C++ is the strongest alternative.

The proposal forecloses the following. The build needs two compilers, rustc and clang. The published header and the declarations of the Metal host interface are mirrored by hand, so their agreement is tested and not compiled. CPU routines that need `i8mm` or BF16 intrinsics are written in C and compiled in the same clang step. A later Swift interface would wrap the C header and would not be native Swift.

We verified the proposal's tool chain on the reference machine. A standard-library-only static library built with rustc 1.97.1, linked with an Objective-C object, compiled a shader from source at run time and ran it on the GPU over a no-copy buffer. A C program and a Go program built with `GOPROXY=off` both called it. The probe files were removed.

## Current State

When the plan was written the repository held an empty `README.md`, the fusion workbench, `fusion.json`, `.gitattributes` and `.gitignore`, and HEAD was `819b5a8` on `main`. Steps 1 to 9 are done since. The report of step 1 is `261109-1831-request-sets-and-comparison-protocol.md` (commit `02f9ce6`), the skeleton of step 2 stands at `2cfa027`, `CLAUDE.md` of step 3 at `6205807`, the harness core of step 4 at `72e3a60`, the model manifest of step 5 at `678a1d2`, the harness environment of step 6 at `6e56fdc`, the downloader, the request-set tool and the fetched originals of step 7 at `d1977e0`, the eleven frozen request sets of step 8 at `96f085a` and the frozen check sets of step 9 at `7ffb80a`, which is HEAD. The tree holds `CLAUDE.md` with the two language lines, the harness core with its tests under `bench/harness/`, the two tools with their tests under `bench/tools/`, the manifest `bench/models.toml`, the request sets under `bench/requests/` and the check sets under `bench/checksets/`; `models/` holds every file the manifest lists, outside git. It has no runtime code. The workbench holds the two decision records this plan filed: the language decision is open, and the user answered the checkpoint-reader decision on 2026-11-09 with its option 1. On 2026-11-09 at 21:00 the user ruled every open plan question as proposed and approved steps 6 and 7 (work item `261109-1629-apple-silicon-inference-runtime-v1.md`, `## The user's words`); steps 3, 7, 8 and 9 ran after the rulings, so no step was frozen or written under a proposal that was still open. `## Open Questions` records each ruling.

### What step 2 built, and what later steps fit

- **`Makefile`.** The file has one rule, `help`. Every target of this plan is documented by a comment line `## <target>: <description>` under a group line `##@ <heading>`, and `help` marks a documented target without a rule as `planned`. A step that adds a target writes its rule directly below that target's `##` line and leaves `help` alone. A target this plan did not foresee at step 2 (`request-sets`, `request-sets-selftest`, `configurations`) gets a `##` line of its own in the fitting group. `help` lists the variables `MODEL`, `PART`, `PROJECT` and `DRY`, and no step adds another.
- **`.gitignore`.** The patterns are anchored at the repository root: `/models/`, `/build/`, `/target/`, `/bench/.venv/`, `/bench/.uv-cache/`, `/bench/vendor/`. A directory of the same name deeper in the tree is not ignored.
- **`README.md` and `bench/README.md`.** Both describe the planned layout as a table. A step that creates a path the tables do not name adds the row.

### What steps 4 and 5 built, and what later steps fit

The code is the definition; this section says where each contract lives and which steps follow it. All of it was read in the committed files on 2026-11-09.

- **Manifest format.** The header of `bench/harness/manifest.py` defines it, and the reader refuses a key it does not name. Beyond the fields step 5 lists, every model carries `dir`, its directory name under `bench/requests/` and `models/`, and `kind`, one of `embed`, `label_tokens`, `label_pairs` and `generate`, from which the model's part follows. A revision is a full commit of 40 digits. A file to fetch carries `sha256`, `git_oid` or both: the publisher's file list states a SHA-256 for a file in large-file storage and a git blob id for every other file. A file may carry its own `repository` and `revision`. A file of `[models.ort]` is named by `root` and `path` when it is read in place, and by `repository`, `revision` and `path` when it is fetched. Steps 7, 12 and 13 follow this format.
- **`[roots].ax_models` is an absolute path that exists on the reference machine only.** The ONNX files of all-MiniLM-L6-v2, snowflake-arctic-embed-m-v2.0, sat-3l-sm, xlm-roberta-base-mapa_coarse-ner and bge-m3-zeroshot-v2.0-c and their tokenizer files are read in place under it. The last three of these ONNX files were built by ax-k2-1 and are published nowhere. The plan relies on the path in step 7 (`verify-models` checks these files in place), in step 12 (the adapter loads them), in every run that includes ONNX Runtime for one of these models (steps 18, 32, 37, 38 and 44) and in step 58 (the instructions for repeating the baseline). On another machine the ONNX Runtime part can be repeated only with a copy of ax-k2-1's model directory and the root set to it; `docs/measurement.md` states that precondition (step 18).
- **No cap on the generative models.** The manifest sets `token_cap` on one model, snowflake-arctic-embed-m-v2.0 at 512. The two generative models carry their published limit of 262 144 tokens and no cap. The context of 32 768 tokens under which ax-k2-1 runs them is a setting of the Ollama server, which step 13 sets and records.
- **Files the manifest leaves out.** Its header lists them: the same weights in other formats, vocabulary files that repeat `tokenizer.json`, configuration of the vision towers, READMEs and training artefacts. For the 14B model that leaves out `params.json`, `SYSTEM_PROMPT.txt`, `processor_config.json` and `consolidated.safetensors`; `tekken.json` is listed. Steps 10 and 11 say which of the omitted files their reference runners need.
- **Facts file.** For a generation set the protocol runner reads `facts.json` beside `requests.jsonl` and stops before any load when it is missing. It expects an object whose key `requests` holds a list of objects with `id` and an integer `tokens`, one for every request of the set. Steps 7 and 8 write and check this shape.
- **Command line of the protocol runner.** `python3 -m bench.harness.protocol --out <dir> [--project p]... [--model M | --part encoders|generation] [--dry] [--skip-machine-checks]`, with `--manifest` and `--requests` defaulting to `bench/models.toml` and `bench/requests`. It runs one session per model over the named projects; without `--project` these are `ort`, `ollama`, `llamacpp` and `mlx`. A record is written to `<dir>/<model directory>/<session id>-<project>.json` and is never overwritten. The `baseline` and `compare` targets of steps 12 and 32 call this command.
- **Adapters.** A project named `p` lives in the module `bench.harness.adapters.p`; a project that splits by part uses `p_enc` and `p_gen`, and the split module is preferred. The module exposes `create(context) -> Adapter` and raises `DoesNotTakePart` or `CannotRun` with the reason, for which the runner writes the record. An adapter returns the time its project's own process measured. As step 4 built it, the interface returns times and per-request outcomes and no results, `create(context)` receives no configuration, and a session takes one adapter per project name. Step 12 extends the interface; `### Configurations, closeness and screening` holds the design.
- **Result records.** `bench/harness/records.py` defines the layout and checks a record before it is written. The status of a record is `timed`, `dry`, `cannot_meet_token_rule`, `cannot_run` or `does_not_take_part`. `python3 -m bench.harness.records --check <file or directory>` checks single records and reads every `*.json` below a directory as a result record, so a directory of result records holds nothing else. Closeness records and selection records therefore lie in directories of their own. No file of step 4 tests that every pair of model and project has a record; step 18 adds it.
- **Frozen files.** A path in `FROZEN.sha256` is relative to the directory that holds the file. `python3 -m bench.harness.frozen --check <directory>` also fails on a `requests.jsonl` below the directory that the file does not name. As step 4 built it, the check reads a named file with the request reader only when the file is called `requests.jsonl`; every other named file is hashed and not read. Step 10 extends the check to the check sets (`### What steps 7, 8 and 9 built, and what later steps fit`).
- **Standard library only below `bench/harness/`.** `bench/harness/tests/test_stdlib_only.py` reads every `*.py` below `bench/harness/`, the adapters and the tests included, and allows imports of the standard library and of `bench` alone, plus `mlx` in `probes/readers_probe.py` and nowhere else. The rule follows from how the harness runs: `make bench-selftest` and `python3 -m bench.harness.protocol` run under the system `python3`, which has no third-party package of the harness environment. Code that needs one runs under `bench/.venv/bin/python` and lives outside `bench/harness/`; step 7's `bench/tools/request_sets.py` is the first such module, and `### What steps 7, 8 and 9 built, and what later steps fit` fixes the rule for the rest.
- **Readers.** The probe of step 4 (`bench/results/probes/readers.json`) confirmed that `accumulatedGPUTime` counts nanoseconds and that the peak footprint counts GPU allocations: a GPU buffer of 512 MiB raised it by 512 MiB. The footprint leaves out the clean pages of a mapped file, which the resident size counts: a mapping of 256 MiB that was read in full raised the footprint by 131 264 bytes and the resident size by 256 MiB. One finding goes beyond the report: the resident size did not count the GPU buffer, which the CPU never touched, and grew by 131 072 bytes. Not probed: a GPU buffer created without a copy over a mapped file. Step 20 probes that case, and the open question on the memory reading rests on both probes.
- **Machine checks.** One reading of the idle-GPU check showed 98 percent with no harness load running and 0 percent two seconds later. Step 12 changes the check to wait, before the first timed run it gates, which is a screening run of step 14.

### What steps 7, 8 and 9 built, and what later steps fit

Read in the committed files at `7ffb80a` on 2026-11-09. Where this section and a file differ, the file governs.

- **Where Python that imports a third-party package lives.** Two classes of Python exist under `bench/`, told apart by the interpreter that runs them, and the test of step 4 enforces the line between them. Code under `bench/harness/` runs under the system `python3` and imports the standard library and `bench` only. Code that imports torch, transformers, tokenizers, wtpsplit, mlx or another package of the harness environment runs under `bench/.venv/bin/python` and lives outside `bench/harness/`: under `bench/tools/` when it runs outside the timed sessions, as `request_sets.py` does, and in a runner directory of its own when it is the process a session times, as `bench/ort-go/`, `bench/llamacpp/` and `bench/asima-go/` are for the other projects. The reference runners of steps 10 and 11 are therefore `bench/tools/reference/`, tested by `make request-sets-selftest`, which already runs every test under `bench/tools/tests/` with the venv's Python; the children of the MLX adapters of steps 16 and 17 are `bench/mlx/`. The one module of the reference work that the harness itself reads, the raw-results format, is standard library only and lies flat in the harness as `bench/harness/raw.py`; the plan as approved placed it at `bench/harness/reference/raw.py`, and with the runners gone from the harness the subpackage has no reason to exist. An adapter below `bench/harness/` starts its venv-side child with `bench/.venv/bin/python -B -m bench.<package>.<module>` and imports nothing from it. `test_stdlib_only.py` stays as step 4 wrote it; no file is exempted from it.
- **Request-set tool.** `bench/tools/request_sets.py` imports `tokenizers` and `transformers` inside the functions that count and render, and `make request-sets` runs it with `bench/.venv/bin/python`. Step 8 therefore depended on step 6 in practice, and its `Dependencies:` line now says so.
- **Where a file lies** is one function, `Manifest.location` in `bench/harness/manifest.py`, as step 7 built it: `models/<dir>/<path>` for a file of the model, also for one from another repository; `models/<dir>/ort/<path>` for a fetched comparison file; the root's directory for a comparison file read in place.
- **Facts file, `sources`.** The tool writes under `sources` every page that a block's `documents` name, with SHA-256 and fetch date, whether or not the stream drew a unit from it: a block names its documents in order, and a stream reaches the next act only when the one before it is used up. Which pages supplied text is read from the `spans` of the requests, and each `STATEMENT.md` of step 8 shows it in its column "Text in this set". The plan states the key's meaning as it is and corrects no tool: the facts files and statements are written, and a narrower `sources` would carry no information the `spans` do not.
- **Extraction rule.** The paragraph extraction of `bench/tools/eurlex_units.py` lets the last article of a page run into the annexes, so the article-sized unit that `units --unit article` lists last for a page is not an article (for D5 the paragraphs 1080 to 1251, `bench/checksets/SOURCES.md`). The check sets avoid it. No later step of this plan uses `units --unit article`; a check set or request set built anew after a ruling would, and must not take the last article of a page as a unit.
- **Check-set files and their shapes.** `bench/checksets/closeness/<dir>.jsonl` and `bench/checksets/generation/<dir>.jsonl` are files of request lines in the format of `## Data Structures`, which the request reader of step 4 reads; the generation files carry `max_tokens` 256 and `temperature` 0 on every line. `bench/checksets/chat/conversations.jsonl` and `bench/checksets/tokenizer/texts.jsonl` have shapes of their own, documented in `bench/checksets/SOURCES.md` and stated in `## Data Structures`; step 10 gives the harness a reader for each (`bench/harness/checksets.py`), and the runners of steps 10 and 11 read the files through it. `bench/checksets/FROZEN.sha256` names all thirteen files.
- **What the frozen check covered at step 9.** The check hashed every file `bench/checksets/FROZEN.sha256` names and read none of them with a reader, because it reads a named file only when it is called `requests.jsonl`. Step 10 extends the check: a named file is read with the reader its path selects, `requests.jsonl` anywhere and every file under `closeness/` and `generation/` with the request reader, `tokenizer/texts.jsonl` and `chat/conversations.jsonl` with the readers of `bench/harness/checksets.py`; and every `*.jsonl` below a frozen directory has to be named, not only `requests.jsonl`. Step 12 is the first step that reads a check set in a measurement, so the extension stands before it.
- **Byte-identical files across models.** Two models that share a vocabulary and a limit get the same bytes from the tool: the closeness check sets of sat-3l-sm and xlm-roberta-base-mapa_coarse-ner are one file twice, and so are those of bge-m3 and snowflake-arctic-embed-m-v2.0; the request sets of all-MiniLM-L6-v2 and bge-small-en-v1.5 are byte-identical, and so are those of bge-m3 and snowflake-arctic-embed-m-v2.0 (the hashes in the two `FROZEN.sha256` files). A hash of a check set or a request set identifies the bytes and never the model. Every record that carries such a hash (closeness, selection and result records) also names the model, and every check joins on the model name and compares the hash with the one `FROZEN.sha256` holds for that model's file. Equal hashes under two models are expected and are no finding.
- **Default system message of the 14B template.** `chat_template.jinja` of ministral-3:14b holds the publisher's default system message in the template text itself (`default_system_message`, read on 2026-11-09) and inserts it, about 520 tokens, when the first message is not a system message. Every generation check prompt of the 14B model therefore carries a system message, so that the twelve short prompts stay under 512 tokens; four prompts of the 9B set carry none. The path without a system message is exercised for the 14B template by the chat conversations alone (five of fourteen carry no system message), and asima's interpreter reads the default text from the template file, which the manifest fetches; the omitted `SYSTEM_PROMPT.txt` is not needed for it, and step 11 records whether the two texts agree.
- **Repeated paragraphs in a check set.** For Qwen3-Embedding-0.6B the paragraph cursor started over once, so the long texts of the band 4096 to 8191 downward reuse paragraphs that its over-limit text also holds (`SOURCES.md`); D5 supplies about 130 k tokens against a demand of 153 k. No two texts of a file are equal, but a runner relies on neither property: it processes the texts of a check set in file order, one result per text, and deduplicates nothing.

### What we verified on the reference machine, and what we assume

| Item | State on 2026-11-09 | Basis |
|---|---|---|
| Machine | Apple M2 Max, 64 GiB, macOS 27.2, on mains power | `sysctl`, `sw_vers`, `pmset` |
| C and Objective-C | Apple clang 21.0.0, Xcode 27.2 | verified |
| Offline shader compiler | **Not installed.** `xcrun metal` reports a missing Metal Toolchain | verified |
| Shader compilation at run time | Works without that toolchain (`newLibraryWithSource`, 9 to 80 ms for a small library) | verified by probe |
| Metal device | Unified memory; largest single buffer 38.9 GiB; recommended working set 51.8 GiB | verified by probe |
| Rust | rustc, cargo, clippy, rustfmt 1.97.1 installed; the default toolchain is 1.80.0 | verified |
| Go | 1.26.0, cgo enabled | verified |
| Python | 3.11.8 with torch 2.11.0, transformers 5.6.0, sentence-transformers 5.3.0, tokenizers 0.22.2, mlx 0.31.2, mlx-lm 0.31.3, onnxruntime 1.24.4; `uv` 0.10.10 | verified |
| Ollama | 0.40.0 with `qwen3.5:9b` (nvfp4, MLX runner) and `ministral-3:14b` (Q4_K_M, llama.cpp runner) already pulled; the second tag holds two variants for two runners; 0.40.15 is published. `ollama list` and `/api/tags` show `ministral-3:14b` once per variant, with the IDs `129e04c05b56` and `ea48518bc8c1`. `ollama show qwen3.5:9b` prints no runner line; `details.runner` of `/api/show` and `/api/tags` names it | verified (`ollama list`, `ollama show`, `/api/tags`, `/api/show`); report of step 1, `### (d) The comparison projects` |
| ONNX Runtime as ax-k2-1 ships it | 1.25.0; the library's SHA-256 equals ax-k2-1's pin. The `onnxruntime` 1.24.4 of the system Python is not the comparison project | report of step 1, `### (a) How ax-k2-1 calls each model today` |
| llama.cpp | **Not installed**; the release current on 2026-11-09 is `v0.9.0`, commit `cd959bae` | verified; report of step 1, `### (d) The comparison projects` |
| wtpsplit (reference for sat-3l-sm), mlx-embeddings | **Not installed** | verified |
| System-wide GPU utilisation without `sudo` | Readable through `ioreg` | verified |
| Free disk space | 285 GiB | verified |
| Per-process GPU time and peak memory without `sudo` | Readable: `accumulatedGPUTime` per process through `ioreg`, peak footprint through `proc_pid_rusage`. The probe of step 4 confirmed the unit of the first, nanoseconds, and what the second counts; it also found that the resident size leaves out a GPU buffer the CPU never touched | report of step 1, `### (f) Reading GPU use and peak memory`; `bench/results/probes/readers.json` |
| SIMD-group matrix functions on the M1's GPU | Not checked | assumption; step 21 establishes it |
| llama.cpp and MLX support for each model's architecture | Not checked | step 14 to 17 establish it per model |

### Model facts read from the publishers' files

We read `config.json`, the file list and the head of `tokenizer.json` of every model at the revision shown. Sizes are in MiB or GiB of the weight files only.

| Model | Repository at revision | Weights as published | Architecture | Tokenizer |
|---|---|---|---|---|
| all-MiniLM-L6-v2 | `sentence-transformers/all-MiniLM-L6-v2` at `1110a243` | safetensors, 87 MiB, fp32 | BERT, 6 layers of width 384, mean pooling | WordPiece, lower-casing normaliser |
| bge-small-en-v1.5 | `BAAI/bge-small-en-v1.5` at `5c38ec7c` | safetensors, 127 MiB, fp32 | BERT, 12 layers of width 384, CLS pooling | WordPiece, lower-casing normaliser |
| multilingual-e5-base | `intfloat/multilingual-e5-base` at `d1287505` | safetensors, 1 061 MiB, fp32 | XLM-RoBERTa, 12 layers of width 768, mean pooling | Unigram, precompiled character map |
| bge-m3 | `BAAI/bge-m3` at `5617a9f6` | **`pytorch_model.bin` only**, 2 166 MiB, fp32 | XLM-RoBERTa, 24 layers of width 1 024, 8 194 positions, CLS pooling | Unigram, precompiled character map |
| snowflake-arctic-embed-m-v2.0 | `Snowflake/snowflake-arctic-embed-m-v2.0` at `95c27414` | safetensors, 1 165 MiB, fp32 | GTE encoder, 12 layers of width 768, **rotary positions**, packed query-key-value weights, 8 192 positions, CLS pooling, **768 dimensions**; a cut to 256 is an optional shortening (`matryoshka_dimensions`) that ax-k2-1 does not use | Unigram, precompiled character map |
| Qwen3-Embedding-0.6B | `Qwen/Qwen3-Embedding-0.6B` at `97b0c614` | safetensors, 1 136 MiB, bf16 | Qwen3 decoder, 28 layers of width 1 024, grouped-query attention, last-token pooling | Byte-level BPE, NFC |
| sat-3l-sm | `segment-any-text/sat-3l-sm` at `137da054` | safetensors, 815 MiB, fp32 | XLM-RoBERTa with a token-label head, 3 layers of width 768; reference code is wtpsplit | **None in the repository**; the base model's (`FacebookAI/xlm-roberta-base`), Unigram |
| xlm-roberta-base-mapa_coarse-ner | `dmargutierrez/xlm-roberta-base-mapa_coarse-ner` at `79a4e9c0` | **`pytorch_model.bin` only**, 529 MiB, bf16 | XLM-RoBERTa with a token-label head, 13 labels | Unigram, precompiled character map |
| bge-m3-zeroshot-v2.0-c | `MoritzLaurer/bge-m3-zeroshot-v2.0-c` at `705510df` | safetensors, 1 083 MiB, **fp16** | XLM-RoBERTa with a sequence-label head, 24 layers of width 1 024, 2 labels | Unigram, precompiled character map |
| qwen3.5:9b | `Qwen/Qwen3.5-9B` at `c2022362` | 4 safetensors shards, 18.0 GiB, bf16 | **Hybrid**: 32 layers of width 4 096, of which 24 are linear-attention layers (gated delta rule with a causal convolution) and 8 are attention layers; a vision tower we do not load | Byte-level BPE, NFC; `chat_template.jinja`, 7 756 bytes |
| ministral-3:14b | `mistralai/Ministral-3-14B-Instruct-2512-BF16` at `3cea74c1` | 6 safetensors shards, 26.0 GiB, bf16 | Mistral decoder, 40 layers of width 5 120, grouped-query attention, rotary positions with scaling; a vision tower we do not load | Byte-level BPE without normaliser, own split pattern, 1 000 special tokens; `chat_template.jinja`, 11 913 bytes |

The following findings change what the spec assumed and are carried into the steps.

- **Two encoder models publish no safetensors file.** The spec's stop condition "No usable original" was met for bge-m3 and the named-entity model before any work started. We filed it as decision `261109-1644-two-models-publish-no-safetensors-does-version-1-read-pytorch-checkpoints-or-drop-them.md`. The user answered it on 2026-11-09 with option 1: asima gets its own reader for PyTorch checkpoint archives (step 36), and both models stay in version 1.
- **The uncompressed original of the 14B model is a separate repository.** `mistralai/Ministral-3-14B-Instruct-2512`, the repository ax-k2-1's configuration cites, holds the publisher's own 8-bit float compression (14.6 GiB). The uncompressed weights are in the repository with the suffix `-BF16`. We take that one as the reference and list the reading for confirmation.
- **The 9B model is not a plain decoder.** Three of every four layers are linear-attention layers with a recurrent state. They need their own GPU routines (step 51) and a third decoder code path (step 52).
- **Every Unigram tokenizer carries its normalisation rules inside `tokenizer.json`**, as a precompiled character map. For that family no normalisation table of our own is needed, only a reader for the map and grapheme segmentation.
- **ax-k2-1 calls every encoder with one text per call.** Eleven of its tasks on the 14B model send a strict response schema, which the spec puts out of scope, and the others send none. The one task whose prompt and completion sizes ax-k2-1 records is a schema task. Both facts shape the request sets, and the second is an open question below.

### Workload shape read from ax-k2-1

The table summarises the report of step 1, `261109-1831-request-sets-and-comparison-protocol.md`, `### (a) How ax-k2-1 calls each model today`, which carries the citations into ax-k2-1 at commit `a3c49958` and governs where this summary is shorter. Nothing in ax-k2-1 was changed, and none of the excluded files was read. Four entries differ from the plan as approved; they are items 1 to 4 of the report's `### Disagreements and defects`.

| Model group | How ax-k2-1 runs it today |
|---|---|
| Embedders | ONNX Runtime 1.25.0 through `yalue/onnxruntime_go` v1.28.0, default session options, int8 model file, tokenizer through `daulet/tokenizers` v1.27.0. `EmbedBatch` loops over single texts with tensors of shape `[1, seq]`. Chunks are packed to a target of 200 and **at most 256 tokens**; a text over the model's cap is **refused, never shortened**. The active embedder is snowflake-arctic-embed-m-v2.0 with 768 dimensions, a cap of 512 tokens and the prefix `query: ` for queries. Three more are configured and not active: all-MiniLM-L6-v2, bge-small-en-v1.5 and multilingual-e5-base. **The tokenizer file of all-MiniLM-L6-v2 pads every text to 128 tokens**, and ax-k2-1 keeps that padding |
| Sentence boundaries | Same runtime; the text is tokenised without special tokens by the tokenizer of `xlm-roberta-base`; windows of 510 tokens advanced by 256, each wrapped in the two special tokens and run in its own call |
| Named entities | Same runtime and tokenizer file; windows of 510 tokens advanced by 128, one window per call |
| Zero-shot classifier | Same runtime; one premise and hypothesis pair per call, two hypotheses per sentence, at most 512 tokens per pair, a longer pair is refused |
| ministral-3:14b | Ollama's OpenAI-compatible endpoint; Q4_K_M on the llama.cpp runner; temperature 0, `reasoning_effort` `none`, `max_tokens` 4 096; a strict response schema on eleven tasks, **none on the others**; measured prompt 11 497 tokens, completion mean 857 tokens |
| qwen3.5:9b | Same endpoint; nvfp4 on Ollama's MLX runner; temperature 0, thinking off, never a schema, `max_tokens` 8 192; measured prompt 1 179 tokens, completion mean 1 586 tokens |
| Ollama server | **The class `local-32gb`**, which ax-k2-1's loader keeps on the reference machine (its threshold is 32 GiB of physical memory): `OLLAMA_CONTEXT_LENGTH=32768` and no other variable |

## Approach

### One rule for the order

The staged comparison makes every piece of built work a bet on a lead that may not exist. We therefore sequence by cost of evidence. The baseline comes first because the user ordered it so. The GPU routines and a synthetic forward pass with random weights come next: they give a lower bound on asima's time per model before any tokenizer, reader or model path exists. One small model family is then built end to end and compared. Breadth follows only after that comparison, and the generation part only after the encoder part.

```mermaid
flowchart TD
  P0["Ground work: protocol, harness, models, request sets, references (steps 1 to 11)"]
  P1["Baseline of the four comparison projects (steps 12 to 19)"]
  G1{"Does a competitor exist for every model?"}
  P2["GPU routines and synthetic bounds (steps 20 to 24)"]
  G2{"Feasibility assessment, step 25: is a lead ruled out for a model?"}
  P3["First encoder models end to end (steps 26 to 31)"]
  G3{"Interim comparison, step 32: lead?"}
  P4["Encoder breadth, one interim comparison per model family (steps 33 to 43)"]
  G4{"Encoder part comparison, steps 44 and 45: lead for every model?"}
  P5["Generation part (steps 46 to 55)"]
  G5{"Generation part comparison, steps 56 and 57: lead for both models?"}
  P6["Documentation and closing audit (step 58)"]
  U["User decides: continue, rebuild as a thin layer, or end"]
  P0 -->|request sets and references exist| P1
  P1 -->|figures recorded| G1
  G1 -->|yes| P2
  G1 -->|no, for a model| U
  P2 -->|bounds recorded| G2
  G2 -->|not ruled out| P3
  G2 -->|ruled out for a model| U
  P3 -->|first models timed through Go| G3
  G3 -->|yes| P4
  G3 -->|no| U
  P4 -->|every encoder model passes closeness| G4
  G4 -->|yes| P5
  G4 -->|no| U
  P5 -->|the generative models generate| G5
  G5 -->|yes| P6
  G5 -->|no| U
```

The edge from the baseline to the GPU routines is the user's order, not a technical dependency. Where the user answers "continue" at a gate, the work resumes at the phase the gate guards. The chain is total: every phase follows all earlier ones, so a step's dependency on a step of an earlier phase is carried by the chain and has no edge of its own. The gates G2 and G3 are this plan's additions to the halts the spec defines (G4, G5); they bind nobody mechanically and are carried into `## Where this work stops`.

### Structure of the runtime

```mermaid
flowchart TB
  subgraph Callers["Callers"]
    CProg["C program"]
    GoProg["Go program"]
  end
  subgraph Iface["Published interfaces"]
    GoPkg["Go package asima, cgo"]
    CHdr["C interface asima.h"]
  end
  subgraph Pipe["Request pipelines, CPU"]
    EncPipe["Encoder pipeline: batch, pack, pool, label"]
    GenPipe["Generation loop: choose token, stop, stream"]
  end
  subgraph Text["Text handling, CPU"]
    Tok["Tokenizers: WordPiece, Unigram, byte-level BPE"]
    Tmpl["Chat template interpreter"]
    Uni["Unicode tables"]
  end
  subgraph Models["Model paths, one per architecture"]
    Paths["BERT and XLM-RoBERTa, GTE, Qwen3, Mistral, Qwen3.5"]
    Load["Weight readers and memory check"]
  end
  subgraph Gpu["GPU layer"]
    Rout["GPU routines, Metal Shading Language"]
    Host["Metal host module, Objective-C"]
  end
  Metal["Metal"]
  GoProg -->|calls| GoPkg
  CProg -->|calls| CHdr
  GoPkg -->|cgo| CHdr
  CHdr -->|encoder requests| EncPipe
  CHdr -->|generation requests| GenPipe
  CHdr -->|load and release| Load
  EncPipe -->|text| Tok
  GenPipe -->|text and ids| Tok
  GenPipe -->|conversation| Tmpl
  Tok -->|character classes| Uni
  EncPipe -->|token ids| Paths
  GenPipe -->|token ids| Paths
  Load -->|mapped weights| Paths
  Paths -->|encode passes of| Rout
  Rout -->|compiled and dispatched by| Host
  Host -->|commands| Metal
```

Dependencies run downward only. The measurement harness is not in the diagram: it stands outside the runtime, calls the Go package like any caller, and is the only place where third-party software runs. Accelerate does not appear either. As planned, the shipped runtime makes no Accelerate call; the tests use `cblas_sgemm` as the CPU reference for the GPU routines. A CPU step that a measurement shows to gain from Accelerate is added then and listed, as C2 and C3 require.

### Division of work between GPU and CPU

| Stage | Runs on | Reason |
|---|---|---|
| Tokenisation, chat-template rendering | CPU, in parallel over the texts of a request | Branching string work with no GPU form |
| Sorting by length and packing sequences | CPU | Bookkeeping; decides what the GPU never has to compute |
| Embedding lookup, linear maps, attention, norms, activations, pooling, normalisation, label heads, output head | GPU | The arithmetic of every model |
| Choice of the next token | CPU, on logits read from shared memory | Proposed; step 53 measures it against a GPU form and lists it with the figure |
| Stop sequences, decoding ids to text, streaming | CPU | String work |

The spec demands that each CPU step is listed with the measurement that justifies it. Steps 43 and 55 produce that list from stage timers.

### GPU routines

The routines are shader functions in the Metal Shading Language, kept as source files, embedded in the library and compiled when a model loads. Compilation at run time is forced today, because the offline compiler is not installed, and it lets us specialise a routine with the model's dimensions as compile-time constants. Model loading time is reported and does not decide, so the cost is acceptable. All Metal objects live in one Objective-C module; Rust sees a flat interface: open device, create buffer, wrap mapped memory as a buffer without copying, compile, begin a pass, dispatch, commit, wait.

The speed argument rests on the design choices below, and each is tested by measurement in steps 23, 24 and 32 before breadth is built on it.

- **No padding.** A request's token sequences are concatenated into one packed batch with a table of extents. Attention reads the extents, so no padded position is ever computed. inference: a project that batches by padding computes those positions; whether a comparison project does is not established and shows only in the measurements.
- **Few dispatches per layer.** A fixed architecture lets us fuse what a general framework dispatches separately: linear map with bias and activation, residual add with normalisation, attention scores with softmax and value product. At batch size 1 the one benchmark the analysis found shows no GPU advantage, and its source attributes that to dispatch overhead (A.6); inference: fewer dispatches are where a fixed architecture can gain at small sizes.
- **Weights used where they lie.** Weight files are memory-mapped and wrapped as GPU buffers without a copy. bf16 weights are read inside the shader by reinterpreting their bits as the upper half of a 32-bit float, which is exact. inference: the language has no bf16 type but has the bit cast; step 21 tests the read against a CPU conversion.

| Routine | Purpose | Used by | Checked against |
|---|---|---|---|
| `linear` | Matrix product with bias, optional fused activation; fp32, fp16 and bf16 weights | Every model | `cblas_sgemm` and scalar code |
| `embed_sum_norm` | Token, position and type lookup with normalisation | BERT, XLM-RoBERTa, GTE | Scalar code |
| `attention_packed` | Self-attention over a packed batch; optional rotary positions, optional causal mask, grouped keys | Encoders, Qwen3 embedder | Scalar code |
| `norm_residual` | Layer norm or RMS norm with residual add | Every model | Scalar code |
| `pool_normalise` | CLS, mean or last-token pooling, unit length, cut to a dimension | Embedders | Scalar code |
| `qlinear` | Matrix product on group-quantised weights, vector and matrix form | Generative models | Dequantised `linear` |
| `attention_cached` | Attention with a preallocated key-value cache, for prompt and for single tokens | Mistral, Qwen3.5 attention layers | Scalar code |
| `gated_mlp` | The gated feed-forward block of the decoders, fused | Qwen3, Mistral, Qwen3.5 | Scalar code |
| `gdn_conv`, `gdn_recurrence`, `gdn_gated_norm` | Causal convolution, the gated delta rule as a loop over time inside the shader, gated norm | Qwen3.5 linear-attention layers | Scalar code following the reference implementation |

Correctness is checked level by level, and the first encoder model is brought up through every level before a second model is added. Each routine is tested against a CPU reference on random inputs, including lengths of one and sizes that do not fill a tile (steps 21, 22). The model path is tested layer by layer against hidden states recorded from the publisher's reference implementation for three texts, which names the first layer that deviates (step 30). The complete model is tested with the C7 thresholds on the full check set (step 30 onward). Activations start in fp32; fp16 is switched on per model only where the C7 test still passes (step 32).

### Text handling without third-party code

One reader loads `tokenizer.json` into a pipeline of typed stages: normaliser, pre-tokeniser, model, post-processor, decoder. Each stage type the models of the model set use is implemented once. A stage type or a split pattern the code does not know is a load error that names it. The split patterns of the BPE tokenizers (Qwen3, Qwen3.5 and the 14B model's) are implemented as hand-written scanners selected by exact comparison with the pattern string in the file; we do not write a regular-expression engine. The decision mirrors the spec's rule for models: fixed code paths, no generic interpreter.

Unicode data comes from tables generated out of the Unicode Character Database by a project tool. The reference tokenizer's components do not share one Unicode version, so every consumer names the version its reference component uses, and the generator emits tables per version. Operating-system text services are not used: their data changes with the macOS release, and token ids must not.

The chat-template interpreter covers the constructs the published templates of the generative models contain: `set`, `namespace`, macros with keyword arguments, `if`, `for` with the `loop` variables, slices, string methods, the filters and tests they use, whitespace control and `raise_exception`. It parses each of them completely. Branches that only tool definitions or images reach are parsed and raise a named "not in version 1" error when evaluated, because the interface offers neither.

### Weight precision and compression

The encoders run on the published weights. For the generative models, decoding is limited by memory traffic, as the sketch already notes for single-token products: each generated token reads every weight once. Ollama runs the generative models at four to five bits per weight (nvfp4 and Q4_K_M), so asima at 16 bits per weight would read three to four times as much per token. inference: the bound is reasoned here and measured in step 24. A lead on generation therefore needs weights compressed to about the competitor's size, and whether such weights are admissible depends on the open decision about closeness. Step 24 measures the bound per weight size, steps 15 and 17 measure the agreement of each compressed comparison file with the original, and step 25 puts both in front of the user. Step 54 then builds asima's own compression from the originals, to the ruling the user gave.

### Interfaces

The C interface uses opaque handles and returns a status from every function, with an error object the caller inspects and frees. A panic or an Objective-C exception is caught at the boundary and becomes an error value. Streaming is pull-style: the caller asks for the next piece of text, so no call ever runs from C into Go. Calls on one model from several threads are correct by construction: tokenisation runs outside any lock, and GPU passes of one model are submitted one after another.

### Measurement harness

The harness is Python, plus one Go program that runs ONNX Runtime exactly as ax-k2-1 does. Every project is timed in its own process around the request loop, in process where the project allows it, so that no competitor is charged a network round trip it does not need. Ollama is the exception by its nature, and ax-k2-1 uses it over HTTP as well. Result files written by the harness are machine output and are committed unedited by the executor that ran it; hand-authored data (the set descriptions, check sets, the model manifest) belongs to the data-implementer.

The harness proper, everything below `bench/harness/`, runs under the system `python3` and imports the standard library only; a test of step 4 holds it to that. Python that needs a third-party package runs under `bench/.venv/bin/python` and lives outside the harness: the reference runners under `bench/tools/reference/`, the MLX children under `bench/mlx/`, the request-set tool under `bench/tools/`. An adapter starts such a program as its child and parses what it returns. asima is a project of the harness like the four others from step 31 on: `bench/harness/adapters/asima.py` drives the Go timing runner, returns results and scores through the same calls as the comparison adapters, and asima's closeness records lie beside theirs (`### Configurations, closeness and screening`, "asima as a project of the harness").

The request sets stand between the two kinds. Every length in them is defined in tokens of a model's own tokenizer, so about 1 456 texts per embedder cannot be cut by hand. The code-implementer therefore writes one tool that cuts the source pages into units, counts and packs (step 7). The data-implementer writes the set descriptions, runs the tool, checks its output against the specification and freezes it (step 8).

### Rules the report of step 1 fixes for several steps

The report `261109-1831-request-sets-and-comparison-protocol.md` is the specification of the request sets and of the comparison protocol. We do not restate it; each step below names the sections it takes in a `Source:` line. Six rules bind several steps at once.

- **Requests.** One request is one logical operation of ax-k2-1, and requests are issued one after another. Every project receives the same requests as text and may batch inside a request; the ONNX Runtime runner calls the model once per text, because ax-k2-1 does (`### Overview`).
- **Lengths.** Every length is counted with the model's own reference tokenizer. No embedder text exceeds 256 tokens and no token-label text exceeds 510, so the timed sets need neither windowing nor shortening (`### (b) Request-set specifications`, b.0 to b.3).
- **Token rule.** For every request every project generates exactly `max_tokens` tokens, 857 for ministral-3:14b and 1 586 for qwen3.5:9b. A timed run counts only if every request met the rule, and no time is scaled by a token count. llama.cpp, MLX and asima run with the end-token stop disabled; Ollama offers no such switch on the endpoint ax-k2-1 uses, so there the count rests on requests that ask for far more text than the limit (`### (c) The rule for the number of generated tokens`).
- **Versions.** ONNX Runtime and Ollama stay at the versions ax-k2-1 runs, 1.25.0 and 0.40.0. llama.cpp and MLX are taken at the version current on the day their step runs and again on the day of each part comparison. The split is our reading of two statements of the spec that contradict each other when read alone: `## Measurement protocol`, step 4, and `## User Decisions Pending`, item 6 (`### Disagreements and defects`, item 5).
- **Session.** Every project stays loaded for the whole session while the summed memory figures of the warm-up runs are at most 48 GiB. Above that, each round loads a project, sends the first request once untimed, takes the timed run and unloads. The record names the mode (`### (d) The comparison projects`, "The session"). The report names no figure. Step 4 fixed it in `bench/harness/protocol.py`: a project's figure is the larger of its peak footprint and its resident size, read after its warm-up run. The projects are loaded one after another during the warm-up and the mode is decided on the running sum; the moment the sum passes the limit, everything is unloaded and each further project is warmed up alone. The record carries the figure of each project, the sum and the limit. The probe of step 4 showed that the larger of the two can undercount a process that maps files and also holds GPU buffers. For this rule the limit leaves 16 GiB of the machine's 64 GiB as a margin. Nothing in the harness detects a session that swapped.
- **Closeness of the comparison configurations.** It is measured once per configuration, outside the timed session. ONNX Runtime and Ollama are taken as ax-k2-1 runs them whatever the figure. llama.cpp and MLX run in the fastest candidate that passes (`### (d) The comparison projects`, "Choosing the configuration"; `### (e) Measuring closeness`). The next section says how the harness measures, chooses and records.

### Configurations, closeness and screening

The harness core of step 4 times one adapter per project. It returns no result, names no configuration and runs ten rounds only. The third revision adds the missing machinery once, in step 12, so that steps 14 to 17 implement its calls and write no measuring or record code of their own. The later additions to the core are each owned by one step: the check-set readers and the extended frozen check (step 10), the reader of the reference continuations (step 15, because step 11 writes them), the comparison form of the check and the `compare` rule (step 32), the memory module (step 43) and the verdict for generated text (step 54). One notion carries the design. A **configuration** is a named setting of one project for one model: a candidate of llama.cpp or MLX for an encoder model, a rung of a ladder for a generative model, or the single way in which ONNX Runtime, Ollama and asima run a model, which has the name `default`.

```mermaid
flowchart LR
  subgraph Inputs["Frozen inputs and references"]
    CS["Check set"]
    REF["Reference record"]
    RS["Request set"]
  end
  subgraph Project["Adapter module of one project"]
    CAND["candidates, the names of its configurations"]
    AD["Adapter built for one configuration"]
  end
  subgraph Choice["Command configurations, per model and project"]
    CL["Closeness of each candidate"]
    SC["Screening with one warm-up and three runs"]
  end
  subgraph ChoiceRecords["Records of the choice"]
    CR["Closeness record per configuration"]
    SR["Selection record per model and project"]
  end
  subgraph Timing["Full protocol"]
    RUN["Protocol runner, one session per position"]
    RR["Result record that names the configuration"]
  end
  CHK["baseline-check"]
  CAND -->|names| CL
  CS -->|texts| CL
  REF -->|compared with| CL
  AD -->|results on the check set| CL
  CL -->|figures and verdict| CR
  CL -->|candidates that pass| SC
  RS -->|requests| SC
  AD -->|three run times| SC
  SC -->|lowest median| SR
  CL -->|every candidate where the kind has no verdict| SR
  SR -->|selected configurations| RUN
  RS -->|requests| RUN
  AD -->|ten timed runs| RUN
  RUN -->|writes| RR
  RR -->|configuration that was timed| CHK
  CR -->|closeness of that configuration| CHK
  SR -->|what had to be timed| CHK
```

The diagram reads from left to right. The command `configurations` takes the names of a project's candidates, has the adapter of each run the check set and compares the results with the reference record, which gives one closeness record per configuration. Candidates that pass are screened: the adapter of each runs the request set three times after a warm-up, and the lowest median enters the selection record. Where the kind of result has no verdict, every candidate enters it. The protocol runner takes the selected configurations from that record, times the adapter of each on the same request set under the full protocol and writes a result record that names the configuration. `baseline-check` holds every result record to the closeness record of its configuration and to the selection record.

**What the adapter interface gains.** Every addition has a default, so the adapters and the tests of step 4 stay valid as they are. The statement is an inference from reading the tests, and step 12 confirms it with `make bench-selftest`.

| Addition | Where | Meaning |
|---|---|---|
| `configuration` on `AdapterContext`, `None` by default | `bench/harness/adapters/base.py` | The name `create(context)` builds the adapter for. A project without candidates receives `None` |
| `configuration` on `Adapter`, `default` by default | same file | The name the adapter runs in. The runner writes it into the result record and refuses an adapter that names another configuration than the one asked for |
| `candidates(context)`, an optional function beside `create(context)` | the project's adapter module | The names of the project's configurations for the model in a fixed order, for a ladder the smallest weights first. A candidate may stand in for another project: its closeness is recorded under that project's name, and it is never timed |
| `NeedsConfiguration`, a third exception of `create(context)` | `bench/harness/adapters/base.py` | Raised by a project with candidates that receives no name. The runner stops before any load and names `make configurations` |
| `Adapter.results(requests)`, optional | same file | Encoder kinds: the result of every text or pair of the requests, in order, in the types of `bench/harness/raw.py` |
| `Adapter.most_likely_tokens(sequences)`, optional | same file | Generation: for each sequence of prompt ids followed by continuation ids, the most likely token at every position of the continuation |

**Closeness.** `bench/harness/closeness.py`, standard library only, turns the results of a configuration and the reference record into a closeness record, by points 2 to 6 of the procedure in the report's `### (e) Measuring closeness`. A closeness check set of an encoder model is a file of request lines (step 9). The request reader of step 4 reads it, and the adapter takes it through `results` as it takes a request set through `run`, so the results come from the same adapter that is timed. The module reads the reference through `bench/harness/raw.py` (step 10) and stores the configuration's results in the same format under `build/closeness-raw/`, which git ignores; the closeness record carries the hash of that file. The raw results stay out of git because their size is not established: we estimate between a third of a megabyte and three megabytes per embedder candidate, depending on the vector width and on the file layout step 10 chooses. For the encoder kinds the module applies the thresholds of C7 and writes the verdict `pass` or `fail`. For generated text it writes the three figures of the report and the verdict `none`, until step 54 supplies the test the user ruled. A text the reference did not answer in full, which is the text over the limit, stays out of the figures and is reported apart with what the configuration did with it. A text the reference answered and the configuration did not counts as failing its criterion.

**Choosing.** `bench/harness/configurations.py` is the command behind the new target `configurations`. For one model and project it measures the closeness of every candidate, or of the single configuration where the adapter module has no `candidates`. A project whose adapter offers no results call gets no record from its own run; that is Ollama, whose files are measured through a candidate of llama.cpp or MLX that stands in for it. The command then chooses, in two cases that are disjoint and complete because the kind of result is a fact of the model.

- **The kind has a verdict**, which holds for the three encoder kinds, and for generated text from step 54 on. A candidate drops out when the project cannot run it, when its verdict is `fail` or when its closeness could not be measured. The remaining candidates are screened, and the one with the lowest median is selected. A single remaining candidate is selected without a screening.
- **The kind has no verdict**, which holds for generated text until the user has ruled. No candidate can be called the fastest that passes. A candidate drops out only when the project cannot run it, and every remaining one is selected, in the order `candidates` gives.

The command writes one selection record per model and project with candidates. The record holds every candidate with its closeness record, its state and its screening times, and the list of selected names. A list that is empty carries the reason.

**Screening.** A screening is a session of step 4 with one candidate, three rounds in place of ten and without the passes that do not decide. `bench/harness/protocol.py` gains the number of rounds as a parameter, ten by default. The screening therefore inherits the warm-up run, the token rule, the readings and the machine check, and it writes no result record: its three times and their median go into the selection record. The candidates of a model are screened one after another on the frozen request set. One screening follows the next directly, so the machine check has to wait for a settled machine, and that change moves from step 18 to step 12.

**How a session learns its configuration.** The protocol runner reads the selection record, and no adapter does. For each project the runner looks for the newest selection record of the model. Where one exists, it passes each selected name to `create(context)`. Where none exists, it passes no name: a project with a single configuration runs, and a project with candidates raises `NeedsConfiguration`. A record that selects nothing makes the runner write the `cannot_run` record with the record's reason. That case includes a project that passes closeness in no candidate, which has no admissible configuration under step 4 of the spec's protocol. A session still takes one adapter per project name. Where a project has several selected configurations, the runner runs one session per position: the first session holds every project in its first selected configuration, the second every project that has a second one, and so on. The pairing by position serves the alternation alone, and every figure is read per project and configuration. The `compare` target of step 32 goes through the same runner and therefore times llama.cpp and MLX in their selected configurations without further work.

**Where the records lie, and which command checks them.**

| Directory | Record | File below `<model directory>/` | Written by | Checked by |
|---|---|---|---|---|
| `bench/results/baseline/`, `bench/results/dry/` and the directories of the comparisons | Result record, with the new key `configuration` | `<session id>-<project>.json`, as before | Protocol runner | `python3 -m bench.harness.records --check` |
| `bench/results/closeness/` | Closeness record | `<session id>-<project>-<configuration>.json` | `configurations` | `python3 -m bench.harness.closeness --check` |
| `bench/results/selection/` | Selection record | `<session id>-<project>.json` | `configurations` | `python3 -m bench.harness.configurations --check` |

A directory of result records still holds nothing but result records, so `records --check` keeps its meaning. `baseline-check` reads all three kinds and joins them by model, project and configuration (step 18). `## Data Structures` lists what each record carries. A hash of a check set or a request set in any of them identifies the file's bytes and not the model: two models that share a vocabulary have byte-identical files (`### What steps 7, 8 and 9 built, and what later steps fit`), so a check joins on the model name first and compares the hash with the one `FROZEN.sha256` holds for that model's file, and equal hashes under two models are no finding.

**asima as a project of the harness.** From step 31 on asima is the fifth project, under the name `asima`, and nothing in the machinery above is written twice for it. Its adapter, `bench/harness/adapters/asima.py`, starts the Go timing runner `bench/asima-go` as its child, as the ONNX Runtime adapter starts its Go program, and implements the same calls: `run` for the timed session, `results` for the three encoder kinds (step 31 for embeddings, step 37 for the two label kinds) and `most_likely_tokens` for generated text (step 53), each served by the Go runner through the published interface alone, which is why `## API Changes` carries a scoring call. asima's closeness is therefore measured as every project's is, through the adapter that is timed, and its records are written by the same command into the same directories: `make configurations PROJECT=asima MODEL=<m>` writes `bench/results/closeness/<model directory>/<session id>-asima-<configuration>.json` and a selection record, with the flag "the verdict does not decide participation" unset. These records are where asima's closeness figures are recorded for C7.5; the `closeness` target of step 30 is the runtime's own bring-up test and records nothing. For every encoder model asima has the single configuration `default`: the choice of fp16 activations per model (step 32) is a property of the runtime build, and the record's settings carry the build. For a generative model asima has candidates from step 54 on: the uncompressed weights and each compression scheme step 54 builds, named by the scheme in the character set a configuration name allows, the smallest weights first. The command then does for asima what it does for llama.cpp and MLX: it discards the candidates that fail the ruled closeness test, screens the rest and selects the lowest median, and a `--candidate` restriction carries a ruling that narrows the set (`## Open Questions`, asima's timed configuration). The `compare` target of step 32 runs `configurations` for asima before each session, so that the closeness record and the selection belong to the build that is timed, and `compare-check` is the check of step 18 over a comparison directory, with asima among the projects and held to a `timed` record and a closeness verdict `pass` (step 32).

**Which configuration each project is timed in at the baseline.**

| Project | Models | Configuration timed in step 18 | Name in the record |
|---|---|---|---|
| ONNX Runtime | The seven models ax-k2-1 configures an ONNX file for | As ax-k2-1 runs it, whatever its closeness | `default` |
| Ollama | Both generative models | As ax-k2-1 runs it, whatever the agreement of its file | `default` |
| llama.cpp and MLX | The encoder models the project can run | The candidate with the lowest screening median among those that pass C7 | The candidate's name, which the adapters of steps 14 and 16 give |
| llama.cpp and MLX | Both generative models | Proposal, and an open question of the user: every rung the project can run, one session per weight size, the smallest first, with Ollama in the first session | The rung's name, which the adapters of steps 15 and 17 give |

The proposal for the generative ladders has two grounds. Step 25, as approved, compares the bound of step 24 with a baseline figure per weight size, whatever the later ruling on closeness admits. One session per weight size also keeps the smaller sizes in the session mode that holds every project loaded. inference from the published sizes: the 16-bit rungs of llama.cpp and MLX for the 14B model are about 26 GiB each, so those two alone pass the limit of 48 GiB, and a single session over every rung would load and unload each file in every round. Step 56 no longer times every rung: the closeness test the user ruled gives the generation kind its verdict, and the same command then selects the rung with the lowest screening median among those that pass.

### Order of the ground work and where the user's rulings enter

The diagram shows steps 1 to 19 and the questions that entered before step 20, grouped by the step that first needed them. It is the transitive reduction of the `Dependencies:` lines: an edge that follows from two others is not drawn. The user gave every ruling the diagram shows on 2026-11-09 at 21:00, before steps 3, 7, 8 and 9 ran (`## Open Questions`), so the edges from the rulings are satisfied and no step of phase B waits for one. The third revision makes step 12 the owner of the harness extension, so steps 13, 14 and 16 hang on step 12. The edges they had from steps 8 and 10 follow from that one, and so does the edge step 18 had from step 12, through steps 14 and 15. The fourth revision adds step 6 to the `Dependencies:` line of step 8, which held in practice from the start, because `make request-sets` runs the tool with the venv's Python; the edge follows from those of steps 6 and 7 and is not drawn.

```mermaid
flowchart TD
  subgraph Rulings["Rulings of the user, all given 2026-11-09"]
    RL["Language lines of CLAUDE.md"]
    RS["Response schema of the 14B request set"]
    RA["Text sources, reference repository of the 14B model, tokenizer of sat-3l-sm"]
    RB["File for bge-small-en-v1.5, inactive embedders, participation, Ollama version, rungs timed at the baseline"]
  end
  subgraph PhaseA["Phase A, ground work"]
    S1["1 Report, done"]
    S2["2 Skeleton, done"]
    S3["3 CLAUDE.md, done"]
    S4["4 Harness core, done"]
    S5["5 Model manifest, done"]
    S6["6 Harness environment, done"]
    S7["7 Models, source pages, request-set tool, done"]
    S8["8 Request sets, frozen, done"]
    S9["9 Check sets, frozen, done"]
    S10["10 Encoder references"]
    S11["11 Generation references"]
  end
  subgraph PhaseB["Phase B, baseline"]
    S12["12 ONNX Runtime"]
    S13["13 Ollama"]
    S14["14 llama.cpp, encoders"]
    S15["15 llama.cpp, generation"]
    S16["16 MLX, encoders"]
    S17["17 MLX, generation"]
    S18["18 Baseline run"]
    S19["19 Baseline report"]
  end
  S1 -->|protocol| S4
  S2 -->|Makefile| S3
  S2 -->|Makefile| S4
  S2 -->|Makefile| S6
  S4 -->|manifest validator| S5
  S5 -->|files to fetch| S7
  S6 -->|tokenizer libraries| S7
  S7 -->|tokenizer files, pages, tool| S8
  S7 -->|tokenizer files, pages, tool| S9
  S8 -->|request sets| S10
  S9 -->|check sets| S10
  S9 -->|check sets| S11
  S10 -->|reference records and raw results| S12
  S12 -->|baseline rule and record layout| S13
  S12 -->|closeness, choice and screening| S14
  S12 -->|closeness, choice and screening| S16
  S11 -->|reference continuations| S15
  S14 -->|build and runner| S15
  S11 -->|reference continuations| S17
  S16 -->|adapter| S17
  S13 -->|adapter and limit probe| S18
  S15 -->|adapter and ladder| S18
  S17 -->|adapter and ladder| S18
  S18 -->|result records| S19
  RL -->|decides the content| S3
  RS -->|fixes the request format| S8
  RA -->|fixes texts and tokenizers| S8
  RA -->|fixes texts and tokenizers| S9
  RB -->|fixes files, versions and rungs| S18
```

## Implementation Steps

**Phase A. Ground work (steps 1 to 11)**

1. **Design the request sets and the comparison protocol**
    - Executor: analyst
    - Approval: none
    - Files: one analysis report in the work item's analysis store, topic `request-sets-and-comparison-protocol`
    - Changes: A written derivation with these parts. (a) Per model, how ax-k2-1 calls it today, cited to the files named in `### Workload shape read from ax-k2-1`. (b) Per model, a request-set specification: number of requests, texts per request, token-length distribution, languages, query or passage role; for the generative models prompt size, number of generated tokens and template variables. Texts for the token-label models stay inside the model's limit so that no project needs windowing. The embedders ax-k2-1 does not run take the active embedder's shape. (c) The rule by which every project generates the same number of tokens, and how each project enforces and reports it. (d) Per comparison project: invocation, version, settings, model file per model; ONNX Runtime and Ollama take part only for the models ax-k2-1 runs through them. (e) The procedure that measures the closeness of each comparison configuration, including the measurement without verdict for generated text. (f) How GPU use and peak memory of a process are read. (g) Public sources and licences of the texts; no content is copied from ax-k2-1.
    - Verification: no command exists. The orchestrator reads the report against parts (a) to (g) and checks that each request-set specification can be authored in step 8 without a further question.
    - Dependencies: none

2. **Create the repository skeleton**
    - Executor: code-implementer
    - Approval: none
    - Files: `Makefile`, `.gitignore`, `README.md`, `bench/README.md`
    - Changes: A `Makefile` with a `help` target that lists every target later steps add. `.gitignore` entries for `models/`, `build/`, `target/`, `bench/.venv/`, `bench/.uv-cache/`, `bench/vendor/`. A `README.md` that names the project, the layout (`runtime/`, `go/asima/`, `examples/`, `bench/`, `docs/`, `tools/`, `models/`) and the spec by its file name.
    - Verification: `make help && for p in models/x build/x target/x bench/.venv/x bench/.uv-cache/x bench/vendor/x; do git check-ignore -q "$p" || exit 1; done` (corrected on 2026-11-09: `git check-ignore -q` accepts one pathname and exits 128 when given six; the step was validated with this line, exit 0)
    - Dependencies: none

3. **Write `CLAUDE.md`**
    - Executor: code-implementer
    - Approval: none
    - Files: `CLAUDE.md`
    - CLAUDE.md: Every session edits or runs something in this tree, so every session needs the rules that no review would otherwise catch in time: the shipped runtime takes no third-party package; a frozen request set is never edited; ax-k2-1 is read-only and three of its paths are never read; downloaded models live in `models/` and never in git; the commands that validate a change. The language lines decide the language of every reply and every record.
    - Changes: At most 60 lines: what asima is in two sentences; the language lines exactly as the user rules on the open question below, or none; the rules named in the `CLAUDE.md:` line of this step; the validation entry point that exists at this step (`make help`, which lists every target); a pointer to the spec and this plan by file name.
    - Verification: `test "$(wc -l < CLAUDE.md)" -le 60 && grep -q 'third-party' CLAUDE.md && grep -q 'make help' CLAUDE.md`
    - Dependencies: 2; the user's ruling on the language lines (`## Open Questions`). The lines are this step's content, so it cannot proceed under the proposal. No step before step 20 depends on this one, so the ruling holds up nothing earlier. (Record, fourth revision: the user ruled as proposed on 2026-11-09 at 21:00, and the step ran after that ruling, commit `6205807`.)

4. **Build the harness core**
    - Executor: code-implementer
    - Approval: none
    - Source: `261109-1831-request-sets-and-comparison-protocol.md`, `### (b) Request-set specifications` (b.0, "File and fields"), `### (c) The rule for the number of generated tokens`, `### (d) The comparison projects` ("The session"), `### (f) Reading GPU use and peak memory`, `### Disagreements and defects` (items 12 and 13), `## Recommendations` (item 3)
    - Files: `bench/harness/__init__.py`, `bench/harness/protocol.py`, `bench/harness/requests.py`, `bench/harness/stats.py`, `bench/harness/records.py`, `bench/harness/machine.py`, `bench/harness/readers.py`, `bench/harness/probes/readers_probe.py`, `bench/harness/manifest.py`, `bench/harness/frozen.py`, `bench/harness/adapters/base.py`, `bench/harness/tests/`, `bench/results/probes/readers.json` (generated), `Makefile`
    - Changes: Standard library only, runs on the installed Python 3.11.
        - **Request reader**, to the report's b.0: the four line kinds with their keys; `role` is required on `embed` lines and refused on every other kind; `max_tokens` is the exact number of tokens every project generates and is at least 1; the file rules of b.0 are checked (UTF-8, LF line ends, final newline). The reader carries no field for a response schema, which is the proposal.
        - **Protocol runner**, to the spec's protocol and the report's "The session": requests one after another; one untimed warm-up run; ten rounds, each running every participating project once, with the starting project rotating from round to round. Two session modes, all-loaded and load-per-round, chosen by the 48 GiB rule of `### Rules the report of step 1 fixes for several steps`; the record names the mode. After the ten rounds the passes that do not decide: the first text of each request as a single call, one streamed pass for the time to the first non-empty piece, and the loading time. A dry mode, `DRY=1`, loads each project, performs the warm-up run and writes one record marked dry, without a timed run.
        - **Token rule**: the adapter reports per request the number of generated tokens and the stop cause. A run in which a request misses `max_tokens` is recorded with `token_rule_met: false`, left out of the ten timed runs and repeated once; a second miss marks the project as unable to meet the rule for that request set.
        - **Statistics**: median, spread as slowest minus fastest, and the lead test of the spec's protocol step 7. The result record of `## Data Structures`.
        - **Machine checks** before a session: mains power, a one-minute load average under 1.0, an idle GPU reading under 5 percent.
        - **Three readers**, as the report's part (f) describes them: the GPU time of one process (the sum of `accumulatedGPUTime` over the process's `AGXDeviceUserClient` entries, read after the warm-up run and after the last timed run while the process lives); the system-wide GPU use (sampled once per second during the warm-up run only); the peak memory of a process (`ri_lifetime_max_phys_footprint`, with the peak resident size beside it). Each reads a child of the harness and a process the harness did not start.
        - **Probe of the readers**: it confirms or refutes the two statements part (f) marks as inference. The unit of `accumulatedGPUTime` is checked against a GPU load of known duration together with the system-wide reading. What the footprint counts is checked with a GPU buffer and a mapped file of known size. The probe alone imports `mlx` from the installed Python (0.31.2, verified); the harness core does not. Its result file is committed unedited, the header of `readers.py` states what was confirmed, and a refuted statement is corrected in the reader and named in the step's report.
        - A validator for the manifest, which is TOML so that the standard library reads it. A check that the files a `FROZEN.sha256` names match their hashes; for request sets it also reads every file with the request reader. An adapter interface that every project implements. Tests run against a fake adapter and cover both session modes, the rotation, a missed token rule and the dry mode.
    - Verification: `make bench-selftest && python3 -m bench.harness.probes.readers_probe --out bench/results/probes/readers.json` (the probe exits 0 when both readings were taken, whatever they show)
    - Dependencies: 1, 2. The reader is built without a response-schema field; only step 8 needed that ruling. The readers record both memory figures; only step 43 needs the ruling on which one is held against the budgets of C8. (Record, fourth revision: the response schema was ruled as proposed on 2026-11-09, so the reader stands; the memory reading is still open.)

5. **Write the model manifest**
    - Executor: data-implementer
    - Approval: yes (data step)
    - Source: `261109-1831-request-sets-and-comparison-protocol.md`, `### (b) Request-set specifications` (b.0, "Source documents"; b.1, "Prefixes and limits the manifest must carry"), `### (d) The comparison projects` (model files, tokenizer files, the Ollama table), `### Disagreements and defects` (items 4, 6, 7 and 10), `## Recommendations` (item 4)
    - Files: `bench/models.toml`
    - Changes: One entry per model of the model set with name, directory name (`dir`), kind of request set (`kind`), repository, pinned revision as a full commit, files to fetch with size and hash, published precision, architecture family, tokenizer family and tokenizer file, the published token limit and, where ax-k2-1 sets a lower cap, that cap; for an embedder also pooling, output dimension and optional cut dimensions, query prefix and passage prefix. The hash of a file is the SHA-256 where the publisher's file list states one, which it does for files in large-file storage, and the git blob id (`git_oid`) for every other file. The header of `bench/harness/manifest.py` defines the keys, and the reader refuses any other. (Corrected in the second revision to what the step delivered: as approved, the text asked for a SHA-256 for every file and named neither `dir` nor `kind`.) The model facts are those of `### Model facts read from the publishers' files`; prefixes and limits are those of the report's table in b.1. snowflake-arctic-embed-m-v2.0 is entered with 768 dimensions and the optional cut 256. Two entries follow proposals: the repository with the suffix `-BF16` as the reference of the 14B model, and the tokenizer file of `FacebookAI/xlm-roberta-base` for sat-3l-sm.
        - **Comparison files, ONNX Runtime**: for each of the seven models ax-k2-1 configures an ONNX file for, the file with its size and SHA-256 and the tokenizer file with its SHA-256, as the report's part (d) lists them. A file ax-k2-1 holds on disk is named by its path under a root variable; a file step 7 fetches is named by repository and revision. bge-small-en-v1.5 is entered with the configured int8 file and multilingual-e5-base with the int8 file of 278 184 162 bytes. Both, and the entries of the three inactive embedders as such, follow proposals.
        - **Comparison files, Ollama**: per tag the ID, the runner and the quantisation. For `ministral-3:14b` also the digest of the `llamacpp` variant and the digest and size of its model blob, because the tag holds two variants.
        - **Source documents**: a table of the five acts D1 to D5 with key, CELEX number, title, the two languages and the URL pattern of the report's b.0. Step 7 fetches the pages from it.
    - Verification: `python3 -m bench.harness.manifest --check bench/models.toml`
    - Dependencies: 1, 4. The step proceeded under five proposals. Step 8 needed the ruling on the reference repository of the 14B model and on the tokenizer of sat-3l-sm. Step 18 needed the ruling on the file for bge-small-en-v1.5, on the inactive embedders and on participation. (Record, fourth revision: the user ruled all five as proposed on 2026-11-09; the entries stand as delivered.)

6. **Create the harness environment**
    - Executor: code-implementer
    - Approval: **yes. Installs Python packages into `bench/.venv` inside the project tree** (torch, transformers, sentence-transformers, tokenizers, wtpsplit, mistral-common, mlx, mlx-lm, mlx-embeddings, onnxruntime, numpy, safetensors, gguf). The wheel cache is kept in `bench/.uv-cache`, so nothing is written outside the tree. Download size not established; we estimate about 1 GiB. mlx-embeddings is under GPL v3 and is used by the harness only.
    - Source: `261109-1831-request-sets-and-comparison-protocol.md`, `### (d) The comparison projects` ("Versions")
    - Files: `bench/harness/requirements.in`, `bench/harness/requirements.lock`, `Makefile`
    - Changes: A pinned requirement set and a `venv` target that builds the environment with `uv` from the lock file. MLX is pinned at the versions current on the day the step runs, not at those of the system Python; on 2026-11-09 they were `mlx` 0.32.4, `mlx-lm` 0.32.2 and `mlx-embeddings` 0.1.0. The `onnxruntime` package of this environment is not the comparison project, which runs through Go in step 12.
    - Verification: `make venv && bench/.venv/bin/python -c "import torch, transformers, sentence_transformers, tokenizers, wtpsplit, mlx, mlx_lm, mlx_embeddings, onnxruntime"`
    - Dependencies: 2

7. **Fetch the original models and the source pages, and write the request-set tool**
    - Executor: code-implementer
    - Approval: **yes. Downloads about 52 GiB into `models/` inside the project tree**: the encoder originals 8.1 GiB, `Qwen/Qwen3.5-9B` 18.0 GiB, `mistralai/Ministral-3-14B-Instruct-2512-BF16` 26.0 GiB (shards only, without the duplicate consolidated file). The step fetches exactly the files `bench/models.toml` lists, each at its pinned revision, and checks each against the size and hash the manifest holds. Among them is the tokenizer file of sat-3l-sm, which comes from `FacebookAI/xlm-roberta-base`. Also the comparison files ax-k2-1 configures and does not hold on disk: the int8 ONNX file of multilingual-e5-base (278 184 162 bytes) from `Xenova/multilingual-e5-base`, the int8 ONNX file of bge-small-en-v1.5 (33 760 831 bytes) from `Xenova/bge-small-en-v1.5`, and the tokenizer file of each. **The download includes program code of a model's publisher: `configuration_hf_alibaba_nlp_gte.py` (7 126 bytes) and `modeling_hf_alibaba_nlp_gte.py` (40 434 bytes) from `Snowflake/snowflake-arctic-embed-m-v2.0` at revision `95c27414`, each pinned by its git blob id.** The publisher's reference implementation cannot load this model without them, because the model's `config.json` names them as its implementation. This step stores the two files and neither imports nor runs them. **Step 10 executes them on this machine, with the user's rights and without a sandbox,** when it loads the original of this model to record its reference results. We have not reviewed the two files; step 10 reads them before the first load and reports what they import and whether they open files or network connections. No other entry of the manifest is program code. The two PyTorch checkpoint archives, of bge-m3 and of the named-entity model, are pickled data; step 10 loads them with the loader restricted to tensors, so that nothing in them is executed. **Whoever approves this step approves that execution in step 10 as well.** Without the two files the model, which is ax-k2-1's active embedder, has no reference record, and the user decides what follows for it. **Also fetches the ten EUR-Lex pages of the five acts, in English and German, into `bench/vendor/eurlex/` inside the project tree**, which git ignores; their size is not established. A file that a later step finds missing from the manifest is not covered by this approval: it is put to the user with its repository and size before it is fetched.
    - Source: `261109-1831-request-sets-and-comparison-protocol.md`, `### (b) Request-set specifications` (b.0 in full; the fill rules of b.5 and b.6; b.7), `### (d) The comparison projects` (model files), `### (g) Sources and licences of the texts`, `### Disagreements and defects` (item 8), `## Recommendations` (item 2)
    - Files: `bench/tools/fetch_models.py`, `bench/tools/request_sets.py`, `bench/tools/tests/test_fetch_models.py`, `bench/tools/tests/test_request_sets.py`, `bench/harness/manifest.py`, `bench/harness/tests/test_manifest.py`, `bench/sources/pages.json` (generated), `bench/README.md`, `Makefile`
    - Changes: Two tools.
        - **The downloader**, standard library only: reads the manifest, fetches each file at its pinned revision, resumes an interrupted file and verifies size and hash. It fetches no file the manifest does not list. It handles each shape the manifest uses.
            - **Two hash kinds.** A file with `sha256` is verified by its SHA-256. A file with `git_oid` is verified by its git blob id, the SHA-1 over the header `blob <size>`, a zero byte and the file's bytes. A file that carries both passes both.
            - **A file with its own repository.** A file that carries `repository` and `revision` is fetched from there and stored in the model's directory like the others. The manifest has one: the tokenizer file of sat-3l-sm, from `FacebookAI/xlm-roberta-base`.
            - **Fetched comparison files.** The files of `[models.ort]` that are named by repository and revision are fetched into the subdirectory `ort/` of the model's directory, because their `tokenizer.json` would otherwise replace the model's own. They are the ONNX file and the tokenizer file of bge-small-en-v1.5 and of multilingual-e5-base. A file of `[models.ort]` that is named by a root is never fetched.
        - **Where a file lies** on disk is decided in one function of `bench/harness/manifest.py`, which the downloader, the request-set tool and every adapter call: `models/<dir>/<path>` for a file to fetch, `models/<dir>/ort/<path>` for a fetched comparison file, and the root's directory with the path for a file read in place.
        - **`verify-models`** checks every fetched file under the hash kinds its entry carries, and every file read in place under a root by size and SHA-256, without changing anything there. A root that does not exist on the machine is reported by name. The `##` line of the target in the `Makefile` speaks of SHA-256 only and is corrected.
        - **Publisher code.** The two Python files of snowflake-arctic-embed-m-v2.0 are stored like any other file. No tool of this step imports or runs them.
        - **Source pages.** The downloader also fetches each page of the manifest's source table once and writes `bench/sources/pages.json` with key, language, URL, size, SHA-256 and fetch date per page. Targets `fetch-models` and `verify-models`.
        - **The request-set tool**, run with the environment of step 6. It implements the report's b.0 once: the unit lists per document and language (paragraphs, articles with title and body, preamble) by the extraction rules stated there; token counting per kind with the tokenizer file the manifest names, truncation and padding off, generation prompts rendered through the published `chat_template.jinja`; the packer and the stream. From a set description (`## Data Structures`) it builds the request file of one model, with the fill rules of b.5 and b.6 selected by name. Beside each request file it writes the facts file of `## Data Structures`. Its key `requests` holds one object per request with `id` and the integer `tokens`; the protocol runner reads exactly these two fields for a generation set and refuses the set when one is missing. The other keys carry what b.7 asks a statement to carry. One subcommand lists the units of a document with their token counts, which step 9 uses for D5. The same pages, tokenizer files and description give the same bytes. Unit extraction is a module of its own, so that a ruling for other text sources replaces that module only. The tool states the format of the set description in its help text and in `bench/README.md`. Targets `request-sets` (all models, or one with `MODEL`) and `request-sets-selftest`.
        - **Tests of the tool**: extraction on a sample page held as a string in the test file; the packer with an over-long paragraph and with a text discarded as too short; the alternation of languages; identical bytes on a second run; a facts file that the protocol runner's reader accepts; for each model of the manifest the count of one fixed sentence with the fetched tokenizer file.
        - **Tests of the downloader**, without network: both hash kinds on files the test writes, a file that fails each kind, the place of a file with its own repository, the place of a fetched comparison file, and a root that does not exist. `request-sets-selftest` runs every test under `bench/tools/tests/`.
    - Verification: `make fetch-models && make verify-models && make request-sets-selftest && make bench-selftest` (the last command added in the fourth revision to make the record true: the step changed `bench/harness/manifest.py` and `bench/harness/tests/test_manifest.py`, and it was validated with `make bench-selftest` as well, item 4 of issue `261109-2030-plan-gaps-beside-the-harness-items-third-party-imports-below-the-harness-compare-check-and-asimas-timed-configuration.md`)
    - Dependencies: 5, 6 (the tool counts and renders with the libraries of the harness environment). The step proceeded under three proposals: the `-BF16` repository, which decides 26 GiB of the download; public text sources, which decide the page fetch and the extraction module; the int8 files of the inactive embedders. Step 8 needed the first two ruled, step 18 the third. (Record, fourth revision: the user approved the step and ruled all three as proposed on 2026-11-09 at 21:00; the step ran after the rulings, commit `d1977e0`.)

8. **Author and freeze the request sets**
    - Executor: data-implementer
    - Approval: yes (data step)
    - Source: `261109-1831-request-sets-and-comparison-protocol.md`, `### (b) Request-set specifications` (b.0 to b.7), `### (c) The rule for the number of generated tokens`, `### (g) Sources and licences of the texts`, `### Design under the three open points`, `### Disagreements and defects` (items 2 and 8), `## Recommendations` (item 5)
    - Files: `bench/requests/sets.toml`; `bench/requests/<model>/requests.jsonl`, `bench/requests/<model>/facts.json` (both written by the tool) and `bench/requests/<model>/STATEMENT.md` for each of the eleven model directories the report's b.0 names, which are the `dir` values of the manifest; `bench/requests/FROZEN.sha256`
    - Changes: The set descriptions of the eleven models, transcribed from the report's b.1 to b.6 in the format step 7's tool documents: blocks, requests, texts per request, text unit, packer parameters, documents and languages; for the two generative models the system message, the user message with its slots, the prompt window, `template_vars` and `max_tokens` (857 and 1 586). `make request-sets` then writes every request file and facts file. The data-implementer checks each file against its specification: number of requests and texts, length ranges, alternation of languages, no embedder text over 256 tokens, no token-label text over 510, every prompt inside its window. Each facts file is checked as well: its key `requests` names every request of the set by `id` with an integer `tokens`, the shape the protocol runner reads for the two generative sets. A set the tool cannot build to its specification stops the step, with the block and the shortfall named; no request file is edited by hand. Each `STATEMENT.md` carries what b.7 lists, taken from the facts file, and the attribution line of part (g); the statement of the 14B set records that no schema is sent although ax-k2-1 sends one on the task the set reflects. `FROZEN.sha256` holds one `shasum -a 256` line per `requests.jsonl`, with the path relative to `bench/requests/`, as `cd bench/requests && shasum -a 256 */requests.jsonl > FROZEN.sha256` writes it. The check of step 4 resolves the paths against the directory of `FROZEN.sha256` and fails on a `requests.jsonl` below it that the file does not name. From this step on the request files are not edited.
    - Verification: `python3 -m bench.harness.frozen --check bench/requests`
    - Dependencies: 1, 4, 5, 6, 7 (step 7 delivers the tokenizer and template files, the source pages and the tool; step 6 the venv whose Python `make request-sets` runs the tool with, added in the fourth revision to make the record true). The user's rulings on the response schema, on the text sources, on the reference repository of the 14B model and on the tokenizer of sat-3l-sm. This step is the first that needed them, because it freezes texts and token counts taken with those files. (Record, fourth revision: all four were ruled as proposed on 2026-11-09 at 21:00, and the sets were frozen after that, commit `96f085a`.)

9. **Author the check sets**
    - Executor: data-implementer
    - Approval: yes (data step)
    - Source: `261109-1831-request-sets-and-comparison-protocol.md`, `### (b) Request-set specifications` (b.0, document D5), `### (e) Measuring closeness` ("Check sets"), `### (g) Sources and licences of the texts`, `## Recommendations` (item 6)
    - Files: `bench/checksets/tokenizer/texts.jsonl`, `bench/checksets/closeness/<model>.jsonl`, `bench/checksets/chat/conversations.jsonl`, `bench/checksets/generation/<model>.jsonl`, `bench/checksets/SOURCES.md`, `bench/checksets/FROZEN.sha256`
    - Changes: Texts come from the reserved act D5, cut with the unit listing of step 7's tool, so that no check text is a timed text.
        - **Tokenizer check set**: each script ax-k2-1 declares in `embedder.scripts`, mixed-script text, emoji, control characters, empty input, and code points assigned in the last three Unicode versions. D5 supplies the Latin text. For every other script the data-implementer writes short strings for this project, as the report's part (g) recommends, which carries no licence.
        - **Closeness check sets**, sized as the report's part (e) states. Per embedder at least 200 texts from 4 tokens up to the model's token limit, and one text over the limit. Per token-label model at least 20 000 tokens in texts of at most 510 tokens, and one longer text. For the classifier 1 000 pairs. A text longer than D5 supplies in one language is built from D5's paragraphs in order, English then German, and `SOURCES.md` says so. Each closeness check set is a file of request lines of the model's kind, in the format of `## Data Structures`, with the role on every embedder line. The request reader of step 4 then reads it, and an adapter takes it as it takes a request set (`### Configurations, closeness and screening`). The text over the limit is the only text of its request, because a project that refuses it refuses the whole request.
        - **Generation check prompts**: 16 per generative model, 12 of 64 to 512 prompt tokens and 4 at the prompt size of the model's request set. Step 11 records 256 continuation tokens for each.
        - **Chat conversations** with and without system message, with several turns, and with thinking switched on and off.
        - `SOURCES.md` carries the attribution line of part (g) and names which texts were written for this project. The paths in `FROZEN.sha256` are relative to `bench/checksets/`, as in step 8.
    - Verification: `python3 -m bench.harness.frozen --check bench/checksets && make bench-selftest` (record, fourth revision: at this step the frozen check hashed the thirteen files and read none with a reader, because the check of step 4 reads a named file only when it is called `requests.jsonl`; step 10 extends it, `### What steps 7, 8 and 9 built, and what later steps fit`)
    - Dependencies: 1, 4, 7. The user's rulings on the text sources, on the reference repository of the 14B model and on the tokenizer of sat-3l-sm, for the reason step 8 gives. (Record, fourth revision: ruled as proposed on 2026-11-09 at 21:00, before the step ran, commit `7ffb80a`.)

10. **Reference runners for tokenizers and encoders, and their records**
    - Executor: code-implementer
    - Approval: none beyond step 7. **Executes the two Python files of the publisher of snowflake-arctic-embed-m-v2.0 that step 7 fetched, on this machine, with the user's rights and without a sandbox.** The user approves that execution with step 7, whose approval text names the files. Where step 7 was approved without them, this step loads nothing of that model, records no reference for it and reports that.
    - Source: `261109-1831-request-sets-and-comparison-protocol.md`, `### (e) Measuring closeness` ("Reference"; procedure, points 3 and 5), `### Disagreements and defects` (item 4)
    - Files: `bench/tools/reference/__init__.py`, `bench/tools/reference/tokenizers.py`, `bench/tools/reference/encoders.py`, `bench/tools/tests/test_reference.py`, `bench/harness/raw.py`, `bench/harness/checksets.py`, `bench/harness/frozen.py`, `bench/harness/tests/test_raw.py`, `bench/harness/tests/test_checksets.py`, `bench/harness/tests/test_frozen.py`, `bench/reference/<model>/` (generated), `bench/README.md`, `Makefile`
    - Changes: Runs each model's reference tokenizer and reference implementation on the weights as published. The encoders are computed in 32-bit floats on the CPU, which widens 16-bit weights exactly and is repeatable. The reference applies the prefixes and limits of the manifest. Records per model: token ids and normalised strings for the tokenizer check set; vectors at the model's full output dimension, token labels or pair labels with probabilities for the closeness check set; what the reference does with the text over the limit; hidden states after every layer for three texts; the token lengths of the request set. For snowflake-arctic-embed-m-v2.0 the full vectors have 768 dimensions, and the vectors cut to 256 as the publisher's implementation cuts them are recorded beside them for the feature test of step 38. For sat-3l-sm the reference is wtpsplit with its threshold of 0.25. For the 14B model the step records whether the ids of `tokenizer.json` and of the publisher's own `tekken.json` agree on the check set.
        - **Where the runners live**, item 1 of issue `261109-2030-plan-gaps-beside-the-harness-items-third-party-imports-below-the-harness-compare-check-and-asimas-timed-configuration.md`, worked in by the fourth revision. The runners import torch, transformers and wtpsplit, so they lie outside `bench/harness/`, in the package `bench/tools/reference/`, and run under `bench/.venv/bin/python -B -m bench.tools.reference.<module>` (`### What steps 7, 8 and 9 built, and what later steps fit`). Their tests without a model, under `bench/tools/tests/test_reference.py`, run with `make request-sets-selftest`, whose `##` line in the `Makefile` is widened to "the tests under `bench/tools/tests/`". The `bench/README.md` rows for `harness/` and `tools/` say where the runners lie and that `harness/` holds no third-party import; the row for `reference/` stays the records. The runners import from the harness what is standard library only: `bench.harness.manifest` for the files, `bench.harness.requests` for the check sets of request lines, `bench.harness.checksets` for the two other shapes and `bench.harness.raw` for the results. `test_stdlib_only.py` is not changed, and `make bench-selftest` stays green at this step because nothing below `bench/harness/` imports a third-party package. The `reference` and `reference-check` targets get their rules, which run the venv's Python.
        - **Check-set readers**, `bench/harness/checksets.py`, standard library only: one reader for `bench/checksets/tokenizer/texts.jsonl` and one for `bench/checksets/chat/conversations.jsonl`, each to the shape `## Data Structures` states and `bench/checksets/SOURCES.md` documents, with the file rules of the request reader (UTF-8, LF, final newline, one object per line, ids unique and in file order) and a named error for a missing or unknown key. The tokenizer runner of this step and the chat runner of step 11 read the files through it. Tests read files the test writes.
        - **Frozen check extended**, in `bench/harness/frozen.py`: a named file is read with the reader its path selects, `requests.jsonl` anywhere and every file under a directory `closeness/` or `generation/` with the request reader, `tokenizer/texts.jsonl` and `chat/conversations.jsonl` with the readers above, and any other named file is hashed only. The completeness check widens from `requests.jsonl` to every `*.jsonl` below the frozen directory, so an unfrozen check set is a failure by name. The header of the module and the tests of step 4 are extended accordingly. After this step `python3 -B -m bench.harness.frozen --check bench/checksets` reads all thirteen files, which the check of step 9 only hashed.
        - **One result per text, in file order.** The runners process every check set in file order and write one result per text or pair, with no deduplication and no cache keyed by text: the long texts of Qwen3-Embedding-0.6B share paragraphs with the set's over-limit text, and the tool guarantees no two equal texts in a file, but the runners rely on neither property.
        - **What the tokenizer record carries.** Per string of the tokenizer check set: `id`, `group`, the `text` itself, the token ids and the normalised string, in `bench/reference/<model>/tokenizer.json` (name settled here). The record carries the input beside the output so that `tok-check` (step 29) reads one file and parses no check set.
        - **Loading.** Every runner loads from the directories step 7 filled, with the network switched off (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) and `HF_HOME` set to `bench/vendor/hf-home` inside the tree. No file is then fetched by name behind the manifest, and no cache is written outside the tree. A load that asks for a file the manifest does not list stops the step for that model. The step names the file, the manifest gains the entry through an issue for the data-implementer, and the fetch is put to the user as the approval text of step 7 says.
        - **Publisher code.** snowflake-arctic-embed-m-v2.0 loads only with the publisher's two Python files, which the reference implementation imports from the model's directory. The switch that permits this (`trust_remote_code`) is set for this model alone. Before the first load the step confirms the git blob ids of both files against the manifest, reads them and reports what they import and whether they open files or network connections. inference, not checked: the library copies the two files into a module cache under `HF_HOME` before it imports them; the step confirms that the copy lies inside the tree.
        - **Checkpoint archives.** The weights of bge-m3 and of the named-entity model are loaded with the loader restricted to tensors (`weights_only`), which executes nothing from the archive.
        - **Tokenizer of sat-3l-sm.** wtpsplit loads its tokenizer by repository name unless it is given a path (`tokenizer_name_or_path` in `wtpsplit/__init__.py`, read on 2026-11-09) and takes its special tokens for start, separator and padding from the loaded object. We probed the base model's `tokenizer.json` on 2026-11-09 with transformers 5.6.0. Loaded by path from a directory that holds this file alone, the tokenizer has no special tokens. Built directly as the XLM-RoBERTa tokenizer class from the file, or loaded with the base model's `config.json` (615 bytes) beside it, it has `<s>`, `</s>` and `<pad>`. The token ids were the same in each case. The runner therefore builds the tokenizer as that class from the one fetched file and makes wtpsplit use it; how it is handed over is the step's to establish and to report. wtpsplit was not installed for the probe, so that it works with a tokenizer handed to it is inference. The fallback is the base model's `config.json`. The manifest cannot list that file as it stands, because a path stands once per model and sat-3l-sm has a `config.json` of its own, so the fallback is an issue against the manifest reader and the manifest.
        - **Omitted files.** No runner of this step needs a vocabulary file the manifest leaves out: every reference tokenizer is built from `tokenizer.json`. inference from the libraries' loading rules, checked for the file of `FacebookAI/xlm-roberta-base` only; the loading rule above catches a miss.
        - **Raw results.** `bench/harness/raw.py` is standard library only (the plan as approved placed it at `bench/harness/reference/raw.py`; the fourth revision moves it flat into the harness, where the runners no longer are). It is the one definition of how the results of a closeness check set are held and stored: per text or pair, in the order of the check set, a state (`ok`, `shortened`, `refused` or `failed`) and, by the kind, the vector, the token ids with one label per token, or the pair label with the class probabilities. The label of a token is taken from the scores as point 3 of the report's procedure states. The encoder runner writes its records of the closeness check sets through this module, the token ids of every text of a token-label set included, which the comparison by token index needs. The closeness module of step 12 reads the reference through it and stores every configuration's results in the same format. The module's header documents the file layout, which the standard library reads without a third-party package; `bench/harness/tests/test_raw.py` writes and reads back a file of each kind.
    - Verification: `make bench-selftest && python3 -B -m bench.harness.frozen --check bench/checksets && make request-sets-selftest && make reference PART=encoders && make reference-check PART=encoders` (the first command gates the harness changes of this step; the second reads every check set with its reader; the last check reruns three texts per model and compares)
    - Dependencies: 6, 7, 8, 9. Item 1 of issue `261109-2030-plan-gaps-beside-the-harness-items-third-party-imports-below-the-harness-compare-check-and-asimas-timed-configuration.md` is worked in above: the runners lie under `bench/tools/reference/`, and nothing below `bench/harness/` imports a third-party package.

11. **Reference runner for the generative models and the chat templates, and its records**
    - Executor: code-implementer
    - Approval: none
    - Source: `261109-1831-request-sets-and-comparison-protocol.md`, `### (e) Measuring closeness` ("Check sets"; "Generated text: a measurement without a verdict")
    - Files: `bench/tools/reference/generation.py`, `bench/tools/reference/chat.py`, `bench/tools/tests/test_reference.py`, `bench/reference/<model>/` (generated), `Makefile`
    - Changes: For both generative originals at their published bf16 precision: the original's own continuation of each check prompt at temperature 0, 256 tokens long, and under that continuation the most likely next token and the five highest scores at every position. The token ids of every check prompt, which steps 15 and 17 feed to the comparison files. The rendered prompt of every check conversation through the published `chat_template.jinja`. Decoded text for the tokenizer check set. The step states how the 14B original was run within 64 GiB; fp32 would need about 56 GiB and is not viable. The two runners lie in `bench/tools/reference/` beside those of step 10 and run under the venv's Python, for the reason step 10 gives; they read the generation check prompts with the request reader of step 4, the conversations with the reader of `bench/harness/checksets.py`, and write through `bench/harness/raw.py` where the format applies.
        - **Files.** The runner loads both originals through transformers from `config.json`, the index file and the shards, and tokenises with `tokenizer.json`. `tokenizer_config.json` names `LlamaTokenizerFast` for the 14B model and `Qwen2Tokenizer` for the 9B model (read on 2026-11-09). On this route no file the manifest leaves out is needed. `params.json` belongs to the publisher's own inference package and is read beside `consolidated.safetensors`, which is not fetched. `SYSTEM_PROMPT.txt` is the publisher's suggested system message as a separate file; the template of the 14B model carries a default system message in its own text and inserts it when the first message is not a system message (`### What steps 7, 8 and 9 built, and what later steps fit`), so the file is not needed to render, and the step records whether the two texts agree. `processor_config.json` and the preprocessor files serve images. inference, not checked by a load: transformers 5.6 builds the 9B tokenizer from `tokenizer.json` without `vocab.json` and `merges.txt`. The loading rule of step 10 holds here as well, so a file that is needed after all stops the step by name before anything is fetched.
        - **System messages in the check sets.** Every generation check prompt of the 14B model carries a system message, because a prompt without one would carry the template's default of about 520 tokens and could not stay under 512; four prompts of the 9B set carry none. The generation check therefore exercises the 14B model's default-system-message path nowhere, and the chat check exercises it in the five conversations without a system message, whose rendered prompts hold the default text; `template-check` (step 48) must reproduce it from the template file. The record of this step states both facts.
        - **What the chat record carries.** Per conversation: `id`, the `messages`, `template_vars` and `add_generation_prompt` as the check set gives them, and the rendered prompt, in `bench/reference/<model>/chat.json` (name settled here). As in step 10 the record carries the input beside the output, so that `template-check` reads one file and parses no check set.
        - **Two templates for the 9B model.** Its `tokenizer_config.json` carries a chat template beside the file `chat_template.jinja`. The step records whether the two are identical and which one the reference implementation renders with; asima reads the file.
    - Verification: `make reference PART=generation && make reference-check PART=generation`
    - Dependencies: 6, 7, 9

**Phase B. Baseline of the comparison projects (steps 12 to 19)**

12. **ONNX Runtime as ax-k2-1 runs it**
    - Executor: code-implementer
    - Approval: **yes. Downloads third-party Go modules (`yalue/onnxruntime_go` v1.28.0, `daulet/tokenizers` v1.27.0), the ONNX Runtime 1.25.0 library and the tokenizer library into `bench/vendor/` inside the project tree** (the Go module cache is redirected there). Reads ax-k2-1's model files in place and changes nothing there.
    - Source: `261109-1831-request-sets-and-comparison-protocol.md`, `### (a) How ax-k2-1 calls each model today` (first paragraph), `### (d) The comparison projects` ("Participation"; "ONNX Runtime: invocation and settings"; model files and tokenizer files; "Choosing the configuration of llama.cpp and MLX"; "The session"), `### (e) Measuring closeness` (procedure; "Generated text: a measurement without a verdict"), `### Disagreements and defects` (items 1, 5, 6 and 7), `## Recommendations` (item 7)
    - Files: `bench/harness/adapters/base.py`, `bench/harness/protocol.py`, `bench/harness/records.py`, `bench/harness/machine.py`, `bench/harness/closeness.py`, `bench/harness/configurations.py`, `bench/harness/tests/test_closeness.py`, `bench/harness/tests/test_configurations.py`, `bench/harness/tests/test_protocol.py`, `bench/harness/tests/test_protocol_cli.py`, `bench/harness/tests/test_records.py`, `bench/harness/tests/test_machine.py`, `bench/harness/tests/fakes.py`, `bench/ort-go/go.mod`, `bench/ort-go/go.sum`, `bench/ort-go/main.go`, `bench/harness/adapters/ort.py`, `bench/results/closeness/` (generated), `bench/README.md`, `Makefile`
    - Changes: The step has two parts. The first extends the harness core and is verified by itself before the second starts; the second is the ONNX Runtime work the step had before.
        - **Extension of the harness core**, standard library only, as `### Configurations, closeness and screening` designs it. It works in the three items of issue `261109-2000-steps-12-to-18-rely-on-three-things-the-harness-of-step-4-does-not-offer-and-no-step-builds.md`. `make bench-selftest` passes before the ONNX Runtime part starts.
            - **Interface**, in `adapters/base.py`: `configuration` on `AdapterContext` and on `Adapter`, the optional module function `candidates(context)` with its candidate type, the exception `NeedsConfiguration`, and the two optional calls `Adapter.results(requests)` and `Adapter.most_likely_tokens(sequences)`. An adapter that does not implement a call raises `NotImplementedError`, as the two calls for the passes that do not decide already do. Every addition has a default. inference from reading the tests: the fake adapter and the 185 tests of step 4 pass unchanged, because every run record in them comes from a session over the fake adapter. A test of step 4 that has to change after all is named in the step's report with the reason.
            - **Result record**, in `records.py`: a run record carries the key `configuration`, taken from the adapter, and the record check requires it. File name, statuses and the command `records --check` stay as they are. No result record exists in the tree yet, so the schema number stays.
            - **Closeness**, in `closeness.py`: the figures of points 2 to 5 of the report's procedure for the three encoder kinds, with the thresholds of C7 and the verdict; the three figures for generated text from the tokens `most_likely_tokens` returns and the reference's own continuation with its five highest scores per position, with the verdict `none`; the closeness record of `## Data Structures` with its check before every write; the command `python3 -m bench.harness.closeness --check <file or directory>`. Results and reference are read and stored through `bench/harness/raw.py` of step 10. A closeness record names the model and carries the hash of its check set; the check compares the hash with the one `bench/checksets/FROZEN.sha256` holds for that model's file, and two models with byte-identical check sets share the hash by construction (`### What steps 7, 8 and 9 built, and what later steps fit`). The reader of the reference continuations of step 11 is not part of this step; step 15 adds it.
            - **Choice, screening and sessions**, in `configurations.py` and `protocol.py`: the command that measures the closeness of every candidate of a project and model, discards, screens and writes the selection record of `## Data Structures`, with `--candidate` to restrict it to named candidates and `--check` for selection records. A candidate whose results cannot be read, because the project cannot run it or its adapter does not return them, gets a closeness record with the status `not_measurable` and the reason. A candidate that stands in for another project gets its closeness record under that project's name. A project that raises `CannotRun` from `candidates` gets a selection record that selects nothing. The session of step 4 gains the number of rounds, ten by default, and a screening is a session of one candidate with three rounds and without the passes that do not decide. The runner reads the newest selection record of each project and model, passes the selected names to `create(context)`, runs one session per position where a project has several, writes `cannot_run` with the record's reason where nothing is selected, and turns `NeedsConfiguration` into an error that names `make configurations`. The option `--selection` names the directory of the selection records, `bench/results/selection` by default.
            - **Machine checks that wait**, in `machine.py`, moved here from step 18 because one screening follows the next directly. The check of step 4 takes one reading and refuses the session. One reading of the idle GPU showed 98 percent with no harness load running and 0 percent two seconds later. inference, not measured: the one-minute load average stays above 1.0 for a while after a run that used every core, so the single reading would refuse the second candidate and the second model. The check is therefore changed to wait: it reads once per second and passes at the first three consecutive readings in which the GPU is under 5 percent and the load average under 1.0, and it refuses when ten minutes pass without them. Mains power is read once and does not wait. The record carries the seconds waited and the last readings. The thresholds stay the report's; the waiting is this plan's departure from its single reading.
            - **Tests**, all without a model: the figures of each kind on results a test writes, with a text over the limit, a text whose token ids differ and a configuration that refuses a text; a closeness record that fails its check; the choice with fake adapters that have candidates, covering a failing candidate, one the project cannot run, a single remaining one, a kind without a verdict, a stand-in and an empty selection; a screening of three rounds; the sessions the runner derives from a selection record, including two selected configurations of one project and a project without a record; a result record with and without its configuration; the waiting check against readings a test supplies.
            - **Targets.** `configurations` gets its `##` line and its rule: it calls `python3 -m bench.harness.configurations` with `--project`, `--model` and `--part` from `PROJECT`, `MODEL` and `PART`, and writes to `bench/results/closeness/` and `bench/results/selection/`. `bench/README.md` gains the two directories, `build/closeness-raw/` and the three check commands.
        - **ONNX Runtime.** A separate Go module that mirrors ax-k2-1's call shape per model group, in one process with the model loaded once. Per text: one tokenisation with the tokenizer file ax-k2-1 uses, `int64` tensors of shape `[1, seq]`, one `Run`, post-processing in Go; default session options and the runtime's default threads. The tokenizer file is handled as ax-k2-1 handles it: truncation is removed, and **the padding stays as each file has it**, so all-MiniLM-L6-v2 runs padded to 128 tokens. Embedders add the role prefix of the manifest, pool as the model prescribes and normalise; a text over the cap is refused, as ax-k2-1 refuses it. The token-label models wrap each text in the two special tokens with an all-ones mask whose element type follows the graph's declaration. The classifier builds the pair and caches the token ids of each distinct hypothesis. The runner reads a request set, times the loop in process and returns results for the closeness measurement. ONNX Runtime stays at 1.25.0, the version ax-k2-1 ships; the step checks that the library's SHA-256 equals ax-k2-1's pin, which the report's part (a) quotes. The project takes part for the seven models ax-k2-1 configures an ONNX file for.
        - **Adapter.** `bench/harness/adapters/ort.py` exposes `create(context)`, as the runner of step 4 looks it up. For a model without an `[models.ort]` table it raises `DoesNotTakePart` with the reason, and the runner writes that record. The adapter starts the Go program as its child and reports the time that program measured. It finds each file through the function of step 7: the files of all-MiniLM-L6-v2, snowflake-arctic-embed-m-v2.0, sat-3l-sm, the named-entity model and the classifier in place under the root `ax_models`, the fetched files of bge-small-en-v1.5 and multilingual-e5-base under `models/<dir>/ort/`. Before the first load it compares size and SHA-256 of each file with the manifest and stops on a difference; a root that does not exist is an error that names it. The project has one configuration, `default`, and its module has no `candidates`. The adapter implements `results` for the three encoder kinds: the Go program returns per text the vector, the token ids with one label per token or the pair label with the class probabilities, and for a text it refuses the state `refused`. `make configurations PROJECT=ort` then writes one closeness record for each of the seven models, each flagged as taken as ax-k2-1 runs it whatever the figure.
        - **The `baseline` target.** Its rule calls `python3 -m bench.harness.protocol` and passes `--project`, `--model`, `--part` and `--dry` from the variables `PROJECT`, `MODEL`, `PART` and `DRY`. A full run writes to `bench/results/baseline/`. A dry run writes to `bench/results/dry/`, so that the first directory holds the records of full sessions only. A dry session records the machine state with what the checks found and goes on whatever they found; the runner of step 4 does that by itself.
    - Verification: `make bench-selftest && make configurations PROJECT=ort && make baseline PROJECT=ort DRY=1`. The first command gates the harness extension. The second writes one closeness record for each of the seven models. The third writes one valid dry record for each of the seven models, with the configuration `default`, and a "does not take part" record with reason for bge-m3, Qwen3-Embedding-0.6B and the two generative models
    - Dependencies: 4, 5, 8, 10 (the reference records, `raw.py` and the extended frozen check). The file for bge-small-en-v1.5, the inactive embedders and the participation of ONNX Runtime are ruled as proposed (`## Open Questions`), so the step takes part for the seven models without a pending question. The third revision worked in issue `261109-2000-steps-12-to-18-rely-on-three-things-the-harness-of-step-4-does-not-offer-and-no-step-builds.md`: the call that returns results, the closeness record, the selection of a configuration and the screening are now this step's own.

13. **Ollama as ax-k2-1 runs it**
    - Executor: code-implementer
    - Approval: **yes. Restarts the local Ollama server with the settings of ax-k2-1's class for this machine, which is `local-32gb`: `OLLAMA_CONTEXT_LENGTH=32768` and no other variable. Restores the previous state afterwards.** Uses the two models already pulled; pulls nothing. Ollama stays at the installed 0.40.0.
    - Source: `261109-1831-request-sets-and-comparison-protocol.md`, `### (a) How ax-k2-1 calls each model today` ("Which class applies on the reference machine"), `### (c) The rule for the number of generated tokens` (the Ollama row; "Sampling"), `### (d) The comparison projects` ("Ollama: invocation and settings"), `### Disagreements and defects` (items 3, 5 and 10), `## Implications` (third paragraph), `## Recommendations` (item 7)
    - Files: `bench/harness/adapters/ollama.py`, `Makefile`
    - Changes: Calls `POST /v1/chat/completions`, not streamed, with exactly the fields ax-k2-1 sends: `model`, `messages`, `max_tokens`, `temperature` 0, `reasoning_effort` `none`, and no `response_format`. Each model's session loads its own model, and the server's prompt cache stays on. The adapter records per session the Ollama version, the server settings, the output of `ollama show` with the stored default parameters, the runner `ollama ps` names, and `size` and `size_vram`. **For `ministral-3:14b` it records the runner and the variant digest and checks both against the manifest**, because the tag holds two variants. Per request it records `usage.completion_tokens`, `finish_reason` and the cached prompt tokens; the token rule is met when the count equals `max_tokens` and the reason is `length`. The readers of step 4 read the runner process, a child of `ollama serve`. The adapter records that next-token scores cannot be read through this endpoint. **The dry run sends both generative request sets once, and the step reports for every request whether it ended on the limit.** A request that ends early is a finding of this step; the step changes no request file, and what follows is a clause of `## Where this work stops`.
        - **Adapter.** `bench/harness/adapters/ollama.py` exposes `create(context)` and raises `DoesNotTakePart` for a model without an `[models.ollama]` table, which is every model of the encoder part. In the record the stop cause is one of the runner's values `limit`, `end_token` and `stop_sequence`: the adapter maps the endpoint's `finish_reason` `length` to `limit` and `stop` to `end_token`, and keeps the endpoint's own value and the cached prompt tokens in the request's `details`. The process whose GPU time and memory are read is the runner process, which is no child of the harness, so its peak resident size is the largest sample the readers took. The project has one configuration, `default`, and its module has no `candidates`. The adapter implements neither results call of step 12, because the endpoint returns no scores: the closeness of Ollama's two files is measured through candidates of llama.cpp and MLX that stand in for it (steps 15 and 17).
        - **Reading tag and runner.** `ollama list` and `/api/tags` show `ministral-3:14b` once per variant, so the adapter never takes the first row of a tag: it picks the variant whose digest the manifest names. `ollama show` prints no runner line for `qwen3.5:9b`. The runner is therefore read from `details.runner` of `/api/show` or `/api/tags`, and from `/api/ps` for the loaded model, and the output of `ollama show` is recorded as the settings it states.
        - **Context.** The manifest holds no cap for the generative models. The context of 32 768 tokens is the server setting this step applies; the adapter records it among the settings and, where `/api/ps` reports it, the context the loaded model runs with.
    - Verification: `make bench-selftest && make baseline PROJECT=ollama DRY=1`; the second command writes one dry record per generative model that carries, for every request, the number of generated tokens, the stop cause, the endpoint's finish reason and `token_rule_met`, and a "does not take part" record for each model of the encoder part (the first command added in the fourth revision: the adapter lies below `bench/harness/`, which the self-test reads)
    - Dependencies: 4, 5, 8, 12 (the `baseline` rule, which this step's verification calls, and the result record with its key `configuration`). Ollama at 0.40.0 and its participation for the two generative models alone are ruled as proposed (`## Open Questions`).

14. **llama.cpp: build, runner, encoder models**
    - Executor: code-implementer
    - Approval: **yes. Clones and builds llama.cpp at a pinned commit in `bench/vendor/llama.cpp` inside the project tree; nothing is installed system-wide.** The commit is the release current on the day the step runs; on 2026-11-09 that was `v0.9.0`, commit `cd959bae`. Converts the encoder originals to its file format, about 8 GiB more. Size of the checkout and build not established. The screening of the step takes timed runs, so the machine must be on mains power and otherwise idle for it.
    - Source: `261109-1831-request-sets-and-comparison-protocol.md`, `### (d) The comparison projects` ("Participation"; "Versions"; "llama.cpp: invocation and settings"; "Choosing the configuration of llama.cpp and MLX"), `### (e) Measuring closeness` (procedure), `## Recommendations` (item 7)
    - Files: `bench/tools/build_llamacpp.sh`, `bench/llamacpp/CMakeLists.txt`, `bench/llamacpp/runner.cpp`, `bench/harness/adapters/llamacpp.py`, `bench/results/closeness/` (generated), `bench/results/selection/` (generated), `Makefile`
    - Changes: An in-process runner against llama.cpp's own C interface, built in release mode with Metal, all layers on the GPU. Model files are converted from the originals with the project's own converter at the same commit. Embedders run with the pooling type the model prescribes and are normalised by the runner; all texts of a request go into the runner in one call. For each model of the encoder part the step delivers either a working configuration or a record that the project cannot run it, with the reason (C1.3). The report found no ready route for the GTE architecture and for the token-label heads in the published sources; the step establishes each case. Candidates are the output type (`f32` or `f16`), the batch layout and the number of sequences per batch. `bench/harness/adapters/llamacpp.py` exposes `create(context)` and serves both parts from one module. For a model the project cannot run it raises `CannotRun` with the reason, and the runner writes the record C1.3 asks for.
        - **Candidates and results**, on the interface of step 12. The module names the candidates of a model through `candidates(context)`, each with a name that says output type, batch layout and sequences per batch, and `create(context)` builds the adapter for the one `context.configuration` names. Without a name it raises `NeedsConfiguration`. The adapter implements `results` for the three encoder kinds: the runner returns per text the vector, the token ids with one label per token or the pair label with the class probabilities.
        - **The choice**, by the command of step 12 and as the report states: `make configurations PROJECT=llamacpp PART=encoders` runs every candidate on the closeness check set, discards a failing one, times each remaining one with one warm-up and three runs and selects the lowest median for the full protocol. The step writes no screening and no record code of its own. The closeness records and the selection record hold the candidates, their closeness figures and their screening times. Where no candidate of a model passes, the selection record selects nothing, and the runner writes `cannot_run` with that reason.
    - Verification: `make bench-selftest && make configurations PROJECT=llamacpp PART=encoders && make baseline PROJECT=llamacpp PART=encoders DRY=1`. The first command gates the adapter below `bench/harness/`. The second writes, for every model of the encoder part, a closeness record per candidate the project can run and one selection record. The third writes a dry record in the selected configuration, or the "cannot run" record
    - Dependencies: 4, 5, 6, 7, 8, 10, 12. Step 12 delivers the results call, the closeness record, the screening and the selection this step uses. The third revision closed items 2 and 3 of issue `261109-2000-steps-12-to-18-rely-on-three-things-the-harness-of-step-4-does-not-offer-and-no-step-builds.md` there.

15. **llama.cpp: generative models**
    - Executor: code-implementer
    - Approval: none beyond step 14; uses about 80 GiB more disk for the converted files (estimate). The rungs are built one at a time, free space is checked first, and the step stops and reports below 30 GiB free.
    - Source: `261109-1831-request-sets-and-comparison-protocol.md`, `### (c) The rule for the number of generated tokens` (the llama.cpp row), `### (d) The comparison projects` ("llama.cpp: invocation and settings"), `### (e) Measuring closeness` ("Generated text: a measurement without a verdict")
    - Files: `bench/llamacpp/runner.cpp`, `bench/harness/adapters/llamacpp.py`, `bench/harness/closeness.py`, `bench/harness/tests/test_closeness.py`, `bench/results/closeness/` (generated), `bench/results/selection/` (generated)
    - Changes: Converts both originals and builds a ladder of weight sizes (16-bit, 8-bit, about 4-bit) with the project's quantiser. **Token rule**: the runner drives the decode loop itself, stops after `max_tokens` tokens and never on an end token; end-of-generation tokens are excluded from the choice; it reports its token count and the stop cause. **Agreement**: the runner is fed the token ids of each check prompt followed by the reference continuation and reads the scores at every position. Per rung it records the share of positions whose most likely token equals the original's, the share where that token is among the original's five highest, and per prompt the first position that differs. The same three figures are recorded for the model file Ollama uses for the 14B model, loaded directly from the blob the manifest names. The figures are a measurement without verdict. The step records whether the project can run the 9B model's architecture.
        - **Rungs as candidates**, on the interface of step 12. For a generative model `candidates(context)` names the rungs the step built, the smallest weights first, and one more candidate for the 14B model: the file Ollama runs, which stands in for the project `ollama` and is never timed. The adapter implements `most_likely_tokens`, through which the runner returns the most likely token at every position of each continuation.
        - **Reference continuations.** `bench/harness/closeness.py` gains the reader of the records step 11 wrote: per check prompt the token ids of the prompt, the continuation and the five highest scores per position. A test reads a record the test writes. The figures and the closeness record of the generation kind are those of step 12.
        - **Records.** `make configurations PROJECT=llamacpp PART=generation` writes one closeness record per rung, with the three figures and the verdict `none`, and one for Ollama's file of the 14B model under the project name `ollama`. Generated text has no verdict yet, so the selection record selects every rung the project can run, and the dry run loads each of them. Where the project cannot run the 9B model's architecture, the selection record of that model selects nothing and carries the reason.
    - Verification: `make bench-selftest && make configurations PROJECT=llamacpp PART=generation && make baseline PROJECT=llamacpp PART=generation DRY=1`. The first command gates the reader added to the harness core. The third writes one dry record per selected rung
    - Dependencies: 11, 14

16. **MLX: encoder models**
    - Executor: code-implementer
    - Approval: none beyond step 6; about 8 GiB more disk. The screening of the step takes timed runs, so the machine must be on mains power and otherwise idle for it.
    - Source: `261109-1831-request-sets-and-comparison-protocol.md`, `### (d) The comparison projects` ("Participation"; "MLX: invocation and settings"; "Choosing the configuration of llama.cpp and MLX"), `### (e) Measuring closeness` (procedure)
    - Files: `bench/harness/adapters/mlx_enc.py`, `bench/mlx/__init__.py`, `bench/mlx/enc.py`, `bench/results/closeness/` (generated), `bench/results/selection/` (generated), `bench/README.md`, `Makefile`
    - Changes: Runs the encoder models through `mlx_embeddings.load` on the GPU, in process: the adapter starts a child with the Python of `bench/.venv`, the model runs inside that child without a network hop, and the harness itself imports no MLX. **The child's program is `bench/mlx/enc.py`**, started as `bench/.venv/bin/python -B -m bench.mlx.enc`: the runner directory of the MLX project, beside `bench/ort-go/` and `bench/llamacpp/`, outside `bench/harness/` because it imports `mlx_embeddings` (item 1 of issue `261109-2030-plan-gaps-beside-the-harness-items-third-party-imports-below-the-harness-compare-check-and-asimas-timed-configuration.md`; the rule is `### What steps 7, 8 and 9 built, and what later steps fit`). The child reads the requests the adapter hands it, times the loop, returns the times and, for `results`, the results in the format of `bench/harness/raw.py`, which it imports from the harness as standard-library code. `bench/README.md` adds `mlx/` to the row of the runner programs. The module `mlx_enc` exposes `create(context)` for the project name `mlx`; step 17 adds `mlx_gen` for the generation part, and the runner of step 4 prefers the module of the part. The adapter takes the pooling the model prescribes from the last hidden state, because the package's ready-made text embedding pools by mean for the BERT and XLM-RoBERTa families. Candidates are the published precision or 16-bit floats, and the whole request padded to its longest text or length-sorted sub-batches. Per model a working configuration or a "cannot run" record with reason.
        - **Candidates, results and the choice**, as in step 14 and on the interface of step 12: `mlx_enc` names its candidates through `candidates(context)`, builds the adapter for the one `context.configuration` names, raises `NeedsConfiguration` without a name and implements `results` for the three encoder kinds. `make configurations PROJECT=mlx PART=encoders` measures closeness, screens and writes the selection record. The step writes no screening and no record code of its own.
    - Verification: `make bench-selftest && make configurations PROJECT=mlx PART=encoders && make baseline PROJECT=mlx PART=encoders DRY=1`, with the records step 14 names for its own project; the first command gates the adapter below `bench/harness/`
    - Dependencies: 4, 5, 6, 7, 8, 10, 12. Step 12 delivers the results call, the closeness record, the screening and the selection, so this step does not wait for step 14.

17. **MLX: generative models**
    - Executor: code-implementer
    - Approval: none beyond step 6; about 80 GiB more disk (estimate), under the same rule as step 15
    - Source: `261109-1831-request-sets-and-comparison-protocol.md`, `### (c) The rule for the number of generated tokens` (the MLX row), `### (d) The comparison projects` ("MLX: invocation and settings"), `### (e) Measuring closeness` ("Generated text: a measurement without a verdict", with its last paragraph), `### Disagreements and defects` (item 11)
    - Files: `bench/harness/adapters/mlx_gen.py`, `bench/mlx/gen.py`, `bench/results/closeness/` (generated), `bench/results/selection/` (generated)
    - Changes: As step 15, through mlx-lm, with the child's program in `bench/mlx/gen.py`, started by the adapter as step 16 starts `bench.mlx.enc`; the adapter below `bench/harness/` imports no MLX. The ladder is built with `mlx_lm.convert`. **Token rule**: `generate_step` with `max_tokens` and a logits processor that excludes the end tokens; the adapter reports the count of yielded tokens. **Agreement**: the three figures of step 15 per rung, read from one forward pass over prompt and continuation; the step establishes that the pass returns the scores of every position. **The file Ollama runs for the 9B model** is stored as 788 tensor blobs in the nvfp4 format, and mlx-lm may be unable to load it. The step establishes that first. Where the file loads, its three figures are recorded. Where it does not, the step writes a record "agreement share not measurable" with the reason and goes on; step 19 reports the gap and step 25 puts it to the user.
        - **Rungs as candidates**, as in step 15 and on the interface of step 12: `mlx_gen` names the rungs through `candidates(context)`, the smallest weights first, and implements `most_likely_tokens`. The file Ollama runs for the 9B model is one more candidate, which stands in for the project `ollama` and is never timed. `make configurations PROJECT=mlx PART=generation` writes one closeness record per rung and one under the project name `ollama`. Where mlx-lm cannot load Ollama's file, the adapter raises `CannotRun` for that candidate, and the command writes the closeness record with the status `not_measurable` and the reason: that record is the "agreement share not measurable" record. Where the forward pass does not return the scores of every position, the records of the rungs carry that status as well, and the rungs are selected all the same, because generated text has no verdict yet.
    - Verification: `make bench-selftest && make configurations PROJECT=mlx PART=generation && make baseline PROJECT=mlx PART=generation DRY=1`, with either the measured closeness record or the `not_measurable` record for the file Ollama runs for the 9B model, and one dry record per selected rung; the first command gates the adapter below `bench/harness/`
    - Dependencies: 11, 16

18. **Run and record the baseline**
    - Executor: code-implementer
    - Approval: none; the machine must be on mains power and otherwise idle for the run, which takes hours
    - Source: `261109-1831-request-sets-and-comparison-protocol.md`, `### (c) The rule for the number of generated tokens` ("When the rule is missed"), `### (d) The comparison projects` ("The session"), `### (f) Reading GPU use and peak memory` ("Procedure"), `### Disagreements and defects` (item 12)
    - Files: `bench/harness/baseline_check.py`, `bench/harness/tests/test_baseline_check.py`, `bench/results/baseline/` (generated), `docs/measurement.md`, `Makefile`
    - Changes: The full protocol for every model and every project that can run it, in the session mode the rule of `### Rules the report of step 1 fixes for several steps` selects, with the GPU and memory readings and the passes that do not decide. The figure that rule sums is the one step 4 fixed: per project the larger of its peak footprint and its resident size after the warm-up run, decided on the running sum while the projects load one after another. Before the Ollama sessions the step compares the server's version and the model digests with what step 13 recorded under `bench/results/dry/`; where one differs it repeats step 13's dry run first. One model's baseline is run a second time to confirm that the medians fall within the recorded spread.
        - **Which configuration is timed.** The runner of step 12 takes it from the selection records, and the result record names it in `configuration`. ONNX Runtime and Ollama run their one configuration, `default`, as ax-k2-1 runs them. For an encoder model llama.cpp and MLX each run the candidate that steps 14 and 16 selected, the lowest screening median among those that pass closeness. For the two generative models llama.cpp and MLX run every rung that steps 15 and 17 selected, as the user ruled on 2026-11-09 (`## Open Questions`): one session per weight size, the smallest first, with Ollama in the first session. The command `python3 -m bench.harness.configurations` with `--candidate` stays the way to time fewer rungs should the user later want that; it writes a newer selection record and changes no code. Before the run the step states its expected duration, from the times of the dry runs and the screening runs.
        - **Commands.** `make baseline` runs one session per model over the comparison projects and writes to `bench/results/baseline/`. It is the baseline that counts, because the protocol alternates the projects within a session. `make baseline PROJECT=<p>` is the one command per project that C1.5 asks for: it repeats one project alone, in a session without alternation, and `session.projects` of a record shows which kind of session a figure comes from. For a project with several selected configurations either command runs one session per position. `make configurations PROJECT=<p>` repeats the closeness measurement and the choice of one project. All three are written down in `docs/measurement.md` with the preconditions. One precondition is new: the root `ax_models` of the manifest names a directory of the reference machine, and the ONNX Runtime part can be repeated elsewhere only with a copy of ax-k2-1's model directory and the root set to it. No command of this step passes `--skip-machine-checks`.
        - **The check behind `baseline-check`**, which step 4 did not build: `bench/harness/baseline_check.py`, standard library only, with tests against records the test writes. It reads the manifest, the project names of the protocol runner (`COMPARISON_PROJECTS`) and every record under `bench/results/baseline/`, each through the record check of step 4. The directories it reads and the project names are arguments with these defaults, so that a later check of a comparison can call the same module. A pair of model and project without a record fails the check and is named. A `timed` record also fails when its machine state was not checked or names a failure, or when the hash of its request set differs from the one `bench/requests/FROZEN.sha256` holds for that model's file; the check joins on the model name and never on the hash, because two models have byte-identical request sets (`### What steps 7, 8 and 9 built, and what later steps fit`). The module takes, as arguments with defaults, the results directory, the project names, and the names of the projects whose deciding record has to be `timed`, none at the baseline; `compare-check` (step 32) passes `asima` there.
            - **Which record decides.** Where a pair has a selection record under `bench/results/selection/`, the newest one names the configurations the pair has to show, and for each of them the newest result record with that `configuration` decides. A pair whose newest selection record selects nothing has to show `cannot_run`. A pair without a selection record has one configuration, and its newest result record decides, as before. The status of a deciding record has to be `timed`, which the record check holds to ten counted runs with median and spread, `cannot_meet_token_rule`, `cannot_run` or `does_not_take_part`. A selected configuration without a result record fails the check and is named.
            - **The closeness half**, which the second revision left waiting. For every deciding record that is `timed` or `cannot_meet_token_rule` the check takes the newest closeness record of the same model, project and configuration under `bench/results/closeness/`, read through the check of step 12. It fails, naming model, project and configuration, in each of these cases: no such record exists; the hash of its check set is not the one `bench/checksets/FROZEN.sha256` holds; it was measured through the project itself and names another project version or other model files than the result record; its verdict is `fail` and the project is llama.cpp or MLX; its status is `not_measurable` and the model is of an encoder kind. A verdict `fail` of ONNX Runtime or Ollama passes, because both are taken as ax-k2-1 runs them. A record of generated text passes with the verdict `none`, and with the status `not_measurable` where it gives the reason, which is the case steps 17 and 19 report.
            - The `##` line of `baseline-check` in the `Makefile` is brought into line with what the check now holds.
        - **Machine checks.** The check that waits for a settled machine is step 12's since the third revision, because the screening runs of step 14 are the first timed runs. Every session of this step starts behind it, and `make baseline` starts each model's session directly after the last one ended.
    - Verification: `make bench-selftest && make baseline && make baseline-check`
    - Dependencies: 12, 13, 14, 15, 16, 17. The rulings this step waited for (the file for bge-small-en-v1.5, the inactive embedders, the participation of ONNX Runtime and Ollama, the Ollama version, and which rungs of the generative ladders are timed) were all given as proposed on 2026-11-09 (`## Open Questions`), so no ruling holds the step. Where step 13 reported a request that ended before the limit: the user's decision on that request set.

19. **Report the baseline to the user**
    - Executor: analyst
    - Approval: none; the report goes to the user
    - Source: `261109-1831-request-sets-and-comparison-protocol.md`, `### (c) The rule for the number of generated tokens` ("When the rule is missed"), `### Disagreements and defects` (item 11), `## Implications`
    - Files: one analysis report in the work item's analysis store, topic `baseline-of-the-comparison-projects`
    - Changes: Per model: every project's median and spread, the fastest, the configurations and their closeness, and the projects that cannot run it. For llama.cpp and MLX the candidates of each encoder model with their closeness figures and screening medians, from the closeness and selection records, so that the reader sees how close the choice was. A project that ran a model and passed closeness in no candidate is named apart from a project that could not load the model. For the generative models one figure per project and rung, each with the session it comes from. A clear statement for each model for which no project can run it. For each model with a single competitor: which project it is, on which device it ran and at which weight precision, because a lead over a CPU project on int8 files reads differently from a lead over a GPU project. Every project that could not meet the token rule for a request set, with the counts. The agreement figures of the generative ladders and of the files Ollama runs, as input to the open decision on closeness, and a plain statement where such a figure could not be measured.
    - Verification: no command exists. The orchestrator checks every figure in the report against `bench/results/baseline/`, `bench/results/closeness/` and `bench/results/selection/`.
    - Dependencies: 18

**Phase C. GPU routines and early evidence (steps 20 to 25)**

20. **Create the runtime skeleton and the Metal host module**
    - Executor: code-implementer
    - Approval: none
    - Files: `Cargo.toml`, `rust-toolchain.toml`, `runtime/Cargo.toml`, `runtime/build.rs`, `runtime/src/lib.rs`, `runtime/src/gpu/mod.rs`, `runtime/src/gpu/host.rs`, `runtime/gpu/host/metal_host.h`, `runtime/gpu/host/metal_host.m`, `runtime/gpu/kernels/selftest.metal`, `runtime/tests/gpu_selftest.rs`, `runtime/examples/mapped_buffer_probe.rs`, `bench/harness/probes/mapped_buffer_probe.py`, `bench/harness/tests/test_mapped_buffer_probe.py`, `bench/results/probes/mapped_buffer.json` (generated), `bench/harness/readers.py`, `Makefile`, `CLAUDE.md`
    - CLAUDE.md: The build, test, lint and audit commands exist from this step and are what every later session runs to validate a change; without them in the always-loaded file a session validates with the wrong command or none.
    - Changes: A Cargo workspace with no dependency, pinned to the installed 1.97.1. `build.rs` compiles the Objective-C module with the system clang using the standard library only. The host module's flat interface: open the device and check its GPU family, create a shared buffer, wrap mapped memory as a buffer without copying, compile a library from source with constants, cache pipelines, begin a pass, dispatch, commit, wait, report errors as strings; Objective-C exceptions are caught inside the module. Shader sources are embedded in the library. Targets `build`, `test`, `lint` (rustfmt, clippy with warnings as errors) and `audit-own-code` (the workspace has no external package; the link line names only system libraries and frameworks). `CLAUDE.md` gains the commands of these targets.
        - **Probe of the mapped-buffer case**, the measured basis for the open question on the memory reading. The probe of step 4 left one case out: a GPU buffer created without a copy over a mapped file, which is how asima holds its weights. A small program built on the host module maps a file of 1 GiB read-only, wraps the mapping as a GPU buffer without a copy, lets a shader read every page and then reads every page from the CPU. For contrast it allocates a GPU buffer of the same size through Metal, fills it on the GPU and then reads it from the CPU. A harness probe starts the program as its child. After each stage it takes the peak footprint and the resident size with the readers of step 4, and the peak resident size when the child ends. Once, it also runs `footprint` and `vmmap --summary` on the child and records whether each works without `sudo` and what it reports for the mapped file and for the GPU buffer. The result file states per stage the growth of both figures against the known sizes. For asima's layout it states whether the footprint, the resident size, the larger of the two and their sum match the known sizes, undercount them or overcount them. The file is committed unedited, and the header of `bench/harness/readers.py` gains the finding. If the wrap of a read-only file mapping fails, the probe records the failure and the step reports it, because `### GPU routines` rests on that wrap. Step 25 puts the figures to the user.
    - Verification: `make build && make test && make lint && make audit-own-code && make bench-selftest && python3 -m bench.harness.probes.mapped_buffer_probe --out bench/results/probes/mapped_buffer.json` (the probe exits 0 when every reading was taken, whatever the readings show)
    - Dependencies: 2, 3; the user's ruling on the language decision and on the macOS floor. The probe uses the readers of step 4.

21. **GPU routines for encoders, part 1: matrix products**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/gpu/kernels/linear.metal`, `runtime/src/gpu/routines/mod.rs`, `runtime/src/gpu/routines/linear.rs`, `runtime/src/gpu/reference.rs`, `runtime/tests/kernel_linear.rs`
    - Changes: The `linear` routine for fp32, fp16 and bf16 weights with bias and optional fused activation, built on SIMD-group matrix functions with a tile size chosen by measurement. The step establishes that those functions exist on the M1's GPU family and records the source. CPU references in Rust and, for tests only, `cblas_sgemm`.
    - Verification: `cargo test --offline --release --test kernel_linear`
    - Dependencies: 20

22. **GPU routines for encoders, part 2: attention, norms, lookup, pooling**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/gpu/kernels/attention.metal`, `runtime/gpu/kernels/norm.metal`, `runtime/gpu/kernels/embed.metal`, `runtime/gpu/kernels/pool.metal`, `runtime/src/gpu/routines/attention.rs`, `runtime/src/gpu/routines/norm.rs`, `runtime/src/gpu/routines/embed.rs`, `runtime/src/gpu/routines/pool.rs`, `runtime/tests/kernel_encoder.rs`
    - Changes: `attention_packed` over a packed batch with an extent table, in a form that never stores the score matrix so that 8 192 tokens fit, and in a tiled form; the benchmark of step 23 decides which form serves which length. `norm_residual`, `embed_sum_norm`, `pool_normalise`. Tests include sequences of length one, mixed lengths in one batch and the longest length each model allows.
    - Verification: `cargo test --offline --release --test kernel_encoder`
    - Dependencies: 21

23. **Synthetic encoder forward pass and its bound**
    - Executor: code-implementer
    - Approval: none
    - Files: `tools/kernel-bench/Cargo.toml`, `tools/kernel-bench/src/main.rs`, `tools/kernel-bench/src/encoders.rs`, `bench/results/kernel-bounds/encoders.json` (generated), `Makefile`
    - Changes: A tool that assembles the routines into a forward pass with random weights at the shape of each encoder model and runs it over the token lengths of that model's frozen request set, as recorded in step 10. It reports the time per request set, which is a lower bound on asima's time because tokenisation is missing.
    - Verification: `make kernel-bench PART=encoders` writes one bound per encoder model
    - Dependencies: 10, 22

24. **Matrix products on compressed weights and the decoding bound**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/gpu/kernels/qlinear.metal`, `runtime/src/gpu/routines/qlinear.rs`, `runtime/tests/kernel_qlinear.rs`, `tools/kernel-bench/src/generation.rs`, `bench/results/kernel-bounds/generation.json` (generated)
    - Changes: The `qlinear` routine for group-quantised weights at 8 and 4 bits in vector and matrix form, tested against the dequantised product. A synthetic run at the shapes of the two generative models that reads every weight once per token, for bf16, 8-bit and 4-bit weights, and a synthetic prompt pass at the request sets' prompt sizes. It reports tokens per second per weight size as an upper bound.
    - Verification: `cargo test --offline --release --test kernel_qlinear && make kernel-bench PART=generation`
    - Dependencies: 21

25. **Feasibility assessment and the first gate**
    - Executor: analyst
    - Approval: **yes, by its purpose: the report is put to the user, who decides whether the work continues for each model whose bound rules a lead out.** The open decision on closeness for generated text is put to the user with this report. Where step 17 could not measure the agreement of the file Ollama runs for the 9B model, that gap is put to the user with the same decision. The open question on the memory reading is put to the user with this report as well, with the figures of the probes of steps 4 and 20; it has to be ruled before step 43.
    - Source: `261109-1831-request-sets-and-comparison-protocol.md`, `### (e) Measuring closeness` (last paragraph), `### Disagreements and defects` (item 11)
    - Files: one analysis report in the work item's analysis store, topic `is-a-lead-reachable`
    - Changes: Per encoder model, the bound of step 23 against the fastest baseline median. Per generative model and weight size, the bound of step 24 against the fastest baseline figure, beside the agreement share of the comparison files at that size. For each model one of two statements: "a lead is ruled out with these routines" or "not ruled out", with the reasoning that the second proves nothing. Where the file Ollama runs for the 9B model could not be loaded by mlx-lm, the report says that the bar the spec proposes for generated text (spec, `## User Decisions Pending`, item 3) has no figure for that model, and names what the user can decide instead. A section on the memory reading: what the probes of steps 4 and 20 measured, which reading counts asima's layout in full, and the options of `## Open Questions` with what each reports for the probe's known sizes.
    - Verification: no command exists. The orchestrator checks every figure against `bench/results/`.
    - Dependencies: 19, 20 (the probe result), 23, 24

**Phase D. First encoder models end to end (steps 26 to 32)**

26. **JSON reader, error type, model configuration**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/src/json.rs`, `runtime/src/error.rs`, `runtime/src/config.rs`, `runtime/tests/json_conformance.rs`
    - Changes: An own JSON reader that keeps strings exact, including escaped surrogates, and reads a 17 MiB tokenizer file without building a full tree where a streaming read suffices. One error type that carries a code, the file and the reason. Reading of `config.json` into a typed description of the architecture; an unknown architecture is an error that names it.
    - Verification: `cargo test --offline json && cargo test --offline --test json_conformance && cargo test --offline config`
    - Dependencies: 20

27. **safetensors reader, mapped weights, memory check**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/src/weights/mod.rs`, `runtime/src/weights/safetensors.rs`, `runtime/src/weights/mmap.rs`, `runtime/src/weights/budget.rs`, `runtime/tests/weights_synthetic.rs`, `runtime/tests/weights_models.rs`
    - Changes: Reads single files and sharded sets. Validates the header: bounds, overlaps, element types. Maps files and hands them to the GPU without a copy. Computes a model's memory need before anything is computed and refuses a model that exceeds what the machine provides, stating need and available amount; a caller option lowers the available amount, which is how the 16 GB and 8 GB budgets are checked on the reference machine. A missing, damaged or unsupported file is an error naming file and reason.
    - Verification: `cargo test --offline --test weights_synthetic && ASIMA_MODELS=models cargo test --offline --test weights_models -- --ignored`
    - Dependencies: 7, 26

28. **Unicode table generator and the tables WordPiece needs**
    - Executor: code-implementer
    - Approval: **yes. Adds files of the Unicode Character Database (Unicode licence, a few MiB) to the repository as generator input.**
    - Files: `tools/unicode-gen/Cargo.toml`, `tools/unicode-gen/src/main.rs`, `data/ucd/<version>/`, `runtime/src/unicode/mod.rs`, `runtime/src/unicode/tables_category.rs` and `runtime/src/unicode/tables_decomposition.rs` (generated, committed), `Makefile`
    - Changes: A generator, standard library only, that emits compact lookup tables per named Unicode version. The step reads from the reference tokenizer's sources which version each of its components uses and records it in the module header. Tables for this step: general category, white space, punctuation, canonical decomposition and combining class.
    - Verification: `make unicode-tables && git diff --exit-code runtime/src/unicode && cargo test --offline unicode`
    - Dependencies: 20; the user's confirmation that derived Unicode tables count as data

29. **WordPiece tokenizer**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/src/tokenizer/mod.rs`, `runtime/src/tokenizer/file.rs`, `runtime/src/tokenizer/bert_normalizer.rs`, `runtime/src/tokenizer/bert_pretokenizer.rs`, `runtime/src/tokenizer/wordpiece.rs`, `runtime/src/tokenizer/postprocess.rs`, `runtime/tests/tok_exact.rs`, `Makefile`
    - Changes: The reader of `tokenizer.json` into typed stages, with the load error for unknown stages. The reader does not rely on a `type` key in the `model` object, because one file of the model set has none (step 34). The BERT normaliser and pre-tokeniser, the WordPiece model, the template post-processor for single texts and pairs, shortening to a limit with a flag. A `tok-check` target that compares asima's ids with the reference record for every text of the check set. The check reads the record of step 10, `bench/reference/<model>/tokenizer.json`, which carries each string beside its ids and its normalised form (`## Data Structures`), so the Rust side parses no check-set file; steps 34, 40 and 46 reuse the target as it stands.
    - Verification: `make tok-check MODEL=all-MiniLM-L6-v2 && make tok-check MODEL=bge-small-en-v1.5`, zero differing texts
    - Dependencies: 10, 26, 28

30. **BERT model path and the embedding pipeline**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/src/model/mod.rs`, `runtime/src/model/encoder_bert.rs`, `runtime/src/pipeline/mod.rs`, `runtime/src/pipeline/embed.rs`, `runtime/tests/layers_exact.rs`, `runtime/tests/closeness.rs`, `Makefile`
    - Changes: The fixed BERT path configured from `config.json`. The pipeline: parallel tokenisation, sorting, packing, GPU passes, pooling as the model prescribes, unit length, optional prefix, optional cut of the vector, original order restored, shortened texts flagged. Bring-up through the levels of `### GPU routines`: the layer test names the first deviating layer. A `closeness` target runs the C7 test for one model or, with `PART=encoders`, for every encoder model brought up so far.
    - Verification: `make closeness MODEL=all-MiniLM-L6-v2 && make closeness MODEL=bge-small-en-v1.5`, every cosine at least 0.999
    - Dependencies: 22, 27, 29

31. **C interface and Go package, first cut**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/include/asima.h`, `runtime/src/capi/mod.rs`, `runtime/src/capi/embed.rs`, `runtime/tests/capi_layout.rs`, `go/asima/go.mod`, `go/asima/asima.go`, `go/asima/asima_test.go`, `examples/c/embed.c`, `examples/go/embed/main.go`, `bench/asima-go/go.mod`, `bench/asima-go/main.go`, `bench/harness/adapters/asima.py`, `docs/interface.md`, `Makefile`
    - Changes: Load, embed, release and the error object, in C and in Go, as `## API Changes` lists them. Panics become error values. A test holds the header and the Rust declarations together. The Go module has no requirement. A timing runner that uses only the Go package, and the harness adapter that drives it, so that asima is timed through its Go interface. The interface description starts here and grows with steps 37, 42 and 53.
        - **asima as a project of the harness**, item 2 of issue `261109-2030-plan-gaps-beside-the-harness-items-third-party-imports-below-the-harness-compare-check-and-asimas-timed-configuration.md`, as `### Configurations, closeness and screening` designs it. `bench/harness/adapters/asima.py` exposes `create(context)` under the project name `asima`, with the single configuration `default` for every encoder model and no `candidates` yet (step 54 adds them for the generative models). It starts `bench/asima-go` as its child, as the ONNX Runtime adapter starts its Go program, and implements `results` for the kind `embed`: the Go runner returns per text the vector at the model's full output dimension, or the state `shortened` with the vector where asima shortened the text, in the format of `bench/harness/raw.py`. The adapter records the runtime build (commit and build options) as the project version and the model files with their hashes, so that a closeness record and a result record of the same build can be joined. `make configurations PROJECT=asima MODEL=<m>` then writes asima's closeness record and selection record for an encoder model; the `compare` rule of step 32 runs it before each session.
    - Verification: `make bench-selftest && make examples && make test-go` (the Go commands run with `GOFLAGS=-mod=mod GOPROXY=off`; the first command gates the adapter below `bench/harness/`)
    - Dependencies: 30 (the results call, the closeness record and the selection record the adapter serves are step 12's, carried by the chain of phases)

32. **Throughput work on the first models and the interim comparison**
    - Executor: code-implementer
    - Approval: none; the machine must be idle for the comparison run
    - Files: `runtime/src/pipeline/embed.rs`, `runtime/src/pipeline/timers.rs`, `runtime/src/gpu/routines/` and `runtime/gpu/kernels/` as the stage timers direct, `bench/harness/compare.py`, `bench/harness/baseline_check.py`, `bench/harness/tests/test_baseline_check.py`, `bench/results/interim/` (generated), `bench/README.md`, `Makefile`
    - Changes: Timers per stage. The measures of `### GPU routines`: one command buffer per packed batch, fused routines, fp16 activations where the closeness test still passes. A `compare` target that runs asima and every project that can run the model under the full protocol in one session. The step ends when the comparison of both models is recorded, whatever it shows.
        - **The `compare` rule**, in `bench/harness/compare.py` behind the target. For the models named by `MODEL` or `PART` it first runs the closeness measurement and the choice for asima, `python3 -m bench.harness.configurations --project asima`, so that asima's closeness record and selection record belong to the build that is timed, and then one session per model through the protocol runner of step 12 with `asima` added to the comparison projects, which run in the configurations their newest selection records name. `make compare MODEL=<m>` writes to `bench/results/interim/`, `make compare PART=<part>` to `bench/results/compare-<part>/`, so that the directories steps 44 and 56 name hold the records of part comparisons alone. `DRY=1` is passed through.
        - **The `compare-check` rule**, item 2 of issue `261109-2030-plan-gaps-beside-the-harness-items-third-party-imports-below-the-harness-compare-check-and-asimas-timed-configuration.md`. `make compare-check PART=<part>` calls the module of step 18, `bench/harness/baseline_check.py`, over `bench/results/compare-<part>/` with the project names `asima`, `ort`, `ollama`, `llamacpp` and `mlx` and with `asima` as the project whose deciding record has to be `timed`; the check is otherwise the one `baseline-check` makes. For asima that means, per model of the part: the newest result record in the configuration asima's newest selection record names is `timed`, with ten counted runs; the newest closeness record of that model and configuration exists, was measured through asima itself with the same build and model files as the result record, carries the hash `bench/checksets/FROZEN.sha256` holds for the model's check set, and has the verdict `pass`; and the flag that the verdict does not decide participation is unset. For the four comparison projects the check holds what step 18 states. The module gains the `timed` argument, a test against records a test writes, and `bench/README.md` gains the comparison directories.
    - Verification: `make bench-selftest && make closeness MODEL=all-MiniLM-L6-v2 && make closeness MODEL=bge-small-en-v1.5 && make compare MODEL=all-MiniLM-L6-v2 && make compare MODEL=bge-small-en-v1.5` (the first command gates the harness changes of this step)
    - Dependencies: 18, 31; gate G3 follows this step

**Phase E. Encoder breadth (steps 33 to 45)**

33. **Grapheme segmentation and the precompiled character map**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/src/unicode/tables_grapheme.rs` (generated), `runtime/src/unicode/grapheme.rs`, `runtime/src/tokenizer/precompiled.rs`, `runtime/src/tokenizer/replace.rs`, `runtime/tests/normalizer_exact.rs`
    - Changes: Grapheme-cluster segmentation from generated tables. The reader of the character map inside `tokenizer.json` and its application as the reference applies it. The normaliser is read where it stands alone as well as inside a sequence of normalisers: in the `tokenizer.json` of `FacebookAI/xlm-roberta-base`, which sat-3l-sm uses, it is the character map alone. The replace stage for the one pattern the files contain. Tested against the normalised strings recorded in step 10 and against the Unicode segmentation test file.
    - Verification: `cargo test --offline grapheme && ASIMA_MODELS=models cargo test --offline --test normalizer_exact -- --ignored`
    - Dependencies: 10, 28, 29

34. **Unigram tokenizer**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/src/tokenizer/unigram.rs`, `runtime/src/tokenizer/metaspace.rs`, `runtime/src/tokenizer/whitespace_split.rs`, `runtime/src/tokenizer/file.rs`
    - Changes: The Unigram model with scores and the unknown token, the Metaspace stage in both variants the files use, the whitespace split.
        - **The older serialisation.** The `tokenizer.json` of `FacebookAI/xlm-roberta-base`, which sat-3l-sm uses, was written by an older version of the reference library; its `version` is `1.0`. We read it on 2026-11-09 in ax-k2-1's copy, whose git blob id equals the manifest's. Its `model` object has the keys `unk_id` and `vocab` and no `type`, so a reader that selects the model by `model.type` fails on it. The files of snowflake-arctic-embed-m-v2.0 and of the classifier carry `type` `Unigram` and `byte_fallback` beside those two keys. The reader of step 29 therefore takes a `model` object without `type` as Unigram exactly when its keys are `unk_id` and `vocab`, and any other object without `type` is a load error that names its keys. The Metaspace stage of that file is spelled with `add_prefix_space` and `str_rep` and without `prepend_scheme`. inference from the reference library's reader: this spelling means that the marker is always prepended. The reference tokenizer loads the file, and `tok-check` for sat-3l-sm decides.
    - Verification: `for m in multilingual-e5-base bge-m3 snowflake-arctic-embed-m-v2.0 xlm-roberta-base-mapa_coarse-ner bge-m3-zeroshot-v2.0-c sat-3l-sm; do make tok-check MODEL="$m" || exit 1; done`, zero differing texts for each
    - Dependencies: 33

35. **XLM-RoBERTa variant and multilingual-e5-base**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/src/model/encoder_bert.rs`, `runtime/src/pipeline/embed.rs`
    - Changes: The position offset and single token type of XLM-RoBERTa as configuration of the BERT path. Query and passage prefixes. An interim comparison is recorded.
    - Verification: `make closeness MODEL=multilingual-e5-base && make compare MODEL=multilingual-e5-base`
    - Dependencies: 32, 34

36. **Reader for PyTorch checkpoint archives, and bge-m3**
    - Executor: code-implementer
    - Approval: none. The step runs: the user answered decision `261109-1644-two-models-publish-no-safetensors-does-version-1-read-pytorch-checkpoints-or-drop-them.md` on 2026-11-09 with its option 1.
    - Source: `261109-1644-two-models-publish-no-safetensors-does-version-1-read-pytorch-checkpoints-or-drop-them.md`, option 1 and its `Answered:` line
    - Files: `runtime/src/weights/torch_zip.rs`, `runtime/src/weights/pickle.rs`, `runtime/tests/weights_torch.rs`
    - Changes: Walks the ZIP directory of uncompressed entries, interprets the fixed set of pickle instructions a state dictionary uses, executes nothing, and refuses any other instruction with an error naming it. Maps tensor data as step 27 does. bge-m3 end to end with its dense vector, including a text shortened at 8 192 tokens. An interim comparison is recorded.
    - Verification: `cargo test --offline --test weights_torch && make closeness MODEL=bge-m3 && make compare MODEL=bge-m3`
    - Dependencies: 35

37. **Label heads: sentence boundaries, named entities, zero-shot classifier**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/src/model/heads.rs`, `runtime/src/pipeline/label_tokens.rs`, `runtime/src/pipeline/label_pairs.rs`, `runtime/include/asima.h`, `runtime/src/capi/labels.rs`, `runtime/src/capi/mod.rs`, `runtime/tests/capi_layout.rs`, `go/asima/labels.go`, `go/asima/asima_test.go`, `bench/asima-go/main.go`, `bench/harness/adapters/asima.py`, `docs/interface.md`
    - Changes: The token-label head and the sequence-label head on the XLM-RoBERTa path, pair encoding, labels with scores per token and class probabilities per pair. sat-3l-sm with its three layers. The named-entity model, whose weights the reader of step 36 loads. Interim comparisons are recorded.
        - **First cut of the label entry points**, so that the comparisons of this step run through Go, as the protocol requires. In C: `asima_label_tokens` and `asima_label_pairs` with their result accessors, in the header and in `capi/labels.rs`, and the layout test of step 31 extended to the new declarations. In Go: `LabelTokens` and `LabelPairs`, each with a test. `## API Changes` outlines both. The timing runner and the harness adapter of step 31 gain requests of the kinds `label_tokens` and `label_pairs`, and the adapter's pass over single calls takes the first text or the first pair of each request. The adapter's `results` call covers both label kinds from this step on: the Go runner returns per text the token ids with one label per token, or per pair the label with the class probabilities, in the format of `bench/harness/raw.py`, so that `make configurations PROJECT=asima` writes asima's closeness records for the three label models. This step builds what the comparison needs and no more: an over-long text is shortened with the flag, as the pipeline of step 30 does it, and errors use the error object of step 31. Step 42 completes the entry points.
    - Verification: `make bench-selftest && make test && make test-go && for m in sat-3l-sm bge-m3-zeroshot-v2.0-c xlm-roberta-base-mapa_coarse-ner; do make closeness MODEL="$m" && make compare MODEL="$m" || exit 1; done`; thresholds as C7 states them; the first command gates the adapter below `bench/harness/`
    - Dependencies: 35, 36. The interfaces, the timing runner and the adapter of step 31 precede this step through steps 35 and 32. The second revision worked in issue `261109-1901-plan-compares-the-label-models-through-go-before-any-step-gives-the-timing-runner-label-requests.md`: the entry points the comparison runs through are now this step's own.

38. **GTE variant and snowflake-arctic-embed-m-v2.0**
    - Executor: code-implementer
    - Approval: none
    - Source: `261109-1831-request-sets-and-comparison-protocol.md`, `### (b) Request-set specifications` (b.1, last paragraph), `### Disagreements and defects` (item 4)
    - Files: `runtime/src/model/encoder_gte.rs`, `runtime/gpu/kernels/attention.metal`, `runtime/src/gpu/routines/attention.rs`
    - Changes: The encoder with rotary positions and packed query-key-value weights, read from the model code the publisher ships in the repository. Rotary positions enter `attention_packed` as an option with its own routine test. The query prefix. The model returns 768 dimensions, and the closeness test and the comparison use the full vector. The cut to 256 dimensions is the optional shortening of C2; the model's closeness target tests it apart, against the cut vectors step 10 recorded. An interim comparison is recorded.
    - Verification: `cargo test --offline --release --test kernel_encoder && make closeness PART=encoders && make compare MODEL=snowflake-arctic-embed-m-v2.0`
    - Dependencies: 35

39. **NFC normalisation**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/src/unicode/tables_composition.rs` (generated), `runtime/src/unicode/nfc.rs`, `runtime/tests/nfc_conformance.rs`
    - Changes: Canonical decomposition, ordering and composition, including the algorithmic Hangul cases, with a fast path for text that is already normalised. Tested against the Unicode normalisation test file of the pinned version.
    - Verification: `cargo test --offline --test nfc_conformance`
    - Dependencies: 28

40. **Byte-level BPE tokenizer, first model**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/src/tokenizer/bpe.rs`, `runtime/src/tokenizer/byte_level.rs`, `runtime/src/tokenizer/split_patterns.rs`, `runtime/src/tokenizer/added_tokens.rs`, `runtime/src/tokenizer/decode.rs`
    - Changes: The BPE model with merge ranks, the byte-level stage, added and special tokens, decoding to text. The split pattern of Qwen3 as a hand-written scanner selected by exact comparison with the pattern string; another pattern is a load error.
    - Verification: `make tok-check MODEL=Qwen3-Embedding-0.6B`, zero differing texts
    - Dependencies: 29, 39

41. **Qwen3 decoder path as an embedder**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/src/model/decoder_qwen3.rs`, `runtime/gpu/kernels/mlp.metal`, `runtime/src/gpu/routines/mlp.rs`, `runtime/gpu/kernels/attention.metal`, `runtime/tests/kernel_decoder.rs`
    - Changes: RMS norm, the causal mask and grouped keys as options of `attention_packed`, the fused `gated_mlp`, bf16 weights read bit-exactly. Last-token pooling and the instruction prefix for queries. An interim comparison is recorded.
    - Verification: `cargo test --offline --release --test kernel_decoder && make closeness PART=encoders && make compare MODEL=Qwen3-Embedding-0.6B`
    - Dependencies: 38, 40

42. **Complete the encoder interface in C and Go**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/include/asima.h`, `runtime/src/capi/labels.rs`, `runtime/src/capi/mod.rs`, `go/asima/asima.go`, `go/asima/labels.go`, `go/asima/asima_test.go`, `examples/c/labels.c`, `examples/go/labels/main.go`, `docs/interface.md`
    - Changes: Completes, in both interfaces, the token-label and pair-label entry points that step 37 cut first, and adds their example programs. The caller's choice between shortening with a flag and an error. Every error path returns a value: missing file, damaged file, unsupported model, memory refusal, over-long text. A test calls one model from 16 goroutines and from 16 threads and compares with sequential results. Every model of the encoder part is loaded and called through both interfaces.
    - Verification: `make test && make examples && make test-go`
    - Dependencies: 37, 41

43. **Memory, GPU use and CPU steps of the encoder part**
    - Executor: code-implementer
    - Approval: none
    - Source: `261109-1831-request-sets-and-comparison-protocol.md`, `### (f) Reading GPU use and peak memory` ("Procedure" and the paragraph after it)
    - Files: `bench/harness/memory.py`, `bench/harness/readers.py` (only where the ruled reading needs a figure the readers do not return yet), `bench/results/memory/` (generated), `docs/cpu-steps.md`, `Makefile`
    - Changes: Peak memory per encoder model on the reference machine, recorded as both readings of step 4, the peak footprint and the peak resident size. The reading the user ruled is checked against the 12 GiB budget and decides the list of models at or under 5 GiB. The ruling rests on the probes of steps 4 and 20. Where it names a figure the readers do not return yet, such as the file-backed resident pages, this step adds that reader. A memory record under `bench/results/memory/` names the model and the configuration it was measured in, `default` for every encoder model, so that step 56 can read which configurations of a generative model are within the budget. The GPU reading during a run. The list of steps kept on the CPU, each with its stage-timer figure. Remaining throughput work the timers point to.
    - Verification: `make bench-selftest && make mem PART=encoders && make closeness PART=encoders` (the first command added in the fourth revision, item 4 of issue `261109-2030-plan-gaps-beside-the-harness-items-third-party-imports-below-the-harness-compare-check-and-asimas-timed-configuration.md`: the step changes `bench/harness/readers.py` and adds `bench/harness/memory.py`, both below `bench/harness/`)
    - Dependencies: 42; the user's ruling on which memory reading is held against the budgets of C8. This step is the first that compares a figure with a budget.

44. **Run the encoder part comparison**
    - Executor: code-implementer
    - Approval: none for the run. **If the comparison projects are rebuilt or updated to the versions current on that day, as the spec's protocol proposes, that update needs approval (rebuild of llama.cpp, new packages in `bench/.venv`).** Under the reading of versions in `## Approach` the update concerns llama.cpp and MLX; ONNX Runtime and Ollama stay at the versions ax-k2-1 runs, and an update of either needs the same approval. The machine must be idle.
    - Source: `261109-1831-request-sets-and-comparison-protocol.md`, `### (d) The comparison projects` ("Versions"), `### Disagreements and defects` (item 5)
    - Files: `bench/results/compare-encoders/` (generated)
    - Changes: The full protocol for every model of the encoder part, asima timed through its Go interface, together with a fresh closeness run and the GPU reading. The fresh closeness run is the one the `compare` rule of step 32 makes: `configurations PROJECT=asima` for every model of the part before its session, which writes asima's closeness records under `bench/results/closeness/` with the configuration `default` and the build that is timed; those records are asima's recorded closeness figures for C7.5, and `compare-check` holds every result record of this directory to them. llama.cpp and MLX run in the configuration their newest selection record names. Where one of them was updated for this comparison, `make configurations` is run again for that project first, so that the closeness records and the selection belong to the version that is timed.
    - Verification: `make compare PART=encoders && make compare-check PART=encoders`
    - Dependencies: 43. Item 2 of issue `261109-2030-plan-gaps-beside-the-harness-items-third-party-imports-below-the-harness-compare-check-and-asimas-timed-configuration.md` is worked in by the fourth revision: `compare-check` has its rule and content in step 32, and asima's closeness figures are recorded through its adapter (steps 31 and 37).

45. **Report the encoder part comparison; second gate**
    - Executor: analyst
    - Approval: **yes, by its purpose: if any model shows no lead, the work halts and the user decides between continuing, a thin layer over an existing project, and ending.**
    - Source: `261109-1831-request-sets-and-comparison-protocol.md`, `## Implications` (second paragraph)
    - Files: one analysis report in the work item's analysis store, topic `encoder-part-comparison`
    - Changes: Per model: asima's median and spread, the fastest competitor's, the lead test of the protocol, closeness figures, peak memory, GPU reading. One line per model: lead or no lead. For a model with a single competitor the line names that project, the device it ran on and its weight precision.
    - Verification: no command exists. The orchestrator checks every figure against `bench/results/compare-encoders/`.
    - Dependencies: 44

**Phase F. Generation part (steps 46 to 57)**

46. **Byte-level BPE tokenizer for the two generative models**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/src/tokenizer/split_patterns.rs`, `runtime/src/tokenizer/bpe.rs`, `runtime/src/tokenizer/added_tokens.rs`, `runtime/src/tokenizer/decode.rs`, `runtime/tests/tok_exact.rs`
    - Changes: The split patterns of Qwen3.5 and of the 14B model as two further scanners. The option that looks a whole word up before merging. The special tokens of the 14B model, 1 000 in the file at the pinned revision. Decoding that returns the reference text, piece by piece for streaming, including pieces that end inside a character.
    - Verification: `make tok-check MODEL=qwen3.5-9b && make tok-check MODEL=ministral-3-14b`, zero differing texts for ids and for decoded text
    - Dependencies: 11, 40

47. **Chat template interpreter, part 1: reading templates**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/src/template/mod.rs`, `runtime/src/template/lexer.rs`, `runtime/src/template/parser.rs`, `runtime/src/template/ast.rs`, `runtime/tests/template_parse.rs`
    - Changes: Lexer and parser for the constructs listed in `### Text handling without third-party code`. Both published templates parse completely. A construct outside the list is a load error naming it and its position.
    - Verification: `cargo test --offline template && ASIMA_MODELS=models cargo test --offline --test template_parse -- --ignored`
    - Dependencies: 26

48. **Chat template interpreter, part 2: rendering**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/src/template/eval.rs`, `runtime/src/template/value.rs`, `runtime/src/template/builtins.rs`, `runtime/tests/template_exact.rs`, `Makefile`
    - Changes: Evaluation with the value types, filters, tests and string methods the templates use, template variables supplied by the caller, and the template's own errors returned as error values. Branches reached only by tool definitions or images raise the "not in version 1" error. The `template-check` target reads the record of step 11, `bench/reference/<model>/chat.json`, which carries each conversation's `messages`, `template_vars` and `add_generation_prompt` beside the rendered prompt (`## Data Structures`), renders the same input and compares; the Rust side parses no check-set file. The conversations without a system message render, for the 14B model, the default system message the template holds in its own text, so the interpreter takes that text from the template file and from nowhere else; an assistant message may carry `reasoning_content`, and `add_generation_prompt` may be false.
    - Verification: `make template-check MODEL=qwen3.5-9b && make template-check MODEL=ministral-3-14b`, every rendered prompt identical character for character to the record of step 11
    - Dependencies: 11, 47

49. **GPU routines for decoding**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/gpu/kernels/attention_cached.metal`, `runtime/src/gpu/routines/attention_cached.rs`, `runtime/src/gpu/routines/kv_cache.rs`, `runtime/tests/kernel_decoding.rs`
    - Changes: `attention_cached` with a preallocated key-value cache, in a form for a whole prompt and a form for one token, with rotary positions including the scaled variant the 14B model uses. The output head as `linear` or `qlinear` over the vocabulary.
    - Verification: `cargo test --offline --release --test kernel_decoding`
    - Dependencies: 24, 41

50. **Mistral decoder path with the uncompressed weights**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/src/model/decoder_mistral.rs`, `runtime/src/model/generative.rs`, `runtime/tests/next_token.rs`, `Makefile`
    - Changes: Loads the text model from the published shards and leaves the vision tower and projector unmapped. Prompt pass and single-token pass on bf16 weights. The memory check of step 27 applied to weights plus cache. An engineering check, not the C7 criterion: under the reference continuation asima's most likely token equals the reference's at 99 percent of positions or more, and the first differing position is reported with both scores.
    - Verification: `make next-token-check MODEL=ministral-3-14b`
    - Dependencies: 11, 46, 49

51. **GPU routines for the linear-attention layers**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/gpu/kernels/gdn.metal`, `runtime/src/gpu/routines/gdn.rs`, `runtime/tests/kernel_gdn.rs`
    - Changes: `gdn_conv` with its state, `gdn_recurrence` as a loop over time inside the shader with one thread per state column, `gdn_gated_norm`. CPU references follow the publisher's reference implementation, in its form for a whole prompt and its form for one token; the two must agree with each other and with the routines.
    - Verification: `cargo test --offline --release --test kernel_gdn`
    - Dependencies: 24

52. **Qwen3.5 decoder path with the uncompressed weights**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/src/model/decoder_qwen35.rs`, `runtime/src/model/generative.rs`
    - Changes: The hybrid stack in the order `layer_types` of `config.json` gives: linear-attention layers with convolution and recurrent state, attention layers with output gate and partial rotary positions, the text model only. The same engineering check as step 50.
    - Verification: `make next-token-check MODEL=qwen3.5-9b`
    - Dependencies: 11, 46, 49, 51

53. **Generation loop and the generation interface in C and Go**
    - Executor: code-implementer
    - Approval: none
    - Source: `261109-1831-request-sets-and-comparison-protocol.md`, `### (c) The rule for the number of generated tokens` (the asima row), `### Disagreements and defects` (item 9), `## Recommendations` (item 8)
    - Files: `runtime/src/pipeline/generate.rs`, `runtime/src/pipeline/sampler.rs`, `runtime/src/pipeline/stop.rs`, `runtime/src/capi/generate.rs`, `runtime/include/asima.h`, `go/asima/generate.go`, `go/asima/generate_test.go`, `examples/c/generate.c`, `examples/go/generate/main.go`, `bench/asima-go/main.go`, `bench/harness/adapters/asima.py`, `docs/interface.md`, `docs/cpu-steps.md`
    - Changes: Temperature, top-k, top-p, repetition penalty, stop sequences held back while a partial match is possible, maximum length. Prompt or chat conversation as input. Complete output and pull-style streaming in both interfaces. **An option to continue past the end token**, off by default: with it set, generation ends only on a stop sequence or on the maximum length. **The number of generated tokens and the stop cause** (end token, stop sequence, limit) are readable in both interfaces, for the complete form and for a stream; `## API Changes` outlines them. One test per control shows the documented change of the output, the new option included; at temperature 0 the same request returns the same text in 20 runs. The choice of the next token is measured on the CPU against a GPU form and the result is listed. The timing runner and the harness adapter of step 31 gain generation requests: they set the option, generate exactly `max_tokens` tokens and report count and stop cause per request, as the token rule requires.
        - **Scoring call, for the closeness of generated text.** `asima_score` in C and `Score` in Go (`## API Changes`): for a sequence of token ids, the most likely next token after every position, read from one prompt pass over the sequence. It exists so that asima's generation closeness is measured as every project's is, through the adapter that is timed and through the published interface alone: the timing runner serves the adapter's `most_likely_tokens` call with it, feeding each check prompt's ids followed by the reference continuation of step 11, and `make configurations PROJECT=asima MODEL=<generative model>` writes asima's closeness record of the generation kind with the three figures of step 12 and, until step 54, the verdict `none`. The call is documented in `docs/interface.md` as a measurement aid; the alternative, a scoring program with access to the runtime's internals, would have measured a process other than the one that is timed.
    - Verification: `make bench-selftest && make test && make examples && make test-go` (the first command gates the adapter below `bench/harness/`)
    - Dependencies: 42, 48, 50, 52

54. **Own weight compression for the generative models**
    - Executor: code-implementer
    - Approval: none. **Starts only after the user has ruled on the closeness of generated text (spec, `## User Decisions Pending`, item 3).**
    - Files: `runtime/src/weights/quantize.rs`, `runtime/src/weights/cache.rs`, `runtime/src/model/generative.rs`, `runtime/tests/quantize.rs`, `bench/harness/closeness_generation.py`, `bench/harness/tests/test_closeness_generation.py`, `bench/harness/adapters/asima.py`, `bench/asima-go/main.go`, `Makefile`
    - Changes: asima compresses the weights itself from the originals, group-wise, in the layout of `## Data Structures`, and keeps the result in a cache directory the caller names. Both decoder paths run on `qlinear`. The closeness test for generated text as the user ruled it. `bench/harness/closeness_generation.py` holds that test and gives the generation kind of the closeness record of step 12 its verdict, so that `make configurations` writes `pass` or `fail` for the rungs of llama.cpp and MLX and for asima's own configurations alike, and step 56 can select among them. Per model the configurations that pass, and among them the ones within the 12 GiB budget, read with the memory reading ruled for step 43. If no configuration of a model both passes and fits, the step stops and reports.
        - **asima's configurations as candidates**, item 3 of issue `261109-2030-plan-gaps-beside-the-harness-items-third-party-imports-below-the-harness-compare-check-and-asimas-timed-configuration.md`. From this step on the asima adapter's module has `candidates(context)` for the two generative models: the uncompressed weights and every compression scheme this step builds, the smallest weights first, each named by its scheme in the character set a configuration name allows (`## Data Structures`); for an encoder model the module still has no candidates. `create(context)` builds the adapter for the configuration named, and the Go runner loads the model with the matching compression option and cache directory. `make configurations PROJECT=asima PART=generation` then measures each candidate's closeness through `most_likely_tokens` (step 53), discards those that fail the ruled test, screens the rest and writes asima's selection record; which of the selected configurations is timed in step 56, and whether the budget narrows the set, is `## Open Questions`, asima's timed configuration.
    - Verification: `make bench-selftest && cargo test --offline --test quantize && make closeness MODEL=qwen3.5-9b && make closeness MODEL=ministral-3-14b && make configurations PROJECT=asima PART=generation` (the first command gates the harness changes of this step; the last writes one closeness record per candidate of each generative model, with the verdict the ruled test gives, and one selection record per model)
    - Dependencies: 53; the user's ruling named above

55. **Throughput, memory and hardware coverage of the generation part**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/src/pipeline/generate.rs`, `runtime/src/gpu/routines/` and `runtime/gpu/kernels/` as the stage timers direct, `bench/results/memory/` (generated), `docs/hardware.md`, `docs/cpu-steps.md`
    - Changes: Fewer dispatches per token, chunked prompt pass, cache layout, as the timers direct. Peak memory of both models in their passing configurations, as both readings of step 4, with the ruled one held against the budgets; one memory record per model and configuration, named as step 43 names them, so that step 56 reads which configurations are within 12 GiB from the records alone. `docs/hardware.md`: the processor and GPU features the runtime uses with the statement that the M1 has each; the models expected to run within 5 GiB; whether supporting 8 GB cost anything in the sense of the spec; the statement that operation on M1, 16 GB and 8 GB machines was not tested on real hardware.
    - Verification: `make mem PART=generation && make closeness PART=generation && make closeness PART=encoders && make test`
    - Dependencies: 54

56. **Run the generation part comparison**
    - Executor: code-implementer
    - Approval: as step 44
    - Source: `261109-1831-request-sets-and-comparison-protocol.md`, `### (c) The rule for the number of generated tokens`, `### (d) The comparison projects` ("The session"), `### Disagreements and defects` (items 5 and 9)
    - Files: `bench/results/compare-generation/` (generated)
    - Changes: The full protocol for both generative models, in the session mode the 48 GiB rule selects. The llama.cpp and MLX configurations are the fastest rungs of their ladders that pass the closeness test the user ruled; Ollama runs as ax-k2-1 runs it. The rungs are selected by `make configurations PROJECT=llamacpp PART=generation` and the same command for `mlx`, run again for this comparison: with the verdict of step 54 the command discards the rungs that fail, screens the others and selects the lowest median, so that each project enters the one session with a single rung. Every project generates exactly `max_tokens` tokens per request. asima runs with the end-token stop disabled and reports the token count and the stop cause of every request through its Go interface; a run in which any project misses the rule is handled as in step 18. Time to the first token and loading time are recorded and do not decide.
        - **asima's configuration.** asima is timed in the configuration its newest selection record names, chosen by `make configurations PROJECT=asima PART=generation` as the `compare` rule runs it before the session: the lowest screening median among the candidates of step 54 that pass the ruled test. Under the proposal of `## Open Questions` (asima's timed configuration) the candidates are first narrowed with `--candidate` to those whose memory record of step 55 lies within 12 GiB under the ruled reading, so that the lead of C3.5 and the budget of C8.2 are shown by one and the same configuration; under the other answer no narrowing is applied, and the report of step 57 names the timed configuration and the one that fits the budget apart. The result record names the configuration, and `compare-check` holds asima's `timed` record and its closeness record of that configuration together, as step 32 states.
    - Verification: `make compare PART=generation && make compare-check PART=generation`
    - Dependencies: 55; the user's ruling on asima's timed configuration (`## Open Questions`), which this step is the first to need. Items 2 and 3 of issue `261109-2030-plan-gaps-beside-the-harness-items-third-party-imports-below-the-harness-compare-check-and-asimas-timed-configuration.md` are worked in by the fourth revision: `compare-check` has its rule in step 32, asima's candidates are step 54's, and the one half of item 3 that is the user's stands in `## Open Questions`.

57. **Report the generation part comparison; third gate**
    - Executor: analyst
    - Approval: **yes, by its purpose, as step 45.**
    - Source: `261109-1831-request-sets-and-comparison-protocol.md`, `### (c) The rule for the number of generated tokens` ("When the rule is missed")
    - Files: one analysis report in the work item's analysis store, topic `generation-part-comparison`
    - Changes: As step 45, for the two generative models, with the configuration each project ran. Per project and request set the report states whether the token rule was met, and names every project that could not meet it.
    - Verification: no command exists. The orchestrator checks every figure against `bench/results/compare-generation/`.
    - Dependencies: 56

**Phase G. Closing (step 58)**

58. **Documentation and closing audit**
    - Executor: code-implementer
    - Approval: none
    - Files: `docs/interface.md`, `docs/measurement.md`, `docs/hardware.md`, `README.md`, `Makefile`
    - Changes: The interface description is complete enough that the example programs use nothing outside it. The measurement instructions let a person repeat the baseline, each closeness test and each comparison with one command each. A `check` target runs build, tests, lint, examples, Go tests and the own-code audit. The audit confirms that the shipped library contains no tokenizer or file-reading code from outside this project.
    - Verification: `make check`
    - Dependencies: 45, 57

## Where this work stops

Each clause is answered yes or no at closure. A "no" on a clause that names the user's decision means the work item cannot close.

- Was the baseline of all four comparison projects recorded and reported to the user before any part of asima was compared (step 19)?
- For every model for which the baseline found no comparison project able to run it: did the work on that model stop, and did the user decide whether it stays in version 1?
- Were both decisions this plan filed answered by the user before the steps that depend on them started (language before step 20, checkpoint reader before step 36)?
- Did the user see the feasibility assessment of step 25 and decide, for every model whose bound rules a lead out, whether the work continues? (The antecedent is a measurement this plan performs.)
- Was every interim comparison that showed no lead (steps 32, 35, 36, 37, 38, 41) put to the user before the next model step started?
- Encoder part: does the comparison of step 44 show a lead beyond variation for every model of the part? If not: did the work halt, and did the user decide between continuing, rebuilding as a thin layer over an existing project, and ending?
- Generation part: the same question for step 56 and both generative models.
- Was the closeness of generated text ruled by the user before step 54 started?
- For each generative model: does a configuration exist that passes the closeness test and stays within the 12 GiB budget? If not: did the work on that model stop, and did the user decide between a looser closeness test and a higher memory floor?
- Did supporting 8 GB Macs remove a model, make compressed weights mandatory on larger machines, or lower the speed on the reference machine? If yes: was 8 GB support dropped from version 1 and is that stated in `docs/hardware.md`?
- For every model whose uncompressed original the readers of version 1 cannot load: did the work on that model stop, and did the user decide?
- Does the delivered documentation state that operation on M1, 16 GB and 8 GB machines was not tested on real hardware?
- Does `make check` pass, including the own-code audit?
- Is every acceptance criterion of C1 to C8 either met with a recorded figure or named in a report to the user as not met, with the reason?

The revision of 2026-11-09 adds the clauses below. They follow from the report of step 1 and remove none of the clauses above.

- Were the request sets frozen (step 8) only after the user had ruled on the response schema of the 14B request set?
- Were the request sets and the check sets frozen (steps 8 and 9) only after the user had ruled on the text sources, the reference repository of the 14B model and the tokenizer of sat-3l-sm?
- Did the baseline run (step 18) start only after the user had ruled on the file for bge-small-en-v1.5, the inactive embedders, the participation of ONNX Runtime and Ollama, and the Ollama version?
- Was the memory reading that is held against the budgets of C8 ruled by the user before step 43 compared a figure with a budget?
- For every proposal the work proceeded under and the user then ruled otherwise: was the change that followed carried out and closed before the step that needs the ruling started?
- Did the dry run of step 13 show every request of both generative request sets ending on the limit under Ollama? If not: was that put to the user before step 18, and was the request set either built and frozen anew before any timed run, or Ollama reported in step 19 as unable to meet the token rule for it? (The antecedent is a measurement this plan performs.)
- For every project that missed the token rule twice for a request set in a baseline or comparison run: was it reported to the user (steps 19 and 57) as unable to meet the rule, and did the user decide what its figure counts for?
- Could the agreement of the file Ollama runs with the original be measured for both generative models? If not: was the gap reported in step 19 and put to the user in step 25 together with the decision on closeness? (The antecedent is a measurement this plan performs.)

The second revision of 2026-11-09 adds the clauses below and removes none.

- Did the user approve step 7 with its statement on the two Python files of the publisher of snowflake-arctic-embed-m-v2.0 before step 10 executed them?
- Was the result of the mapped-buffer probe (step 20) put to the user with the report of step 25 before the user ruled on the memory reading?
- Did a step find that it needs a file the manifest does not list? If yes: was the file put to the user with its repository and size before it was fetched? (The antecedent is a finding this plan makes.)

The third revision of 2026-11-09 adds the clauses below and removes none.

- Did the sessions of the two generative models in the baseline run (step 18) start only after the user had ruled on which rungs of the ladders of llama.cpp and MLX are timed?
- Did llama.cpp or MLX run an encoder model and pass closeness in no candidate? If yes: was that project recorded as unable to run the model, with the closeness figures as the reason, and named as such in the report of step 19? (The antecedent is a measurement this plan performs.)

The fourth revision of 2026-11-09 adds the clauses below and removes none.

- Does a closeness record of asima's own, written through its adapter under the project name `asima`, exist for every model of a part in the configuration that was timed, before that part's comparison was reported (steps 45 and 57)?
- Was the question whether asima's timed configuration for a generative model has to be within the 12 GiB budget ruled by the user before step 56 started?
- Did `make bench-selftest` pass at the end of every step whose `Files:` names a Python file below `bench/harness/`?

This plan tags and releases nothing. A release of asima is a later act and would need its own precondition; the plan sets none.

## Spec coverage

Cn.k is the k-th acceptance criterion under capability Cn of the spec.

| Criterion | Steps |
|---|---|
| C1.1 request set per model with workload statement | 1, 7, 8 |
| Protocol step 3, the same number of generated tokens for every project | 4, 13, 15, 17, 18, 53, 56 |
| C1.2 ten runs, median, spread, version, settings, model file | 4, 5, 12 to 18 |
| C1.3 "cannot run" recorded with reason | 12 to 18 |
| C1.4 closeness of every comparison configuration | 10, 11, 12 to 18; for generated text as a measurement without verdict until the user rules |
| C1.5 repeatable with one command per project | 18, 58 |
| C2.1 every encoder model loads from original files, through C and Go | 30, 35 to 38, 41, 42 |
| C2.2 closeness for every encoder model | 30, 35 to 38, 41, 44 |
| C2.3 lead for every encoder model | 32, 44, 45 |
| C2.4 over-long text shortened with flag, or error on request | 29, 30, 42 |
| C2.5 GPU reading; CPU steps listed with measurement | 43, 44 |
| C3.1 both models load and generate, complete and as stream, C and Go | 50, 52, 53 |
| C3.2 each control changes the output; same text at temperature 0 | 53 |
| C3.3 prompt identical to the reference's | 9, 11, 47, 48 |
| C3.4 closeness for each generative model | 54; waits for the user's ruling |
| C3.5 lead for each generative model | 56, 57 |
| C3.6 GPU reading; CPU steps listed | 53, 55, 56 |
| C4.1 identical token ids on the check set, every model | 9, 10, 28, 29, 33, 34, 39, 40, 46 |
| C4.2 decoding returns the reference text | 11, 46 |
| C4.3 no tokenizer code from outside | 20, 58 |
| C5.1 loads from the publisher's files, no conversion | 27, 36, 50, 52 |
| C5.2 error names file and reason, caller keeps running | 26, 27, 42 |
| C5.3 refusal before computing, with need and available amount | 27, 50 |
| C5.4 no file-reading code from outside | 20, 58 |
| C6.1 C and Go programs written against the description only | 31, 42, 53, 58 |
| C6.2 every error is a value | 31, 42, 53 |
| C6.3 concurrent calls return correct results | 42, 53 |
| C6.4 Go builds without third-party modules | 31 |
| C7.1 to C7.3 thresholds for vectors, token labels, pair labels | 30, 35 to 38, 41, 44 |
| C7.4 generated text | 15, 17, 25, 54; no threshold until the user rules |
| C7.5 check sets, references and figures recorded | 9, 10, 11 (sets and references); 31, 37, 53 and 54 (asima's results and scores through its adapter, its closeness records); 32 (`compare-check`), 44, 56 |
| C8.1 peak memory per model | 43, 55 |
| C8.2 every model within 12 GiB in a passing configuration | 43, 54, 55 |
| C8.3 list of models within 5 GiB | 43, 55 |
| C8.4 no feature the M1 lacks; features listed | 20, 21, 55 |
| C8.5 documentation states what was not tested | 55, 58 |

No criterion is left without a step. C3.4 and C7.4 wait for the user's ruling on closeness for generated text and are marked. C5.1 no longer waits on a decision, because the user answered the one on the checkpoint reader.

## Data Structures

**Request set**, one JSON object per line, as the report of step 1 fixes it (`261109-1831-request-sets-and-comparison-protocol.md`, `### (b) Request-set specifications`, b.0). The file is UTF-8 with LF line ends and a final newline, and its keys stand in the order shown.

| Kind | Line |
|---|---|
| Embedding | `{"id": "e-001", "kind": "embed", "role": "passage", "texts": ["...", "..."]}`, with `role` `query` or `passage` |
| Token labels | `{"id": "t-001", "kind": "label_tokens", "texts": ["...", "..."]}` |
| Pair labels | `{"id": "p-001", "kind": "label_pairs", "pairs": [["premise", "hypothesis"]]}` |
| Generation | `{"id": "g-001", "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}], "template_vars": {}, "max_tokens": 857, "temperature": 0}` |

`role` stands on `embed` lines only. `max_tokens` is the number of tokens every project generates, not an upper bound that may go unused. A request text never contains a prefix; the project applies the prefix the manifest names for the role.

**Set description** (`bench/requests/sets.toml`), the input of step 7's tool, written in step 8. Per model it names the languages and an ordered list of blocks. An encoder block carries the columns of the report's tables in b.1 to b.4: kind, role, texts per request as a list with one entry per request, text unit, documents, packer parameters or length range, and for pairs the hypotheses. A generation block carries what b.5 and b.6 fix: the name of the fill rule, the system message, the user message with its slots, document and language per request, the prompt window, `template_vars` and `max_tokens`. Step 7 settles the field names and documents them.

**Facts file** (`bench/requests/<model>/facts.json`), written by the tool beside each request file. It is one JSON object. Its key `requests` holds a list with one object per request, in the order of the request file: `id`, the id of the request; `tokens`, an integer; and the document, the language and the unit indices. For a generation request `tokens` is the size of the rendered prompt in the model's reference tokenizer, the reference prompt size that every project's own count is compared with. For an encoder request it is the sum over the texts of the request. The protocol runner of step 4 reads `id` and `tokens` of a generation set and nothing else, and it refuses a set whose facts file lacks either for a request. The other keys of the object carry the token-length histogram in bins of 32 and the total, the tokenizer file with its hash, and under `sources` every page the set's blocks name, with SHA-256 and fetch date, whether or not a unit was drawn from it; the pages that supplied text follow from the `spans` of the requests, and the statement of step 8 shows them in its column "Text in this set" (`### What steps 7, 8 and 9 built, and what later steps fit`). Step 7 settled the names and documents them in the module header.

**Tokenizer check set** (`bench/checksets/tokenizer/texts.jsonl`, step 9), a shape of its own because the request format has no kind for it: one JSON object per line, UTF-8, LF, final newline, `{"id": "k-001", "group": "script:Latin", "source": "D5 EN paragraph 1", "text": "..."}`. Control characters under U+0020 stand as JSON escapes; every other character stands as itself, U+2028 and U+2029 included, so a reader splits on LF alone and parses each line as JSON. 80 strings; `group` names what the string tests and `source` where it comes from (`bench/checksets/SOURCES.md`). Read by `bench/harness/checksets.py` (step 10) for the tokenizer runner of step 10 and the decoding record of step 11.

**Chat conversations** (`bench/checksets/chat/conversations.jsonl`, step 9), a shape of its own because a conversation is rendered and never generated: one JSON object per line, UTF-8, LF, final newline, `{"id": "c-001", "messages": [{"role": "...", "content": "..."}], "template_vars": {}, "add_generation_prompt": true, "note": "..."}`. An assistant message may carry `reasoning_content`; `template_vars` is passed to the template as it stands; `add_generation_prompt` is the template's argument of that name and is false for the one conversation that ends with an assistant turn. 14 conversations. Read by `bench/harness/checksets.py` for the chat runner of step 11.

**Reference records of the tokenizer and chat check sets** (steps 10 and 11), each carrying the input beside the output so that the Rust-side checks read one file: `bench/reference/<model>/tokenizer.json`, per string `id`, `group`, `text`, the token ids and the normalised string, read by `tok-check` (step 29); `bench/reference/<model>/chat.json`, per conversation `id`, `messages`, `template_vars`, `add_generation_prompt` and the rendered prompt, read by `template-check` (step 48). The runners define the exact layout and document it in their module headers.

**Result record**, one JSON file per model, project and session: model, project, the configuration the project ran in (`configuration`, which is `default` for a project with a single one), project version, settings, model file with SHA-256, hash of the request set, session mode, the ten run times, median, spread, loading time, time to first token or for a single text, machine state at start, date. For the GPU: the process's GPU time between the warm-up run and the last timed run, its ratio to the summed wall time of the ten runs, and mean and maximum of the system-wide reading during the warm-up run. For memory: the peak footprint and the peak resident size. For generation, per request: prompt tokens and their difference from the facts file, generated tokens, stop cause and `token_rule_met`. For Ollama also the runner, the variant digest and the cached prompt tokens per request. A dry record carries the same fields without timed runs and is marked dry. `bench/harness/records.py` defines the layout and the statuses and checks every record before it is written; where this paragraph and that file differ, the file governs.

**Raw results** of a closeness check set, for the reference and for every configuration, in the one format `bench/harness/raw.py` defines (step 10): per text or pair, in the order of the check set, a state (`ok`, `shortened`, `refused` or `failed`) and, by the kind, the vector, the token ids with one label per token, or the pair label with the class probabilities. The reference's files lie under `bench/reference/<model>/`, a configuration's under `build/closeness-raw/`, which git ignores.

**Closeness record**, one JSON file per measured configuration, `bench/results/closeness/<model directory>/<session id>-<project>-<configuration>.json`, written by `make configurations` (step 12). It names the model, the project and the configuration it speaks for, and the project and candidate it was measured through. The two pairs differ only where a candidate stands in for Ollama; the record then speaks for the project `ollama` and its configuration `default`. Its status is `measured`, or `not_measurable` with the reason. A measured record carries the project version, the settings and the model files with their SHA-256; the check set, the reference record and the stored raw results, each with path and SHA-256; the kind of result with its figures; the texts over the limit with what the reference and the configuration did with each; the thresholds applied; the verdict `pass`, `fail` or `none`; and a flag that the verdict does not decide participation, which is set for ONNX Runtime and Ollama. The figures are those of the report's `### (e) Measuring closeness`. Embeddings: the minimum, the first percentile and the mean of the cosine similarity, and whether every text reaches 0.999. Token labels: the share of identical labels and the texts whose token ids differ from the reference's. Pair labels: the share of identical labels and the mean absolute difference of the class probabilities. Generated text: the share of positions whose most likely token equals the original's, the share where it is among the original's five highest, and per prompt the first position that differs. A configuration name consists of lower-case letters, digits, dots, underscores and hyphens, because it is part of the file name; asima's names are `default` for every encoder model and, for a generative model, the names of its compression schemes as step 54 settles them. A record written for asima carries the project name `asima`, the runtime build as the project version, and the participation flag unset, because asima's verdict decides. `bench/harness/closeness.py` defines the layout and checks every record before it is written; where this paragraph and that file differ, the file governs.

**Selection record**, one JSON file per run of `make configurations` for a model and a project with candidates, `bench/results/selection/<model directory>/<session id>-<project>.json`: model, project, project version, date, hash of the request set and machine state. Per candidate, in the order `candidates` gives: the name, the settings, the model files, the closeness record with its SHA-256, status and verdict, whether the candidate dropped out and why, and for a screened candidate the warm-up time, the three run times, their median and whether every run met the token rule. The key `selected` lists the names that enter the full protocol, in order; where the list is empty, the record gives the reason. A candidate that stands in for another project is listed and never selected. The newest record of a model and project is the one that holds. `bench/harness/configurations.py` defines the layout and checks every record before it is written; where this paragraph and that file differ, the file governs.

**Model manifest** (`bench/models.toml`): the fields listed in step 5 and the table of source documents, in the format the header of `bench/harness/manifest.py` defines. `### What steps 4 and 5 built, and what later steps fit` names what the format adds to the list of step 5 and where the plan relies on the root `ax_models`.

**Compressed weights**, starting design, fixed by measurement in step 54: weights of a linear map in groups of 64 consecutive values along the input dimension; per group a 16-bit scale and a 16-bit offset; values as 4-bit or 8-bit codes packed little-endian. The cache file is asima's own: a JSON header that names the format version, the source files with their hashes, the scheme and the tensor table, followed by raw data aligned for mapping. The scheme's name is the configuration name under which the harness measures and times that compression (`### Configurations, closeness and screening`, "asima as a project of the harness").

**Memory record**, one JSON file per model and configuration under `bench/results/memory/` (steps 43 and 55): model, configuration (`default` for every encoder model), the runtime build, both readings of step 4 as peaks over the run, the reading the user ruled and the budget it is held against, and the request set's hash. `bench/harness/memory.py` defines the layout.

**Packed batch**: one buffer of token ids for all sequences of a request and one table of `(offset, length)` per sequence, in length order, with the permutation back to the caller's order.

## API Changes

Everything is new. The C interface in `runtime/include/asima.h`, in outline:

```c
typedef struct asima_model asima_model;
typedef struct asima_result asima_result;
typedef struct asima_generation asima_generation;
typedef struct asima_error asima_error;

int  asima_model_load(const char *dir, const asima_load_options *opt, asima_model **out, asima_error **err);
void asima_model_release(asima_model *m);

int  asima_embed(asima_model *m, const char *const *texts, size_t n, const asima_embed_options *opt, asima_result **out, asima_error **err);
int  asima_label_tokens(asima_model *m, const char *const *texts, size_t n, const asima_label_options *opt, asima_result **out, asima_error **err);
int  asima_label_pairs(asima_model *m, const asima_pair *pairs, size_t n, const asima_label_options *opt, asima_result **out, asima_error **err);
/* accessors on asima_result: vector, labels, scores, shortened flag; asima_result_release */

int  asima_generate_start(asima_model *m, const asima_prompt *p, const asima_generate_options *opt, asima_generation **out, asima_error **err);
int  asima_generate_next(asima_generation *g, asima_piece *piece, asima_error **err);   /* ASIMA_OK with a piece, ASIMA_DONE at the end */
/* asima_generate_options carries, beside the controls of C3, ignore_end_token: generation continues past the end token and ends on a stop sequence or the maximum length */
size_t asima_generation_token_count(const asima_generation *g);   /* tokens generated so far */
int    asima_generation_stop_cause(const asima_generation *g);    /* ASIMA_STOP_NONE while running, then ASIMA_STOP_END_TOKEN, ASIMA_STOP_SEQUENCE or ASIMA_STOP_LIMIT */
void asima_generation_release(asima_generation *g);

int  asima_score(asima_model *m, const uint32_t *ids, size_t n, uint32_t *most_likely_next, asima_error **err);
/* for a sequence of n token ids, the most likely next token after each of its positions, from one prompt pass; a measurement aid for the closeness of generated text (step 53), used by the harness through the Go package */

int         asima_error_code(const asima_error *e);
const char *asima_error_message(const asima_error *e);
void        asima_error_free(asima_error *e);
```

The Go package `asima` in `go/asima` mirrors it: `Load`, `(*Model).Close`, `Embed`, `LabelTokens`, `LabelPairs`, `Generate`, `GenerateStream`, `Score`, with Go `error` values that carry the code. `Generate` returns the text together with the number of generated tokens and the stop cause, and a stream offers both after its last piece. The generation options carry the switch that continues past the end token. The report of step 1 requires the switch and the two accessors for the token rule (`261109-1831-request-sets-and-comparison-protocol.md`, `### (c) The rule for the number of generated tokens`; `### Disagreements and defects`, item 9). `Score` serves the harness's closeness measurement of generated text through the adapter that is timed (fourth revision, step 53); it is the one call the spec's C3 does not name, added for the same reason as the token-rule accessors. Names and option fields are settled in steps 31, 37, 42 and 53 and written into `docs/interface.md`.

## Testing Strategy

Tests exist on the levels below, each with its command.

- **Harness** (`make bench-selftest`, `make request-sets-selftest`): the protocol runner against a fake adapter, with both session modes, a missed token rule and the dry mode; the request-set tool on a sample page and with the fetched tokenizer files. The frozen check reads every request file with the request reader. The second revision adds the tests of the downloader without network (step 7), of the baseline check against records a test supplies (step 18), and of the mapped-buffer probe's reading of its child (step 20). The third revision puts the tests of the harness extension into step 12: the closeness figures of each kind on results a test writes, the choice and the screening against fake adapters with candidates, the sessions the runner derives from a selection record, a result record with its configuration, and the waiting machine checks against readings a test supplies. Step 15 adds the test of the reader of the reference continuations, and the baseline check of step 18 is tested with closeness and selection records as well. The fourth revision adds, in step 10, the tests of the raw-results format, of the two check-set readers and of the extended frozen check, and in step 32 the test of the check over a comparison directory with asima held to a `timed` record; the tests of the reference runners lie under `bench/tools/tests/` and run with `make request-sets-selftest`, because the runners import third-party packages. **Every step whose `Files:` names a Python file below `bench/harness/` carries `make bench-selftest` in its verification line**, the adapters included, because `test_stdlib_only.py` reads them all: that is steps 10, 12, 13, 14, 15, 16, 17, 18, 20, 31, 32, 37, 43, 53 and 54 among the open steps, and step 7 among the done ones (item 4 of issue `261109-2030-plan-gaps-beside-the-harness-items-third-party-imports-below-the-harness-compare-check-and-asimas-timed-configuration.md`).
- **Units and routines** (`make test`): the JSON reader, the weight readers on synthetic and damaged files, the Unicode tables against the Unicode test files, every GPU routine against a CPU reference. They need no model and run in every session.
- **Exactness against the references** (`make tok-check`, `make template-check`): token ids, decoded text and rendered prompts compared with the records of steps 10 and 11. They need the downloaded models and run as ignored tests behind the make targets.
- **Closeness** (`make closeness`): the C7 tests per model, and the layer-by-layer test that names the first deviating layer.
- **Speed** (`make compare`): the spec's protocol. Results are machine output and are committed unedited.

The interfaces are tested through the example programs, which use only the published interface, and through Go tests that run with the module proxy switched off. Lint runs rustfmt and clippy with warnings as errors.

A step that changes a GPU routine reruns that routine's tests and the closeness tests of the models already brought up; its verification line carries `make closeness PART=encoders` or `PART=generation` for that purpose.

## Risks & Mitigations

| Risk | Mitigation |
|---|---|
| No lead on the small models, where dispatch count and tokenisation dominate | The bound of step 23 and the interim comparison of step 32 arrive before breadth is built; gates G2 and G3 |
| Decoding is bound by memory traffic, so a lead needs weights as small as the competitor's, and their admissibility is undecided | Steps 15, 17 and 24 measure both sides of the trade; step 25 puts the decision to the user with figures; step 54 waits for the ruling |
| Ollama cannot be made to emit a fixed number of tokens: the endpoint ax-k2-1 uses has no switch against the end token | The request sets ask for far more text than the limit. The dry run of step 13 shows whether every request ends on the limit, before any timed run. A miss goes to the user before step 18; a project that cannot meet the rule is reported in step 19 |
| The file Ollama runs for the 9B model cannot be loaded by mlx-lm, so the bar the spec proposes for generated text has no figure for that model | Step 17 establishes it, step 19 reports it, and step 25 puts it to the user with the decision on closeness |
| With every project loaded at once, the 16-bit rungs of the 14B model exceed the machine's memory | The load-per-round session mode of step 4; the record names the mode |
| For the active embedder and the two token-label models ONNX Runtime on the CPU may be the only competitor | The spec accepts a single competitor. Step 19 names device and weight precision of the competitor for each such model, so that a lead is read for what it is |
| The work proceeds under a proposal and the user rules otherwise | Each open question names the steps that proceed, the step that waits and what the other answer costs. The change is filed as an issue and closed before the waiting step starts |
| An EUR-Lex page changes after the request sets were built | The page hashes are recorded, and the request sets are frozen; nothing is rebuilt from the pages after step 8 |
| The 14B original at 16-bit precision strains 64 GiB in the reference implementation | Step 11 states how it was run; fp32 is ruled out beforehand |
| The reference tokenizer's components use different Unicode versions | Tables per named version; the check set includes recently assigned code points |
| The hand-mirrored header and host declarations drift from their counterparts | A layout test (step 31) and example programs compiled against the header |
| A feature of the M2's GPU is missing on the M1 | Step 21 establishes it for the matrix functions; the feature list of step 55; untested hardware is stated as such |
| Comparison projects cannot run a model's architecture, notably the 9B model's | Recorded per model in steps 14 to 17; Ollama runs both generative models today, so a competitor exists for them |
| ax-k2-1's model files change during the work | The manifest pins their SHA-256; a change is detected before a run |
| Disk space: originals 52 GiB plus converted comparison files, about 240 GiB estimated in all, against 285 GiB free today | Steps 15 and 17 build one weight size at a time, check free space first, and stop and report below 30 GiB free |
| Run-to-run variation from heat or background load | Machine checks before every run; projects alternate within a session |
| A later revision of a chat template uses constructs outside the interpreter's list | Revisions are pinned; an unknown construct is a load error that names it |
| The measurement metric built for generated text differs from what the user rules | The tool of steps 11, 15 and 17 is confined to the harness; step 54 replaces it if needed |
| Program code of a model's publisher runs on the reference machine: the two Python files without which the original of snowflake-arctic-embed-m-v2.0 does not load | The approval of step 7 names the files and their execution in step 10. Both are pinned by git blob id. Step 10 reads them before the first load and runs with the network off |
| Neither memory figure counts a process in full, so a check against a budget can pass a model that exceeds it | Both figures are recorded from step 4 on. The probe of step 20 measures asima's layout, step 25 puts the figures to the user, and step 43 waits for the ruling |
| The ONNX Runtime part reads files under an absolute path of the reference machine, among them the files ax-k2-1 built itself for sat-3l-sm, the named-entity model and the classifier | `verify-models` checks them in place and names a root that is missing. `docs/measurement.md` states the precondition for repeating the baseline elsewhere |
| A reference runner or a converter needs a file the manifest leaves out | The reference runners load with the network off, so a missing file stops the step by name. The manifest gains the entry, and the fetch is put to the user first |
| The screening chooses on three runs, and two candidates may lie closer together than their run-to-run variation | Every candidate in the choice passes closeness, so a wrong pick costs speed of the competitor and no correctness. The selection record keeps the three times of every candidate, and step 19 shows how close the choice was |
| Timing every rung of both ladders makes the baseline of the generative models long | Which rungs are timed is the user's question. The dry runs of steps 15 and 17 show how long one run takes, and step 18 states the expected duration before it starts |
| The raw results of the comparison configurations are not in git, so a closeness figure cannot be recomputed from the repository alone | The closeness record carries the hash of the raw results, of the check set and of the reference record, and `make configurations` produces them again from frozen inputs |
| A third-party import creeps below `bench/harness/`, and `make bench-selftest` goes red at a step that does not run it | Every step that names a Python file below `bench/harness/` runs the self-test (`## Testing Strategy`); venv-side code has two homes and no third, `bench/tools/` and a runner directory |
| The runtime's own `closeness` test (step 30) and the harness's `closeness.py` (step 12) both apply the C7 thresholds, and the two could disagree | The record the harness writes through asima's adapter is the figure that counts (C7.5, `compare-check`); the Rust test is a bring-up check. A disagreement between the two is a defect in one of them and is filed as such |
| asima's generation closeness needs a scoring call the spec's C3 does not name | `asima_score` is small, documented as a measurement aid, and measured through the same adapter and process that is timed; without it the figure would come from a process other than the timed one |

## Open Questions

Every question below is the user's, and none is answered by this plan. The work item runs in autonomous mode by the user's word; that mode answers none of these questions and removes no `Approval:` flag of a step.

**How the work proceeds while a question is open.** Each question names its proposal, the steps that proceed under the proposal and the first step that needs the ruling. A step that proceeds under a proposal is done when its work under the proposal is done. A ruling against the proposal does not reopen that step: the change it causes is filed as an issue for the executor that owns the files, and the step that needs the ruling does not start before that issue is closed. Step 3 is the exception, because the ruling is its content.

**Rulings of 2026-11-09.** At 21:00 the user answered every question then open as proposed, in the words "alle wie vorgeschalgen", recorded verbatim in the work item `261109-1629-apple-silicon-inference-runtime-v1.md`, `## The user's words`. The questions marked `[x]` below cite that line; each keeps its text as the record of what was proposed, and the steps that proceeded under a proposal no longer carry a pending clause. The same source records the user's approval of step 6 (install the harness's Python packages) and of step 7 (download the models, the pages and the two publisher files, executed in step 10), each answered "1". **Still open after the rulings:** the implementation language (decision record, before step 20), the memory reading (waits for the probe of step 20 and is put to the user with step 25, before step 43), the oldest macOS version (before step 20), the Unicode tables as data (before step 28), the closeness of generated text (spec, before step 54), and the question the fourth revision adds, asima's timed configuration (before step 56).

Decision records, cited and not held here:

- [ ] Implementation language: `261109-1644-which-language-is-the-runtime-written-in-now-that-third-party-packages-are-excluded.md`, open. Proposal: Rust with an Objective-C module for Metal. Needed before step 20; steps 3 to 19 do not depend on it.
- [x] The two models without a safetensors file: `261109-1644-two-models-publish-no-safetensors-does-version-1-read-pytorch-checkpoints-or-drop-them.md`. Answered by the user on 2026-11-09 with option 1: asima gets its own reader for PyTorch checkpoint archives. Step 36 runs, and bge-m3 and the named-entity model stay in the encoder part.

The spec's open user decision, which we do not answer:

- [ ] Closeness for generated text (spec, `## User Decisions Pending`, item 3). Steps 15 and 17 measure the proposed quantity without a verdict. Step 25 puts the question to the user with figures, and with the gap for the 9B model where step 17 found one. Steps 54, 56 and 57 depend on the answer, and it must be given before step 54 starts.

Questions that were open in the plan as approved:

- [x] **Language lines of `CLAUDE.md`.** Proposal: `**Language:** de` for replies and `**Artifact language:** en` for records. The alternative was no line, and replies and records would then both be English. First step that needed the ruling: 3. Answered as proposed by the user on 2026-11-09 (work item, `## The user's words`); step 3 wrote both lines, commit `6205807`.
- [x] **Response schema of the 14B request set.** Eleven of ax-k2-1's tasks on the 14B model send a strict response schema, which the spec puts out of scope. Proposal: no project receives a schema, the request asks for a JSON object in words, and the statement of the set records the deviation. Proceeded under it: step 4. First step that needed the ruling: 8. The other answer would have added a `response_schema` field to the request format, the reader and every adapter, might have removed MLX as a competitor for this model, and would have changed the spec. Answered as proposed by the user on 2026-11-09 (work item, `## The user's words`); the 14B set was frozen without a schema, and its statement records the deviation.
- [x] **Text sources.** Proposal: public texts only, the five EU acts from EUR-Lex, and nothing copied from ax-k2-1. Proceeded under it: step 7 (page fetch and the tool's extraction module). First steps that needed the ruling: 8 and 9. Answered as proposed by the user on 2026-11-09 (work item, `## The user's words`); every text of the request sets and check sets comes from EUR-Lex or was written for this project (`bench/checksets/SOURCES.md`, the statements of step 8).
- [x] **Reading: the reference of `ministral-3:14b` is the repository with the suffix `-BF16`.** Proceeded under it: steps 5 and 7 (26 GiB of the download). First steps that needed the ruling: 8 and 9. Answered as proposed by the user on 2026-11-09 (work item, `## The user's words`); the manifest entry and the download stand.
- [x] **Reading: sat-3l-sm takes the tokenizer file of its base model**, because its own repository publishes none and the reference code loads the base model's. Proceeded under it: steps 5 and 7. First steps that needed the ruling: 8 and 9. Answered as proposed by the user on 2026-11-09 (work item, `## The user's words`); the file of `FacebookAI/xlm-roberta-base` is fetched and counted with.
- [x] **Reading: ONNX Runtime and Ollama take part only for the models ax-k2-1 runs through them.** Proceeded under it: steps 5, 12 and 13. First step that needed the ruling: 18. Answered as proposed by the user on 2026-11-09 (work item, `## The user's words`): ONNX Runtime takes part for the seven models ax-k2-1 configures an ONNX file for, the three inactive embedders included, and Ollama for the two generative models.
- [ ] **Oldest macOS version.** The spec names none. Proposal: macOS 15 as the build target, with the statement that only 27.2 is tested. Needed before step 20. Not in the lists put to the user on 2026-11-09; still open.
- [ ] **Unicode tables as data.** Tables derived from the Unicode Character Database ship inside the runtime. Proposal: they count as data, like a model's vocabulary, not as third-party code. Needed before step 28. Not in the lists put to the user on 2026-11-09; still open.
- [ ] The offline shader compiler is not installed. The plan compiles shaders at run time and needs no install. Installing the component would shorten model loading only; say so if it is wanted. (Information, not a ruling the plan waits for.)

Questions the report of step 1 adds (`261109-1831-request-sets-and-comparison-protocol.md`, `## Open Questions`):

- [x] **Which file counts for bge-small-en-v1.5 under ONNX Runtime.** ax-k2-1's configuration names an int8 file that is not on its disk; the file on its disk is the fp32 export. Proposal: the configured int8 file, fetched at its pinned revision. Proceeded under it: steps 5, 7 and 12. First step that needed the ruling: 18. Answered as proposed by the user on 2026-11-09 (work item, `## The user's words`); the int8 file is fetched under `models/bge-small-en-v1.5/ort/`.
- [x] **Do the three configured but inactive embedders count as models ax-k2-1 runs through ONNX Runtime?** They are all-MiniLM-L6-v2, bge-small-en-v1.5 and multilingual-e5-base. Proposal: yes. Proceeded under it: steps 5, 7 and 12. First step that needed the ruling: 18. Answered as proposed by the user on 2026-11-09 (work item, `## The user's words`): yes.
- [ ] **Which memory reading is held against the budgets of C8.** Still open: the proposal was withdrawn in the second revision, and the question waits for the probe of step 20 (work item, `## The user's words`, last sentence). The probe of step 4 measured what the two figures count (`bench/results/probes/readers.json`). The peak footprint counts GPU allocations and leaves out the clean pages of a mapped file: a mapping of 256 MiB that was read in full raised it by 131 264 bytes. The resident size counts those pages and did not count a GPU buffer the CPU never touched: a buffer of 512 MiB raised it by 131 072 bytes. The larger of the two, which the report recommended and this plan proposed until its second revision, therefore undercounts a process that holds both kinds of memory, and their sum counts ordinary memory twice. One case is not measured yet: a GPU buffer created without a copy over a mapped file, which is how asima holds its weights. The probe of step 20 measures it and establishes whether a system tool reads file-backed pages apart from the rest without `sudo`. Step 25 puts the question to the user with those figures. Proposal, which replaces "the larger": the ruling waits for that probe, and the reading is then the one that never undercounts asima's layout. If one of the two figures counts the mapped weights and the GPU buffers in full, it is that figure. If neither does and file-backed pages can be read apart, it is the footprint plus the file-backed resident pages. Otherwise it is the sum of the two, stated as an upper bound. Proceeds without the ruling: step 4, which records both figures, and every step before step 43. First step that needs the ruling: 43; steps 54 and 55 use it as well.
- [x] **Does Ollama stay at 0.40.0?** That version is installed and is the one ax-k2-1 was read against; 0.40.15 is published. Proposal: it stays. Proceeded under it: step 13. First step that needed the ruling: 18. Answered as proposed by the user on 2026-11-09 (work item, `## The user's words`): Ollama stays at 0.40.0 for the baseline.

Question the third revision adds:

- [x] **Which rungs of the generative ladders are timed at the baseline.** The spec times llama.cpp and MLX "in the fastest configuration whose results pass the same closeness test as asima's" (`## Measurement protocol`, step 4). For generated text that test is the user's open decision, so at step 18 no rung can be called passing, and the report measures the rungs without a verdict. Neither the spec nor the report says which rung is then timed. Proposal: every rung of both ladders that the project can run, 16-bit, 8-bit and about 4-bit, each under the full protocol, in one session per weight size, with Ollama in the session of the smallest. Step 25, as approved, compares the bound of step 24 with a baseline figure per weight size, and with every rung timed it has that figure whatever the ruling on closeness admits later. The cost is machine time: three sessions per generative model in place of one, whose duration is not established before the dry runs of steps 15 and 17. Proceeded under the proposal: steps 15 and 17. First step that needed the ruling: 18. Answered as proposed by the user on 2026-11-09 (work item, `## The user's words`): every rung is timed at the baseline. `--candidate` stays the way to time fewer, should the user want that later.

Question the fourth revision adds:

- [ ] **Does asima's timed configuration for a generative model have to be within the 12 GiB budget?** The spec states the lead (C3.5) and the budget (C8.2, "in a configuration that passes C7") apart and names no link between them. From step 54 on asima has several configurations per generative model, and the harness selects the fastest that passes the ruled closeness test, as it does for llama.cpp and MLX. Where that configuration is also within 12 GiB under the ruled memory reading, the question does not arise, and smaller weights are the faster ones for decoding, so that is the expected case. Proposal: yes; asima is timed in the fastest configuration that passes and whose memory record of step 55 lies within the budget, so that the lead of C3.5 is the lead of the configuration a 16 GB Mac runs, and one configuration shows both criteria. Carried out by `make configurations PROJECT=asima PART=generation` with `--candidate` naming those configurations; no code changes. The other answer times the fastest passing configuration whatever its memory and shows C8.2 with a smaller one; the report of step 57 then names two configurations per model, and the lead claimed is not the lead of the configuration the floor runs. Proceeds under the proposal: steps 54 and 55, which build and measure every configuration under either answer. First step that needs the ruling: 56. Item 3 of issue `261109-2030-plan-gaps-beside-the-harness-items-third-party-imports-below-the-harness-compare-check-and-asimas-timed-configuration.md`.

Established by a step and not asked of the user:

- Whether llama.cpp and MLX can run each encoder model: steps 14 and 16.
- Which candidate of llama.cpp and of MLX is the fastest that passes closeness for each encoder model: `make configurations` in steps 14 and 16.
- Whether Ollama ends every request of the two generative sets on the limit: the dry run of step 13.
- Whether mlx-lm can load the file Ollama runs for the 9B model: step 17.
- The unit of `accumulatedGPUTime` and what the two memory figures count: the probe of step 4, which is done. How they count a GPU buffer created without a copy over a mapped file: the probe of step 20.
- Whether a reference runner needs a file the manifest leaves out: steps 10 and 11, which load with the network off.
- The realised token-length histograms of the request sets: the facts files of step 8, which are written.
- The check-set texts in the scripts EUR-Lex lacks: step 9 wrote them for this project, as the report recommends (`bench/checksets/SOURCES.md`).
- Which of asima's configurations of a generative model pass the ruled test and which fit the budget: steps 54 and 55; which one is timed: `make configurations PROJECT=asima PART=generation` in step 56, under the ruling above.
- Whether the default system message of the 14B template equals the publisher's `SYSTEM_PROMPT.txt`: step 11.

## Revision record

Revision of 2026-11-09, in place. Step numbers, order and executors are unchanged; steps 1 and 2 are done and were not changed beyond the verification line of step 2. "Report" is `261109-1831-request-sets-and-comparison-protocol.md`, and an item number is a row of its `### Disagreements and defects`.

| Cause | What changed | Where |
|---|---|---|
| Item 1, padding kept | The ONNX Runtime runner keeps each tokenizer file's padding | Workload table, step 12 |
| Item 2, embedder texts | At most 256 tokens per text; an over-long text is refused by ax-k2-1 | Workload table, steps 8 and 12 |
| Item 3, class `local-32gb` | Ollama runs with `OLLAMA_CONTEXT_LENGTH=32768` only | Workload table, step 13 |
| Item 4, 768 dimensions | Full output is timed and compared; the cut to 256 is a feature test | Model table, steps 5, 10 and 38 |
| Item 5, versions | ax-k2-1's versions for ONNX Runtime and Ollama, current ones for llama.cpp and MLX | `## Approach`, steps 6, 12, 13, 14, 44 and 56 |
| Items 6 and 7, ONNX files | Entered under the proposals; two open questions added | Steps 5, 7, 12 and 18, `## Open Questions` |
| Item 8, step 8 | Runs after step 7; the tool that cuts, counts and packs is the code-implementer's in step 7; the set descriptions are data in step 8 | Steps 5, 7, 8 and 9, `## Data Structures` |
| Item 9, token rule in asima | Option to continue past the end token; accessors for token count and stop cause; generation requests in the timing runner | Steps 53 and 56, `## API Changes` |
| Item 10, two variants of a tag | Runner and variant digest recorded and checked | Steps 5 and 13 |
| Item 11, the 9B file under mlx-lm | "Not measurable" record; reported and put to the user | Steps 17, 19 and 25, `**Decidability:**` |
| Item 12, memory with all projects loaded | Two session modes | Steps 4, 18 and 56 |
| Item 13, request format | `role` on embed lines only; `max_tokens` is the exact number | Step 4, `## Data Structures` |
| Report, parts (c) to (f) and `## Implications` | Token rule, session, choice of configuration, three readers with their probe, check-set sizes, reference in 32-bit floats; what the reports to the user name | Steps 4, 9, 10, 11, 13 to 19, 45 and 57 |
| Report, `## Open Questions` | Four questions added; each question names the steps that proceed and the step that waits | `## Open Questions`, `Dependencies:` of steps 3, 4, 5, 7, 8, 9, 12, 13, 18 and 43 |
| User's answer of 2026-11-09 | The checkpoint reader is decided; step 36 runs unconditionally | Model facts, steps 36 and 37, spec coverage, `## Open Questions` |
| Defective verification lines | Step 2: `git check-ignore -q` takes one pathname. Steps 34 and 37: the placeholder `<m>` is no shell word. Step 9: two commands joined by prose | Steps 2, 9, 34 and 37 |
| What step 2 built | `Makefile` and `.gitignore` conventions stated for later steps | `## Current State` |
| Defect found and not fixed here | Issue `261109-1901-plan-compares-the-label-models-through-go-before-any-step-gives-the-timing-runner-label-requests.md` | Step 37 cites it |

Second revision of 2026-11-09, in place, after steps 4 and 5 were done. Step numbers, order and executors are unchanged. Steps 1, 2 and 4 were not changed. Step 5, which is done, was changed in one passage so that it says what the step delivered. The set of steps whose `Files:` line names `CLAUDE.md` is unchanged: steps 3 and 20. No approval flag, no stopping point and no clause of `## Where this work stops` was weakened; the approval text of step 7 was extended, step 10 gained a flag, and clauses were added under "The second revision of 2026-11-09". "Issue 1901" is `261109-1901-plan-compares-the-label-models-through-go-before-any-step-gives-the-timing-runner-label-requests.md`. "Issue 1935" is `261109-1935-the-plan-does-not-carry-four-contracts-step-4-fixed-and-its-memory-question-rests-on-a-refuted-assumption.md`, with its items 1 to 5. "Return of step 4" and "return of step 5" are what the two executors reported, checked against the committed files at `72e3a60` and `678a1d2`.

| Cause | What changed | Where |
|---|---|---|
| Issue 1901 | Step 37 builds the first cut of the label entry points in C and Go and the label requests of the timing runner and the adapter; step 42 completes them | Steps 31, 37 and 42, `## API Changes` |
| Issue 1935, item 1, manifest format | The keys `dir` and `kind`, full revisions and both hash kinds are stated; the downloader verifies both kinds | `## Current State`, steps 5 and 7, `## Data Structures` |
| Issue 1935, item 2, facts file | The key `requests` with `id` and `tokens` | `## Current State`, steps 7 and 8, `## Data Structures` |
| Issue 1935, item 3, `baseline-check` | `bench/harness/baseline_check.py` with its tests, and what the check holds a record to | Step 18 |
| Issue 1935, item 4, session figure | The larger of peak footprint and resident size after the warm-up run, decided on the running sum | `### Rules the report of step 1 fixes for several steps` |
| Issue 1935, item 5, memory reading | The probe's finding is stated; "the larger" is replaced as the proposal; a probe of the mapped-buffer case stands in step 20; the question goes to the user with step 25 | Steps 20, 25 and 43, `## Open Questions`, `## Where this work stops`, risks |
| Issue 1935, the idle-GPU observation | The machine checks wait for a settled machine instead of refusing on one reading | Step 18 |
| Return of step 5, shapes of the manifest | The downloader handles `git_oid`, a file with its own repository and the fetched files of `[models.ort]`; one function decides where a file lies | Steps 7 and 12 |
| Return of step 5, publisher code | The approval text of step 7 names the two Python files and their execution; step 10 carries the flag and the handling | Steps 7 and 10, `## Where this work stops`, risks |
| Return of step 5, `[roots].ax_models` | Where the plan relies on the path, and the precondition for repeating the baseline elsewhere | `## Current State`, steps 7, 12 and 18, risks |
| Return of step 5, older tokenizer file | The `model` object without `type`, Metaspace in the older spelling, the normaliser alone | Steps 29, 33 and 34 |
| Return of step 5, Ollama listings | The tag is listed once per variant; the runner is read from `/api/show`, `/api/tags` or `/api/ps` | Table of verified items, step 13 |
| Return of step 5, no cap on the generative models | The context is the server setting step 13 owns | `## Current State`, step 13 |
| Return of step 5, omitted files | What the reference runners need, loading with the network off, the tokenizer of sat-3l-sm under wtpsplit, the two chat templates of the 9B model | Steps 10 and 11, risks |
| Return of step 4, command line and adapters | Adapter modules, `create(context)` and its two exceptions, the `baseline` rule with its two output directories, the per-project command of C1.5, the paths in `FROZEN.sha256` | `## Current State`, steps 8, 9, 12 to 14, 16 and 18 |
| Defect found and not fixed here | Issue `261109-2000-steps-12-to-18-rely-on-three-things-the-harness-of-step-4-does-not-offer-and-no-step-builds.md`: results for the closeness measurement, the screening, the selection of a configuration | Steps 12, 14, 16 and 18 cite it |

Third revision of 2026-11-09, in place, after step 6 was done. Step numbers, order and executors are unchanged. Steps 1, 2, 4, 5 and 6, which are done, were not changed; `## Current State` now names step 6 as done at `6e56fdc`. The set of steps whose `Files:` line names `CLAUDE.md` is unchanged: steps 3 and 20. No approval flag, no stopping point and no clause of `## Where this work stops` was weakened. The approval lines of steps 14 and 16 gained the note that their screening needs an idle machine on mains power, and two clauses were added under "The third revision of 2026-11-09". "Issue 2000" is `261109-2000-steps-12-to-18-rely-on-three-things-the-harness-of-step-4-does-not-offer-and-no-step-builds.md` with its items 1 to 3: results for the closeness measurement, the screening, and which configuration a session runs. The harness code was read at `72e3a60`, and `make bench-selftest` ran 185 tests there on 2026-11-09.

| Cause | What changed | Where |
|---|---|---|
| Issue 2000, all items | One design for configurations, closeness, choice and screening, with what the adapter interface gains, where the records lie and which command checks each kind | `### Configurations, closeness and screening`, `## Data Structures`, `## Testing Strategy`, risks |
| Issue 2000, all items | Step 12 owns the extension of the harness core and is verified by `make bench-selftest` before its ONNX Runtime part starts; steps 13, 14 and 16 depend on step 12 | Step 12, `Dependencies:` of steps 13, 14 and 16, the diagram of the ground work |
| Issue 2000, item 1, results | The optional calls `Adapter.results` and `Adapter.most_likely_tokens`; a closeness check set is a file of request lines; `raw.py` is the one format of raw results for reference and configuration | Steps 9, 10, 12, 14, 15, 16 and 17 |
| Issue 2000, item 1, closeness record | `bench/harness/closeness.py` with the record, its check and its command; records under `bench/results/closeness/`, raw results under `build/closeness-raw/`; `records --check` is unchanged | Step 12, `## Data Structures` |
| Issue 2000, item 1, Ollama | Ollama's files are measured through a candidate of llama.cpp or MLX that stands in for it; the "not measurable" record is a closeness record with that status | Steps 13, 15 and 17 |
| Issue 2000, item 1, `baseline-check` | The closeness half the second revision left waiting, and which record decides where a project has several configurations; the check takes its directories and project names as arguments | Step 18 |
| Issue 2000, item 2, screening | A screening is a session with one candidate and three rounds; the choice and the selection record are `bench/harness/configurations.py` and the target `configurations` | Steps 12, 14 and 16 |
| Issue 2000, item 2, machine checks | The check that waits moves from step 18 to step 12, because the screening runs of step 14 are the first timed runs | Steps 12 and 18, `## Current State` |
| Issue 2000, item 3, configuration | `configuration` on the adapter context, on the adapter and in the result record; `candidates(context)` and `NeedsConfiguration`; the runner reads the selection record and runs one session per position | Steps 12 to 18, `## Data Structures` |
| Issue 2000, item 3, step 18 | The configuration each project is timed in; for the generative ladders a proposal and a question for the user | Step 18, `## Open Questions`, `## Where this work stops` |
| Issue 2000, item 3, later comparisons | The selection is repeated after an update of llama.cpp or MLX; the ruled test of step 54 gives generated text its verdict, and step 56 selects one rung per project by it | Steps 44, 54 and 56 |
| Reading stated, not asked | A project of llama.cpp or MLX that passes closeness in no candidate has no admissible configuration and is recorded as `cannot_run` with that reason; step 19 names it apart | `### Configurations, closeness and screening`, steps 14 and 19, `## Where this work stops` |
| Step 6 done during the revision | The harness environment stands at `6e56fdc`; the diagram of the ground work marks steps 4, 5 and 6 as done | `## Current State`, the diagram of the ground work |
| Defects found and not fixed here | Issue `261109-2030-plan-gaps-beside-the-harness-items-third-party-imports-below-the-harness-compare-check-and-asimas-timed-configuration.md`: third-party imports below `bench/harness/`, `compare-check` without a rule, asima's timed configuration, harness changes outside the self-test | Steps 10, 44 and 56 cite it |

Fourth revision of 2026-11-09, in place, after steps 7, 8 and 9 were done. Step numbers, order and executors are unchanged. Steps 1, 2 and 6, which are done, were not changed. Steps 3, 4, 5, 7, 8 and 9, which are done, were changed only to make the record true, and each such passage says so: the rulings the steps proceeded under are marked as given, step 7's verification line names `make bench-selftest`, with which the step was validated, step 8's `Dependencies:` line names step 6, and step 9's verification line states what the frozen check covered at that step. The set of steps whose `Files:` line names `CLAUDE.md` is unchanged: steps 3 and 20. No approval flag, no stopping point and no clause of `## Where this work stops` was weakened; three clauses were added under "The fourth revision of 2026-11-09". "Issue 2030" is `261109-2030-plan-gaps-beside-the-harness-items-third-party-imports-below-the-harness-compare-check-and-asimas-timed-configuration.md` with its items 1 to 4. "Rulings" are the user's answers of 2026-11-09 at 21:00, recorded in the work item `261109-1629-apple-silicon-inference-runtime-v1.md`, `## The user's words`. The committed files were read at `7ffb80a`.

| Cause | What changed | Where |
|---|---|---|
| Rulings | Nine questions marked answered as proposed, each citing the work item; the pending clauses of the steps that proceeded under them removed (open steps) or marked given (done steps); the approvals of steps 6 and 7 recorded; the questions still open listed with the first step that waits | `## Open Questions`, `## Current State`, the diagram of the ground work, `Dependencies:` of steps 3, 4, 5, 7, 8, 9, 12, 13 and 18, step 18 |
| Issue 2030, item 1 | Python that imports a third-party package lives outside `bench/harness/`: reference runners under `bench/tools/reference/` (steps 10 and 11), MLX children under `bench/mlx/` (steps 16 and 17); `raw.py` moves flat to `bench/harness/raw.py`; `test_stdlib_only.py` is unchanged and `make bench-selftest` stays green at every step | `## Current State` (two bullets and the new subsection), `### Measurement harness`, steps 10, 11, 16 and 17, `## Data Structures`, `## Testing Strategy`, risks |
| Issue 2030, item 2 | asima is a project of the harness: its adapter implements `results` (steps 31 and 37) and `most_likely_tokens` through a scoring call (step 53), its closeness records lie under `bench/results/closeness/` beside the others and are where C7.5's figures are recorded; the `compare` rule runs `configurations PROJECT=asima` before each session; `compare-check` is the check of step 18 over a comparison directory with asima held to a `timed` record and a verdict `pass` | `### Configurations, closeness and screening` ("asima as a project of the harness"), steps 31, 32, 37, 44, 53, `## API Changes` (`asima_score`, `Score`), `## Data Structures`, `## Spec coverage` (C7.5), risks |
| Issue 2030, item 3 | asima's compression schemes are candidates of its adapter from step 54 on, chosen as every project's are; memory records name the configuration; one question for the user, whether the timed configuration has to be within the 12 GiB budget, with a proposal, the command that carries it out and step 56 as the first step that waits | Steps 43, 54, 55 and 56, `## Open Questions`, `## Where this work stops`, `## Data Structures` (memory record, compressed weights) |
| Issue 2030, item 4 | `make bench-selftest` in the verification line of every step that names a Python file below `bench/harness/`; step 7's line made true, step 43's fixed | Steps 7, 10, 13, 14, 16, 17, 31, 32, 37, 43, 53 and 54, `## Testing Strategy`, `## Where this work stops` |
| Finding of step 9, frozen check | The check read only files called `requests.jsonl`; step 10 extends it to read every named file with the reader its path selects and to require every `*.jsonl` below the directory to be named; readers for the two own shapes in `bench/harness/checksets.py` | `## Current State`, steps 9 and 10, `## Testing Strategy` |
| Finding of step 9, check-set shapes | The shapes of `tokenizer/texts.jsonl` and `chat/conversations.jsonl` stated; the reference records of steps 10 and 11 carry the input beside the output, so `tok-check` and `template-check` read one file each | `## Data Structures`, steps 10, 11, 29 and 48 |
| Finding of step 9, default system message | The 14B template holds and inserts its default system message; every 14B check prompt carries a system message, four 9B prompts none; the chat check exercises the path; `SYSTEM_PROMPT.txt` is not needed to render | `## Current State`, steps 11 and 48 |
| Finding of step 9, byte-identical files | Two pairs of closeness check sets and two pairs of request sets are one file twice; a hash identifies bytes, not a model; checks join on the model name, and equal hashes are no finding | `## Current State`, `### Configurations, closeness and screening`, steps 12 and 18 |
| Finding of step 8, facts `sources` | The key lists every page a block's documents name; the plan states the meaning as it is and corrects no tool | `## Current State`, `## Data Structures` |
| Finding of step 7, extraction rule | The last article of a page runs into the annexes; no later step uses `units --unit article`, and one that would must not take it | `## Current State` |
| Finding of step 8, dependency | Step 8 depends on step 6, because the tool runs with the venv's Python | Step 8, the diagram's prose |
| Finding of step 9, repeated paragraphs | A runner processes a check set in file order, one result per text, with no deduplication | `## Current State`, step 10 |
| Steps 7, 8 and 9 done | `## Current State` names the three commits and what the tree holds | `## Current State`, the diagram of the ground work |

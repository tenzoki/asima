# Implementation Plan: asima version 1, an own inference runtime for Apple Silicon

**Date:** 2026-11-09
**Spec:** `261109-1521-spec-apple-silicon-inference-runtime-v1.md`, approved by the user on 2026-11-09 with all its proposals. Analysis: `261109-1311-prior-art-and-rust-sme-status.md`. Work item: `261109-1629-apple-silicon-inference-runtime-v1.md`.
**Decidability:** The load-bearing question is, per model, "is asima faster than the fastest comparison project beyond run-to-run variation, with results close to the uncompressed original?". The speed half is decidable: it is arithmetic on ten recorded runs per project under the spec's protocol. The closeness half is decidable for the models of the encoder part, whose thresholds the spec fixes. For the generative models it is not decidable today, because the closeness threshold is an open user decision (spec, `## User Decisions Pending`, item 3). The plan therefore measures the proposed quantity without a verdict (steps 15, 17) and makes the one step that needs the verdict (step 54) wait for the user's ruling. Two further questions are answered by a changed mechanism, which the spec already chose: operation on M1, 16 GB and 8 GB machines is not decidable on the reference machine and is replaced by a measured memory budget and a feature list. The early question "is a lead reachable at all" is decidable in one direction only: a synthetic forward pass that is already slower than the competitor rules a lead out, while a faster one proves nothing (steps 23 to 25).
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

The repository holds an empty `README.md`, the fusion workbench, `fusion.json`, `.gitattributes` and `.gitignore`. It has no code, no build system, no `CLAUDE.md` and no tests. HEAD is `819b5a8` on `main`. The workbench holds no decision record and no issue besides the two decisions this plan files.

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
| Ollama | 0.40.0 with `qwen3.5:9b` (nvfp4, MLX runner) and `ministral-3:14b` (Q4_K_M, llama.cpp runner) already pulled | verified (`ollama list`, `ollama show`) |
| llama.cpp | **Not installed** | verified |
| wtpsplit (reference for sat-3l-sm), mlx-embeddings | **Not installed** | verified |
| System-wide GPU utilisation without `sudo` | Readable through `ioreg` | verified |
| Free disk space | 285 GiB | verified |
| Per-process GPU time without `sudo` | Not checked | assumption; step 4 establishes it |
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
| snowflake-arctic-embed-m-v2.0 | `Snowflake/snowflake-arctic-embed-m-v2.0` at `95c27414` | safetensors, 1 165 MiB, fp32 | GTE encoder, 12 layers of width 768, **rotary positions**, packed query-key-value weights, 8 192 positions, CLS pooling, vector cut to 256 | Unigram, precompiled character map |
| Qwen3-Embedding-0.6B | `Qwen/Qwen3-Embedding-0.6B` at `97b0c614` | safetensors, 1 136 MiB, bf16 | Qwen3 decoder, 28 layers of width 1 024, grouped-query attention, last-token pooling | Byte-level BPE, NFC |
| sat-3l-sm | `segment-any-text/sat-3l-sm` at `137da054` | safetensors, 815 MiB, fp32 | XLM-RoBERTa with a token-label head, 3 layers of width 768; reference code is wtpsplit | **None in the repository**; the base model's (`FacebookAI/xlm-roberta-base`), Unigram |
| xlm-roberta-base-mapa_coarse-ner | `dmargutierrez/xlm-roberta-base-mapa_coarse-ner` at `79a4e9c0` | **`pytorch_model.bin` only**, 529 MiB, bf16 | XLM-RoBERTa with a token-label head, 13 labels | Unigram, precompiled character map |
| bge-m3-zeroshot-v2.0-c | `MoritzLaurer/bge-m3-zeroshot-v2.0-c` at `705510df` | safetensors, 1 083 MiB, **fp16** | XLM-RoBERTa with a sequence-label head, 24 layers of width 1 024, 2 labels | Unigram, precompiled character map |
| qwen3.5:9b | `Qwen/Qwen3.5-9B` at `c2022362` | 4 safetensors shards, 18.0 GiB, bf16 | **Hybrid**: 32 layers of width 4 096, of which 24 are linear-attention layers (gated delta rule with a causal convolution) and 8 are attention layers; a vision tower we do not load | Byte-level BPE, NFC; `chat_template.jinja`, 7 756 bytes |
| ministral-3:14b | `mistralai/Ministral-3-14B-Instruct-2512-BF16` at `3cea74c1` | 6 safetensors shards, 26.0 GiB, bf16 | Mistral decoder, 40 layers of width 5 120, grouped-query attention, rotary positions with scaling; a vision tower we do not load | Byte-level BPE without normaliser, own split pattern, 1 000 special tokens; `chat_template.jinja`, 11 913 bytes |

The following findings change what the spec assumed and are carried into the steps.

- **Two encoder models publish no safetensors file.** The spec's stop condition "No usable original" is met for bge-m3 and the named-entity model before any work starts. We file it as decision `261109-1644-two-models-publish-no-safetensors-does-version-1-read-pytorch-checkpoints-or-drop-them.md` and recommend an own reader (step 36).
- **The uncompressed original of the 14B model is a separate repository.** `mistralai/Ministral-3-14B-Instruct-2512`, the repository ax-k2-1's configuration cites, holds the publisher's own 8-bit float compression (14.6 GiB). The uncompressed weights are in the repository with the suffix `-BF16`. We take that one as the reference and list the reading for confirmation.
- **The 9B model is not a plain decoder.** Three of every four layers are linear-attention layers with a recurrent state. They need their own GPU routines (step 51) and a third decoder code path (step 52).
- **Every Unigram tokenizer carries its normalisation rules inside `tokenizer.json`**, as a precompiled character map. For that family no normalisation table of our own is needed, only a reader for the map and grapheme segmentation.
- **ax-k2-1 calls every encoder with one text per call**, and its 14B tasks use a response schema, which the spec puts out of scope. Both shape the request sets (step 1) and the second is an open question below.

### Workload shape read from ax-k2-1

Read on 2026-11-09 from `codebase/config/task-model-mapping.yaml`, `codebase/config/llm-class-examples/local-16gb.yaml` and the Go packages `pkg/rag`, `pkg/satchunk`, `pkg/pseudonym/onnxrec`, `pkg/exclusion/nli`, `pkg/onnxlib` and `pkg/ai`. Nothing there was changed, and none of the excluded files was read.

| Model group | How ax-k2-1 runs it today |
|---|---|
| Embedder | ONNX Runtime 1.25.0 through `yalue/onnxruntime_go` v1.28.0, default session options, int8 model file, tokenizer through `daulet/tokenizers`; `EmbedBatch` loops over single texts; at most 512 tokens; prefix `query: ` for queries |
| Sentence boundaries | Same runtime; windows of 512 tokens with stride 256, one window per call |
| Named entities | Same runtime; windows of 512 tokens with stride 128, one window per call |
| Zero-shot classifier | Same runtime; one premise and hypothesis pair per call, two hypotheses per sentence, at most 512 tokens |
| ministral-3:14b | Ollama's OpenAI-compatible endpoint; Q4_K_M on the llama.cpp runner; temperature 0; JSON tasks with a response schema; measured prompt 11 497 tokens, completion mean 857 tokens |
| qwen3.5:9b | Same endpoint; nvfp4 on Ollama's MLX runner; temperature 0, thinking off; measured prompt 1 179 tokens, completion mean 1 586 tokens |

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

The harness is Python, plus one Go program that runs ONNX Runtime exactly as ax-k2-1 does. Every project is timed in its own process around the request loop, in process where the project allows it, so that no competitor is charged a network round trip it does not need. Ollama is the exception by its nature, and ax-k2-1 uses it over HTTP as well. Result files written by the harness are machine output and are committed unedited by the executor that ran it; hand-authored data (request sets, check sets, the model manifest) belongs to the data-implementer.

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
    - Verification: `make help && git check-ignore -q models/x build/x target/x bench/.venv/x bench/.uv-cache/x bench/vendor/x`
    - Dependencies: none

3. **Write `CLAUDE.md`**
    - Executor: code-implementer
    - Approval: none
    - Files: `CLAUDE.md`
    - CLAUDE.md: Every session edits or runs something in this tree, so every session needs the rules that no review would otherwise catch in time: the shipped runtime takes no third-party package; a frozen request set is never edited; ax-k2-1 is read-only and three of its paths are never read; downloaded models live in `models/` and never in git; the commands that validate a change. The language lines decide the language of every reply and every record.
    - Changes: At most 60 lines: what asima is in two sentences; the language lines exactly as the user rules on the open question below, or none; the rules named in the `CLAUDE.md:` line of this step; the validation entry point that exists at this step (`make help`, which lists every target); a pointer to the spec and this plan by file name.
    - Verification: `test "$(wc -l < CLAUDE.md)" -le 60 && grep -q 'third-party' CLAUDE.md && grep -q 'make help' CLAUDE.md`
    - Dependencies: 2; the user's answer on the language lines

4. **Build the harness core**
    - Executor: code-implementer
    - Approval: none
    - Files: `bench/harness/__init__.py`, `bench/harness/protocol.py`, `bench/harness/stats.py`, `bench/harness/records.py`, `bench/harness/machine.py`, `bench/harness/manifest.py`, `bench/harness/frozen.py`, `bench/harness/adapters/base.py`, `bench/harness/tests/`, `Makefile`
    - Changes: Standard library only, runs on the installed Python 3.11. The protocol runner: one untimed warm-up, ten timed runs, projects alternating within one session. Statistics: median, spread as slowest minus fastest, and the lead test of the spec's protocol step 7. The result record (see `## Data Structures`). Machine checks before a run: mains power, load average. Readers for a process's peak memory and for GPU use, the per-process reading where the system offers one without `sudo`, the system-wide `ioreg` reading otherwise. A validator for the model manifest, which is TOML so that the standard library reads it, and a check that request-set files match their recorded hashes. An adapter interface that every project implements. Tests run against a fake adapter.
    - Verification: `make bench-selftest`
    - Dependencies: 1, 2

5. **Write the model manifest**
    - Executor: data-implementer
    - Approval: yes (data step)
    - Files: `bench/models.toml`
    - Changes: One entry per model of the model set with repository, pinned revision, files to fetch with size and SHA-256 as the publisher's file list states them, published precision, architecture family, tokenizer family and tokenizer source, pooling, prefixes and token limit. The facts are those of `### Model facts read from the publishers' files`. Per model, the comparison files: ax-k2-1's ONNX file with its path under a root variable and its SHA-256, and the Ollama tag with its digest.
    - Verification: `python3 -m bench.harness.manifest --check bench/models.toml`
    - Dependencies: 1, 4

6. **Create the harness environment**
    - Executor: code-implementer
    - Approval: **yes. Installs Python packages into `bench/.venv` inside the project tree** (torch, transformers, sentence-transformers, tokenizers, wtpsplit, mistral-common, mlx, mlx-lm, mlx-embeddings, onnxruntime, numpy, safetensors, gguf). The wheel cache is kept in `bench/.uv-cache`, so nothing is written outside the tree. Download size not established; we estimate about 1 GiB. mlx-embeddings is under GPL v3 and is used by the harness only.
    - Files: `bench/harness/requirements.in`, `bench/harness/requirements.lock`, `Makefile`
    - Changes: A pinned requirement set and a `venv` target that builds the environment with `uv` from the lock file.
    - Verification: `make venv && bench/.venv/bin/python -c "import torch, transformers, sentence_transformers, tokenizers, wtpsplit, mlx, mlx_lm, mlx_embeddings, onnxruntime"`
    - Dependencies: 2

7. **Fetch the original models**
    - Executor: code-implementer
    - Approval: **yes. Downloads about 52 GiB into `models/` inside the project tree**: the encoder originals 8.1 GiB, `Qwen/Qwen3.5-9B` 18.0 GiB, `mistralai/Ministral-3-14B-Instruct-2512-BF16` 26.0 GiB (shards only, without the duplicate consolidated file). Also the int8 ONNX file ax-k2-1 configures for multilingual-e5-base, size not established.
    - Files: `bench/tools/fetch_models.py`, `Makefile`
    - Changes: A standard-library downloader that reads the manifest, fetches each file at its pinned revision, resumes, and verifies the SHA-256. Targets `fetch-models` and `verify-models`.
    - Verification: `make fetch-models && make verify-models`
    - Dependencies: 5

8. **Author and freeze the request sets**
    - Executor: data-implementer
    - Approval: yes (data step)
    - Files: `bench/requests/<model>/requests.jsonl` and `bench/requests/<model>/STATEMENT.md` for each model of the model set, `bench/requests/FROZEN.sha256`
    - Changes: One request set per model to the specification of step 1, in the format of `## Data Structures`, from the public sources step 1 names. Each statement says how the set reflects ax-k2-1's workload. `FROZEN.sha256` records the hash of every request file; from this step on the files are not edited.
    - Verification: `python3 -m bench.harness.frozen --check bench/requests`
    - Dependencies: 1, 4; the user's answers on the response schema and on the text sources

9. **Author the check sets**
    - Executor: data-implementer
    - Approval: yes (data step)
    - Files: `bench/checksets/tokenizer/texts.jsonl`, `bench/checksets/closeness/<model>.jsonl`, `bench/checksets/chat/conversations.jsonl`, `bench/checksets/generation/<model>.jsonl`, `bench/checksets/SOURCES.md`, `bench/checksets/FROZEN.sha256`
    - Changes: The tokenizer check set covers each script ax-k2-1 declares in `embedder.scripts`, mixed-script text, emoji, control characters, empty input, and code points assigned in the last three Unicode versions. A closeness check set per model, with one text over the model's token limit. Chat conversations with and without system message, with several turns, and with thinking switched on and off. Generation check prompts for the two generative models.
    - Verification: `python3 -m bench.harness.frozen --check bench/checksets` and `make bench-selftest`
    - Dependencies: 1, 4

10. **Reference runners for tokenizers and encoders, and their records**
    - Executor: code-implementer
    - Approval: none
    - Files: `bench/harness/reference/tokenizers.py`, `bench/harness/reference/encoders.py`, `bench/harness/reference/raw.py`, `bench/reference/<model>/` (generated), `Makefile`
    - Changes: Runs each model's reference tokenizer and reference implementation at the published precision. Records per model: token ids and normalised strings for the tokenizer check set; vectors, token labels or pair labels with probabilities for the closeness check set; hidden states after every layer for three texts; the token lengths of the request set. For sat-3l-sm the reference is wtpsplit. For the 14B model the step records whether the ids of `tokenizer.json` and of the publisher's own `tekken.json` agree on the check set.
    - Verification: `make reference PART=encoders && make reference-check PART=encoders` (the check reruns three texts per model and compares)
    - Dependencies: 6, 7, 8, 9

11. **Reference runner for the generative models and the chat templates, and its records**
    - Executor: code-implementer
    - Approval: none
    - Files: `bench/harness/reference/generation.py`, `bench/harness/reference/chat.py`, `bench/reference/<model>/` (generated), `Makefile`
    - Changes: For both generative originals at their published bf16 precision: the original's own continuation of each check prompt at temperature 0, and under that continuation the most likely next token and the five highest scores at every position. The rendered prompt of every check conversation through the published `chat_template.jinja`. Decoded text for the tokenizer check set. The step states how the 14B original was run within 64 GiB; fp32 would need about 56 GiB and is not viable.
    - Verification: `make reference PART=generation && make reference-check PART=generation`
    - Dependencies: 6, 7, 9

**Phase B. Baseline of the comparison projects (steps 12 to 19)**

12. **ONNX Runtime as ax-k2-1 runs it**
    - Executor: code-implementer
    - Approval: **yes. Downloads third-party Go modules (`yalue/onnxruntime_go` v1.28.0, `daulet/tokenizers` v1.27.0), the ONNX Runtime 1.25.0 library and the tokenizer library into `bench/vendor/` inside the project tree** (the Go module cache is redirected there). Reads ax-k2-1's model files in place and changes nothing there.
    - Files: `bench/ort-go/go.mod`, `bench/ort-go/go.sum`, `bench/ort-go/main.go`, `bench/harness/adapters/ort.py`, `Makefile`
    - Changes: A separate Go module that mirrors ax-k2-1's call shape per model group: one text per call, default session options, no padding, pair format for the classifier. It reads a request set, times the loop in process, and returns results for the closeness measurement. The step confirms the runtime version ax-k2-1 ships.
    - Verification: `make baseline PROJECT=ort DRY=1` writes one valid record per model ax-k2-1 runs and a "does not take part" record with reason for the others
    - Dependencies: 4, 5, 8, 10

13. **Ollama as ax-k2-1 runs it**
    - Executor: code-implementer
    - Approval: **yes. Restarts the local Ollama server with the settings of ax-k2-1's class for this machine and restores the previous state afterwards.** Uses the two models already pulled; pulls nothing.
    - Files: `bench/harness/adapters/ollama.py`, `Makefile`
    - Changes: Calls the OpenAI-compatible endpoint as ax-k2-1 does: temperature 0, thinking off, the token rule of step 1. Records the model digests and server settings. Records that next-token scores cannot be read through this endpoint.
    - Verification: `make baseline PROJECT=ollama DRY=1`
    - Dependencies: 4, 5, 8

14. **llama.cpp: build, runner, encoder models**
    - Executor: code-implementer
    - Approval: **yes. Clones and builds llama.cpp at a pinned commit in `bench/vendor/llama.cpp` inside the project tree; nothing is installed system-wide.** Converts the encoder originals to its file format, about 8 GiB more. Size of the checkout and build not established.
    - Files: `bench/tools/build_llamacpp.sh`, `bench/llamacpp/CMakeLists.txt`, `bench/llamacpp/runner.cpp`, `bench/harness/adapters/llamacpp.py`, `Makefile`
    - Changes: An in-process runner against llama.cpp's own C interface, on the GPU. For each model of the encoder part either a working configuration or a record that the project cannot run it, with the reason (C1.3). Where settings exist, the candidates are recorded so that the fastest one passing closeness can be chosen.
    - Verification: `make baseline PROJECT=llamacpp PART=encoders DRY=1`
    - Dependencies: 4, 5, 6, 7, 8, 10

15. **llama.cpp: generative models**
    - Executor: code-implementer
    - Approval: none beyond step 14; uses about 80 GiB more disk for the converted files (estimate). The rungs are built one at a time, free space is checked first, and the step stops and reports below 30 GiB free.
    - Files: `bench/llamacpp/runner.cpp`, `bench/harness/adapters/llamacpp.py`
    - Changes: Converts both originals and builds a ladder of weight sizes (16-bit, 8-bit, about 4-bit). Runs requests with the token rule of step 1. Measures, under the original's continuation, the share of positions whose most likely token equals the original's, for every rung and for the model file Ollama uses for the 14B model. Records the share as a measurement without verdict. Records whether the project can run the 9B model's architecture.
    - Verification: `make baseline PROJECT=llamacpp PART=generation DRY=1`
    - Dependencies: 11, 14

16. **MLX: encoder models**
    - Executor: code-implementer
    - Approval: none beyond step 6; about 8 GiB more disk
    - Files: `bench/harness/adapters/mlx_enc.py`, `Makefile`
    - Changes: Runs the encoder models through mlx-embeddings on the GPU, in process. Per model a working configuration or a "cannot run" record with reason.
    - Verification: `make baseline PROJECT=mlx PART=encoders DRY=1`
    - Dependencies: 4, 5, 6, 7, 8, 10

17. **MLX: generative models**
    - Executor: code-implementer
    - Approval: none beyond step 6; about 80 GiB more disk (estimate), under the same rule as step 15
    - Files: `bench/harness/adapters/mlx_gen.py`
    - Changes: As step 15, through mlx-lm: the ladder of weight sizes, the token rule, the share of agreeing next tokens per rung, and the same share for the file Ollama uses for the 9B model where MLX can load it.
    - Verification: `make baseline PROJECT=mlx PART=generation DRY=1`
    - Dependencies: 11, 16

18. **Run and record the baseline**
    - Executor: code-implementer
    - Approval: none; the machine must be on mains power and otherwise idle for the run, which takes hours
    - Files: `bench/results/baseline/` (generated), `docs/measurement.md`, `Makefile`
    - Changes: The full protocol for every model and every project that can run it. One command per project, written down in `docs/measurement.md` with the preconditions. A check target that confirms every pair of model and project has either ten timed runs with median and spread or a "cannot run" record, and every configuration a closeness record. One model's baseline is run a second time to confirm that the medians fall within the recorded spread.
    - Verification: `make baseline && make baseline-check`
    - Dependencies: 12, 13, 14, 15, 16, 17

19. **Report the baseline to the user**
    - Executor: analyst
    - Approval: none; the report goes to the user
    - Files: one analysis report in the work item's analysis store, topic `baseline-of-the-comparison-projects`
    - Changes: Per model: every project's median and spread, the fastest, the configurations and their closeness, and the projects that cannot run it. A clear statement for each model for which no project can run it. The agreement shares of the generative ladders, as input to the open decision on closeness.
    - Verification: no command exists. The orchestrator checks every figure in the report against `bench/results/baseline/`.
    - Dependencies: 18

**Phase C. GPU routines and early evidence (steps 20 to 25)**

20. **Create the runtime skeleton and the Metal host module**
    - Executor: code-implementer
    - Approval: none
    - Files: `Cargo.toml`, `rust-toolchain.toml`, `runtime/Cargo.toml`, `runtime/build.rs`, `runtime/src/lib.rs`, `runtime/src/gpu/mod.rs`, `runtime/src/gpu/host.rs`, `runtime/gpu/host/metal_host.h`, `runtime/gpu/host/metal_host.m`, `runtime/gpu/kernels/selftest.metal`, `runtime/tests/gpu_selftest.rs`, `Makefile`, `CLAUDE.md`
    - CLAUDE.md: The build, test, lint and audit commands exist from this step and are what every later session runs to validate a change; without them in the always-loaded file a session validates with the wrong command or none.
    - Changes: A Cargo workspace with no dependency, pinned to the installed 1.97.1. `build.rs` compiles the Objective-C module with the system clang using the standard library only. The host module's flat interface: open the device and check its GPU family, create a shared buffer, wrap mapped memory as a buffer without copying, compile a library from source with constants, cache pipelines, begin a pass, dispatch, commit, wait, report errors as strings; Objective-C exceptions are caught inside the module. Shader sources are embedded in the library. Targets `build`, `test`, `lint` (rustfmt, clippy with warnings as errors) and `audit-own-code` (the workspace has no external package; the link line names only system libraries and frameworks). `CLAUDE.md` gains the commands of these targets.
    - Verification: `make build && make test && make lint && make audit-own-code`
    - Dependencies: 2, 3; the user's ruling on the language decision and on the macOS floor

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
    - Approval: **yes, by its purpose: the report is put to the user, who decides whether the work continues for each model whose bound rules a lead out.** The open decision on closeness for generated text is put to the user with this report.
    - Files: one analysis report in the work item's analysis store, topic `is-a-lead-reachable`
    - Changes: Per encoder model, the bound of step 23 against the fastest baseline median. Per generative model and weight size, the bound of step 24 against the fastest baseline figure, beside the agreement share of the comparison files at that size. For each model one of two statements: "a lead is ruled out with these routines" or "not ruled out", with the reasoning that the second proves nothing.
    - Verification: no command exists. The orchestrator checks every figure against `bench/results/`.
    - Dependencies: 19, 23, 24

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
    - Changes: The reader of `tokenizer.json` into typed stages, with the load error for unknown stages. The BERT normaliser and pre-tokeniser, the WordPiece model, the template post-processor for single texts and pairs, shortening to a limit with a flag. A `tok-check` target that compares asima's ids with the reference record for every text of the check set.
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
    - Changes: Load, embed, release and the error object, in C and in Go, as `## API Changes` lists them. Panics become error values. A test holds the header and the Rust declarations together. The Go module has no requirement. A timing runner that uses only the Go package, and the harness adapter that drives it, so that asima is timed through its Go interface. The interface description starts here and grows with steps 42 and 53.
    - Verification: `make examples && make test-go` (the Go commands run with `GOFLAGS=-mod=mod GOPROXY=off`)
    - Dependencies: 30

32. **Throughput work on the first models and the interim comparison**
    - Executor: code-implementer
    - Approval: none; the machine must be idle for the comparison run
    - Files: `runtime/src/pipeline/embed.rs`, `runtime/src/pipeline/timers.rs`, `runtime/src/gpu/routines/` and `runtime/gpu/kernels/` as the stage timers direct, `bench/harness/compare.py`, `bench/results/interim/` (generated), `Makefile`
    - Changes: Timers per stage. The measures of `### GPU routines`: one command buffer per packed batch, fused routines, fp16 activations where the closeness test still passes. A `compare` target that runs asima and every project that can run the model under the full protocol in one session. The step ends when the comparison of both models is recorded, whatever it shows.
    - Verification: `make closeness MODEL=all-MiniLM-L6-v2 && make closeness MODEL=bge-small-en-v1.5 && make compare MODEL=all-MiniLM-L6-v2 && make compare MODEL=bge-small-en-v1.5`
    - Dependencies: 18, 31; gate G3 follows this step

**Phase E. Encoder breadth (steps 33 to 45)**

33. **Grapheme segmentation and the precompiled character map**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/src/unicode/tables_grapheme.rs` (generated), `runtime/src/unicode/grapheme.rs`, `runtime/src/tokenizer/precompiled.rs`, `runtime/src/tokenizer/replace.rs`, `runtime/tests/normalizer_exact.rs`
    - Changes: Grapheme-cluster segmentation from generated tables. The reader of the character map inside `tokenizer.json` and its application as the reference applies it. The replace stage for the one pattern the files contain. Tested against the normalised strings recorded in step 10 and against the Unicode segmentation test file.
    - Verification: `cargo test --offline grapheme && ASIMA_MODELS=models cargo test --offline --test normalizer_exact -- --ignored`
    - Dependencies: 10, 28, 29

34. **Unigram tokenizer**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/src/tokenizer/unigram.rs`, `runtime/src/tokenizer/metaspace.rs`, `runtime/src/tokenizer/whitespace_split.rs`
    - Changes: The Unigram model with scores and the unknown token, the Metaspace stage in both variants the files use, the whitespace split.
    - Verification: `make tok-check MODEL=<m>` with zero differing texts for multilingual-e5-base, bge-m3, snowflake-arctic-embed-m-v2.0, xlm-roberta-base-mapa_coarse-ner, bge-m3-zeroshot-v2.0-c and sat-3l-sm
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
    - Approval: none. **Runs only if the user answers decision `261109-1644-two-models-publish-no-safetensors-does-version-1-read-pytorch-checkpoints-or-drop-them.md` with its option 1; otherwise the step is skipped.**
    - Files: `runtime/src/weights/torch_zip.rs`, `runtime/src/weights/pickle.rs`, `runtime/tests/weights_torch.rs`
    - Changes: Walks the ZIP directory of uncompressed entries, interprets the fixed set of pickle instructions a state dictionary uses, executes nothing, and refuses any other instruction with an error naming it. Maps tensor data as step 27 does. bge-m3 end to end with its dense vector, including a text shortened at 8 192 tokens. An interim comparison is recorded.
    - Verification: `cargo test --offline --test weights_torch && make closeness MODEL=bge-m3 && make compare MODEL=bge-m3`
    - Dependencies: 35; the decision named above

37. **Label heads: sentence boundaries, named entities, zero-shot classifier**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/src/model/heads.rs`, `runtime/src/pipeline/label_tokens.rs`, `runtime/src/pipeline/label_pairs.rs`
    - Changes: The token-label head and the sequence-label head on the XLM-RoBERTa path, pair encoding, labels with scores per token and class probabilities per pair. sat-3l-sm with its three layers. The named-entity model if step 36 ran. Interim comparisons are recorded.
    - Verification: `make closeness MODEL=sat-3l-sm && make closeness MODEL=bge-m3-zeroshot-v2.0-c && make closeness MODEL=xlm-roberta-base-mapa_coarse-ner` (the last only if step 36 ran), then `make compare MODEL=<m>` for each; thresholds as C7 states them
    - Dependencies: 35; 36 for the named-entity model

38. **GTE variant and snowflake-arctic-embed-m-v2.0**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/src/model/encoder_gte.rs`, `runtime/gpu/kernels/attention.metal`, `runtime/src/gpu/routines/attention.rs`
    - Changes: The encoder with rotary positions and packed query-key-value weights, read from the model code the publisher ships in the repository. Rotary positions enter `attention_packed` as an option with its own routine test. Query prefix and the cut to 256 dimensions. An interim comparison is recorded.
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
    - Changes: Token labels and pair labels in both interfaces. The caller's choice between shortening with a flag and an error. Every error path returns a value: missing file, damaged file, unsupported model, memory refusal, over-long text. A test calls one model from 16 goroutines and from 16 threads and compares with sequential results. Every model of the encoder part is loaded and called through both interfaces.
    - Verification: `make test && make examples && make test-go`
    - Dependencies: 37, 41

43. **Memory, GPU use and CPU steps of the encoder part**
    - Executor: code-implementer
    - Approval: none
    - Files: `bench/harness/memory.py`, `bench/results/memory/` (generated), `docs/cpu-steps.md`, `Makefile`
    - Changes: Peak memory per encoder model on the reference machine, checked against the 12 GiB budget, and the list of models at or under 5 GiB. The GPU reading during a run. The list of steps kept on the CPU, each with its stage-timer figure. Remaining throughput work the timers point to.
    - Verification: `make mem PART=encoders && make closeness PART=encoders`
    - Dependencies: 42

44. **Run the encoder part comparison**
    - Executor: code-implementer
    - Approval: none for the run. **If the comparison projects are rebuilt or updated to the versions current on that day, as the spec's protocol proposes, that update needs approval (rebuild of llama.cpp, new packages in `bench/.venv`).** The machine must be idle.
    - Files: `bench/results/compare-encoders/` (generated)
    - Changes: The full protocol for every model of the encoder part, asima timed through its Go interface, together with a fresh closeness run and the GPU reading.
    - Verification: `make compare PART=encoders && make compare-check PART=encoders`
    - Dependencies: 43

45. **Report the encoder part comparison; second gate**
    - Executor: analyst
    - Approval: **yes, by its purpose: if any model shows no lead, the work halts and the user decides between continuing, a thin layer over an existing project, and ending.**
    - Files: one analysis report in the work item's analysis store, topic `encoder-part-comparison`
    - Changes: Per model: asima's median and spread, the fastest competitor's, the lead test of the protocol, closeness figures, peak memory, GPU reading. One line per model: lead or no lead.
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
    - Changes: Evaluation with the value types, filters, tests and string methods the templates use, template variables supplied by the caller, and the template's own errors returned as error values. Branches reached only by tool definitions or images raise the "not in version 1" error.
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
    - Files: `runtime/src/pipeline/generate.rs`, `runtime/src/pipeline/sampler.rs`, `runtime/src/pipeline/stop.rs`, `runtime/src/capi/generate.rs`, `runtime/include/asima.h`, `go/asima/generate.go`, `go/asima/generate_test.go`, `examples/c/generate.c`, `examples/go/generate/main.go`, `docs/interface.md`, `docs/cpu-steps.md`
    - Changes: Temperature, top-k, top-p, repetition penalty, stop sequences held back while a partial match is possible, maximum length. Prompt or chat conversation as input. Complete output and pull-style streaming in both interfaces. One test per control shows the documented change of the output; at temperature 0 the same request returns the same text in 20 runs. The choice of the next token is measured on the CPU against a GPU form and the result is listed.
    - Verification: `make test && make examples && make test-go`
    - Dependencies: 42, 48, 50, 52

54. **Own weight compression for the generative models**
    - Executor: code-implementer
    - Approval: none. **Starts only after the user has ruled on the closeness of generated text (spec, `## User Decisions Pending`, item 3).**
    - Files: `runtime/src/weights/quantize.rs`, `runtime/src/weights/cache.rs`, `runtime/src/model/generative.rs`, `runtime/tests/quantize.rs`, `bench/harness/closeness_generation.py`, `Makefile`
    - Changes: asima compresses the weights itself from the originals, group-wise, in the layout of `## Data Structures`, and keeps the result in a cache directory the caller names. Both decoder paths run on `qlinear`. The closeness test for generated text as the user ruled it. Per model the configurations that pass, and among them the ones within the 12 GiB budget. If no configuration of a model both passes and fits, the step stops and reports.
    - Verification: `cargo test --offline --test quantize && make closeness MODEL=qwen3.5-9b && make closeness MODEL=ministral-3-14b`
    - Dependencies: 53; the user's ruling named above

55. **Throughput, memory and hardware coverage of the generation part**
    - Executor: code-implementer
    - Approval: none
    - Files: `runtime/src/pipeline/generate.rs`, `runtime/src/gpu/routines/` and `runtime/gpu/kernels/` as the stage timers direct, `bench/results/memory/` (generated), `docs/hardware.md`, `docs/cpu-steps.md`
    - Changes: Fewer dispatches per token, chunked prompt pass, cache layout, as the timers direct. Peak memory of both models in their passing configurations. `docs/hardware.md`: the processor and GPU features the runtime uses with the statement that the M1 has each; the models expected to run within 5 GiB; whether supporting 8 GB cost anything in the sense of the spec; the statement that operation on M1, 16 GB and 8 GB machines was not tested on real hardware.
    - Verification: `make mem PART=generation && make closeness PART=generation && make closeness PART=encoders && make test`
    - Dependencies: 54

56. **Run the generation part comparison**
    - Executor: code-implementer
    - Approval: as step 44
    - Files: `bench/results/compare-generation/` (generated)
    - Changes: The full protocol for both generative models. The llama.cpp and MLX configurations are the fastest rungs of their ladders that pass the closeness test the user ruled; Ollama runs as ax-k2-1 runs it. Time to the first token and loading time are recorded and do not decide.
    - Verification: `make compare PART=generation && make compare-check PART=generation`
    - Dependencies: 55

57. **Report the generation part comparison; third gate**
    - Executor: analyst
    - Approval: **yes, by its purpose, as step 45.**
    - Files: one analysis report in the work item's analysis store, topic `generation-part-comparison`
    - Changes: As step 45, for the two generative models, with the configuration each project ran.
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

This plan tags and releases nothing. A release of asima is a later act and would need its own precondition; the plan sets none.

## Spec coverage

Cn.k is the k-th acceptance criterion under capability Cn of the spec.

| Criterion | Steps |
|---|---|
| C1.1 request set per model with workload statement | 1, 8 |
| C1.2 ten runs, median, spread, version, settings, model file | 4, 12 to 18 |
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
| C5.1 loads from the publisher's files, no conversion | 27, 36, 50, 52; for two models only under the open decision |
| C5.2 error names file and reason, caller keeps running | 26, 27, 42 |
| C5.3 refusal before computing, with need and available amount | 27, 50 |
| C5.4 no file-reading code from outside | 20, 58 |
| C6.1 C and Go programs written against the description only | 31, 42, 53, 58 |
| C6.2 every error is a value | 31, 42, 53 |
| C6.3 concurrent calls return correct results | 42, 53 |
| C6.4 Go builds without third-party modules | 31 |
| C7.1 to C7.3 thresholds for vectors, token labels, pair labels | 30, 35 to 38, 41, 44 |
| C7.4 generated text | 15, 17, 25, 54; no threshold until the user rules |
| C7.5 check sets, references and figures recorded | 9, 10, 11, 44, 56 |
| C8.1 peak memory per model | 43, 55 |
| C8.2 every model within 12 GiB in a passing configuration | 43, 54, 55 |
| C8.3 list of models within 5 GiB | 43, 55 |
| C8.4 no feature the M1 lacks; features listed | 20, 21, 55 |
| C8.5 documentation states what was not tested | 55, 58 |

No criterion is left without a step. Two are conditional on open decisions and are marked.

## Data Structures

**Request set**, one JSON object per line. Encoder requests: `{"id": "...", "kind": "embed" | "label_tokens" | "label_pairs", "role": "query" | "passage", "texts": ["..."]}`, with `"pairs": [["premise", "hypothesis"]]` in place of `texts` for the classifier. Generation requests: `{"id": "...", "messages": [{"role": "...", "content": "..."}], "template_vars": {"enable_thinking": false}, "max_tokens": 0, "temperature": 0}`.

**Result record**, one JSON file per model, project and session: model, project, project version, settings, model file with SHA-256, hash of the request set, the ten run times, median, spread, loading time, time to first token or for a single text, GPU reading, peak memory, machine state at start, date.

**Model manifest** (`bench/models.toml`): the fields listed in step 5.

**Compressed weights**, starting design, fixed by measurement in step 54: weights of a linear map in groups of 64 consecutive values along the input dimension; per group a 16-bit scale and a 16-bit offset; values as 4-bit or 8-bit codes packed little-endian. The cache file is asima's own: a JSON header that names the format version, the source files with their hashes, the scheme and the tensor table, followed by raw data aligned for mapping.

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
void asima_generation_release(asima_generation *g);

int         asima_error_code(const asima_error *e);
const char *asima_error_message(const asima_error *e);
void        asima_error_free(asima_error *e);
```

The Go package `asima` in `go/asima` mirrors it: `Load`, `(*Model).Close`, `Embed`, `LabelTokens`, `LabelPairs`, `Generate`, `GenerateStream`, with Go `error` values that carry the code. Names and option fields are settled in steps 31, 42 and 53 and written into `docs/interface.md`.

## Testing Strategy

Tests exist on the levels below, each with its command.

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
| Ollama cannot be made to emit a fixed number of tokens | Step 1 designs the token rule and states how each project meets it; a project that cannot meet it is reported in step 19 |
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

## Open Questions

Decision records, cited and not held here:

- [ ] Implementation language: `261109-1644-which-language-is-the-runtime-written-in-now-that-third-party-packages-are-excluded.md`. Needed before step 20.
- [ ] The two models without a safetensors file: `261109-1644-two-models-publish-no-safetensors-does-version-1-read-pytorch-checkpoints-or-drop-them.md`. Needed before step 36; decides whether bge-m3 and the named-entity model are in the encoder part.

The spec's open user decision, which we do not answer:

- [ ] Closeness for generated text (spec, `## User Decisions Pending`, item 3). Steps 15 and 17 measure the proposed quantity without a verdict. Step 25 puts the question to the user with figures. Steps 54, 56 and 57 depend on the answer, and it must be given before step 54 starts.

Questions only this plan needs answered:

- [ ] ax-k2-1's tasks on the 14B model send a response schema, which the spec puts out of scope. Do the request sets run every project without a schema (our proposal, with the deviation from "as ax-k2-1 runs it" recorded), or is constrained output wanted in version 1 after all? Needed before step 8 freezes the request sets.
- [ ] The request sets take their texts from public sources and copy nothing from ax-k2-1 (our proposal). Needed before step 8.
- [ ] Does `CLAUDE.md` declare `**Language:** de` for replies and `**Artifact language:** en` for records, or nothing? Needed for step 3.
- [ ] The spec names no oldest macOS version. We propose macOS 15 as the build target and state that only 27.2 is tested. Needed before step 20.
- [ ] Tables derived from the Unicode Character Database ship inside the runtime. We read them as data, like a model's vocabulary, not as third-party code. Needed before step 28.
- [ ] Readings for confirmation: the reference for `ministral-3:14b` is the repository with the suffix `-BF16`; for sat-3l-sm the tokenizer file is the base model's, because its own repository publishes none; ONNX Runtime and Ollama take part only for the models ax-k2-1 runs through them.
- [ ] The offline shader compiler is not installed. The plan compiles shaders at run time and needs no install. Installing the component would shorten model loading only; say so if it is wanted.

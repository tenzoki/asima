# Analysis: Prior art and Rust SME status for the Apple Silicon inference runtime

**Date:** 2026-11-09 13:11
**Type:** Comparative (Part A) and Feasibility (Part B)
**Status:** Complete
**Requested by:** orchestrator

## Question

The goal sketch for a Rust inference runtime on Apple Silicon leaves two points open before project start. Part A: what do MLX, llama.cpp and candle already deliver, measured against the sketch's seven components and its main goal of embedding throughput, and where would the planned runtime duplicate them or fill a gap? Part B: what is the state of SME support in Rust on 2026-11-09, is the sketch's claim about Accelerate and the matrix hardware sound, and does the research confirm the decision to leave SME out of version 1?

## Scope

- **Source for the task:** the sketch `inferenz-runtime-apple-silicon.md` (dated 9 November 2026, outside the project tree), read in full [1].
- **Compared in depth:** MLX (with `mlx-lm`, `mlx-embeddings`, `mlx-swift-lm`), llama.cpp (with ggml's CPU, BLAS and KleidiAI paths), candle. Named briefly: text-embeddings-inference, fastembed-rs and `ort`, ONNX Runtime, mistral.rs, uzu, KleidiAI, Core ML on the Neural Engine.
- **Method:** primary sources only where a claim carries weight: repository files at their `main`/`master` head on 2026-11-09, release metadata, Rust tracking issues, the Rust project-goal pages. Secondary sources are named as such.
- **Local probes:** small compile-only tests on the analysis machine (Apple M2 Max, macOS 27.2, rustc 1.97.1 stable and a 2026-07-25 nightly, Apple clang 21.0.0). The machine reports `hw.optional.arm.FEAT_SME: 0`, so SME code was assembled and disassembled, never executed [39][47].
- **Project tree:** HEAD `e8045ff` ("first commit", 2026-11-09 12:14 +0100), branch `main`, tracking `origin/main` with no ahead/behind count; untracked: `.claude/`, `.gitattributes`, `.gitignore`, `fusion-workbench/`, `fusion.json`. The tree holds no code, so no claim below is about project code.
- **Evidence labels:** *verified* means read in a primary source or observed in a local probe during this analysis. *Inference* and *speculation* are marked where they occur.
- **Not done:** no benchmark was run. Every throughput figure below is quoted from its source.

## Findings

### A. Prior art

#### A.1 Coverage of the sketch's seven components

| Sketch component | MLX stack | llama.cpp | candle |
|---|---|---|---|
| 1. Model loading (safetensors/GGUF, mmap, fixed architectures) | safetensors and GGUF readers are default build options [2]. Architectures are written per model in Python (`mlx-lm`, `mlx-embeddings`) or Swift (`mlx-swift-lm`) on a general lazy array framework, not as fixed native code [2][4][5]. | GGUF only, converted ahead of time. Architectures are compiled in; the registry lists `bert`, `modern-bert`, `nomic-bert`, `nomic-bert-moe`, `neo-bert`, `jina-bert-v2`, `jina-bert-v3`, `eurobert`, `gemma-embedding`, `llama-embed` beside the decoder families [13]. | safetensors, GGUF and GGML readers; architectures hand-written per model in `candle-transformers` (`bert.rs`, `modernbert.rs`, `nomic_bert.rs`, `jina_bert.rs`, `xlm_roberta.rs`, `stella_en_v5.rs`, `nvembed_v2`, `qwen3.rs`, quantised decoder variants) [16]. |
| 2. Kernel layer with dispatch (NEON, Accelerate; later SME, Metal) | Metal GPU is the default device. A CPU backend exists and links Accelerate when found [2]. We found no SME path. | NEON with compile-time checks for `dotprod`, `i8mm`, FP16, SVE and SME [10]. Accelerate and the BLAS backend are on by default on Apple [9][10]. Optional KleidiAI micro-kernels add SME and SME2 paths, Apple arm64 listed as supported with runtime detection [9][12]. Metal is on by default on macOS and can be disabled at build or run time [9]. | CPU backend on the pure-Rust `gemm` crate, optional `accelerate` feature for `sgemm`/`dgemm`, optional `metal` feature, NEON kernels for quantised types (`quantized/neon.rs`) [16]. No SME path. |
| 3. Quantisation (group-wise INT4/INT8, pre-packing) | Group-wise affine quantisation, defaults group size 64 and 4 bits; further modes `mxfp4`, `mxfp8` [3]. A SIMD quantised matmul exists in the CPU backend [3]. | Block-wise integer formats from 1.5 to 8 bits [8]. `repack.cpp` holds GEMV and GEMM kernels on repacked Q4_0 weights [12]. | "Quantization support using the llama.cpp quantized types" [16], with `k_quants.rs` and `repack.rs`. |
| 4. Generation runtime (KV cache, sampling, stop, streaming, chat templates) | `mlx-lm`: samplers, logits processors, streaming, KV and prompt caches, batch generation, server; chat templates through the Hugging Face tokenizer [4]. | Complete: sampling, streaming, OpenAI-compatible server, Jinja chat templates read from model metadata, enabled by default [14]. | A `generation` module and per-model example loops [16]. A full runtime on candle is mistral.rs [21]. |
| 5. Embedding pipeline (batching, pooling, normalisation, Matryoshka) | `mlx-embeddings`: batch processing, mean pooling and normalisation, BERT, XLM-RoBERTa, ModernBERT, Qwen3 [5]. Swift: `MLXEmbedders`, `MLXRerankers` [6]. | Pooling `none`, `mean`, `cls`, `last`, `rank`; several normalisation modes; OpenAI-compatible `/v1/embeddings`; reranking [13][14]. We found no Matryoshka option in the server documentation. | Pooling and normalisation are written by hand in the examples. text-embeddings-inference wraps candle with dynamic batching and pooling [17]. |
| 6. Tokenizer (BPE, WordPiece, Unigram; `tokenizer.json`) | Delegated to Hugging Face tokenizers in Python [4]. | Built in: SentencePiece-style BPE, GPT-2 BPE, WordPiece, Unigram, read from GGUF metadata rather than `tokenizer.json` [13]. | The Hugging Face `tokenizers` crate [16]. |
| 7. Interfaces (C ABI, Swift, PyO3) | Python, C++, C (`mlx-c`), Swift [2]; unofficial Rust bindings `mlx-rs` [7]. | C API (`llama.h`), XCFramework for Swift [8][13]; third-party Rust crate `llama-cpp-2` (used in [23]). | Rust API, `candle-pyo3`, WASM; the repository holds no C ABI crate [16]. |

#### A.2 MLX

MLX covers every component functionally, but as a GPU-first array framework, which is the opposite of the sketch's architecture. Its strengths are the Metal path, the quantisation scheme the sketch describes (group-wise 4-bit and 8-bit), and first-party Swift and C APIs [2][3]. Three properties argue against it for the sketch's stated niche. The published macOS wheel of the Metal backend is 45 MB for macOS 14 and 15 and 78 MB for macOS 26 [27], which is not a small embeddable binary. `mlx-embeddings`, the main embedding port, is licensed under GPL v3 [5] and saw its last push in May 2026. Computation is lazy and scheduled by the framework [2], which leaves latency control with MLX rather than the caller (inference).

The only published MLX embedding figure we found is self-reported: about 44,000 tokens per second for a batch of 32 texts with Qwen3-Embedding-0.6B on an M2 Max with 32 GB, from the README of a small community server project; method and precision are not stated [24].

#### A.3 llama.cpp

llama.cpp already implements the sketch's version-1 kernel plan almost line for line, in C and C++. The plan's step 1 (GEMV on quantised weights with own NEON kernels) corresponds to ggml's GEMV kernels on repacked Q4_0 weights [12]; the build probes the compiler for `dotprod` and `i8mm` [10]. Step 2 (GEMM through Accelerate, dequantising where needed) is ggml's BLAS backend: on Apple it is on by default with vendor "Apple", it takes matrix products whose dimensions are at least 32, and it converts non-F32 weights to float before calling `cblas_sgemm` [10][11]. The build documentation states the same split the sketch draws: BLAS "may lead to some performance improvements in prompt processing using batch sizes higher than 32" and "doesn't affect the generation performance" [9]. Step 3 (a swappable dispatch layer) is ggml's backend and kernel selection, described as choosing "the best compatible CPU kernel from the detected CPU features, tensor type, operation shape, and active backend priority" [9].

The sketch names own SME kernels on quantised weights as "the only clear added value" of SME. That value is also already available in open source: the KleidiAI integration in ggml (build flag `GGML_CPU_KLEIDIAI`, off by default) includes SME and SME2 micro-kernels for 4-bit block-quantised weights, 8-bit weights, F32, F16 and BF16 [12], and lists Apple arm64 as a supported target [9]. KleidiAI itself is Apache-2.0 and designed so that single micro-kernels can be lifted as `.c` and `.h` files into another runtime [15]. We found no published figure for these kernels on an Apple M4 in llama.cpp.

For embeddings specifically, llama.cpp is a complete encoder runtime: BERT-family and ModernBERT architectures, WordPiece tokenizer, pooling, normalisation, batched multi-sequence decoding and a server [13][14]. A CPU-only configuration without GPU dependency is supported (`-DGGML_METAL=OFF` or `--n-gpu-layers 0`) [9]. What it does not offer is a Rust-native codebase, safetensors loading at run time, or `tokenizer.json` handling; those arrive through conversion to GGUF.

#### A.4 candle

candle is the closest structural match to the sketch in Rust and the weakest of the three on measured embedding throughput. It has the pieces the sketch lists under "Vorbilder": Rust tensors with an Accelerate feature, a Metal feature, quantised kernels with NEON, the `tokenizers` crate, and encoder models for embedding [16]. It is a general tensor framework, so fusion and layout decisions that the sketch wants built into fixed architectures are not present.

In the one cross-library benchmark we found, candle reached 603 embeddings per second where ONNX Runtime reached 3,052 (short texts, batch 32, 8 threads, M4 Max) [23]. That runner did not enable candle's `accelerate` feature (its `Cargo.toml` lists plain `candle-core = "0.10"`), so the figure measures the pure-Rust `gemm` path and says nothing about candle with Accelerate. No published figure for that configuration turned up.

#### A.5 Other directly relevant projects

| Project | Why it matters | Why it does not close the gap |
|---|---|---|
| text-embeddings-inference (Hugging Face, v1.9.4) | Rust embedding server on candle or ONNX Runtime, with `metal` and `accelerate` build features and a Homebrew package for Apple Silicon [17]. The nearest existing "embedding throughput" product in Rust. | A server, not an embeddable library; inherits candle's kernels. |
| fastembed-rs (v7.6.1) with `ort` | Rust embedding library: ONNX Runtime through `ort`, `tokenizers` for encoding, candle for Qwen3 embedding models [18][19]. | Carries ONNX Runtime (the macOS arm64 Python wheel is 20.9 MB [27]) and the generic graph executor the sketch wants to drop. |
| ONNX Runtime (v1.31.1) | The sketch's starting point. Core ML and XNNPACK providers and a KleidiAI option in its math library are build options, all off by default [20]. | See fastembed-rs. In [23], dynamic int8 quantisation on M4 Max brought no speed gain and lowered cosine similarity to 0.961. |
| mistral.rs (v0.9.5) | Rust runtime on candle with embeddings, Metal, and Accelerate wheels [21]. Shows the candle route for the generative half. | Broad scope (agents, UI, multimodal), not a small binary. |
| uzu (trymirai) | Rust inference engine for Apple devices with Swift, Python and TypeScript bindings [22]. Prior art for the interface layer. | Its README shows chat generation only; we found no embedding path. |
| Core ML on the Neural Engine | Apple reported 3.47 ms for DistilBERT at sequence length 128, batch 1, on an iPhone 13 (2022) [26]. Relevant to the sketch's "later, for embedders with fixed lengths". | Fixed shapes, Core ML only, as the sketch already notes. |

#### A.6 Published embedding figures on Apple Silicon

Published, reproducible embedding throughput on Apple Silicon is scarce. We found one cross-library harness and two self-reported project READMEs.

| Source | Hardware | Model | Figures |
|---|---|---|---|
| `rust-embedding-bench`, single author, repository created 2026-05-28 [23] | M4 Max (12 P + 4 E cores), 48 GB, macOS 26.3.1 | all-MiniLM-L6-v2 (22M parameters), fp32 or F16 | Batch 32, 8 CPU threads, embeddings/s for short (5–20 tokens) / medium (50–100) / long (200–256) texts: llama.cpp Metal 9,676 / 2,137 / 948; ONNX Runtime fp32 3,052 / 848 / 261; fastembed 2,849 / 856 / 315; ONNX Runtime dynamic int8 2,732 / 703 / 250; candle 603 / 119 / 31. llama.cpp CPU-only, short texts, batch 32: 3,300. Batch 1, 1 thread, latency p50 on short texts: ONNX Runtime 1.10 ms, llama.cpp Metal 1.26 ms, candle 8.15 ms. |
| `qwen3-embeddings-mlx` README, self-reported, method not stated [24] | M2 Max, 32 GB | Qwen3-Embedding-0.6B on MLX | 44,000 tokens/s at batch 32; 1–3 ms single embedding |
| `ripvec` 0.9.0 README, self-reported, model not named [25] | M2 Max | not named (ModernBERT is the default) | 73.8 chunks/s on Metal, 73.5 chunks/s on CPU through Accelerate |

Three readings follow from [23], each limited to one small model on one machine. On batched short texts, Metal was about three times faster than the best CPU stack (9,676 against 3,300 and 3,052). At batch 1 the GPU gave no advantage; the report attributes this to dispatch overhead. Among CPU stacks, llama.cpp and ONNX Runtime were within ten percent of each other on short texts.

#### A.7 Where the plan duplicates and where a gap remains

**Duplication.** Components 1, 4, 5 and 6 exist in all three stacks. The version-1 kernel design (component 2, plan steps 1 to 3) exists in ggml, including the Accelerate path with dequantisation and, through KleidiAI, SME kernels on quantised weights. The generative half of the sketch has no gap that we could identify: llama.cpp, MLX and mistral.rs each cover it, and the sketch itself defers the Metal path that those projects already have.

**Remaining gap.** No single project offers all of the following together: Rust-native code, a small embeddable binary, a CPU-only encoder path, and a C ABI with Swift and PyO3 bindings. candle has the first and third but no C ABI and no demonstrated CPU throughput; llama.cpp has the second to fourth through C but is not Rust; fastembed-rs has Rust ergonomics on top of ONNX Runtime. The gap is therefore one of packaging and control. The evidence does not show a throughput gap: we found no measurement in which existing CPU stacks leave obvious embedding performance unused on Apple Silicon, and none that proves they are near the hardware limit either.

**A mismatch inside the sketch (inference).** With embedding throughput as the main goal, the workload is dominated by batched matrix-matrix products. The sketch assigns exactly that workload to Accelerate (plan step 2) and reserves its own kernel work for GEMV in decode (plan step 1), which serves the generative path. Microbenchmarks on M4 put one P-core's matrix unit at 2,008 GFLOPS FP32 against 107 GFLOPS for NEON on the same core, and Accelerate's `sgemm` at 1,825 GFLOPS for 512×512 inputs but only 54.8 GFLOPS for 16×16 [41]. The own-code lever for embedding throughput is therefore less the kernel than the shape of the calls: packing sequences into products large enough for the matrix unit's efficient regime, and avoiding per-call dequantisation. Whether weight quantisation helps an embedder at all on this hardware is open; the one data point available says dynamic int8 did not [23].

### B. SME support in Rust

#### B.1 Status on 2026-11-09 (current stable: Rust 1.99.1 of 2026-10-13 [38])

| Item | Status | Evidence |
|---|---|---|
| SME/SME2 intrinsics in `core::arch::aarch64` | Absent, on stable and on nightly. | `stdarch`'s `aarch64` module holds `neon`, `sve`, `sve2`, `mte`, `prefetch`, `rand` and no SME module [31]. Verified. |
| SVE intrinsics (the stated prerequisite) | Nightly only, gate `stdarch_aarch64_sve`, landed 2026-04-15. RFC 3838 for scalable vectors is still an open pull request. | [31][32][33]. Verified. |
| `sme`, `sme2` and related target features | Known to rustc, unstable behind `aarch64_unstable_target_feature`; its tracking issue lists "Figure out ABI interactions" as an open step. | [28][29]. `#[target_feature(enable = "sme")]` is rejected with E0658 on 1.97.1 [39]. Verified. |
| Runtime detection `is_aarch64_feature_detected!("sme")` | Unstable behind `stdarch_aarch64_feature_detection`. | [30]; rejected with E0658 on 1.97.1 [39]. Verified. |
| Streaming-mode and ZA attributes (equivalents of `__arm_streaming`, `__arm_locally_streaming`, `__arm_new("za")`) | Absent. rustc emits none of LLVM's `aarch64_pstate_sm_*` or `aarch64_*_za` function attributes and has no streaming ABI string. | No match in rustc's LLVM attribute code, ABI list or feature-gate list [35]; LLVM's attribute set is documented in [40]. Verified for those three files. |
| ZA or streaming state in inline assembly | Not modelled. The register classes cover `v`, `p` and `ffr`; SVE register support in `asm!` merged 2026-09-05. | [35][36]. Verified. |
| Project plan | The 2026 goal "Sized Hierarchy and Scalable Vectors" lists "Begin design work for supporting the Scalable Matrix Extension (SME)" and names SME as "the next logical step" after SVE. The goal's updates through 2026-10-15 report work on SVE and the Sized hierarchy and none on SME. | [32]. Verified. |
| Design discussion | "How should we handle matrix ABIs?" (rust-lang/rust#133144), open since 2024-11-17, last updated 2025-02-14. | [34]. Verified. |

The sketch's assumption is therefore correct and understated: Rust has no SME intrinsics at all, stable or nightly, and no way to declare a streaming function. Stable SME support depends on SVE stabilisation, which itself depends on unfinished type-system work [32]. No date is published; we expect it to be years away rather than releases away (inference).

A related finding touches the sketch's version-1 NEON plan ("dotprod, i8mm, FP16/BF16"). Of these, FP16 intrinsics are stable since 1.94.0 and `dotprod` intrinsics since 1.98.0; `i8mm` intrinsics (rust-lang/rust#117223) and BF16 intrinsics (gate `stdarch_neon_bf16`) are still unstable [37]. A local probe on 1.97.1 agrees: FP16 compiled, `dotprod` and `i8mm` were rejected [39]. Runtime detection of all four features is stable [39]. The sketch's statement that NEON intrinsics are stable holds for the base set, not for `i8mm` and BF16.

#### B.2 Practical routes today

| Route | State | Constraint |
|---|---|---|
| C with Clang ACLE through the `cc` crate | Works with the system compiler. Apple clang 21.0.0 compiled a function marked `__arm_new("za") __arm_locally_streaming` with `-march=armv9-a+sme2` and emitted `smstart`, `fmopa`, `smstop` [39]. | A C compiler becomes a build dependency; the streaming region lives entirely in C. |
| `asm!` or `global_asm!` in stable Rust | Works for assembling. rustc 1.97.1 accepted `smstart`, `fmopa za0.s, …` and `smstop` in both macros without any feature gate; disassembly confirmed the encodings [39]. | The whole streaming region must sit inside one assembly routine. Rust cannot compile streaming code, most NEON instructions are invalid in streaming mode, and entering or leaving it zeroes the vector registers [40]. ZA must be switched on and off inside the routine, because rustc knows nothing of the lazy-save scheme (inference from [35][40]). |
| Reuse KleidiAI micro-kernels through the `cc` crate | Available, Apache-2.0, built to be lifted file by file [15]; ggml's kernel table shows which variants an LLM runtime uses [12]. | Its README warns that without SME ABI support in the compiler the kernels must not run in a call chain that already uses ZA [15]. |
| Nightly Rust | No benefit for SME: nightly adds the unstable target feature and detection macro but no intrinsics and no streaming attribute [28][30][31]. | Ties the project to nightly for nothing. |

Feature detection without the unstable macro is possible through `sysctlbyname("hw.optional.arm.FEAT_SME")`, the key the analysis machine answered with 0 [47].

#### B.3 The claim that Accelerate uses AMX on M1–M3 and SME on M4

| Part of the claim | Evidence level |
|---|---|
| Accelerate uses the matrix coprocessor (AMX) on M1 | Strong, third-party. Dougall Johnson's AMX notes state the instructions "have been reversed from Accelerate (vImage, libBLAS, libBNNS, libvDSP and libLAPACK all use them)" [44]. Apple documents nothing. |
| The same holds on M2 and M3 | Inference. We found only indirect timing and power observations [45], no disassembly. |
| Accelerate uses the matrix unit on M4 | Strong inference from measurement: `cblas_sgemm` reached 1,825 GFLOPS FP32 on one P-core, about 91 % of the unit's measured peak and far beyond the 107 GFLOPS NEON peak of that core [41]. |
| On M4 the instructions used are SME rather than AMX | Unsettled. One arXiv paper states that "Accelerate framework has integrated SME units" without showing how it knows [42]. One single-author README reports a disassembly of `cblas_sgemm_singlecore` on an M4 Pro, in a virtual machine, that found AMX operations [46]. AMX FMA and SME FMOPA measure the same throughput on M4 (2,006 and 2,008 GFLOPS) [41], so timing cannot tell them apart. |

The part of the claim the sketch relies on is well supported: Accelerate reaches the matrix hardware on every M-series generation, with no code of the project's own. The part that is unverified ("SME on M4") does not affect the decision. Two further properties from the same sources matter for throughput planning. The unit is shared per core cluster and does not scale with thread count [41][43]: four P-core threads delivered what one did, and both clusters together peaked near 2,340 GFLOPS [41]. Among the libraries compared in [42], only Accelerate parallelised across both units.

#### B.4 Consequence for leaving SME out of version 1

The research confirms the decision and changes one of its reasons. Confirmed: SME is functionally optional, Accelerate delivers the matrix hardware uniformly from M1 to M4, and on M1 to M3 Accelerate is the only supported way to reach it, since AMX is undocumented [44]. Changed: the sketch says the Rust limitation makes the problem "disappear for now". The limitation is real but was never the obstacle, because the sketch's own fallback (C or assembly through the `cc` crate) works today on stable Rust [39]. The reasons that carry the decision are different ones: SME exists only on M4 and later, the development machine used here cannot execute it [47], and an open-source set of SME kernels on quantised weights already exists should the need arise [12][15]. Leaving SME out costs little and closes no door.

## Implications

**Confirmed by the findings.**

- SME out of version 1, with the adjusted reasoning in B.4.
- Accelerate for large matrix products, as the uniform route to the matrix hardware.
- Rust as the language for loading, tokenisation, pipeline and interfaces; FP16 and `dotprod` kernels are possible with stable intrinsics on the current toolchain.
- A swappable kernel-dispatch layer. It is also the natural seam for reusing existing kernels instead of writing them.

**Put in question.**

- *The premise that an own runtime is needed for throughput.* The version-1 kernel design duplicates ggml's CPU backend, and no measurement shows existing CPU stacks leaving throughput unused. The demonstrable gap is packaging and control (Rust, small binary, C ABI, CPU-only), which is a different justification from "embedding throughput".
- *CPU-only as the first version, given the clarified goal.* In the one benchmark available, Metal tripled batched short-text throughput over the best CPU stack on an M4 Max [23]. The sketch itself says the main goal "determines the priority of CPU versus Metal"; the clarification names throughput but not the hardware or the constraint that rules out the GPU.
- *The priority order inside the kernel plan.* Own NEON GEMV kernels serve decode. For embedding throughput the leverage sits in the GEMM path the sketch delegates, and in batch packing.
- *Weight quantisation for embedders.* Accelerate takes only floating-point input, so quantised weights cost a dequantisation step or own kernels, and the single data point on int8 encoders on Apple Silicon shows no speed gain [23].
- *"NEON intrinsics are stable".* `i8mm` and BF16 intrinsics are not; kernels using them need the same assembly or C route as SME, or nightly.

## Recommendations

We present options and their conditions; the choice between them is the user's.

1. **Measure before deciding the build-or-reuse question.** A baseline on the target hardware and target models (llama.cpp CPU-only with and without `GGML_CPU_KLEIDIAI`, llama.cpp Metal, ONNX Runtime CPU, candle with the `accelerate` feature) would replace the single third-party benchmark this analysis rests on. Route: analyst for the protocol, code-implementer for a harness, once the user has named hardware and models.
2. **Three shapes the project can take**, to be settled by a decision record once the questions below are answered. (a) Own runtime as sketched, justified by packaging and control, with the baseline from 1 as the bar to meet. (b) Own Rust shell (loading, tokenizer, pipeline, C ABI, Swift, PyO3) over reused kernels: Accelerate for floating-point GEMM and lifted KleidiAI micro-kernels for quantised and SME paths. (c) No own runtime: llama.cpp or ONNX Runtime behind a thin Rust API. Option (b) keeps the sketch's architecture and removes its most expensive duplicated part; whether it fits depends on the answer to question 5.
3. **If an own kernel layer is built,** order the work by the main goal: batch packing and the Accelerate path first, FP16 activations next, quantised GEMV kernels when the generative half is taken up. Route: requirements-designer for the spec.
4. **Candidate decision records** (named here, not filed): own runtime versus reuse; CPU-only versus Metal for version 1; scope of the generative half in version 1.

## Filed Issues

None. The repository holds no code, and the findings are choices for the user rather than defects.

## Sources

Repository files were read at their default-branch head on 2026-11-09 unless a version is given.

1. Goal sketch: `/Users/kai/Library/Mobile Documents/com~apple~CloudDocs/_ksync/Research/asima/inferenz-runtime-apple-silicon.md` (9 November 2026).
2. MLX v0.32.4 (2026-10-14), `README.md` and `CMakeLists.txt`: https://github.com/ml-explore/mlx
3. MLX quantisation: https://github.com/ml-explore/mlx/blob/main/python/mlx/nn/layers/quantized.py and https://github.com/ml-explore/mlx/blob/main/mlx/backend/cpu/quantized.cpp
4. mlx-lm v0.32.2 (2026-10-16), README: https://github.com/ml-explore/mlx-lm
5. mlx-embeddings v0.1.0 (2026-03-24), README, GPL v3: https://github.com/Blaizzy/mlx-embeddings
6. mlx-swift-lm, `Libraries/`: https://github.com/ml-explore/mlx-swift-lm/tree/main/Libraries
7. mlx-rs: https://github.com/oxiglade/mlx-rs
8. llama.cpp README: https://github.com/ggml-org/llama.cpp
9. llama.cpp build documentation (BLAS, Metal, KleidiAI sections): https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md
10. ggml build options: https://github.com/ggml-org/llama.cpp/blob/master/ggml/CMakeLists.txt and https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/CMakeLists.txt
11. ggml BLAS backend: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-blas/ggml-blas.cpp
12. ggml KleidiAI kernel table and repacked kernels: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/kleidiai/kernels.cpp and https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/repack.cpp
13. llama.cpp API and architecture registry: https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h and https://github.com/ggml-org/llama.cpp/blob/master/src/llama-arch.cpp
14. llama.cpp server and embedding documentation: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md and https://github.com/ggml-org/llama.cpp/blob/master/examples/embedding/README.md
15. KleidiAI README (mirror of gitlab.arm.com/kleidi/kleidiai), Apache-2.0: https://github.com/ARM-software/kleidiai
16. candle 0.11.1 (crates.io, 2026-10-31), README, `candle-core/Cargo.toml`, `candle-core/src/quantized/`, `candle-transformers/src/models/`: https://github.com/huggingface/candle
17. text-embeddings-inference v1.9.4 (2026-09-15), README and `router/Cargo.toml`: https://github.com/huggingface/text-embeddings-inference ; https://huggingface.co/docs/text-embeddings-inference/local_metal
18. fastembed-rs v7.6.1 (2026-11-06), README: https://github.com/Anush008/fastembed-rs
19. ort v2.0.0-rc.15 (2026-10-19): https://github.com/pykeio/ort
20. ONNX Runtime v1.31.1 (2026-10-26), `cmake/CMakeLists.txt`: https://github.com/microsoft/onnxruntime
21. mistral.rs v0.9.5 (2026-10-19), README: https://github.com/EricLBuehler/mistral.rs
22. uzu, README: https://github.com/trymirai/uzu
23. rust-embedding-bench, `README.md`, `REPORT.md`, `runners/candle_runner/Cargo.toml` (last push 2026-11-02): https://github.com/jerrythomas/rust-embedding-bench
24. qwen3-embeddings-mlx, README (last push 2025-08-09): https://github.com/jakedahn/qwen3-embeddings-mlx
25. ripvec 0.9.0 README: https://docs.rs/crate/ripvec/0.9.0/source/README.md
26. Apple Machine Learning Research, "Deploying Transformers on the Apple Neural Engine" (2022-06-06): https://machinelearning.apple.com/research/neural-engine-transformers
27. PyPI release metadata, read 2026-11-09: https://pypi.org/pypi/mlx-metal/json (0.32.4) and https://pypi.org/pypi/onnxruntime/json (1.31.1)
28. rustc target-feature table: https://github.com/rust-lang/rust/blob/main/compiler/rustc_target/src/target_features.rs
29. Tracking issue for `aarch64_unstable_target_feature`: https://github.com/rust-lang/rust/issues/150244
30. `std_detect` for AArch64 and its tracking issue: https://github.com/rust-lang/rust/blob/main/library/std_detect/src/detect/arch/aarch64.rs ; https://github.com/rust-lang/rust/issues/127764
31. stdarch AArch64 module and SVE tracking issue: https://github.com/rust-lang/stdarch/tree/main/crates/core_arch/src/aarch64 ; https://github.com/rust-lang/rust/issues/145052 ; https://github.com/rust-lang/stdarch/pull/2071
32. Rust project goal 2026, "Sized Hierarchy and Scalable Vectors", and its monthly updates through 2026-10-15: https://goals.rust-lang.org/2026/scalable-vectors.html ; https://github.com/rust-lang/rust-project-goals/issues/270
33. RFC 3838, open pull request (updated 2026-10-02): https://github.com/rust-lang/rfcs/pull/3838
34. "How should we handle matrix ABIs?": https://github.com/rust-lang/rust/issues/133144 ; related: https://github.com/rust-lang/rust/issues/133146
35. rustc sources without SME handling: https://github.com/rust-lang/rust/blob/main/compiler/rustc_codegen_llvm/src/attributes.rs ; https://github.com/rust-lang/rust/blob/main/compiler/rustc_abi/src/extern_abi.rs ; https://github.com/rust-lang/rust/blob/main/compiler/rustc_target/src/asm/aarch64.rs ; https://github.com/rust-lang/rust/blob/main/compiler/rustc_feature/src/unstable.rs
36. SVE support in inline assembly, merged 2026-09-05: https://github.com/rust-lang/rust/pull/158312
37. NEON intrinsic stability attributes: https://github.com/rust-lang/stdarch/blob/main/crates/core_arch/src/arm_shared/neon/generated.rs ; https://github.com/rust-lang/rust/issues/117223
38. Rust stable channel manifest dated 2026-10-15 (Rust 1.99.1): https://static.rust-lang.org/dist/channel-rust-stable.toml
39. Local compile-only probes on the analysis machine, 2026-11-09: rustc 1.97.1 (2026-07-14), rustc 1.99.0-nightly (2026-07-25), Apple clang 21.0.0; objects inspected with `objdump`. Probe files were removed afterwards.
40. LLVM, "Support for AArch64 Scalable Matrix Extension in LLVM": https://llvm.org/docs/AArch64SME.html
41. Friedrich Schiller University Jena, SME microbenchmarks and GEMM comparison on M4: https://scalable.uni-jena.de/opt/sme/micro.html ; https://scalable.uni-jena.de/opt/sme/gemm.html
42. Deng et al., "Demystifying ARM SME to Optimize General Matrix Multiplications", arXiv:2512.21473 (2025-12-25): https://arxiv.org/abs/2512.21473
43. T. Zakharko, M4 SME exploration, `reports/01-sme-overview.md` ("There is one such block per CPU cluster"): https://github.com/tzakharko/m4-sme-exploration
44. D. Johnson, AMX notes: https://gist.github.com/dougallj/7a75a3be1ec69ca550e7c36dc75e0d6f ; P. Cawley, AMX documentation: https://github.com/corsix/amx
45. H. Oakley, "Inside M4 chips: Matrix processing and Power Modes" (2024-11-27): https://eclecticlight.co/2024/11/27/inside-m4-chips-matrix-processing-and-power-modes/
46. amx-rs README (single author, last push 2026-03-22): https://github.com/eugenehp/amx-rs
47. `sysctl` on the analysis machine (Apple M2 Max, macOS 27.2): `hw.optional.arm.FEAT_SME: 0`, `FEAT_SME2: 0`, `FEAT_I8MM: 1`, `FEAT_BF16: 1`, `FEAT_FP16: 1`, `FEAT_DotProd: 1`.

## Open Questions

Questions only the user can answer:

- [ ] On which hardware must the embedding throughput be reached (chip generations, server or end-user machines), and is GPU use excluded by a requirement or only deferred for effort?
- [ ] Which embedding models are the target (a 22M-parameter MiniLM class, a 300–600M encoder such as bge-m3, or decoder-style embedders such as Qwen3-Embedding)? The answer decides whether one encoder architecture suffices and how much quantisation matters.
- [ ] Is the project wanted for its own properties (Rust-native, small binary, licence, control over latency), or is throughput the only criterion? In the second case, would a measured baseline of existing stacks be accepted as the bar an own runtime has to beat?
- [ ] Is weight quantisation required for the embedders (memory budget), given that Accelerate needs floating-point input?
- [ ] Is C or assembly from third parties acceptable inside the build (KleidiAI micro-kernels, `cc` crate), or is a pure-Rust codebase a requirement?
- [ ] Does the generative half stay in version 1 now that embedding throughput is the main goal?
- [ ] Is an M4-class machine available for development? The machine this analysis ran on is an M2 Max without SME.

Not established by this analysis:

- [ ] Embedding throughput of candle with the `accelerate` feature, of MLX on its CPU device, and of llama.cpp with KleidiAI SME2 kernels on an M4: no published figure found.
- [ ] Whether Accelerate on M4 issues SME or AMX instructions: two sources contradict each other and Apple documents neither.
- [ ] The content of Apple's CPU Optimization Guide on SME: it requires a developer login and was not read.
- [ ] Size of a minimal CPU-only llama.cpp library: the latest release carried no macOS binary asset to measure.

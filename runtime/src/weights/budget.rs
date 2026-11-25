//! The memory check: what a model will take, computed before anything is
//! computed, held against what the machine provides.
//!
//! # What is counted
//!
//! The user ruled on 2026-11-12 that the memory reading held against the
//! budgets of C8 is the process's peak footprint plus the bytes of the files
//! asirl has mapped and wrapped as GPU buffers (work item
//! `261109-1629-apple-silicon-inference-runtime-v1.md`, `## The user's
//! words`, ruling 4.6; the probe of step 20 showed that no reading of the
//! process counts weights the GPU alone reads). [`Need`] follows that
//! reading and bounds it from above: an estimate below the reading
//! measured over a frozen request set is a defect of the estimate (plan
//! step 43; the memory records under `bench/results/memory/` hold the two
//! side by side). What the footprint counts for a loaded encoder model, read
//! with `footprint` on the harness's runner on 2026-11-13, and the term that
//! bounds each:
//!
//! - **The weight files**, counted in full, every byte of every file the
//!   model maps, whether or not a page is ever touched: `weights`.
//! - **The weight copies** the model path makes at load
//!   ([`crate::model::encoder_bert::PathOptions::measured`]: every product
//!   weight copied to fp16 where the copy is lossless, the three
//!   projections fused into one tensor inside that copy): `copies`, counted
//!   as if every product weight were copied, 2 bytes each, so that a model
//!   whose weights stay where they lie is bounded too. Measured as the
//!   `IOAccelerator` lines after load: 20 MB on all-MiniLM-L6-v2 (21 MB
//!   bounded), 162 MB on multilingual-e5-base (170 MB bounded).
//! - **The runtime's own tables**, the tokenizer above all: `tables`,
//!   bounded by [`TABLE_BYTES_PER_ENTRY`] per vocabulary entry plus
//!   [`RUNTIME_BYTES`] for the compiled routines, the device's objects and
//!   the small heap. Measured as the `Malloc` lines after load: 33 MB for
//!   30 522 `WordPiece` entries, 205 MB for 250 002 Unigram entries, 57 MB
//!   for 151 669 byte-level BPE entries, of which 9 to 16 MB are the small
//!   heap that does not grow with the vocabulary.
//! - **The activations of the largest batch the pipeline packs**:
//!   `activations`, the workspace of the largest batch `pack` can form
//!   (`crate::pipeline`, `# The packed batch`): at most
//!   [`crate::pipeline::BATCH_TOKENS`] tokens, unless one sequence of
//!   `max_length` tokens is longer and stands alone, so `R = max(T, L)`
//!   rows in fp32, the precision every path starts in and twice what the
//!   fp16 paths allocate, plus the ids of that batch. The
//!   workspace is made at the first call and grown to the largest batch
//!   seen (`crate::pipeline::workspace_for`), so the bound is what a call
//!   that fills a batch to the bound allocates, and a call of shorter texts
//!   allocates less, which is why the measured reading over a request set
//!   lies under the estimate by the batch's headroom. Until step 44 the
//!   batch had no token bound and the estimate held `S` sequences of `L`
//!   tokens, 28 GiB on Qwen3-Embedding-0.6B, which refused the model on a
//!   16 GB Mac for a call nobody makes (decision `261113-1751-…`, option 1).
//!
//! The label scores of a token-label call (one value per token and label,
//! 13 labels at most in the model set) and the pooled rows of a call lie
//! below 0.3 percent of the workspace and are left out, as the plan's
//! header for this module always said of the label heads.
//!
//! # The formula
//!
//! `need = weights + copies + tables + activations`, with `max_length` the
//! longest sequence the caller may send (the position table; `Model::load`
//! passes it), `S` = [`crate::pipeline::BATCH_SEQUENCES`], `T` =
//! [`crate::pipeline::BATCH_TOKENS`], `L` the maximum length, `R = max(T,
//! L)` the rows of the largest batch, `H` the hidden width, `I` the
//! feed-forward width, `A` the query heads, `KV` the key-value heads, `d`
//! the head width, `V` the vocabulary and `N` the layers:
//!
//! | Family | Copies (2 bytes each) | Activations (4 bytes each) |
//! |---|---|---|
//! | BERT, XLM-RoBERTa | `N (4 H² + 2 H I)` | `R (8 H + I + 1)`: four hidden-state rows, the packed query-key-value rows (`3 H`), the attention rows, the feed-forward rows, and one word of ids per token; the streaming attention stores no scores |
//! | GTE | `N (4 H² + 3 H I)` | `R (8 H + 2 I + 1)`: the gated feed-forward block holds `2 I` rows |
//!
//! `tables = V · TABLE_BYTES_PER_ENTRY + RUNTIME_BYTES` for every family.
//! The own path has model code for the encoders alone (layer plan
//! `261115-1524-…`, step 15, removed its Qwen3 decoder path and the starting
//! rows of the generative families), so [`Need::estimate`] refuses every
//! other family as `Backend::serves` refuses it.
//! The harness transcribes the encoder lines for its memory record
//! (`bench/harness/memory.py`, "The estimate"), because the library
//! publishes no accessor for the figure; a change here is a change there,
//! and `runtime/tests/budget_harness.rs` holds the transcription equal to
//! every estimate of this module, term by term, on every fetched model.
//!
//! # The MLX path
//!
//! [`Need`] carries the backend it was estimated for (layer plan
//! `261115-1524-…`, step 8; spec C8, item 6 "6:1"). The own path's terms are
//! the four above. On the MLX path (`crate::mlx::encoder_bert_mlx`, the
//! BERT-family embedders) the terms are those of a path that copies its
//! weights into MLX's own buffers ([`Need::estimate_mlx`]):
//!
//! - **weights 0**: the files stay mapped and are wrapped as no GPU buffer,
//!   and the ruled reading of the path is the footprint alone;
//! - **copies**: every floating-point parameter the path copies at 2 bytes,
//!   `(V + P + types) H + 2 H + N (4 H² + 2 H I + 9 H + I)`, the tables,
//!   the norms and the biases with the products: 554 906 112 bytes on
//!   multilingual-e5-base, where the product weights alone are 169 869 312
//!   (experiment report `261114-1749-…`, finding 5); with the label head
//!   `config.json` announces on top (layer plan step 9), its weights and
//!   biases too: `L (H + 1)` for the token head over `L` labels,
//!   `H² + H + L (H + 1)` for the pair head with its dense map;
//! - **staging**: the host side of the copies, as many bytes as the copies
//!   term. The load converts every parameter on the CPU into one buffer of
//!   exactly its halves, which MLX copies into its own buffer and the load
//!   then frees (`crate::mlx::encoder_bert_mlx`, `# The configuration: fp16
//!   throughout`); the system allocator keeps freed blocks of that size
//!   dirty in the process, and the footprint counts them for the rest of
//!   its life. Each parameter passes the host once, so what the allocator
//!   can keep of the staging is at most the copies term;
//! - **tables** as the own path;
//! - **activations** of the largest batch, `R (8 H + I)` values at
//!   [`MLX_ACTIVATION_BYTES`] and one id of [`ID_BYTES`] per row: the
//!   path computes in fp16 throughout;
//! - **the runtime** of MLX, [`MLX_RUNTIME_BYTES`], measured once on the
//!   reference machine (below);
//! - **the cache**: the limit of MLX's buffer cache by [`CacheRule`], or
//!   with no cache limit whatever the memory limit leaves.
//!
//! **The staging term**, found on 2026-11-22 on the M2 Max (issue
//! `261122-1600-…`: bge-m3's estimate lay 498 668 376 bytes under its
//! reading). The footprint of the loaded model, read with `footprint` and
//! `vmmap --summary` on the harness's runner before the first request,
//! held a "Malloc Large" category beside the copies' `IOAccelerator` one:
//! 1 351 MiB on bge-m3, 876 on multilingual-e5-base, 787 on sat-3l-sm; on
//! sat-3l-sm, where `vmmap` was read, all but 6 MB of it were "Malloc Large
//! (empty)", blocks freed and kept dirty by the allocator, and on each model
//! it stayed at that size through every request. bge-m3's exceeded
//! multilingual-e5-base's by 498 MB, the amount its estimate fell short by,
//! since the runtime constant below was measured on multilingual-e5-base
//! with that model's staging inside it. The conversion then also wrote one
//! buffer per thread for a large tensor and grew the buffer it collected
//! them into, so it kept more than the copies; since the same day it writes
//! each parameter once into one buffer per tensor, which bounds what the
//! allocator can keep by the copies term, and the same reading after load
//! fell to 518 MiB on bge-m3 and 400 on multilingual-e5-base.
//!
//! The load sets MLX's two limits from these figures before the first array
//! exists ([`MlxLimits`]): `mlx_set_memory_limit` with the budget's
//! available amount (the machine's memory, lowered by the caller's
//! `memory_limit`), and `mlx_set_cache_limit` with the cache term.
//!
//! **The runtime constant**, measured on 2026-11-17 on the M2 Max with
//! 64 GB (machine `apple-m2-max-64gb`): the non-cache footprint of
//! multilingual-e5-base under the tight cache limit 0 (the configuration
//! `mlx-f16-cache0x`) less the other terms, rounded up to the next 256 MiB.
//! The other terms are 995 490 304 bytes (copies 554 906 112, tables
//! 289 556 480, activations 151 027 712). The footprint read 2 399 570 848
//! bytes in a first run, which left 1 404 080 544 (1.31 GiB), and
//! 2 405 485 664 in the run of record
//! (`bench/results/memory/multilingual-e5-base/20261117T200636Z-asirl-mlx-f16-cache0x.json`),
//! which left 1 409 995 360 (1.31 GiB): [`MLX_RUNTIME_BYTES`] is 1.5 GiB. A
//! rounding to 64 MiB (1.31 GiB) would have left the first run's 4x
//! candidate 7 MB under its reading, so the step is 256 MiB. `inference:`
//! the constant holds more than MLX's own state: the footprint is a peak
//! over the process's life, so it also counts what the load holds
//! transiently while it copies (the fp16 staging of the largest table, 384
//! MB on this model), and that part grows with the model's word table; the
//! memory records of the other MLX models (layer plan step 16) are where it
//! shows whether the constant carries. They showed that part to be the
//! staging of every copied parameter, kept by the allocator (above), and
//! not the largest table alone; the staging term now counts it per model.
//! The constant is kept as measured, before that term existed, so on
//! multilingual-e5-base the two overlap by that model's staging: an
//! overestimate, never an underestimate. Measuring the constant anew under
//! the staging term is a new measurement of `mlx-f16-cache0x` by the rule
//! above, which this change does not take.
//!
//! **The cache rule**, chosen by measurement on the same machine and day: the
//! cache limit is once the model's MLX activation term
//! ([`CacheRule::RULE`]), so that the footprint follows the model and not
//! the machine, and the multiple carries to the M3 Max without a constant of
//! that machine. The candidates were 1, 2 and 4 times the term and no cache
//! limit (the cache limit set to the memory limit), the memory limit set in
//! every one; the rule is the smallest multiple whose three-run screening
//! median lies inside the no-limit candidate's runs. The screening of record
//! (`bench/results/selection/multilingual-e5-base/20261117T200846Z-asirl.json`,
//! load average 2.69, every candidate passing C7):
//!
//! | Candidate | Cache limit | Runs (s) | Median (s) | Reading (memory record `20261117T200636Z`) |
//! |---|---|---|---|---|
//! | 1x (`mlx-f16`) | 151 027 712 | 4.217, 4.553, 4.508 | **4.508** | 2 647 379 136 (2.47 GiB) |
//! | 2x | 302 055 424 | 4.406, 4.624, 4.623 | 4.623 | 2 722 221 224 (2.54 GiB) |
//! | 4x | 604 110 848 | 4.467, 4.669, 4.659 | 4.659 | 3 025 259 712 (2.82 GiB) |
//! | none | the memory limit, 64 GiB | 4.391, 4.637, 4.629 | 4.629 | 44 179 526 024 (41.15 GiB) |
//! | 0x (the constant's) | 0 | 4.348, 4.575, 4.575 | 4.575 | 2 405 485 664 (2.24 GiB) |
//!
//! 1x lies inside the no-limit runs (4.391 to 4.637) and is the smallest
//! multiple, so it is the rule; it is also the lowest median of the
//! screening. A first screening the same day, outside the records, ordered
//! the medians the same way (1x 4.537, 2x 4.591, 4x 4.642) with the no-limit
//! candidate at 4.054, 4.363 and one pass of 12.681 s. The rule's reading
//! lies within the 12 GiB of the 16 GB tier and the 5 GiB of the 8 GB tier,
//! and its estimate, 2 757 130 752 bytes, lies 109 751 616 above it.
//!
//! # The llama.cpp path
//!
//! On the llama.cpp path (`crate::llama::embedder`, Qwen3-Embedding as an
//! embedder, layer plan step 11) the library maps the cached f16 GGUF and
//! the Metal backend wraps the mapping as buffers without a copy, so the
//! file is the path's file term, as the safetensors files are the own
//! path's. [`Need::estimate_llama`] holds:
//!
//! - **weights**: the GGUF's length, read before the file is hashed or
//!   built (`crate::cache::Cache::expected_len`);
//! - **copies 0**: the library copies no weight;
//! - **tables** as the own path;
//! - **activations**: the key-value cache of the context, `N · 2 · R · KV ·
//!   d` values at [`LLAMA_KV_BYTES`] (the context holds `R` cells, the
//!   rows of the largest batch, the same `R` as above), plus the compute
//!   buffers the library reserves for its worst-case graph;
//! - **the runtime** of llama.cpp, [`LLAMA_RUNTIME_BYTES`].
//!
//! The compute buffers follow from the graph the library builds and are
//! not derived here: they were read off the library's own report
//! (`sched_reserve: <device> compute buffer size`) on 2026-11-18 on the M2
//! Max for Qwen3-Embedding-0.6B at eight pairs of the context's cells `R`
//! and the physical batch `u` (`n_ubatch`), and are linear in `u`, in `R`
//! and in their product: the GPU's buffer is 45 214 bytes per batch row,
//! 2 bytes per row and cell (the attention mask in f16), 69 700 bytes per
//! cell and 132 MiB beside them; the CPU's 16 426 bytes per batch row, 2
//! bytes per row and cell (the mask's host copy), and under 2 MiB beside.
//! The bound the estimate takes is `u (C + 4 H) · 4 + u R · 4 + R · 18 H ·
//! 4 + 160 MiB` ([`LLAMA_CELL_COLUMNS`], [`LLAMA_COMPUTE_BYTES`]), with `C =
//! 4 H + 2 A d + 2 KV d + I` the columns of one batch row; it lies above
//! every reading (at `R` 32 768: 2 856 MiB estimated against 2 690 MiB
//! reported at `u` 2 048, 8 736 MiB against 8 337 MiB at `u` 32 768), which
//! `runtime/tests/llama_threads.rs` holds for the value the load takes.
//!
//! **Three checks**, each before what it guards (`crate::model`, `# The
//! llama.cpp path and the cache`): the estimate before the cache is
//! touched; the build term, on a miss, before the build starts (below);
//! and, once the context exists, the estimate with the buffers the library
//! reported in its log in place of the estimated ones
//! ([`Need::with_reported_buffers`]: the key-value, compute and output
//! buffers, each rounded up to the whole MiB it printed), which frees the
//! model and refuses where it does not fit.
//!
//! **The generative model over llama.cpp** (`crate::llama::decoder`,
//! Ministral 3, layer plan step 22) is estimated by
//! [`Need::estimate_llama_generate`] with the same terms over its own
//! context: the cached quantised GGUF's length as the file term; the
//! key-value cache of `context` cells (`crate::model::generate_context`,
//! one sequence); the compute bound at those cells and the physical batch
//! the decoder makes (`crate::llama::decoder::BATCH`), derived from the
//! library's report for the decoder (`# The generative terms against the
//! readings`): the batch's terms of the bound above with the graph's scores
//! over the vocabulary, `u V · 4`, in place of the embedder's cell term `R ·
//! 18 H · 4`; and the output buffer of the scores, one float32 row over the
//! vocabulary per row of a batch. The same three checks run.
//!
//! **A GGUF file a caller brings** (`crate::model`, `# A GGUF file a caller
//! brings`; companion plan `261116-1028-…`, step 27) takes the same terms,
//! over the dimensions its own header states
//! (`crate::gguf::read::ModelHeader`) and its length on disk as the file
//! term: [`Need::estimate_llama`] for an embedder, at the header's context
//! length, and [`Need::estimate_llama_generate`] for a generative file.
//! Nothing is built for it, so no build term applies; the first check runs
//! before libllama sees the file, and the third once the context exists.
//!
//! # The build
//!
//! A load that misses the cache builds the GGUF before llama.cpp loads it
//! (`crate::gguf::qwen3`): every tensor streamed from the mapped safetensors
//! through its cast into the cache's write buffer, on the CPU, no range of
//! the source wrapped as a GPU buffer. What the build holds beside what the
//! load holds already is the converter's copy of the vocabulary and the
//! merges for the GGUF's metadata, bounded as the runtime's own tables are
//! ([`TABLE_BYTES_PER_ENTRY`] per vocabulary entry), and the two buffers
//! it writes through ([`BUILD_BUFFER_BYTES`]). [`Need::estimate_build`]
//! holds those with the runtime's own tables, is checked before the build
//! starts, and refuses a build that does not fit; its file term is zero,
//! since the cast reads the source through the mapping and wraps none of
//! it. The memory run records the build's reading beside the load's
//! (`bench/harness/memory.py`, "The build reading").
//!
//! **The quantised GGUF** of Ministral 3 (`crate::gguf::mistral3`, layer
//! plan step 22) is built the same way, its rows widened and quantised in
//! tasks that hold at most `crate::gguf::quantise::buffer_bytes` at once
//! beside the write buffer; [`Need::estimate_quantise_build`] holds those
//! with the converter's vocabulary and the runtime's own tables.
//!
//! **The quantised MLX file** of a generative model (`crate::mlx::cache_build`,
//! companion plan `261116-1028-…`, step 25) is built tensor by tensor, and
//! the build holds one tensor's worth at a time ([`BuildTerms`], counted by
//! `crate::mlx::recipe::Recipe::build_terms`). [`Need::estimate_mlx_build`]
//! holds:
//!
//! - **weights**: the largest range wrapped at once as a GPU buffer, the
//!   pages of the largest nvfp4 tensor ([`crate::weights::mmap::WrappedRange`]),
//!   the build's file term under the ruled reading;
//! - **copies**: the larger of what one tensor holds in Metal buffers on its
//!   way through: an nvfp4 tensor's packed output in the kernel's buffers
//!   and once more on the host before it is written, or an mxfp8 or affine
//!   tensor's copy in an MLX array and `mlx_quantize`'s output beside it
//!   (`embed_tokens`, 248 320 × 4 096 on the 9B), MLX's buffer cache being
//!   cleared after each;
//! - **staging**: the largest tensor converted on the host into bf16;
//! - **tables** as the load's, the runtime's own tables of the vocabulary;
//! - **activations**: the cache's write buffer and the build's own small
//!   heap ([`BUILD_BUFFER_BYTES`]);
//! - **the runtime** of MLX, [`MLX_RUNTIME_BYTES`], since the build runs
//!   `mlx_quantize`.
//!
//! The reading it bounds is the peak footprint of the process that built
//! plus that file term (`runtime/tests/mlx_cache.rs`, the ignored test,
//! reports both against 12 GiB).
//!
//! # The generative MLX path
//!
//! A generative model over MLX (layer plan step 21, `crate::mlx::decoder`)
//! copies the cached quantised file's tensors into MLX arrays one at a time
//! and runs a prompt in chunks of [`PREFILL_CHUNK`] rows over a state sized
//! for `context` positions. [`Need::estimate_mlx_generate`] is checked
//! before the cache is touched, with the file's length the cache computes
//! from the recipe ([`crate::cache::Cache::expected_len`]); a miss then runs
//! the build term of `# The build` before it builds:
//!
//! - **weights**: 0, as on the encoder path: the file is read once into the
//!   copies and released;
//! - **copies**: the cached file's tensor bytes, every one copied as it lies;
//! - **staging**: the largest tensor, the one copy in flight;
//! - **tables** as the encoders', over the vocabulary;
//! - **activations**: the key-value cache of every full-attention layer at
//!   `context` positions in bfloat16, and one layer's once more for the
//!   concatenation that grows it; the recurrent state of every
//!   linear-attention layer in float32 and its convolution inputs in
//!   bfloat16; the working rows of one prompt chunk, [`ACTIVATION_BYTES`]
//!   per column over six residual widths, three intermediate widths and two
//!   of the widest projection; and two float32 blocks of the head's scores
//!   over [`HEAD_ROWS`] rows;
//! - **the runtime** of MLX, and the cache term by the rule of `# The MLX
//!   path` over those activations.
//!
//! # The generative terms against the readings
//!
//! Plan step 55 held every generative estimate to the ruled reading of a run
//! of the model's frozen request set, each configuration built first from
//! the published weights into an empty cache directory (`make mem
//! PART=generation`, 2026-11-25, M2 Max with 64 GB; the records under
//! `bench/results/memory/qwen3.5-9b/` and `ministral-3-14b/`, session
//! `20261125T143404Z` and `20261125T144143Z`). Every estimate lies above its
//! reading. The records carry the estimate of their commit; the llama.cpp
//! rows' compute bound has changed since (below), and the last column gives
//! the load's estimate under it:
//!
//! | Configuration | Reading | Estimate (record) | Build reading | Build and load estimate (record) | Estimate now |
//! |---|---|---|---|---|---|
//! | 9B, MLX `nvfp4mo_mxfp8` | 9.72 GiB (footprint alone) | 11.87 GiB | 9.43 GiB | 16.61 GiB | 11.87 GiB |
//! | 14B, llama.cpp `q8_0` | 16.36 GiB (2.99 footprint + 13.37 GGUF) | 23.95 GiB | 2.80 GiB | 24.31 GiB | 19.33 GiB |
//! | 14B, llama.cpp `q5_k_m` | 11.95 GiB (2.99 footprint + 8.96 GGUF) | 19.54 GiB | 2.76 GiB | 19.90 GiB | 14.91 GiB |
//!
//! On the MLX path the estimate stands 2.15 GiB above the reading. On the
//! llama.cpp path the records' estimate stood 7.59 GiB above in both
//! configurations, almost all of it in the compute bound, whose `R · 18 H`
//! cell term was fitted on the embedder and gave 5.63 GiB at the 14B's
//! 16 384 cells, so that on a machine of 16 GB the first check refused the
//! `q5_k_m` configuration (19.54 GiB against 16) although its reading lies
//! within the 12 GiB of that tier (issue `261125-1613-…`).
//!
//! **The decoder's compute bound** is derived from the library's report
//! (`sched_reserve`'s `compute buffer size`, summed over the GPU and the
//! CPU, each rounded up to the whole MiB, as the third check takes it),
//! read on 2026-11-26 on the M2 Max for the 14B's cached `q5_k_m` GGUF
//! through `crate::llama::decoder::DecoderLlama::load` at contexts of `R`
//! cells, the physical batch `u = min(R, 2048)`:
//!
//! | `R` | `u` | Reported compute | Bound `u (C + 4 H) 4 + u R 4 + u V 4 + 160 MiB` |
//! |---|---|---|---|
//! | 512 | 512 | 354 418 688 | 575 668 224 |
//! | 1 024 | 1 024 | 710 934 528 | 985 661 440 |
//! | 2 048 | 2 048 | 1 428 160 512 | 1 811 939 328 |
//! | 4 096 | 2 048 | 1 444 937 728 | 1 828 716 544 |
//! | 8 192 | 2 048 | 1 478 492 160 | 1 862 270 976 |
//! | 16 384 | 2 048 | 1 545 601 024 | 1 929 379 840 |
//! | 32 768 | 2 048 | 1 679 818 752 | 2 063 597 568 |
//!
//! The `q8_0` file reports the same 1 545 601 024 bytes at 16 384 cells. At
//! a batch of 2 048 rows the report grows by exactly 8 192 bytes per cell,
//! `u · 4`, the attention mask's two f16 copies the shared term already
//! holds, and by nothing per cell of the hidden width: the decoder's graph
//! keeps no `R · 18 H` term (`inference:` its context runs flash attention,
//! which the library's automatic choice enables on Metal, and reads the cache
//! in place). What does not grow with the cells, 1 411 383 296 bytes at that
//! batch, holds the graph's scores over the vocabulary, `u V · 4` (1 GiB at
//! 2 048 rows of 131 072), which the embedder, pooling its rows, never makes.
//! The bound [`Need::estimate_llama_generate`] takes is therefore the shared
//! batch terms with `u V · 4` in place of the embedder's cell term; it lies
//! 366 MiB above the report at the decoder's 16 384 cells and above it at
//! every context read. The output buffer stays as it was, a batch of float32
//! rows over the vocabulary, above the 1 MiB the library reports at creation
//! and the 256 MiB a scoring chunk of `crate::llama::decoder::SCORE_CHUNK`
//! rows grows it to. The embedder's bound is unchanged. With it the `q5_k_m`
//! load's estimate is 14.91 GiB, 2.97 GiB above its reading, and a load that
//! builds is admitted under 15.27 GiB with the build term, both within a
//! 16 GB machine's memory; `q8_0`'s is 19.33 GiB, 2.96 GiB above its
//! reading.
//!
//! # What the machine provides
//!
//! [`machine_memory`] reads `hw.memsize` through `sysctlbyname`, the
//! physical memory of the machine. The budgets of C8 stand in for machines of
//! 16 GB and 8 GB, and physical memory is the figure those tiers are named
//! by; the Metal device's recommended working set (51.8 GiB of 64 on the
//! reference machine) is the GPU's advice on how much of it to hold in
//! buffers and would need a host-module call the module does not have. The
//! caller lowers the amount with [`Budget::cap`], which is how the 16 GB and
//! 8 GB tiers are checked on the reference machine
//! (`runtime/tests/weights_models.rs`).

use std::ffi::{CStr, c_char, c_int, c_void};

use crate::config::{Architecture, DecoderConfig, EncoderConfig, Head, LayerType, ModelConfig};
use crate::error::Error;
use crate::mlx::decoder::{HEAD_ROWS, PREFILL_CHUNK};
use crate::model::Backend;
use crate::pipeline::{BATCH_SEQUENCES, BATCH_TOKENS};

/// The bytes of one activation value: every path starts in fp32.
pub const ACTIVATION_BYTES: u64 = 4;

/// The bytes of one copied product weight: the fp16 copy of
/// [`crate::model::encoder_bert::WeightCopy::F16`].
pub const COPY_BYTES: u64 = 2;

/// The bytes the runtime's tables take per vocabulary entry, a bound over
/// the three tokenizer families (module header, "The runtime's own
/// tables": 786 bytes measured for `WordPiece`, 768 and 784 for Unigram, 270
/// for byte-level BPE).
pub const TABLE_BYTES_PER_ENTRY: u64 = 1024;

/// The bytes the runtime takes beside its tables: the compiled routines,
/// the device's objects and the small heap, 9 to 16 MB measured (module
/// header).
pub const RUNTIME_BYTES: u64 = 32 << 20;

/// The bytes of one activation value on the MLX path: fp16 (module header,
/// `# The MLX path`).
pub const MLX_ACTIVATION_BYTES: u64 = 2;

/// The bytes of one token id of a batch.
pub const ID_BYTES: u64 = 4;

/// MLX's runtime state beside the path's terms (module header, `# The MLX
/// path`, "The runtime constant"): 1.5 GiB.
pub const MLX_RUNTIME_BYTES: u64 = 3 << 29;

/// The bytes of one key or value element of the llama.cpp context: f16,
/// the library's default `type_k` and `type_v`, which the path keeps.
pub const LLAMA_KV_BYTES: u64 = 2;

/// llama.cpp's runtime state beside the path's terms (module header, `# The
/// llama.cpp path`): 512 MiB, a starting figure the memory record of the
/// path (layer plan step 16) holds to its reading.
pub const LLAMA_RUNTIME_BYTES: u64 = 1 << 29;

/// The columns of the hidden width per context cell the compute buffers of
/// the llama.cpp context take beside the batch's terms, measured (module
/// header, `# The llama.cpp path`).
pub const LLAMA_CELL_COLUMNS: u64 = 18;

/// The part of the llama.cpp compute buffers that grows with neither the
/// context nor the batch, measured and rounded up (module header, `# The
/// llama.cpp path`): 160 MiB.
pub const LLAMA_COMPUTE_BYTES: u64 = 160 << 20;

/// The buffers the converter writes through while it builds the cached
/// file: the cache's 8 MiB write buffer and the cast's chunk of 65 536
/// values widened to f32 (module header, `# The build`).
pub const BUILD_BUFFER_BYTES: u64 = (8 << 20) + (1 << 16) * 4;

/// What the build of a quantised MLX file holds at once, in bytes, per kind
/// of tensor (module header, `# The build`): each the largest over the
/// recipe's tensors of that kind.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BuildTerms {
    /// The pages of the largest nvfp4 tensor, wrapped as a GPU buffer.
    pub wrapped: u64,
    /// The largest nvfp4 output: codes, scales and global scale.
    pub nvfp4_output: u64,
    /// The largest tensor `mlx_quantize` takes, copied into an MLX array.
    pub mlx_input: u64,
    /// The largest output of `mlx_quantize`.
    pub mlx_output: u64,
    /// The largest tensor converted into bf16 on the host.
    pub converted: u64,
    /// The model's vocabulary, for the runtime's tables.
    pub vocab: u64,
}

/// The limit of MLX's buffer cache a load over the MLX path applies (module
/// header, `# The MLX path`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheRule {
    /// The model's MLX activation term times the multiple; 0 keeps no
    /// buffer in the cache.
    Multiple(u64),
    /// No cache limit of its own: the cache limit is set to the memory
    /// limit, MLX's own default relation of the two.
    Unlimited,
}

impl CacheRule {
    /// The rule a load applies (module header, `# The MLX path`, "The cache
    /// rule"): once the model's MLX activation term.
    pub const RULE: CacheRule = CacheRule::Multiple(1);

    /// The environment variable that replaces [`CacheRule::RULE`] for one
    /// load, read in `crate::model::Model::load`: a multiple, or the word
    /// [`CacheRule::UNLIMITED_WORD`]. It exists for the measurement the rule
    /// is chosen by (the harness's candidates `mlx-f16-cache<k>x` and
    /// `mlx-f16-nocache`); a caller leaves it unset.
    pub const VARIABLE: &str = "ASIRL_MLX_CACHE_MULTIPLE";

    /// The word that selects [`CacheRule::Unlimited`].
    pub const UNLIMITED_WORD: &str = "none";

    /// The rule `word` names: a multiple in decimal digits, or
    /// [`CacheRule::UNLIMITED_WORD`].
    pub fn parse(word: &str) -> Result<CacheRule, Error> {
        if word == Self::UNLIMITED_WORD {
            return Ok(CacheRule::Unlimited);
        }
        if !word.is_empty()
            && word.bytes().all(|byte| byte.is_ascii_digit())
            && let Ok(multiple) = word.parse::<u64>()
        {
            return Ok(CacheRule::Multiple(multiple));
        }
        Err(Error::argument(format!(
            "{} is \"{word}\"; it takes a multiple of the model's activation term in decimal digits or the word {}, and unset applies the rule",
            Self::VARIABLE,
            Self::UNLIMITED_WORD
        )))
    }

    /// The rule's name in a record: `<k>x` or `none`.
    #[must_use]
    pub fn name(self) -> String {
        match self {
            CacheRule::Multiple(multiple) => format!("{multiple}x"),
            CacheRule::Unlimited => Self::UNLIMITED_WORD.to_string(),
        }
    }
}

/// The two limits a load over the MLX path sets before its first array
/// (module header, `# The MLX path`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlxLimits {
    /// `mlx_set_memory_limit`: the budget's available amount.
    pub memory: u64,
    /// `mlx_set_cache_limit`: the cache term, or the memory limit under
    /// [`CacheRule::Unlimited`].
    pub cache: u64,
    /// The rule the cache limit follows.
    pub rule: CacheRule,
}

/// The sysctl name of the machine's physical memory.
const MEMSIZE: &CStr = c"hw.memsize";

unsafe extern "C" {
    fn sysctlbyname(
        name: *const c_char,
        old: *mut c_void,
        old_len: *mut usize,
        new: *mut c_void,
        new_len: usize,
    ) -> c_int;
}

/// The physical memory of the machine in bytes, from `hw.memsize`.
pub fn machine_memory() -> Result<u64, Error> {
    let mut value: u64 = 0;
    let mut length = size_of::<u64>();
    // SAFETY: a read of one 64-bit sysctl into a value of that size; the
    // name is NUL-terminated and nothing is written.
    let status = unsafe {
        sysctlbyname(MEMSIZE.as_ptr(), (&raw mut value).cast::<c_void>(), &raw mut length, std::ptr::null_mut(), 0)
    };
    if status != 0 {
        return Err(Error::io(format!("sysctlbyname(hw.memsize) failed: {}", std::io::Error::last_os_error())));
    }
    if length != size_of::<u64>() || value == 0 {
        return Err(Error::io(format!("sysctlbyname(hw.memsize) returned {length} bytes with the value {value}")));
    }
    Ok(value)
}

/// What a model will take: its weight files in full, the weight copies of
/// its path, the runtime's tables, and the activations of the largest batch
/// at the configured maximum length (module header).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Need {
    /// The backend the terms are those of (module header, `# The MLX path`).
    pub backend: Backend,
    /// The bytes of every weight file the model maps and wraps; 0 on the
    /// MLX path, which wraps none.
    pub weights: u64,
    /// The bytes of the fp16 copies of the product weights, counted as if
    /// every product weight were copied; on the MLX path every
    /// floating-point parameter it copies, the label head's among them.
    pub copies: u64,
    /// The bytes of the host staging the copies pass through, which the
    /// allocator keeps (module header, `# The MLX path`): the copies term on
    /// the MLX path, 0 on the other paths.
    pub staging: u64,
    /// The bytes of the runtime's tables and objects beside the buffers.
    pub tables: u64,
    /// The bytes the path allocates for the largest batch: up to
    /// `batch_tokens` rows in up to `sequences` sequences, the longest of
    /// `max_length` tokens.
    pub activations: u64,
    /// The bytes of the backend's own runtime state: [`MLX_RUNTIME_BYTES`]
    /// on the MLX path, 0 on the own path, whose runtime is in `tables`.
    pub runtime: u64,
    /// The bytes of the backend's buffer cache: the MLX path's cache term,
    /// 0 on the own path.
    pub cache: u64,
    /// The maximum length the activations were estimated for, in tokens.
    pub max_length: usize,
    /// The sequences of the batch the activations were estimated for.
    pub sequences: usize,
    /// The rows of the batch the activations were estimated for: `R` of
    /// the module header.
    pub batch_tokens: usize,
}

impl Need {
    /// The estimate of the own path for `config` with `weights` bytes of
    /// files at `max_length` tokens, by the formula of the module header. A
    /// family the own path has no model code for is refused as
    /// `Backend::serves` refuses it.
    pub fn estimate(config: &ModelConfig, weights: u64, max_length: usize) -> Result<Need, Error> {
        let rows = BATCH_TOKENS.max(max_length) as u64;
        let (copies, activations, sequences, batch_tokens, vocab) = match &config.architecture {
            Architecture::Bert(encoder) | Architecture::XlmRoberta(encoder) => (
                encoder_copies(encoder, 2),
                rows * (encoder_columns(encoder, 1) + 1) * ACTIVATION_BYTES,
                BATCH_SEQUENCES,
                rows as usize,
                encoder.vocab_size,
            ),
            Architecture::Gte(gte) => (
                encoder_copies(&gte.encoder, 3),
                rows * (encoder_columns(&gte.encoder, 2) + 1) * ACTIVATION_BYTES,
                BATCH_SEQUENCES,
                rows as usize,
                gte.encoder.vocab_size,
            ),
            Architecture::Qwen3(_) | Architecture::Mistral3(_) | Architecture::Qwen3_5(_) | Architecture::Gguf(_) => {
                return Err(Error::unsupported(format!(
                    "the budget has no own-path terms for model_type {}; the own path serves the encoders",
                    config.model_type
                )));
            }
        };
        let tables = vocab as u64 * TABLE_BYTES_PER_ENTRY + RUNTIME_BYTES;
        Ok(Need {
            backend: Backend::Own,
            weights,
            copies,
            staging: 0,
            tables,
            activations,
            runtime: 0,
            cache: 0,
            max_length,
            sequences,
            batch_tokens,
        })
    }

    /// The estimate of the MLX path for `config` at `max_length` tokens with
    /// the cache under `rule`, where `available` bytes are what the budget
    /// provides (module header, `# The MLX path`), and the two limits the
    /// load sets from it. A family the MLX path has no model code for is
    /// refused as `Backend::serves` refuses it.
    pub fn estimate_mlx(
        config: &ModelConfig,
        max_length: usize,
        rule: CacheRule,
        available: u64,
    ) -> Result<(Need, MlxLimits), Error> {
        let (Architecture::Bert(encoder) | Architecture::XlmRoberta(encoder)) = &config.architecture else {
            return Err(Error::unsupported(format!(
                "the budget has no MLX terms for model_type {}; the MLX path serves the BERT-family embedders",
                config.model_type
            )));
        };
        let rows = BATCH_TOKENS.max(max_length) as u64;
        let activations = mlx_encoder_activations(encoder, rows);
        let copies = (mlx_encoder_parameters(encoder) + mlx_head_parameters(&config.head, encoder)) * COPY_BYTES;
        let mut need = Need {
            backend: Backend::Mlx,
            weights: 0,
            copies,
            staging: copies,
            tables: encoder.vocab_size as u64 * TABLE_BYTES_PER_ENTRY + RUNTIME_BYTES,
            activations,
            runtime: MLX_RUNTIME_BYTES,
            cache: 0,
            max_length,
            sequences: BATCH_SEQUENCES,
            batch_tokens: rows as usize,
        };
        let cache = match rule {
            CacheRule::Multiple(multiple) => multiple.saturating_mul(activations),
            CacheRule::Unlimited => available.saturating_sub(need.total()),
        };
        need.cache = cache;
        let limits = MlxLimits {
            memory: available,
            cache: match rule {
                CacheRule::Multiple(_) => cache,
                CacheRule::Unlimited => available,
            },
            rule,
        };
        Ok((need, limits))
    }

    /// The estimate of a generative model over MLX (module header, `# The
    /// generative MLX path`): `file_bytes` the cached file's length,
    /// `largest_tensor` its largest tensor, `context` the positions the
    /// state is sized for; with MLX's two limits as [`Need::estimate_mlx`]
    /// gives them.
    pub fn estimate_mlx_generate(
        config: &ModelConfig,
        file_bytes: u64,
        largest_tensor: u64,
        context: usize,
        rule: CacheRule,
        available: u64,
    ) -> Result<(Need, MlxLimits), Error> {
        let rows = context as u64;
        let (decoder, full_layers, recurrent, widest) = match &config.architecture {
            Architecture::Qwen3_5(qwen) => {
                let full = qwen.layer_types.iter().filter(|kind| **kind == LayerType::FullAttention).count();
                let linear = qwen.layer_types.len() - full;
                let key_width = (qwen.linear_num_key_heads * qwen.linear_key_head_dim) as u64;
                let value_heads = qwen.linear_num_value_heads as u64;
                let value_width = value_heads * qwen.linear_value_head_dim as u64;
                let conv_width = 2 * key_width + value_width;
                let state = value_heads
                    * qwen.linear_value_head_dim as u64
                    * qwen.linear_key_head_dim as u64
                    * ACTIVATION_BYTES
                    + qwen.linear_conv_kernel_dim.saturating_sub(1) as u64 * conv_width * MLX_ACTIVATION_BYTES;
                let query = 2 * (qwen.decoder.num_attention_heads * qwen.decoder.head_dim) as u64;
                (&qwen.decoder, full as u64, linear as u64 * state, conv_width.max(query))
            }
            Architecture::Mistral3(mistral) => {
                let decoder = &mistral.decoder;
                (decoder, decoder.num_hidden_layers as u64, 0, (decoder.num_attention_heads * decoder.head_dim) as u64)
            }
            _ => {
                return Err(Error::unsupported(format!(
                    "the budget has no generative MLX terms for model_type {}; the MLX path generates with qwen3_5 and mistral3",
                    config.model_type
                )));
            }
        };
        let layer_kv = 2 * rows * (decoder.num_key_value_heads * decoder.head_dim) as u64 * MLX_ACTIVATION_BYTES;
        let chunk = PREFILL_CHUNK.min(context) as u64;
        let working = chunk
            * ACTIVATION_BYTES
            * (6 * decoder.hidden_size as u64 + 3 * decoder.intermediate_size as u64 + 2 * widest);
        let head = 2 * HEAD_ROWS as u64 * decoder.vocab_size as u64 * ACTIVATION_BYTES;
        let activations = (full_layers + 1) * layer_kv + recurrent + working + head;
        let mut need = Need {
            backend: Backend::Mlx,
            weights: 0,
            copies: file_bytes,
            staging: largest_tensor,
            tables: decoder.vocab_size as u64 * TABLE_BYTES_PER_ENTRY + RUNTIME_BYTES,
            activations,
            runtime: MLX_RUNTIME_BYTES,
            cache: 0,
            max_length: context,
            sequences: 1,
            batch_tokens: chunk as usize,
        };
        let cache = match rule {
            CacheRule::Multiple(multiple) => multiple.saturating_mul(activations),
            CacheRule::Unlimited => available.saturating_sub(need.total()),
        };
        need.cache = cache;
        let limits = MlxLimits {
            memory: available,
            cache: match rule {
                CacheRule::Multiple(_) => cache,
                CacheRule::Unlimited => available,
            },
            rule,
        };
        Ok((need, limits))
    }

    /// The estimate of the llama.cpp path for the Qwen3 embedder of
    /// `config`, its cached GGUF `gguf_bytes` long, at `max_length` tokens
    /// with a physical batch of `ubatch` rows (module header, `# The
    /// llama.cpp path`), before the context exists. A family the path has no
    /// model code for is refused as `Backend::serves` refuses it.
    pub fn estimate_llama(
        config: &ModelConfig,
        gguf_bytes: u64,
        max_length: usize,
        ubatch: u64,
    ) -> Result<Need, Error> {
        let decoder = match &config.architecture {
            Architecture::Qwen3(qwen) => &qwen.decoder,
            Architecture::Gguf(header) if !header.is_generative() => &header.decoder,
            _ => {
                return Err(Error::unsupported(format!(
                    "the budget has no llama.cpp embedder terms for model_type {}; the llama.cpp path embeds with the qwen3 embedder and a caller's GGUF embedder",
                    config.model_type
                )));
            }
        };
        let rows = BATCH_TOKENS.max(max_length) as u64;
        Ok(Need {
            backend: Backend::LlamaCpp,
            weights: gguf_bytes,
            copies: 0,
            staging: 0,
            tables: decoder.vocab_size as u64 * TABLE_BYTES_PER_ENTRY + RUNTIME_BYTES,
            activations: llama_kv_bytes(decoder, rows) + llama_compute_bytes(decoder, rows, ubatch.min(rows)),
            runtime: LLAMA_RUNTIME_BYTES,
            cache: 0,
            max_length,
            sequences: BATCH_SEQUENCES,
            batch_tokens: rows as usize,
        })
    }

    /// The same estimate with the buffers the library reported once the
    /// context exists in place of the estimated ones: the key-value cache,
    /// the compute buffers and the output buffer, in bytes (module header,
    /// `# The llama.cpp path`).
    #[must_use]
    pub fn with_reported_buffers(self, kv: u64, compute: u64, output: u64) -> Need {
        Need { activations: kv + compute + output, ..self }
    }

    /// The build term of the cached f16 GGUF of the Qwen3 embedder of
    /// `config` (module header, `# The build`): what the converter holds
    /// beside the load's own tables while it writes.
    pub fn estimate_build(config: &ModelConfig) -> Result<Need, Error> {
        let Architecture::Qwen3(qwen) = &config.architecture else {
            return Err(Error::unsupported(format!(
                "the budget has no build term for model_type {}; the cached GGUF is written for qwen3",
                config.model_type
            )));
        };
        let vocab = qwen.decoder.vocab_size as u64;
        Ok(Need {
            backend: Backend::LlamaCpp,
            weights: 0,
            copies: 0,
            staging: 0,
            tables: 2 * vocab * TABLE_BYTES_PER_ENTRY + RUNTIME_BYTES,
            activations: BUILD_BUFFER_BYTES,
            runtime: 0,
            cache: 0,
            max_length: 0,
            sequences: 0,
            batch_tokens: 0,
        })
    }

    /// The estimate of the llama.cpp path for the Ministral 3 decoder of
    /// `config`, its cached quantised GGUF `gguf_bytes` long, in a context
    /// of `context` cells with a physical batch of `ubatch` rows (module
    /// header, `# The llama.cpp path`), before the context exists.
    pub fn estimate_llama_generate(
        config: &ModelConfig,
        gguf_bytes: u64,
        context: usize,
        ubatch: u64,
    ) -> Result<Need, Error> {
        let decoder = match &config.architecture {
            Architecture::Mistral3(mistral) => &mistral.decoder,
            Architecture::Gguf(header) if header.is_generative() => &header.decoder,
            _ => {
                return Err(Error::unsupported(format!(
                    "the budget has no generative llama.cpp terms for model_type {}; the llama.cpp path generates with mistral3 and a caller's generative GGUF",
                    config.model_type
                )));
            }
        };
        let rows = context as u64;
        let ubatch = ubatch.min(rows);
        let output = ubatch * decoder.vocab_size as u64 * ACTIVATION_BYTES;
        Ok(Need {
            backend: Backend::LlamaCpp,
            weights: gguf_bytes,
            copies: 0,
            staging: 0,
            tables: decoder.vocab_size as u64 * TABLE_BYTES_PER_ENTRY + RUNTIME_BYTES,
            activations: llama_kv_bytes(decoder, rows) + llama_generate_compute_bytes(decoder, rows, ubatch) + output,
            runtime: LLAMA_RUNTIME_BYTES,
            cache: 0,
            max_length: context,
            sequences: 1,
            batch_tokens: context,
        })
    }

    /// The build term of the quantised GGUF of the Ministral 3 decoder of
    /// `config` (module header, `# The build`): the converter's vocabulary
    /// beside the runtime's own tables, the write buffer and the
    /// quantiser's tasks, `quantise_bytes` of them at once.
    pub fn estimate_quantise_build(config: &ModelConfig, quantise_bytes: u64) -> Result<Need, Error> {
        let Architecture::Mistral3(mistral) = &config.architecture else {
            return Err(Error::unsupported(format!(
                "the budget has no quantised GGUF build term for model_type {}; it is written for mistral3",
                config.model_type
            )));
        };
        let vocab = mistral.decoder.vocab_size as u64;
        Ok(Need {
            backend: Backend::LlamaCpp,
            weights: 0,
            copies: 0,
            staging: 0,
            tables: 2 * vocab * TABLE_BYTES_PER_ENTRY + RUNTIME_BYTES,
            activations: BUILD_BUFFER_BYTES + quantise_bytes,
            runtime: 0,
            cache: 0,
            max_length: 0,
            sequences: 0,
            batch_tokens: 0,
        })
    }

    /// The build term of the quantised MLX file of a generative model
    /// (module header, `# The build`): what the build holds at once while it
    /// writes, from the recipe's [`BuildTerms`].
    #[must_use]
    pub fn estimate_mlx_build(terms: &BuildTerms) -> Need {
        Need {
            backend: Backend::Mlx,
            weights: terms.wrapped,
            copies: (2 * terms.nvfp4_output).max(terms.mlx_input + terms.mlx_output),
            staging: terms.converted,
            tables: terms.vocab * TABLE_BYTES_PER_ENTRY + RUNTIME_BYTES,
            activations: BUILD_BUFFER_BYTES,
            runtime: MLX_RUNTIME_BYTES,
            cache: 0,
            max_length: 0,
            sequences: 0,
            batch_tokens: 0,
        }
    }

    /// Every term together.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.weights + self.copies + self.staging + self.tables + self.activations + self.runtime + self.cache
    }
}

/// The key-value cache of the llama.cpp context: every layer's keys and
/// values over `rows` cells at [`LLAMA_KV_BYTES`] (module header, `# The
/// llama.cpp path`).
fn llama_kv_bytes(decoder: &DecoderConfig, rows: u64) -> u64 {
    decoder.num_hidden_layers as u64
        * 2
        * rows
        * decoder.num_key_value_heads as u64
        * decoder.head_dim as u64
        * LLAMA_KV_BYTES
}

/// The compute buffers of the llama.cpp embedder's context for a context of
/// `rows` cells and a physical batch of `ubatch` rows, the GPU's and the
/// CPU's together (module header, `# The llama.cpp path`):
/// `u (C + 4 H) 4 + u R 4 + R · 18 H · 4 + LLAMA_COMPUTE_BYTES`.
fn llama_compute_bytes(decoder: &DecoderConfig, rows: u64, ubatch: u64) -> u64 {
    llama_batch_compute_bytes(decoder, rows, ubatch)
        + rows * LLAMA_CELL_COLUMNS * decoder.hidden_size as u64 * ACTIVATION_BYTES
}

/// The compute buffers of the llama.cpp decoder's context for a context of
/// `rows` cells and a physical batch of `ubatch` rows (module header, `# The
/// generative terms against the readings`): the batch's terms of the
/// embedder's bound and the graph's scores over the vocabulary, one float32
/// row per batch row, in place of the embedder's cell term,
/// `u (C + 4 H) 4 + u R 4 + u V 4 + LLAMA_COMPUTE_BYTES`.
fn llama_generate_compute_bytes(decoder: &DecoderConfig, rows: u64, ubatch: u64) -> u64 {
    llama_batch_compute_bytes(decoder, rows, ubatch) + ubatch * decoder.vocab_size as u64 * ACTIVATION_BYTES
}

/// The part of the llama.cpp compute bound both paths share: the batch rows'
/// columns, the attention mask over the batch's rows and the context's
/// cells, and the constant, `u (C + 4 H) 4 + u R 4 + LLAMA_COMPUTE_BYTES`.
fn llama_batch_compute_bytes(decoder: &DecoderConfig, rows: u64, ubatch: u64) -> u64 {
    let hidden = decoder.hidden_size as u64;
    ubatch * (llama_batch_columns(decoder) + 4 * hidden) * ACTIVATION_BYTES
        + ubatch * rows * 2 * LLAMA_KV_BYTES
        + LLAMA_COMPUTE_BYTES
}

/// The floating-point parameters the MLX path copies for an encoder of the
/// BERT family: the word, position and type tables with the embedding norm,
/// and per layer the fused projection, the output, the two feed-forward
/// products with their biases and the two norms (`(V + P + types) H + 2 H +
/// N (4 H² + 2 H I + 9 H + I)`, module header).
fn mlx_encoder_parameters(encoder: &EncoderConfig) -> u64 {
    let (hidden, intermediate, layers) =
        (encoder.hidden_size as u64, encoder.intermediate_size as u64, encoder.num_hidden_layers as u64);
    let tables = (encoder.vocab_size as u64 + encoder.max_position_embeddings as u64 + encoder.type_vocab_size as u64)
        * hidden
        + 2 * hidden;
    tables + layers * (4 * hidden * hidden + 2 * hidden * intermediate + 9 * hidden + intermediate)
}

/// The floating-point parameters of the label head the MLX path copies
/// beside the encoder's (`crate::mlx::encoder_bert_mlx`, `# The heads`): the
/// token head's `classifier`, `L (H + 1)`, or the pair head's
/// `classifier.dense` and `classifier.out_proj`, `H² + H + L (H + 1)`, with
/// `L` the labels of `id2label`; none for an embedder.
fn mlx_head_parameters(head: &Head, encoder: &EncoderConfig) -> u64 {
    let hidden = encoder.hidden_size as u64;
    match head {
        Head::None => 0,
        Head::TokenLabels(names) => names.len() as u64 * (hidden + 1),
        Head::SequenceLabels(names) => hidden * hidden + hidden + names.len() as u64 * (hidden + 1),
    }
}

/// The MLX path's activation term for a batch of `rows` rows: `R (8 H +
/// I)` fp16 values and one id per row (module header).
fn mlx_encoder_activations(encoder: &EncoderConfig, rows: u64) -> u64 {
    rows * (encoder_columns(encoder, 1) * MLX_ACTIVATION_BYTES + ID_BYTES)
}

/// `N (4 H² + ffn · H I)` product weights at [`COPY_BYTES`]: the four
/// attention projections and the feed-forward products, `ffn` of them (two
/// on the BERT paths, three on the GTE path with its gate).
fn encoder_copies(encoder: &EncoderConfig, ffn: u64) -> u64 {
    let (hidden, intermediate, layers) =
        (encoder.hidden_size as u64, encoder.intermediate_size as u64, encoder.num_hidden_layers as u64);
    layers * (4 * hidden * hidden + ffn * hidden * intermediate) * COPY_BYTES
}

/// The columns of one workspace row of an encoder path: `8 H + ffn · I`
/// (`crate::model::ModelPath::columns`: four rows of the width, `3 H` of
/// projections, `H` of attention output, `ffn · I` of feed-forward rows).
fn encoder_columns(encoder: &EncoderConfig, ffn: u64) -> u64 {
    8 * encoder.hidden_size as u64 + ffn * encoder.intermediate_size as u64
}

/// The width of a token's query, key and value projections.
fn attention_width(decoder: &DecoderConfig) -> u64 {
    let (heads, kv_heads, head_dim) =
        (decoder.num_attention_heads as u64, decoder.num_key_value_heads as u64, decoder.head_dim as u64);
    heads * head_dim + 2 * kv_heads * head_dim
}

/// The columns of one batch row of the llama.cpp compute bound: `4 H +
/// 2 A d + 2 KV d + I` (module header, `# The llama.cpp path`: four rows of
/// the width, the projections, the attention output of `A d`, the gated
/// feed-forward rows).
fn llama_batch_columns(decoder: &DecoderConfig) -> u64 {
    let (heads, head_dim) = (decoder.num_attention_heads as u64, decoder.head_dim as u64);
    4 * decoder.hidden_size as u64 + attention_width(decoder) + heads * head_dim + decoder.intermediate_size as u64
}

/// What the machine provides, lowered by the caller where it says so.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    machine: u64,
    cap: Option<u64>,
}

impl Budget {
    /// The machine's physical memory with no cap.
    pub fn of_machine() -> Result<Budget, Error> {
        Ok(Budget { machine: machine_memory()?, cap: None })
    }

    /// A budget over a stated machine amount, for a check that does not
    /// read the machine.
    #[must_use]
    pub fn over(machine: u64) -> Budget {
        Budget { machine, cap: None }
    }

    /// The same budget lowered to `bytes` where that is less than the
    /// machine provides; a cap above the machine changes nothing.
    #[must_use]
    pub fn cap(self, bytes: u64) -> Budget {
        Budget { machine: self.machine, cap: Some(bytes.min(self.machine)) }
    }

    /// The machine's amount.
    #[must_use]
    pub fn machine(&self) -> u64 {
        self.machine
    }

    /// The amount a model may take: the cap where set, else the machine's.
    #[must_use]
    pub fn available(&self) -> u64 {
        self.cap.unwrap_or(self.machine)
    }

    /// Admits a model whose need fits the available amount; refuses the
    /// rest with [`Code::Memory`](crate::error::Code::Memory), stating need
    /// and available amount.
    pub fn admit(&self, need: &Need) -> Result<(), Error> {
        let available = self.available();
        if need.total() <= available {
            return Ok(());
        }
        let provided = match self.cap {
            Some(cap) if cap < self.machine => {
                format!(
                    "{} ({} on the machine, limited by the caller to {})",
                    gib(available),
                    gib(self.machine),
                    gib(cap)
                )
            }
            _ => format!("{} on the machine", gib(available)),
        };
        // The MLX path's two further terms are named where it has them.
        let backend_terms = match need.backend {
            Backend::Mlx => {
                format!(
                    ", {} of the copies' host staging, {} of MLX's runtime state and {} of its buffer cache",
                    gib(need.staging),
                    gib(need.runtime),
                    gib(need.cache)
                )
            }
            Backend::LlamaCpp => format!(", {} of llama.cpp's runtime state", gib(need.runtime)),
            Backend::Own => String::new(),
        };
        Err(Error::memory(format!(
            "the model needs {} on the {} path ({} of weight files, {} of weight copies, {} of tables and {} of activations for a batch of up to {} tokens in up to {} sequence{}, the longest of {} tokens{backend_terms}) and {provided} is available",
            gib(need.total()),
            need.backend.name(),
            gib(need.weights),
            gib(need.copies),
            gib(need.tables),
            gib(need.activations),
            need.batch_tokens,
            need.sequences,
            if need.sequences == 1 { "" } else { "s" },
            need.max_length
        )))
    }
}

/// A byte count in GiB with two decimals, for a message.
#[must_use]
pub fn gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / f64::from(1u32 << 30))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Code;
    use crate::json::Value;

    const GIB: u64 = 1 << 30;

    fn config(text: &str) -> ModelConfig {
        ModelConfig::from_value(&Value::parse(text.as_bytes()).expect("json")).expect("a known architecture")
    }

    const BERT: &str = r#"{"architectures": ["BertModel"], "model_type": "bert", "hidden_size": 384,
        "num_hidden_layers": 6, "num_attention_heads": 12, "intermediate_size": 1536, "vocab_size": 30522,
        "max_position_embeddings": 512, "type_vocab_size": 2, "layer_norm_eps": 1e-12, "hidden_act": "gelu",
        "pad_token_id": 0}"#;

    const GTE: &str = r#"{"architectures": ["GteModel"], "model_type": "gte", "hidden_size": 768,
        "num_hidden_layers": 12, "num_attention_heads": 12, "intermediate_size": 3072, "vocab_size": 250048,
        "max_position_embeddings": 8192, "type_vocab_size": 1, "layer_norm_eps": 1e-12, "hidden_act": "gelu",
        "pad_token_id": 1, "position_embedding_type": "rope", "rope_theta": 160000, "rope_scaling": null,
        "pack_qkv": true, "layer_norm_type": "layer_norm", "unpad_inputs": "true"}"#;

    const QWEN3: &str = r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 1024,
        "num_hidden_layers": 28, "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
        "intermediate_size": 3072, "vocab_size": 151669, "max_position_embeddings": 32768,
        "rms_norm_eps": 1e-06, "rope_theta": 1000000, "rope_scaling": null, "hidden_act": "silu",
        "attention_bias": false, "tie_word_embeddings": true, "use_sliding_window": false}"#;

    const MISTRAL: &str = r#"{"architectures": ["Mistral3ForConditionalGeneration"], "model_type": "mistral3",
        "text_config": {"hidden_size": 5120, "num_hidden_layers": 40, "num_attention_heads": 32,
        "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 16384, "vocab_size": 131072,
        "max_position_embeddings": 262144, "rms_norm_eps": 1e-05, "hidden_act": "silu",
        "rope_parameters": {"rope_type": "default", "rope_theta": 1000000000.0}}}"#;

    #[test]
    fn the_machine_reports_its_memory() {
        let memory = machine_memory().unwrap_or_else(|error| panic!("{error}"));
        assert!(memory >= 4 * GIB, "{memory} bytes");
        assert!(memory.is_multiple_of(GIB), "{memory} bytes");
        assert_eq!(Budget::of_machine().expect("a budget").available(), memory);
    }

    #[test]
    fn the_estimate_follows_the_formula_of_the_header() {
        assert_eq!(BATCH_TOKENS, 8192, "the figures below are written for this bound");
        // BERT: the four attention and two feed-forward products copied; a
        // batch of 512-token sequences fills the token bound, 8 192 rows
        // with one word of ids each.
        let need = Need::estimate(&config(BERT), 1000, 512).expect("an encoder");
        assert_eq!(need.weights, 1000);
        assert_eq!(need.copies, 6 * (4 * 384 * 384 + 2 * 384 * 1536) * 2);
        assert_eq!(need.tables, 30522 * 1024 + (32 << 20));
        assert_eq!(need.activations, 8192 * (8 * 384 + 1536 + 1) * 4);
        assert_eq!(need.total(), 1000 + need.copies + need.tables + need.activations);
        assert_eq!((need.max_length, need.sequences, need.batch_tokens), (512, 16, 8192));

        // GTE: three feed-forward products, two intermediate rows per token;
        // 8 192 positions fill the bound exactly.
        let need = Need::estimate(&config(GTE), 0, 8192).expect("an encoder");
        assert_eq!(need.copies, 12 * (4 * 768 * 768 + 3 * 768 * 3072) * 2);
        assert_eq!(need.activations, 8192 * (8 * 768 + 2 * 3072 + 1) * 4);

        // The decoders: the own path has no model code for them.
        for text in [QWEN3, MISTRAL] {
            let error = Need::estimate(&config(text), 0, 32_768).unwrap_err();
            assert_eq!(error.code(), Code::Unsupported);
            assert!(error.reason().contains("the own path serves the encoders"), "{error}");
        }
    }

    /// multilingual-e5-base's `config.json` in the fields the estimate reads
    /// (`models/multilingual-e5-base/config.json`, read on 2026-11-14).
    const E5: &str = r#"{"architectures": ["XLMRobertaModel"], "model_type": "xlm-roberta", "hidden_size": 768,
        "num_hidden_layers": 12, "num_attention_heads": 12, "intermediate_size": 3072, "vocab_size": 250002,
        "max_position_embeddings": 514, "type_vocab_size": 1, "layer_norm_eps": 1e-05, "hidden_act": "gelu",
        "pad_token_id": 1}"#;

    #[test]
    fn the_mlx_estimate_counts_every_parameter_and_its_own_terms_pinned_to_the_harness_for_e5() {
        let e5 = config(E5);
        let (need, limits) = Need::estimate_mlx(&e5, 514, CacheRule::Multiple(2), 64 * GIB).expect("an encoder");
        assert_eq!(need.backend, Backend::Mlx);
        assert_eq!(need.weights, 0, "the MLX path wraps no file");
        // Every floating-point parameter the path copies (experiment report,
        // finding 5: `135a9a7` counted 554 906 112 bytes at load).
        assert_eq!(need.copies, 554_906_112);
        // Their host staging, as many bytes again (module header, the
        // staging term).
        assert_eq!(need.staging, need.copies);
        assert_eq!(need.tables, 250_002 * 1024 + (32 << 20));
        // 8 192 rows of 8 H + I fp16 values and one id each.
        assert_eq!(need.activations, 8192 * ((8 * 768 + 3072) * 2 + 4));
        assert_eq!(need.activations, 151_027_712);
        assert_eq!(need.runtime, MLX_RUNTIME_BYTES);
        assert_eq!(need.cache, 2 * need.activations);
        assert_eq!(
            need.total(),
            need.copies + need.staging + need.tables + need.activations + need.runtime + need.cache,
            "the seven terms"
        );
        assert_eq!(limits, MlxLimits { memory: 64 * GIB, cache: need.cache, rule: CacheRule::Multiple(2) });

        let (tight, limits) = Need::estimate_mlx(&e5, 514, CacheRule::Multiple(0), 64 * GIB).expect("an encoder");
        assert_eq!((tight.cache, limits.cache), (0, 0));

        // No cache limit: the cache takes what the memory limit leaves, and
        // MLX's cache limit is the memory limit.
        let (open, limits) = Need::estimate_mlx(&e5, 514, CacheRule::Unlimited, 12 * GIB).expect("an encoder");
        assert_eq!(open.total(), 12 * GIB);
        assert_eq!(limits, MlxLimits { memory: 12 * GIB, cache: 12 * GIB, rule: CacheRule::Unlimited });

        let error = Need::estimate_mlx(&config(GTE), 8192, CacheRule::RULE, 64 * GIB).unwrap_err();
        assert_eq!(error.code(), Code::Unsupported);

        // The own path's estimate carries its four terms and no other.
        let own = Need::estimate(&e5, 1_112_201_288, 514).expect("an encoder");
        assert_eq!((own.backend, own.staging, own.runtime, own.cache), (Backend::Own, 0, 0, 0));
        assert_eq!(own.total(), 1_873_649_736, "the memory record of 2026-11-13");
    }

    /// E5's encoder under the head class `class` with `labels` entries of
    /// `id2label`, spliced in front of the encoder fields.
    fn headed(class: &str, labels: usize) -> ModelConfig {
        let id2label: Vec<String> = (0..labels).map(|id| format!("\"{id}\": \"L{id}\"")).collect();
        let fields = E5.strip_prefix(r#"{"architectures": ["XLMRobertaModel"]"#).expect("E5 opens with its class");
        config(&format!(r#"{{"architectures": ["{class}"], "id2label": {{{}}}{fields}"#, id2label.join(", ")))
    }

    #[test]
    fn the_mlx_copies_count_the_label_head_on_top_of_the_encoder() {
        let encoder = Need::estimate_mlx(&config(E5), 514, CacheRule::RULE, 64 * GIB).expect("an encoder").0.copies;
        // The token head: `classifier` over thirteen labels, `L (H + 1)`.
        let tokens = headed("XLMRobertaForTokenClassification", 13);
        assert!(matches!(&tokens.head, Head::TokenLabels(names) if names.len() == 13));
        let need = Need::estimate_mlx(&tokens, 514, CacheRule::RULE, 64 * GIB).expect("a token head").0;
        assert_eq!(need.copies, encoder + 13 * (768 + 1) * 2);
        assert_eq!(need.staging, need.copies, "the head's staging with the encoder's");
        // The pair head: `classifier.dense` and `classifier.out_proj` over
        // two labels, `H² + H + L (H + 1)`.
        let pairs = headed("XLMRobertaForSequenceClassification", 2);
        assert!(matches!(&pairs.head, Head::SequenceLabels(names) if names.len() == 2));
        let need = Need::estimate_mlx(&pairs, 514, CacheRule::RULE, 64 * GIB).expect("a pair head").0;
        assert_eq!(need.copies, encoder + (768 * 768 + 768 + 2 * (768 + 1)) * 2);
    }

    #[test]
    fn the_cache_rule_parses_a_multiple_or_the_word_none() {
        assert_eq!(CacheRule::parse("0").unwrap(), CacheRule::Multiple(0));
        assert_eq!(CacheRule::parse("4").unwrap(), CacheRule::Multiple(4));
        assert_eq!(CacheRule::parse("none").unwrap(), CacheRule::Unlimited);
        for word in ["", "2x", "-1", "None", "1.5", "budget"] {
            let error = CacheRule::parse(word).unwrap_err();
            assert_eq!(error.code(), Code::Argument, "{word}");
            assert!(error.to_string().contains(CacheRule::VARIABLE), "{error}");
        }
        assert_eq!(CacheRule::Multiple(2).name(), "2x");
        assert_eq!(CacheRule::Unlimited.name(), "none");
        assert!(matches!(CacheRule::RULE, CacheRule::Multiple(_)), "the rule is a multiple of the model's own term");
        // The two measured figures `bench/harness/memory.py` transcribes
        // (`MLX_CACHE_RULE`, `MLX_RUNTIME_BYTES`; `test_memory.py` pins them
        // there): a change here is a change there.
        assert_eq!(CacheRule::RULE, CacheRule::Multiple(1));
        assert_eq!(MLX_RUNTIME_BYTES, 1_610_612_736);
    }

    #[test]
    fn an_mlx_refusal_names_the_path_and_its_two_terms() {
        let (need, _) = Need::estimate_mlx(&config(E5), 514, CacheRule::Multiple(4), 64 * GIB).expect("an encoder");
        let error = Budget::over(GIB).admit(&need).unwrap_err();
        assert_eq!(error.code(), Code::Memory);
        assert!(error.reason().contains("on the mlx path"), "{error}");
        assert!(error.reason().contains("0.00 GiB of weight files"), "{error}");
        assert!(error.reason().contains("0.52 GiB of the copies' host staging"), "{error}");
        assert!(error.reason().contains("of MLX's runtime state and 0.56 GiB of its buffer cache"), "{error}");
    }

    #[test]
    fn the_generative_llama_estimate_holds_the_file_its_context_and_the_output_rows() {
        let mistral = config(MISTRAL);
        let need = Need::estimate_llama_generate(&mistral, 14_359_314_944, 16_384, 2048).expect("the 14B");
        // 40 layers, keys and values, 16 384 cells, 8 heads of 128, f16.
        let kv = 40 * 2 * 16_384 * 8 * 128 * 2;
        let output = 2048 * 131_072 * 4;
        assert_eq!(need.weights, 14_359_314_944);
        assert_eq!((need.batch_tokens, need.sequences, need.copies), (16_384, 1, 0));
        let decoder = match &mistral.architecture {
            Architecture::Mistral3(mistral) => mistral.decoder.clone(),
            _ => unreachable!(),
        };
        // The decoder's compute bound: the batch's terms and the graph's
        // scores over the vocabulary, no cell term of the hidden width.
        let columns = 4 * 5120 + 32 * 128 + 2 * 8 * 128 + 32 * 128 + 16_384;
        let compute = 2048 * (columns + 4 * 5120) * 4 + 2048 * 16_384 * 4 + 2048 * 131_072 * 4 + (160 << 20);
        assert_eq!(llama_generate_compute_bytes(&decoder, 16_384, 2048), compute);
        assert_eq!(compute, 1_929_379_840);
        assert_eq!(need.activations, kv + compute + output);
        // The bound against the compute buffers llama.cpp reported for the
        // 14B's context (module header, `# The generative terms against the
        // readings`): (cells, batch, reported bytes).
        for (cells, batch, reported) in [
            (512, 512, 354_418_688),
            (1024, 1024, 710_934_528),
            (2048, 2048, 1_428_160_512),
            (4096, 2048, 1_444_937_728),
            (8192, 2048, 1_478_492_160),
            (16_384, 2048, 1_545_601_024),
            (32_768, 2048, 1_679_818_752),
        ] {
            let bound = llama_generate_compute_bytes(&decoder, cells, batch);
            assert!(bound >= reported, "{cells} cells: bound {bound} under the reported {reported}");
        }
        // The 16 GB evidence configuration fits a 16 GB machine: the
        // `q5_k_m` GGUF of the memory record of 2026-11-25.
        let q5 = Need::estimate_llama_generate(&mistral, 9_620_571_072, 16_384, 2048).expect("the 14B");
        assert_eq!(q5.total(), 16_012_690_368);
        Budget::over(16 * GIB).admit(&q5).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(Need::estimate_llama_generate(&config(QWEN3), 1, 16, 16).unwrap_err().code(), Code::Unsupported);
        let build = Need::estimate_quantise_build(&mistral, 96 << 20).expect("the 14B");
        assert_eq!(build.activations, BUILD_BUFFER_BYTES + (96 << 20));
        assert_eq!(build.tables, 2 * 131_072 * TABLE_BYTES_PER_ENTRY + RUNTIME_BYTES);
    }

    #[test]
    fn the_llama_estimate_holds_the_file_the_cache_and_the_compute_buffers_pinned_to_the_harness() {
        // The figures `bench/harness/tests/test_memory.py` pins its
        // transcription to (`memory.llama_estimate`, `memory.build_estimate`):
        // a change here is a change there.
        let qwen = config(QWEN3);
        let need = Need::estimate_llama(&qwen, 1000, 32_768, 2048).expect("the qwen3 embedder");
        assert_eq!(need.backend, Backend::LlamaCpp);
        assert_eq!((need.weights, need.copies, need.staging, need.cache), (1000, 0, 0, 0));
        assert_eq!(need.tables, 151_669 * 1024 + (32 << 20));
        // The key-value cache of 32 768 cells, 3 758 096 384 bytes, and the
        // compute bound at a physical batch of 2 048 rows.
        assert_eq!(need.activations, 3_758_096_384 + 2_994_733_056);
        assert_eq!(need.runtime, LLAMA_RUNTIME_BYTES);
        assert_eq!((need.max_length, need.sequences, need.batch_tokens), (32_768, 16, 32_768));
        let whole = Need::estimate_llama(&qwen, 1000, 32_768, 32_768).expect("the qwen3 embedder");
        assert_eq!(whole.activations, 3_758_096_384 + 9_160_359_936);
        // A batch above the context's rows is the context's rows.
        assert_eq!(Need::estimate_llama(&qwen, 1000, 32_768, 1 << 20).expect("qwen3").activations, whole.activations);
        let reported = need.with_reported_buffers(7, 11, 13);
        assert_eq!((reported.activations, reported.weights), (31, 1000));
        let refused = Need::estimate_llama(&config(E5), 1000, 514, 2048).unwrap_err();
        assert_eq!(refused.code(), Code::Unsupported);
        let error = Budget::over(GIB).admit(&need).unwrap_err();
        assert!(error.reason().contains("on the llamacpp path"), "{error}");
        assert!(error.reason().contains("0.50 GiB of llama.cpp's runtime state"), "{error}");

        let build = Need::estimate_build(&qwen).expect("the qwen3 embedder");
        assert_eq!((build.weights, build.copies, build.staging, build.runtime), (0, 0, 0, 0));
        assert_eq!(build.tables, 2 * 151_669 * 1024 + (32 << 20));
        assert_eq!(build.activations, (8 << 20) + (1 << 16) * 4);
        assert_eq!(
            (LLAMA_KV_BYTES, LLAMA_RUNTIME_BYTES, LLAMA_CELL_COLUMNS, LLAMA_COMPUTE_BYTES),
            (2, 536_870_912, 18, 167_772_160)
        );
    }

    #[test]
    fn a_budget_admits_what_fits_and_refuses_the_rest_by_the_figures() {
        let need = Need::estimate(&config(BERT), 26 * GIB, 512).expect("an encoder");
        let machine = Budget::over(64 * GIB);
        machine.admit(&need).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(machine.available(), 64 * GIB);
        assert_eq!(machine.cap(128 * GIB).available(), 64 * GIB, "a cap above the machine changes nothing");

        let capped = machine.cap(8 * GIB);
        assert_eq!(capped.available(), 8 * GIB);
        let error = capped.admit(&need).unwrap_err();
        assert_eq!(error.code(), Code::Memory);
        assert!(error.reason().starts_with(&format!("the model needs {}", gib(need.total()))), "{error}");
        assert!(error.reason().contains("26.00 GiB of weight files"), "{error}");
        assert!(
            error
                .reason()
                .contains("for a batch of up to 8192 tokens in up to 16 sequences, the longest of 512 tokens"),
            "{error}"
        );
        assert!(
            error
                .reason()
                .ends_with("8.00 GiB (64.00 GiB on the machine, limited by the caller to 8.00 GiB) is available"),
            "{error}"
        );

        let error = Budget::over(16 * GIB).admit(&need).unwrap_err();
        assert!(error.reason().ends_with("16.00 GiB on the machine is available"), "{error}");
        assert_eq!(gib(GIB / 2), "0.50 GiB");
    }
}

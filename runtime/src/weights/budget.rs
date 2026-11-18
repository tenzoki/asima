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
//!   fp16 paths allocate, plus the ids of that batch and, on the Qwen3
//!   path, the partials of the split attention of a batch with a sequence
//!   longer than [`crate::model::encoder_bert::OnePass::SPLIT_LENGTH`]. The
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
//! | Qwen3 (embedder) | `N (2 H A d + 2 H KV d + 3 H I)` | `R (4 H + 2 A d + 2 KV d + I + 1)`, plus the larger of the partials of the split attention of a batch of `S` sequences the longest of `min(T, L)` tokens and of a batch of the one sequence of `L` tokens, each nothing at or under the split length: the two shapes a batch under the bound can take |
//! | Mistral | none yet (step 50 refines) | the prompt pass of one sequence, `L (4 H + A d + 2 KV d + 2 I)`, plus the key-value cache `N · 2 · L · KV · d`, plus the logits of one token `V`; the starting estimate until the path exists |
//! | Qwen3.5 | none yet (step 52 refines) | the prompt pass of one sequence with the wider of the attention and the linear-attention projections, plus the cache of the full-attention layers, plus the recurrent and convolution states of the linear-attention layers, plus `V`; the starting estimate until the path exists |
//!
//! `tables = V · TABLE_BYTES_PER_ENTRY + RUNTIME_BYTES` for every family.
//! The harness transcribes the encoder lines for its memory record
//! (`bench/harness/memory.py`, "The estimate"), because the library
//! publishes no accessor for the figure; a change here is a change there.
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
//!   (experiment report `261114-1749-…`, finding 5);
//! - **tables** as the own path;
//! - **activations** of the largest batch, `R (8 H + I)` values at
//!   [`MLX_ACTIVATION_BYTES`] and one id of [`ID_BYTES`] per row: the
//!   path computes in fp16 throughout;
//! - **the runtime** of MLX, [`MLX_RUNTIME_BYTES`], measured once on the
//!   reference machine (below);
//! - **the cache**: the limit of MLX's buffer cache by [`CacheRule`], or
//!   with no cache limit whatever the memory limit leaves.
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
//! shows whether the constant carries.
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
//! 4 + 160 MiB` ([`LLAMA_CELL_COLUMNS`], [`LLAMA_COMPUTE_BYTES`]), with `C`
//! the Qwen3 path's workspace columns of the formula's table; it lies above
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

use crate::config::{Architecture, DecoderConfig, EncoderConfig, LayerType, ModelConfig, Qwen3_5Config};
use crate::error::Error;
use crate::gpu::routines::attention::{Attention, AttentionShape};
use crate::model::Backend;
use crate::model::encoder_bert::OnePass;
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
    /// every product weight were copied.
    pub copies: u64,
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
    /// the module header on the encoders, the one sequence's length on
    /// the decoders.
    pub batch_tokens: usize,
}

impl Need {
    /// The estimate for `config` with `weights` bytes of files at
    /// `max_length` tokens, by the formula of the module header.
    #[must_use]
    pub fn estimate(config: &ModelConfig, weights: u64, max_length: usize) -> Need {
        let length = max_length as u64;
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
            Architecture::Qwen3(qwen) => {
                let decoder = &qwen.decoder;
                (
                    qwen3_copies(decoder),
                    rows * (qwen3_columns(decoder) + 1) * ACTIVATION_BYTES + qwen3_scratch(decoder, length),
                    BATCH_SEQUENCES,
                    rows as usize,
                    decoder.vocab_size,
                )
            }
            Architecture::Mistral3(mistral) => {
                let decoder = &mistral.decoder;
                (
                    0,
                    decoder_pass(decoder, attention_width(decoder), length)
                        + kv_cache(decoder, decoder.num_hidden_layers as u64, length)
                        + logits(decoder),
                    1,
                    max_length,
                    decoder.vocab_size,
                )
            }
            Architecture::Qwen3_5(qwen) => (0, qwen3_5_pass(qwen, length), 1, max_length, qwen.decoder.vocab_size),
        };
        let tables = vocab as u64 * TABLE_BYTES_PER_ENTRY + RUNTIME_BYTES;
        Need {
            backend: Backend::Own,
            weights,
            copies,
            tables,
            activations,
            runtime: 0,
            cache: 0,
            max_length,
            sequences,
            batch_tokens,
        }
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
        let mut need = Need {
            backend: Backend::Mlx,
            weights: 0,
            copies: mlx_encoder_parameters(encoder) * COPY_BYTES,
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
        let Architecture::Qwen3(qwen) = &config.architecture else {
            return Err(Error::unsupported(format!(
                "the budget has no llama.cpp terms for model_type {}; the llama.cpp path serves the qwen3 embedder",
                config.model_type
            )));
        };
        let decoder = &qwen.decoder;
        let rows = BATCH_TOKENS.max(max_length) as u64;
        Ok(Need {
            backend: Backend::LlamaCpp,
            weights: gguf_bytes,
            copies: 0,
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
            tables: 2 * vocab * TABLE_BYTES_PER_ENTRY + RUNTIME_BYTES,
            activations: BUILD_BUFFER_BYTES,
            runtime: 0,
            cache: 0,
            max_length: 0,
            sequences: 0,
            batch_tokens: 0,
        })
    }

    /// Every term together.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.weights + self.copies + self.tables + self.activations + self.runtime + self.cache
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

/// The compute buffers of the llama.cpp context for a context of `rows`
/// cells and a physical batch of `ubatch` rows, the GPU's and the CPU's
/// together (module header, `# The llama.cpp path`):
/// `u (C + 4 H) 4 + u R 4 + R · 18 H · 4 + LLAMA_COMPUTE_BYTES`.
fn llama_compute_bytes(decoder: &DecoderConfig, rows: u64, ubatch: u64) -> u64 {
    let hidden = decoder.hidden_size as u64;
    ubatch * (qwen3_columns(decoder) + 4 * hidden) * ACTIVATION_BYTES
        + ubatch * rows * 2 * LLAMA_KV_BYTES
        + rows * LLAMA_CELL_COLUMNS * hidden * ACTIVATION_BYTES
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

/// `N (2 H A d + 2 H KV d + 3 H I)` product weights at [`COPY_BYTES`]: the
/// query and output projections, the key and value projections, the gate,
/// up and down products.
fn qwen3_copies(decoder: &DecoderConfig) -> u64 {
    let (hidden, intermediate, layers) =
        (decoder.hidden_size as u64, decoder.intermediate_size as u64, decoder.num_hidden_layers as u64);
    let (heads, head_dim) = (decoder.num_attention_heads as u64, decoder.head_dim as u64);
    layers * (hidden * attention_width(decoder) + hidden * heads * head_dim + 3 * hidden * intermediate) * COPY_BYTES
}

/// The columns of one workspace row of the Qwen3 path: `4 H + 2 A d +
/// 2 KV d + I` (`crate::model::decoder_qwen3::DecoderQwen3::columns`: four
/// rows of the width, the projections, the attention output of `A d`, the
/// fused gated feed-forward rows).
fn qwen3_columns(decoder: &DecoderConfig) -> u64 {
    let (heads, head_dim) = (decoder.num_attention_heads as u64, decoder.head_dim as u64);
    4 * decoder.hidden_size as u64 + attention_width(decoder) + heads * head_dim + decoder.intermediate_size as u64
}

/// The partials of the split attention the largest batch of the Qwen3
/// path can need at `length` tokens (module header, `# The formula`): the
/// larger of a batch of [`BATCH_SEQUENCES`] sequences the longest of
/// `min(T, L)` tokens and a batch of the one sequence of `L` tokens, as
/// the pipeline allocates them batch by batch
/// (`crate::pipeline::Plan::needs`, `crate::model::decoder_qwen3`,
/// `long_batch_scratch_bytes`); nothing at or under the split length.
fn qwen3_scratch(decoder: &DecoderConfig, length: u64) -> u64 {
    let full = split_scratch(decoder, BATCH_SEQUENCES as u64, length.min(BATCH_TOKENS as u64));
    let alone = split_scratch(decoder, 1, length);
    full.max(alone)
}

/// The partials of one batch of `sequences` sequences, the longest of
/// `max_length` tokens, one head per dispatch (`crate::model::decoder_qwen3`,
/// `long_attention_shape`).
fn split_scratch(decoder: &DecoderConfig, sequences: u64, max_length: u64) -> u64 {
    let (Ok(max_length), Ok(sequences)) = (u32::try_from(max_length), u32::try_from(sequences)) else {
        return u64::MAX / 4;
    };
    if !OnePass::splits_long_sequences(max_length) {
        return 0;
    }
    let shape = AttentionShape {
        key_chunk: AttentionShape::LONG_KEY_CHUNK,
        ..AttentionShape::packed(max_length, sequences, max_length, 1, decoder.head_dim as u32)
    };
    Attention::split_scratch_bytes(&shape) as u64
}

/// `4 L (4 H + projection + 2 I)`, the prompt pass of one sequence.
fn decoder_pass(decoder: &DecoderConfig, projection_width: u64, length: u64) -> u64 {
    let (hidden, intermediate) = (decoder.hidden_size as u64, decoder.intermediate_size as u64);
    ACTIVATION_BYTES * length * (4 * hidden + projection_width + 2 * intermediate)
}

/// The key-value cache of `layers` attention layers over `length` tokens.
fn kv_cache(decoder: &DecoderConfig, layers: u64, length: u64) -> u64 {
    layers * 2 * length * decoder.num_key_value_heads as u64 * decoder.head_dim as u64 * ACTIVATION_BYTES
}

/// The logits of one token.
fn logits(decoder: &DecoderConfig) -> u64 {
    ACTIVATION_BYTES * decoder.vocab_size as u64
}

fn qwen3_5_pass(qwen: &Qwen3_5Config, length: u64) -> u64 {
    let decoder = &qwen.decoder;
    let (key_heads, key_dim) = (qwen.linear_num_key_heads as u64, qwen.linear_key_head_dim as u64);
    let (value_heads, value_dim) = (qwen.linear_num_value_heads as u64, qwen.linear_value_head_dim as u64);
    let conv = qwen.linear_conv_kernel_dim as u64;
    // Query and key use the key heads, value and gate the value heads.
    let linear_width = 2 * key_heads * key_dim + 2 * value_heads * value_dim;
    let full_layers = qwen.layer_types.iter().filter(|kind| **kind == LayerType::FullAttention).count() as u64;
    let linear_layers = qwen.layer_types.len() as u64 - full_layers;
    let recurrent_state = value_heads * key_dim * value_dim;
    let conv_state = conv * (2 * key_heads * key_dim + value_heads * value_dim);
    decoder_pass(decoder, attention_width(decoder).max(linear_width), length)
        + kv_cache(decoder, full_layers, length)
        + linear_layers * (recurrent_state + conv_state) * ACTIVATION_BYTES
        + logits(decoder)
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
                format!(", {} of MLX's runtime state and {} of its buffer cache", gib(need.runtime), gib(need.cache))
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
        let need = Need::estimate(&config(BERT), 1000, 512);
        assert_eq!(need.weights, 1000);
        assert_eq!(need.copies, 6 * (4 * 384 * 384 + 2 * 384 * 1536) * 2);
        assert_eq!(need.tables, 30522 * 1024 + (32 << 20));
        assert_eq!(need.activations, 8192 * (8 * 384 + 1536 + 1) * 4);
        assert_eq!(need.total(), 1000 + need.copies + need.tables + need.activations);
        assert_eq!((need.max_length, need.sequences, need.batch_tokens), (512, 16, 8192));

        // GTE: three feed-forward products, two intermediate rows per token;
        // 8 192 positions fill the bound exactly.
        let need = Need::estimate(&config(GTE), 0, 8192);
        assert_eq!(need.copies, 12 * (4 * 768 * 768 + 3 * 768 * 3072) * 2);
        assert_eq!(need.activations, 8192 * (8 * 768 + 2 * 3072 + 1) * 4);

        // Qwen3: the projections of the grouped-query attention, the gated
        // feed-forward products; a sequence of 32 768 tokens stands alone
        // above the bound, and the split attention's partials are the
        // larger of that one sequence's and of sixteen sequences of 8 192
        // (both split, both over the split length), none at the split
        // length.
        let need = Need::estimate(&config(QWEN3), 0, 32_768);
        assert_eq!(need.copies, 28 * (1024 * 4096 + 1024 * 2048 + 3 * 1024 * 3072) * 2);
        let rows = 32_768 * (4 * 1024 + 2 * 2048 + 2 * 1024 + 3072 + 1) * 4;
        let alone = (32_768 / 32) * (32_768 / 4096) * 32 * (128 + 2) * 4;
        let full = 16 * (8192 / 32) * (8192 / 4096) * 32 * (128 + 2) * 4;
        assert_eq!(alone, full, "the two shapes meet at this bound");
        assert_eq!(need.activations, rows + alone);
        assert_eq!(need.batch_tokens, 32_768);
        let short = Need::estimate(&config(QWEN3), 0, 4096);
        assert_eq!(short.activations, 8192 * (4 * 1024 + 2 * 2048 + 2 * 1024 + 3072 + 1) * 4);
        let middle = Need::estimate(&config(QWEN3), 0, 6000);
        let middle_scratch = 16 * 6000u64.div_ceil(32) * 6000u64.div_ceil(4096) * 32 * (128 + 2) * 4;
        assert_eq!(middle.activations, 8192 * (4 * 1024 + 2 * 2048 + 2 * 1024 + 3072 + 1) * 4 + middle_scratch);

        // Mistral: the starting estimate of one sequence, no copies yet.
        let need = Need::estimate(&config(MISTRAL), 0, 32_768);
        let pass = 4 * 32_768 * (4 * 5120 + 32 * 128 + 2 * 8 * 128 + 2 * 16_384);
        let cache = 40 * 2 * 32_768 * 8 * 128 * 4;
        assert_eq!(need.activations, pass + cache + 4 * 131_072);
        assert_eq!(need.copies, 0);
        assert_eq!(need.tables, 131_072 * 1024 + (32 << 20));
        assert_eq!((need.sequences, need.batch_tokens), (1, 32_768));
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
        assert_eq!(need.tables, 250_002 * 1024 + (32 << 20));
        // 8 192 rows of 8 H + I fp16 values and one id each.
        assert_eq!(need.activations, 8192 * ((8 * 768 + 3072) * 2 + 4));
        assert_eq!(need.activations, 151_027_712);
        assert_eq!(need.runtime, MLX_RUNTIME_BYTES);
        assert_eq!(need.cache, 2 * need.activations);
        assert_eq!(
            need.total(),
            need.copies + need.tables + need.activations + need.runtime + need.cache,
            "the six terms"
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
        let own = Need::estimate(&e5, 1_112_201_288, 514);
        assert_eq!((own.backend, own.runtime, own.cache), (Backend::Own, 0, 0));
        assert_eq!(own.total(), 1_873_649_736, "the memory record of 2026-11-13");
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
        assert!(error.reason().contains("of MLX's runtime state and 0.56 GiB of its buffer cache"), "{error}");
    }

    #[test]
    fn the_llama_estimate_holds_the_file_the_cache_and_the_compute_buffers_pinned_to_the_harness() {
        // The figures `bench/harness/tests/test_memory.py` pins its
        // transcription to (`memory.llama_estimate`, `memory.build_estimate`):
        // a change here is a change there.
        let qwen = config(QWEN3);
        let need = Need::estimate_llama(&qwen, 1000, 32_768, 2048).expect("the qwen3 embedder");
        assert_eq!(need.backend, Backend::LlamaCpp);
        assert_eq!((need.weights, need.copies, need.cache), (1000, 0, 0));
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
        assert_eq!((build.weights, build.copies, build.runtime), (0, 0, 0));
        assert_eq!(build.tables, 2 * 151_669 * 1024 + (32 << 20));
        assert_eq!(build.activations, (8 << 20) + (1 << 16) * 4);
        assert_eq!(
            (LLAMA_KV_BYTES, LLAMA_RUNTIME_BYTES, LLAMA_CELL_COLUMNS, LLAMA_COMPUTE_BYTES),
            (2, 536_870_912, 18, 167_772_160)
        );
    }

    #[test]
    fn a_budget_admits_what_fits_and_refuses_the_rest_by_the_figures() {
        let need = Need::estimate(&config(MISTRAL), 26 * GIB, 32_768);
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
                .contains("for a batch of up to 32768 tokens in up to 1 sequence, the longest of 32768 tokens"),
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

        let batch = Need::estimate(&config(BERT), GIB, 512);
        let error = Budget::over(GIB).admit(&batch).unwrap_err();
        assert!(
            error
                .reason()
                .contains("for a batch of up to 8192 tokens in up to 16 sequences, the longest of 512 tokens"),
            "{error}"
        );
        assert_eq!(gib(GIB / 2), "0.50 GiB");
    }
}

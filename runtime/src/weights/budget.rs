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
    /// The bytes of every weight file the model maps.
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
        Need { weights, copies, tables, activations, max_length, sequences, batch_tokens }
    }

    /// Every term together.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.weights + self.copies + self.tables + self.activations
    }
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
        Err(Error::memory(format!(
            "the model needs {} ({} of weight files, {} of weight copies, {} of tables and {} of activations for a batch of up to {} tokens in up to {} sequence{}, the longest of {} tokens) and {provided} is available",
            gib(need.total()),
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

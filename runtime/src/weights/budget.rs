//! The memory check: what a model will take, computed before anything is
//! computed, held against what the machine provides.
//!
//! # What is counted
//!
//! The user ruled on 2026-11-12 that the memory reading held against the
//! budgets of C8 is the process's peak footprint plus the bytes of the files
//! asima has mapped and wrapped as GPU buffers (work item
//! `261109-1629-apple-silicon-inference-runtime-v1.md`, `## The user's
//! words`, ruling 4.6; the probe of step 20 showed that no reading of the
//! process counts weights the GPU alone reads). [`Need`] follows that
//! reading: the weight files are counted **in full**, every byte of every
//! file the model maps, whether or not a page is ever touched, and the
//! activations are what the model path will allocate as Metal buffers, which
//! the footprint counts.
//!
//! # The formula
//!
//! `need = weights + activations(family, max_length)`, with `max_length` the
//! longest packed batch the caller configures, in tokens, and activations in
//! fp32 (4 bytes), the precision every path starts in. The per-family
//! formulas below are the starting estimate; the step that brings up a path
//! (30 for BERT, 35 for XLM-RoBERTa, 38 for GTE, 41 for Qwen3, 50 for
//! Mistral, 52 for Qwen3.5) refines its line to what the path allocates.
//! With `H` the hidden width, `I` the feed-forward width, `A` the query
//! heads, `KV` the key-value heads, `d` the head width, `V` the vocabulary,
//! `L` the maximum length and `N` the layers:
//!
//! | Family | Activations |
//! |---|---|
//! | BERT, XLM-RoBERTa, GTE | `4 L (8 H + I)`: four hidden-state buffers, the packed query-key-value buffer (`3 H`), the feed-forward intermediate, the pooled or per-token output; attention runs in the streaming form and stores no scores |
//! | Qwen3 (embedder) | `4 L (4 H + A d + 2 KV d + 2 I)`: the decoder's prompt pass with the gated feed-forward pair, no cache |
//! | Mistral | the prompt pass above, plus the key-value cache `N · 2 · L · KV · d · 4`, plus the logits of one token `4 V` |
//! | Qwen3.5 | the prompt pass with the wider of the attention and the linear-attention projections, plus the cache of the full-attention layers, plus the recurrent and convolution states of the linear-attention layers, plus `4 V` |
//!
//! The label heads of the token and pair models add `4 L · labels`, which is
//! below a megabyte and left out.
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
//! 8 GB tiers are checked on the reference machine: a cap of 8 GiB refuses
//! the two generative models at bf16 (`runtime/tests/weights_models.rs`).

use std::ffi::{CStr, c_char, c_int, c_void};

use crate::config::{Architecture, DecoderConfig, EncoderConfig, LayerType, ModelConfig, Qwen3_5Config};
use crate::error::Error;

/// The bytes of one activation value: every path starts in fp32.
pub const ACTIVATION_BYTES: u64 = 4;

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

/// What a model will take: its weight files in full and the activations of
/// its path at the configured maximum length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Need {
    /// The bytes of every weight file the model maps.
    pub weights: u64,
    /// The bytes the path allocates at `max_length`.
    pub activations: u64,
    /// The maximum length the activations were estimated for, in tokens.
    pub max_length: usize,
}

impl Need {
    /// The estimate for `config` with `weights` bytes of files at
    /// `max_length` tokens, by the formula of the module header.
    #[must_use]
    pub fn estimate(config: &ModelConfig, weights: u64, max_length: usize) -> Need {
        let length = max_length as u64;
        let activations = match &config.architecture {
            Architecture::Bert(encoder) | Architecture::XlmRoberta(encoder) => encoder_pass(encoder, length),
            Architecture::Gte(gte) => encoder_pass(&gte.encoder, length),
            Architecture::Qwen3(qwen) => decoder_pass(&qwen.decoder, attention_width(&qwen.decoder), length),
            Architecture::Mistral3(mistral) => {
                let decoder = &mistral.decoder;
                decoder_pass(decoder, attention_width(decoder), length)
                    + kv_cache(decoder, decoder.num_hidden_layers as u64, length)
                    + logits(decoder)
            }
            Architecture::Qwen3_5(qwen) => qwen3_5_pass(qwen, length),
        };
        Need { weights, activations, max_length }
    }

    /// Weights and activations together.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.weights + self.activations
    }
}

/// `4 L (8 H + I)`.
fn encoder_pass(encoder: &EncoderConfig, length: u64) -> u64 {
    let (hidden, intermediate) = (encoder.hidden_size as u64, encoder.intermediate_size as u64);
    ACTIVATION_BYTES * length * (8 * hidden + intermediate)
}

/// The width of a token's query, key and value projections.
fn attention_width(decoder: &DecoderConfig) -> u64 {
    let (heads, kv_heads, head_dim) =
        (decoder.num_attention_heads as u64, decoder.num_key_value_heads as u64, decoder.head_dim as u64);
    heads * head_dim + 2 * kv_heads * head_dim
}

/// `4 L (4 H + projection + 2 I)`.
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
            "the model needs {} ({} of weight files and {} of activations at {} tokens) and {provided} is available",
            gib(need.total()),
            gib(need.weights),
            gib(need.activations),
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
        let need = Need::estimate(&config(BERT), 1000, 512);
        assert_eq!(need.weights, 1000);
        assert_eq!(need.activations, 4 * 512 * (8 * 384 + 1536));
        assert_eq!(need.total(), 1000 + need.activations);
        assert_eq!(need.max_length, 512);

        let need = Need::estimate(&config(MISTRAL), 0, 32_768);
        let pass = 4 * 32_768 * (4 * 5120 + 32 * 128 + 2 * 8 * 128 + 2 * 16_384);
        let cache = 40 * 2 * 32_768 * 8 * 128 * 4;
        assert_eq!(need.activations, pass + cache + 4 * 131_072);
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
        assert!(error.reason().contains("at 32768 tokens"), "{error}");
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

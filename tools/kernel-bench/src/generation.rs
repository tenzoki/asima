//! The generation part of the kernel bound (plan step 24): the two
//! generative models at the shape of `models/<dir>/config.json`, with
//! random weights at three sizes, bf16 (dense, the published precision),
//! 8-bit and 4-bit group-quantised (the layout of `qlinear.metal`), timed in
//! the decoding step and in the prompt pass.
//!
//! # The decoding bound
//!
//! One token: every weight of the model read once through the vector form
//! of `qlinear` (which takes dense bf16 and the quantised formats alike, one
//! kernel for every size), the attention over a key-value cache of the
//! prompt length, the norms and the lm head. The token's dispatches go into
//! one command buffer, which is committed and waited for before the next
//! token's is encoded, because a decoding loop reads the logits before it
//! can choose the next token; the figure is tokens per second over a run of
//! [`DECODE_TOKENS`] tokens, the median over the timed passes. It is an
//! upper bound on asima's decoding rate at that weight size: nothing on the
//! CPU (the choice of the token, decoding it to text, the streaming) is
//! counted, and what [`DecoderShape::leaves_out`] lists is missing. The
//! pass runs one norm more than the model: a norm before the first layer
//! stands in for that layer's input norm, and the last layer's second norm
//! has no consumer; one dispatch over one row, which costs more, not less.
//!
//! The attention over the cache is a stand-in: `attention_cached` is step
//! 49's, so the cache's bytes are read through two vector products, the keys
//! as a (prompt length × key width) table against one row and the values,
//! stored transposed, as a (key width × prompt length) table against the
//! scores. Both read the cache once, as the real routine does, at bf16; the
//! softmax and the per-head grouping are left out, which is arithmetic over
//! data already in registers.
//!
//! # The prompt pass
//!
//! Every request of the model's frozen set at its reference prompt size
//! (`bench/requests/<dir>/facts.json`), as one packed sequence through the
//! matrix form of `qlinear` (bf16 through `linear`), `attention_packed`
//! over the sequence, the norms, and the lm head for the last row alone. A
//! lower bound on the time of the prompt pass with these kernels, with two
//! stated exceptions that make it an overestimate of what a decoder needs:
//! the attention has no causal mask yet (step 35), so every query attends to
//! every key, twice the causal work, and the record carries the attention's
//! share of the GPU time so that a reader can halve it; and the attention of
//! qwen3.5-9b's full-attention layers runs as twice the heads at half the
//! head dimension (`attention_packed` instantiates head dimensions up to 128,
//! the model has 256), the same products and bytes under a different
//! grouping.
//!
//! # Beside the baseline
//!
//! Per weight size the fastest timed baseline record at that rung (bf16;
//! `q8_0` and `q8_g64`; `q4_k_m`, `q4_g64` and Ollama's `nvfp4` or
//! `Q4_K_M`) with the figures the step-19 report derived from it: the sum of
//! the per-request times to the first piece as the prefill bound, the median
//! minus that sum as the generation-only time, and the generated tokens over
//! it as the generation-only tokens per second. Ollama's records carry a
//! prompt-cache hit on every timed run (the report's finding 4), and the
//! record says so beside its figures.

use std::path::Path;
use std::time::Instant;

use asima::gpu::reference::f32_to_f16;
use asima::gpu::routines::Operand;
use asima::gpu::routines::attention::{Attention, AttentionOperands, AttentionOptions, AttentionShape, Form};
use asima::gpu::routines::linear::{Activation, Linear, LinearShape, Tile, WeightDtype};
use asima::gpu::routines::norm::{Norm, NormKind, NormOperands, NormOptions, NormShape};
use asima::gpu::routines::qlinear::{Form as QForm, QLinear, QLinearOperands, QLinearShape, WeightFormat};
use asima::gpu::{Buffer, Device, Error};

use crate::encoders::{self, Encoder, Failure, Libraries, Mode, Random, Stage, median, spread};
use crate::json::Json;
use crate::manifest::ModelEntry;
use crate::{Options, file_record, read_file, read_json};

/// The tokens one timed decoding pass generates.
pub const DECODE_TOKENS: usize = 32;

/// The weight sizes, in the order the record lists them.
const FORMATS: [WeightFormat; 3] = [WeightFormat::Dense(WeightDtype::Bf16), WeightFormat::Q8, WeightFormat::Q4];

/// The head dimension the attention stand-in runs at (`Attention::HEAD_DIMS`
/// holds 128 and nothing larger).
const ATTENTION_HEAD_DIM: u32 = 128;

/// The dispatches of the streaming-read probe.
const PROBE_DISPATCHES: usize = 10;

fn failure(text: impl Into<String>) -> Failure {
    Box::<dyn std::error::Error>::from(text.into())
}

// --- The model shape -----------------------------------------------------------

/// The kind of one decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Self-attention with a key-value cache.
    Attention,
    /// Qwen3.5's gated delta rule over a recurrent state.
    LinearAttention,
}

/// The shape of a linear-attention layer of qwen3.5 (`linear_*` of its
/// `config.json`; the tensor shapes of the shards agree with the widths
/// derived here, read on 2026-11-12).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearAttentionShape {
    /// `linear_num_key_heads`.
    pub key_heads: u32,
    /// `linear_key_head_dim`.
    pub key_dim: u32,
    /// `linear_num_value_heads`.
    pub value_heads: u32,
    /// `linear_value_head_dim`.
    pub value_dim: u32,
    /// `linear_conv_kernel_dim`.
    pub conv_kernel: u32,
}

impl LinearAttentionShape {
    /// The width of `in_proj_qkv`: two key widths and a value width.
    fn qkv_width(&self) -> u32 {
        2 * self.key_heads * self.key_dim + self.value_heads * self.value_dim
    }

    /// The width of `in_proj_z` and the input of `out_proj`.
    fn value_width(&self) -> u32 {
        self.value_heads * self.value_dim
    }

    /// The bytes of the recurrent state of one layer: value heads × key
    /// dimension × value dimension in fp32.
    fn state_bytes(&self) -> usize {
        self.value_heads as usize * self.key_dim as usize * self.value_dim as usize * 4
    }
}

/// The shape of one generative model, read from `config.json` (its
/// `text_config`) and the manifest entry.
#[derive(Debug, Clone)]
pub struct DecoderShape {
    /// The manifest name.
    pub name: String,
    /// The manifest directory.
    pub dir: String,
    /// The manifest architecture.
    pub architecture: String,
    /// `num_hidden_layers`.
    pub layers: u32,
    /// `hidden_size`.
    pub width: u32,
    /// `num_attention_heads`.
    pub heads: u32,
    /// `num_key_value_heads`.
    pub kv_heads: u32,
    /// `head_dim`.
    pub head_dim: u32,
    /// `intermediate_size`.
    pub intermediate: u32,
    /// `vocab_size`.
    pub vocab: u32,
    /// `rms_norm_eps`.
    pub eps: f64,
    /// The kind of each layer, `layer_types` or all attention.
    pub layer_types: Vec<LayerKind>,
    /// Whether the query projection carries the output gate beside the
    /// queries (`attn_output_gate`), doubling its width.
    pub gated_queries: bool,
    /// The linear-attention shape, for a model with such layers.
    pub linear: Option<LinearAttentionShape>,
    /// The manifest token limit.
    pub token_limit: u32,
}

impl DecoderShape {
    /// The shape from the manifest entry and the parsed `config.json`.
    pub fn read(entry: &ModelEntry, config: &Json) -> Result<DecoderShape, Failure> {
        if entry.kind != "generate" {
            return Err(failure(format!("{}: not a generative model: kind {}", entry.name, entry.kind)));
        }
        let text = config.get("text_config").unwrap_or(config);
        let number = |key: &str| text.number(key).map(|value| value as u32).map_err(failure);
        let layers = number("num_hidden_layers")?;
        let (layer_types, linear, gated_queries) = match entry.architecture.as_str() {
            "mistral3" => (vec![LayerKind::Attention; layers as usize], None, false),
            "qwen3_5" => {
                let types = text
                    .array("layer_types")
                    .map_err(failure)?
                    .iter()
                    .map(|kind| match kind.as_str() {
                        Some("full_attention") => Ok(LayerKind::Attention),
                        Some("linear_attention") => Ok(LayerKind::LinearAttention),
                        other => Err(failure(format!("{}: unknown layer type {other:?}", entry.name))),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                if types.len() != layers as usize {
                    return Err(failure(format!("{}: {} layer types for {layers} layers", entry.name, types.len())));
                }
                let linear = LinearAttentionShape {
                    key_heads: number("linear_num_key_heads")?,
                    key_dim: number("linear_key_head_dim")?,
                    value_heads: number("linear_num_value_heads")?,
                    value_dim: number("linear_value_head_dim")?,
                    conv_kernel: number("linear_conv_kernel_dim")?,
                };
                let gated = text.get("attn_output_gate").is_some_and(|value| *value == Json::Bool(true));
                (types, Some(linear), gated)
            }
            other => return Err(failure(format!("{}: no code path for the architecture {other}", entry.name))),
        };
        Ok(DecoderShape {
            name: entry.name.clone(),
            dir: entry.dir.clone(),
            architecture: entry.architecture.clone(),
            layers,
            width: number("hidden_size")?,
            heads: number("num_attention_heads")?,
            kv_heads: number("num_key_value_heads")?,
            head_dim: number("head_dim")?,
            intermediate: number("intermediate_size")?,
            vocab: number("vocab_size")?,
            eps: text.number("rms_norm_eps").map_err(failure)?,
            layer_types,
            gated_queries,
            linear,
            token_limit: entry.token_limit,
        })
    }

    /// The width of the query projection's output.
    fn q_width(&self) -> u32 {
        self.heads * self.head_dim * if self.gated_queries { 2 } else { 1 }
    }

    /// The width of the key and the value projections' outputs.
    fn kv_width(&self) -> u32 {
        self.kv_heads * self.head_dim
    }

    /// The width of the attention's output, the input of the output projection.
    fn attention_width(&self) -> u32 {
        self.heads * self.head_dim
    }

    fn attention_layers(&self) -> usize {
        self.layer_types.iter().filter(|kind| **kind == LayerKind::Attention).count()
    }

    fn linear_layers(&self) -> usize {
        self.layer_types.len() - self.attention_layers()
    }

    /// The attention shape the stand-in runs for one sequence of `tokens`:
    /// the model's heads at 128, or twice the heads at half the dimension.
    fn attention_shape(&self, tokens: u32) -> AttentionShape {
        let split = self.head_dim / ATTENTION_HEAD_DIM;
        AttentionShape {
            tokens,
            sequences: 1,
            max_length: tokens,
            heads: self.heads * split,
            kv_heads: self.kv_heads * split,
            head_dim: ATTENTION_HEAD_DIM,
            ldq: self.q_width(),
            ldk: self.kv_width(),
            ldv: self.kv_width(),
            ldo: self.attention_width(),
            key_chunk: 0,
        }
    }

    /// The shape as the record carries it.
    pub fn to_json(&self) -> Json {
        Json::object([
            ("architecture", Json::from(self.architecture.as_str())),
            ("layers", Json::from(self.layers)),
            ("attention_layers", Json::from(self.attention_layers())),
            ("linear_attention_layers", Json::from(self.linear_layers())),
            ("hidden_size", Json::from(self.width)),
            ("heads", Json::from(self.heads)),
            ("kv_heads", Json::from(self.kv_heads)),
            ("head_dim", Json::from(self.head_dim)),
            ("query_width", Json::from(self.q_width())),
            ("gated_queries", Json::from(self.gated_queries)),
            ("intermediate_size", Json::from(self.intermediate)),
            ("vocab_size", Json::from(self.vocab)),
            ("eps", Json::from(self.eps)),
            (
                "linear_attention",
                Json::from(self.linear.map(|linear| {
                    Json::object([
                        ("key_heads", Json::from(linear.key_heads)),
                        ("key_dim", Json::from(linear.key_dim)),
                        ("value_heads", Json::from(linear.value_heads)),
                        ("value_dim", Json::from(linear.value_dim)),
                        ("conv_kernel", Json::from(linear.conv_kernel)),
                        ("qkv_width", Json::from(linear.qkv_width())),
                        ("state_bytes_per_layer", Json::from(linear.state_bytes())),
                    ])
                })),
            ),
            ("token_limit", Json::from(self.token_limit)),
        ])
    }

    /// What this model's bounds leave out, one line each.
    pub fn leaves_out(&self, cache_tokens: u32, max_tokens: u32) -> Vec<String> {
        let mut out = vec![
            "every CPU stage: the choice of the next token from the logits, decoding it to text, the streaming, the chat template and the tokenisation of the prompt".to_string(),
            "the weights are random at each size, not the model's; the quantised codes are uniform random bytes with one scale and offset per group".to_string(),
            "the embedding lookup of the token (one row of the table) and the write of the new key and value into the cache".to_string(),
            format!(
                "the attention over the cache is a stand-in (module header): the cache's bytes at bf16 for the longest prompt of the set, {cache_tokens} tokens, read once through two vector products; the softmax and the grouping of the heads are left out, and the cache grows by up to {max_tokens} tokens over a request, which the stand-in does not follow"
            ),
            "rotary positions (step 29) and the causal mask (step 35): the prompt pass attends every query to every key, twice the causal work; the stage split names the attention's share".to_string(),
            "the gated MLP's elementwise product gate × up (step 49): the gate and up products run, the down product reads the gate alone".to_string(),
        ];
        if let Some(linear) = self.linear {
            out.push(format!(
                "the linear-attention layers' causal convolution and gated delta rule (step 51): their projections and norms run, the recurrence does not; it reads and writes a state of {} bytes per layer and token, {} bytes over the {} layers, which at the nominal bandwidth is below a millisecond per token",
                linear.state_bytes(),
                linear.state_bytes() * self.linear_layers() * 2,
                self.linear_layers()
            ));
            out.push(
                "the gated RMS norm of the linear-attention output runs as a plain RMS norm over the value heads"
                    .to_string(),
            );
        }
        if self.head_dim > ATTENTION_HEAD_DIM {
            out.push(format!(
                "the attention of the prompt pass runs as {} heads of {ATTENTION_HEAD_DIM} in place of {} heads of {}: the same products and bytes, grouped differently (the kernel instantiates head dimensions up to 128)",
                self.heads * self.head_dim / ATTENTION_HEAD_DIM,
                self.heads,
                self.head_dim
            ));
        }
        out.push("the lm head runs at the weight size of the layers; a conversion may keep it at a higher precision, which adds its bytes back".to_string());
        out
    }
}

// --- The request set ----------------------------------------------------------------

/// One request of the frozen set: its reference prompt size and the tokens
/// every project generates for it.
#[derive(Debug, Clone)]
pub struct GenerationRequest {
    /// The request id.
    pub id: String,
    /// The prompt size in the model's reference tokenizer (the facts file).
    pub prompt_tokens: u32,
    /// `max_tokens` of the request line.
    pub max_tokens: u32,
}

/// Reads the facts file and the request file of a model's set.
fn read_requests(facts: &Json, requests_text: &str) -> Result<Vec<GenerationRequest>, Failure> {
    let mut max_tokens = Vec::new();
    for line in requests_text.lines().filter(|line| !line.trim().is_empty()) {
        let request = Json::parse(line).map_err(|error| failure(format!("a request line: {error}")))?;
        max_tokens.push((
            request.string("id").map_err(failure)?.to_string(),
            request.number("max_tokens").map_err(failure)? as u32,
        ));
    }
    let mut out = Vec::new();
    for fact in facts.array("requests").map_err(failure)? {
        let id = fact.string("id").map_err(failure)?.to_string();
        let prompt_tokens = fact.number("tokens").map_err(failure)? as u32;
        let (_, max) = max_tokens
            .iter()
            .find(|(request_id, _)| *request_id == id)
            .ok_or_else(|| failure(format!("request {id} of the facts file is not in the request file")))?;
        if prompt_tokens == 0 {
            return Err(failure(format!("request {id} has an empty prompt")));
        }
        out.push(GenerationRequest { id, prompt_tokens, max_tokens: *max });
    }
    if out.is_empty() {
        return Err(failure("a set with no request"));
    }
    Ok(out)
}

// --- The weights --------------------------------------------------------------------

/// One weight map at the run's format: the codes with their parameters, or
/// the dense table; and the stage its products count under.
struct Map {
    w: Buffer,
    params: Option<Buffer>,
    n: u32,
    k: u32,
    stage: Stage,
}

impl Map {
    /// A random map whose dequantised values are uniform with the variance
    /// 1/k, so that a product keeps the activations of order one: random
    /// codes under one scale and offset per group, or a random dense table.
    fn random(
        device: &Device,
        random: &mut Random,
        format: WeightFormat,
        n: u32,
        k: u32,
        stage: Stage,
    ) -> Result<Map, Error> {
        let scale = (3.0 / k as f32).sqrt();
        match format {
            WeightFormat::Dense(dtype) => {
                let w = encoders::random_table(device, random, dtype, n as usize * k as usize, scale)?;
                Ok(Map { w, params: None, n, k, stage })
            }
            WeightFormat::Q8 | WeightFormat::Q4 => {
                let mut w = device.new_buffer(format.weight_bytes(n, k).max(4))?;
                // SAFETY: no pass uses the fresh buffer.
                random.fill_bytes(unsafe { w.bytes_mut() });
                let levels = ((1u32 << format.bits()) - 1) as f32;
                let word = u32::from(f32_to_f16(2.0 * scale / levels)) | (u32::from(f32_to_f16(-scale)) << 16);
                let words = n as usize * WeightFormat::groups(k) as usize;
                let bytes: Vec<u8> = (0..words).flat_map(|_| word.to_le_bytes()).collect();
                Ok(Map { w, params: Some(encoders::bytes_of(device, &bytes)?), n, k, stage })
            }
        }
    }

    fn bytes(&self) -> usize {
        self.w.len() + self.params.as_ref().map_or(0, Buffer::len)
    }
}

struct AttentionWeights {
    q: Map,
    k: Map,
    v: Map,
    o: Map,
    /// The per-head norms of qwen3.5's queries and keys.
    q_norm: Option<Buffer>,
    k_norm: Option<Buffer>,
}

impl AttentionWeights {
    fn bytes(&self) -> usize {
        self.q.bytes()
            + self.k.bytes()
            + self.v.bytes()
            + self.o.bytes()
            + self.q_norm.as_ref().map_or(0, Buffer::len)
            + self.k_norm.as_ref().map_or(0, Buffer::len)
    }
}

struct LinearAttentionWeights {
    qkv: Map,
    z: Map,
    b: Map,
    a: Map,
    out: Map,
    head_norm: Buffer,
}

impl LinearAttentionWeights {
    fn bytes(&self) -> usize {
        self.qkv.bytes() + self.z.bytes() + self.b.bytes() + self.a.bytes() + self.out.bytes() + self.head_norm.len()
    }
}

enum BlockWeights {
    Attention(AttentionWeights),
    Linear(LinearAttentionWeights),
}

struct LayerWeights {
    block: BlockWeights,
    norm1: Buffer,
    gate: Map,
    up: Map,
    down: Map,
    norm2: Buffer,
}

/// Every weight of one model at one size.
struct Weights {
    layers: Vec<LayerWeights>,
    final_norm: Buffer,
    lm_head: Map,
}

impl Weights {
    fn random(device: &Device, shape: &DecoderShape, format: WeightFormat) -> Result<Weights, Error> {
        let mut random = Random::new(0x5eed_0024);
        let gamma = |device: &Device, width: u32| encoders::constant_floats(device, width as usize, 1.0);
        let mut layers = Vec::with_capacity(shape.layers as usize);
        for kind in &shape.layer_types {
            let mut map = |n, k| Map::random(device, &mut random, format, n, k, Stage::Linear);
            let block = match kind {
                LayerKind::Attention => BlockWeights::Attention(AttentionWeights {
                    q: map(shape.q_width(), shape.width)?,
                    k: map(shape.kv_width(), shape.width)?,
                    v: map(shape.kv_width(), shape.width)?,
                    o: map(shape.width, shape.attention_width())?,
                    q_norm: shape.gated_queries.then(|| gamma(device, shape.head_dim)).transpose()?,
                    k_norm: shape.gated_queries.then(|| gamma(device, shape.head_dim)).transpose()?,
                }),
                LayerKind::LinearAttention => {
                    let linear = shape.linear.expect("a linear-attention layer has its shape");
                    BlockWeights::Linear(LinearAttentionWeights {
                        qkv: map(linear.qkv_width(), shape.width)?,
                        z: map(linear.value_width(), shape.width)?,
                        b: map(linear.value_heads, shape.width)?,
                        a: map(linear.value_heads, shape.width)?,
                        out: map(shape.width, linear.value_width())?,
                        head_norm: gamma(device, linear.value_dim)?,
                    })
                }
            };
            layers.push(LayerWeights {
                block,
                norm1: gamma(device, shape.width)?,
                gate: map(shape.intermediate, shape.width)?,
                up: map(shape.intermediate, shape.width)?,
                down: map(shape.width, shape.intermediate)?,
                norm2: gamma(device, shape.width)?,
            });
        }
        Ok(Weights {
            layers,
            final_norm: gamma(device, shape.width)?,
            lm_head: Map::random(device, &mut random, format, shape.vocab, shape.width, Stage::Pool)?,
        })
    }

    /// The bytes of every weight buffer: what one token reads of the
    /// weights, the norms' scales included.
    fn bytes(&self) -> usize {
        let layers: usize = self
            .layers
            .iter()
            .map(|layer| {
                let block = match &layer.block {
                    BlockWeights::Attention(a) => a.bytes(),
                    BlockWeights::Linear(l) => l.bytes(),
                };
                block
                    + layer.norm1.len()
                    + layer.gate.bytes()
                    + layer.up.bytes()
                    + layer.down.bytes()
                    + layer.norm2.len()
            })
            .sum();
        layers + self.final_norm.len() + self.lm_head.bytes()
    }
}

/// The key-value cache of one attention layer for the stand-in: the keys as
/// `tokens` rows of the key width and the values transposed, key width rows
/// of `tokens`, both bf16.
struct KvCache {
    k: Buffer,
    v_t: Buffer,
}

impl KvCache {
    fn random(device: &Device, random: &mut Random, tokens: u32, kv_width: u32) -> Result<KvCache, Error> {
        let count = tokens as usize * kv_width as usize;
        Ok(KvCache {
            k: encoders::random_table(device, random, WeightDtype::Bf16, count, 1.0)?,
            v_t: encoders::random_table(device, random, WeightDtype::Bf16, count, 1.0)?,
        })
    }

    fn bytes(&self) -> usize {
        self.k.len() + self.v_t.len()
    }
}

// --- The activations ----------------------------------------------------------------

/// The activation buffers, sized for `tokens` rows.
struct Workspace {
    tokens: u32,
    stream: [Buffer; 2],
    h: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attention: Buffer,
    o: Buffer,
    gate: Buffer,
    up: Buffer,
    down: Buffer,
    qkv: Buffer,
    z: Buffer,
    ba: Buffer,
    scores: Buffer,
    logits: Buffer,
    extents: Buffer,
}

impl Workspace {
    fn new(device: &Device, shape: &DecoderShape, tokens: u32, cache_tokens: u32) -> Result<Workspace, Error> {
        let rows = |columns: u32| device.new_buffer((tokens as usize * columns as usize * 4).max(4));
        let linear = shape.linear;
        let mut random = Random::new(0x5eed_ac71);
        let mut stream0 = rows(shape.width)?;
        // SAFETY: no pass uses the fresh buffer.
        for chunk in unsafe { stream0.bytes_mut() }.chunks_exact_mut(4) {
            chunk.copy_from_slice(&random.uniform(1.0).to_ne_bytes());
        }
        let extents: Vec<u8> = [0u32.to_ne_bytes(), tokens.to_ne_bytes()].concat();
        Ok(Workspace {
            tokens,
            stream: [stream0, rows(shape.width)?],
            h: rows(shape.width)?,
            q: rows(shape.q_width())?,
            k: rows(shape.kv_width())?,
            v: rows(shape.kv_width())?,
            attention: rows(shape.attention_width().max(shape.kv_width()))?,
            o: rows(shape.width)?,
            gate: rows(shape.intermediate)?,
            up: rows(shape.intermediate)?,
            down: rows(shape.width)?,
            qkv: rows(linear.map_or(1, |linear| linear.qkv_width()))?,
            z: rows(linear.map_or(1, |linear| linear.value_width()))?,
            ba: rows(linear.map_or(1, |linear| 2 * linear.value_heads))?,
            scores: device.new_buffer((cache_tokens as usize * 4).max(4))?,
            logits: device.new_buffer(shape.vocab as usize * 4)?,
            extents: encoders::bytes_of(device, &extents)?,
        })
    }
}

// --- The pipelines ----------------------------------------------------------------------

/// The matrix-form pipelines of one size, indexed by [tile filling, activation fused].
enum MatrixProducts<'lib> {
    Dense([[Linear<'lib>; 2]; 2]),
    Quantised([[QLinear<'lib>; 2]; 2]),
}

struct Pipelines<'lib> {
    /// The vector form at the weights' format, plain and with `SiLU`.
    vector: [QLinear<'lib>; 2],
    /// The vector form on the bf16 cache, for the attention stand-in.
    vector_cache: QLinear<'lib>,
    matrix: MatrixProducts<'lib>,
    norm_plain: Norm<'lib>,
    norm_residual: Norm<'lib>,
    norm_head: Norm<'lib>,
    attention: Attention<'lib>,
}

impl<'lib> Pipelines<'lib> {
    fn new(libraries: &'lib Libraries, format: WeightFormat) -> Result<Pipelines<'lib>, Error> {
        let vector = |activation| QLinear::new(&libraries.qlinear, format, false, activation, QForm::VECTOR);
        let matrix = match format {
            WeightFormat::Dense(dtype) => {
                let linear = |activation, tile| Linear::new(&libraries.linear, dtype, false, activation, tile);
                MatrixProducts::Dense([
                    [linear(Activation::None, Tile::T32X32)?, linear(Activation::Silu, Tile::T32X32)?],
                    [linear(Activation::None, Tile::DEFAULT)?, linear(Activation::Silu, Tile::DEFAULT)?],
                ])
            }
            WeightFormat::Q8 | WeightFormat::Q4 => {
                let qlinear =
                    |activation, tile| QLinear::new(&libraries.qlinear, format, false, activation, QForm::Matrix(tile));
                MatrixProducts::Quantised([
                    [qlinear(Activation::None, Tile::T32X32)?, qlinear(Activation::Silu, Tile::T32X32)?],
                    [qlinear(Activation::None, Tile::DEFAULT)?, qlinear(Activation::Silu, Tile::DEFAULT)?],
                ])
            }
        };
        let kind = NormKind::RmsNorm;
        Ok(Pipelines {
            vector: [vector(Activation::None)?, vector(Activation::Silu)?],
            vector_cache: QLinear::new(
                &libraries.qlinear,
                WeightFormat::Dense(WeightDtype::Bf16),
                false,
                Activation::None,
                QForm::VECTOR,
            )?,
            matrix,
            norm_plain: Norm::wide(&libraries.norm, NormOptions { kind, residual: false, write_sum: false })?,
            norm_residual: Norm::wide(&libraries.norm, NormOptions { kind, residual: true, write_sum: true })?,
            norm_head: Norm::new(&libraries.norm, NormOptions { kind, residual: false, write_sum: false })?,
            attention: Attention::new(
                &libraries.attention,
                ATTENTION_HEAD_DIM,
                AttentionOptions { form: Form::MEASURED, ..AttentionOptions::default() },
            )?,
        })
    }
}

// --- The pass ---------------------------------------------------------------------------

/// The operands of one norm: the input, an optional residual, the scale,
/// the output and the optional sum output.
#[derive(Clone, Copy)]
struct NormIo<'b> {
    x: Operand<'b>,
    residual: Option<&'b Buffer>,
    gamma: &'b Buffer,
    y: &'b Buffer,
    sum: Option<&'b Buffer>,
}

impl<'b> NormIo<'b> {
    fn plain(x: Operand<'b>, gamma: &'b Buffer, y: &'b Buffer) -> Self {
        NormIo { x, residual: None, gamma, y, sum: None }
    }
}

fn encode_norm(encoder: &mut Encoder<'_>, pipeline: &Norm<'_>, shape: &NormShape, io: NormIo<'_>) -> Result<(), Error> {
    pipeline.encode(
        encoder.pass(Stage::Norm)?,
        shape,
        &NormOperands {
            x: io.x,
            residual: io.residual.map(Operand::whole),
            gamma: Operand::whole(io.gamma),
            beta: None,
            y: Operand::whole(io.y),
            sum: io.sum.map(Operand::whole),
        },
    )
}

/// One model at one size: its shape, weights, caches, workspace and pipelines.
struct Forward<'a> {
    shape: &'a DecoderShape,
    weights: &'a Weights,
    caches: &'a [KvCache],
    workspace: &'a Workspace,
    pipelines: &'a Pipelines<'a>,
    cache_tokens: u32,
}

impl Forward<'_> {
    /// Encodes y = x · Wᵀ (`SiLU` fused when `silu`) for `m` rows: the vector
    /// form for one row, the matrix form otherwise.
    fn product(
        &self,
        encoder: &mut Encoder<'_>,
        m: u32,
        map: &Map,
        x: Operand<'_>,
        y: &Buffer,
        silu: bool,
    ) -> Result<(), Error> {
        let pass = encoder.pass(map.stage)?;
        let activation = usize::from(silu);
        let operands = QLinearOperands {
            x,
            w: Operand::whole(&map.w),
            params: map.params.as_ref().map(Operand::whole),
            bias: None,
            y: Operand::whole(y),
        };
        if m == 1 {
            return self.pipelines.vector[activation].encode(pass, &QLinearShape::packed(1, map.n, map.k), &operands);
        }
        let filling = usize::from(Tile::for_shape(m, map.n) == Tile::DEFAULT);
        match &self.pipelines.matrix {
            MatrixProducts::Dense(linear) => linear[filling][activation].encode(
                pass,
                &LinearShape::packed(m, map.n, map.k),
                x,
                Operand::whole(&map.w),
                None,
                Operand::whole(y),
            ),
            MatrixProducts::Quantised(qlinear) => {
                qlinear[filling][activation].encode(pass, &QLinearShape::packed(m, map.n, map.k), &operands)
            }
        }
    }

    /// The attention block for `m` rows: the projections, the per-head norms
    /// of qwen3.5, the attention (its stand-in over cache `cache_index` for
    /// one row), the output projection into `o`. Returns the dispatches.
    fn encode_attention_block(
        &self,
        encoder: &mut Encoder<'_>,
        m: u32,
        a: &AttentionWeights,
        cache_index: usize,
    ) -> Result<usize, Error> {
        let (shape, ws, pipelines) = (self.shape, self.workspace, self.pipelines);
        let eps = shape.eps as f32;
        let mut dispatches = 4;
        self.product(encoder, m, &a.q, Operand::whole(&ws.h), &ws.q, false)?;
        self.product(encoder, m, &a.k, Operand::whole(&ws.h), &ws.k, false)?;
        self.product(encoder, m, &a.v, Operand::whole(&ws.h), &ws.v, false)?;
        if let (Some(q_norm), Some(k_norm)) = (&a.q_norm, &a.k_norm) {
            // Per-head norms over the queries (the gate half of a row too,
            // which costs more, not less) and the keys.
            let q_rows = NormShape::packed(m * shape.q_width() / shape.head_dim, shape.head_dim, eps);
            let k_rows = NormShape::packed(m * shape.kv_heads, shape.head_dim, eps);
            encode_norm(encoder, &pipelines.norm_head, &q_rows, NormIo::plain(Operand::whole(&ws.q), q_norm, &ws.q))?;
            encode_norm(encoder, &pipelines.norm_head, &k_rows, NormIo::plain(Operand::whole(&ws.k), k_norm, &ws.k))?;
            dispatches += 2;
        }
        if m == 1 {
            // The stand-in over the cache (module header).
            let cache = &self.caches[cache_index];
            let kv_width = shape.kv_width();
            let pass = encoder.pass(Stage::Attention)?;
            let operands = |x, w, y| QLinearOperands { x, w, params: None, bias: None, y };
            pipelines.vector_cache.encode(
                pass,
                &QLinearShape::packed(1, self.cache_tokens, kv_width),
                &operands(Operand::whole(&ws.k), Operand::whole(&cache.k), Operand::whole(&ws.scores)),
            )?;
            pipelines.vector_cache.encode(
                pass,
                &QLinearShape::packed(1, kv_width, self.cache_tokens),
                &operands(Operand::whole(&ws.scores), Operand::whole(&cache.v_t), Operand::whole(&ws.attention)),
            )?;
            dispatches += 2;
        } else {
            pipelines.attention.encode(
                encoder.pass(Stage::Attention)?,
                &shape.attention_shape(m),
                &AttentionOperands {
                    q: Operand::whole(&ws.q),
                    k: Operand::whole(&ws.k),
                    v: Operand::whole(&ws.v),
                    o: Operand::whole(&ws.attention),
                    extents: Operand::whole(&ws.extents),
                    scratch: None,
                },
            )?;
            dispatches += 1;
        }
        self.product(encoder, m, &a.o, Operand::whole(&ws.attention), &ws.o, false)?;
        Ok(dispatches)
    }

    /// The linear-attention block for `m` rows: the projections, the norm's
    /// stand-in, the output projection into `o`. Returns the dispatches.
    fn encode_linear_block(
        &self,
        encoder: &mut Encoder<'_>,
        m: u32,
        l: &LinearAttentionWeights,
    ) -> Result<usize, Error> {
        let (shape, ws, pipelines) = (self.shape, self.workspace, self.pipelines);
        let linear = shape.linear.expect("a linear-attention layer has its shape");
        self.product(encoder, m, &l.qkv, Operand::whole(&ws.h), &ws.qkv, false)?;
        self.product(encoder, m, &l.z, Operand::whole(&ws.h), &ws.z, false)?;
        self.product(encoder, m, &l.b, Operand::whole(&ws.h), &ws.ba, false)?;
        self.product(encoder, m, &l.a, Operand::whole(&ws.h), &ws.ba, false)?;
        // The gated norm's stand-in over the value heads.
        let head_rows = NormShape::packed(m * linear.value_heads, linear.value_dim, shape.eps as f32);
        encode_norm(
            encoder,
            &pipelines.norm_head,
            &head_rows,
            NormIo::plain(Operand::whole(&ws.z), &l.head_norm, &ws.z),
        )?;
        self.product(encoder, m, &l.out, Operand::whole(&ws.z), &ws.o, false)?;
        Ok(6)
    }

    /// Encodes one pass over `m` tokens (1: the decoding step over the cache;
    /// more: the prompt pass) and returns the number of dispatches.
    fn encode(&self, encoder: &mut Encoder<'_>, m: u32) -> Result<usize, Failure> {
        if m > self.workspace.tokens {
            return Err(failure(format!("{m} tokens exceed the workspace of {}", self.workspace.tokens)));
        }
        let (shape, ws, pipelines) = (self.shape, self.workspace, self.pipelines);
        let eps = shape.eps as f32;
        let norm_shape = NormShape::packed(m, shape.width, eps);
        let mut dispatches = 1usize;
        let mut stream = 0;
        let mut cache_index = 0;

        let first = NormIo::plain(Operand::whole(&ws.stream[0]), &self.weights.final_norm, &ws.h);
        encode_norm(encoder, &pipelines.norm_plain, &norm_shape, first)?;
        for layer in &self.weights.layers {
            // The block: its input is h, its output lands in o.
            dispatches += match &layer.block {
                BlockWeights::Attention(a) => {
                    cache_index += 1;
                    self.encode_attention_block(encoder, m, a, cache_index - 1)?
                }
                BlockWeights::Linear(l) => self.encode_linear_block(encoder, m, l)?,
            };
            // The residual stream alternates between the two stream buffers.
            let (carried, next) = (&ws.stream[stream], &ws.stream[1 - stream]);
            let io = NormIo {
                residual: Some(carried),
                sum: Some(next),
                ..NormIo::plain(Operand::whole(&ws.o), &layer.norm1, &ws.h)
            };
            encode_norm(encoder, &pipelines.norm_residual, &norm_shape, io)?;
            stream = 1 - stream;
            self.product(encoder, m, &layer.gate, Operand::whole(&ws.h), &ws.gate, true)?;
            self.product(encoder, m, &layer.up, Operand::whole(&ws.h), &ws.up, false)?;
            self.product(encoder, m, &layer.down, Operand::whole(&ws.gate), &ws.down, false)?;
            let (carried, next) = (&ws.stream[stream], &ws.stream[1 - stream]);
            let io = NormIo {
                residual: Some(carried),
                sum: Some(next),
                ..NormIo::plain(Operand::whole(&ws.down), &layer.norm2, &ws.h)
            };
            encode_norm(encoder, &pipelines.norm_residual, &norm_shape, io)?;
            stream = 1 - stream;
            dispatches += 5;
        }
        // The final norm and the lm head over the last row alone: a decoder
        // needs the logits of the last position only.
        let last = Operand { buffer: &ws.stream[stream], offset: (m as usize - 1) * shape.width as usize * 4 };
        let final_io = NormIo::plain(last, &self.weights.final_norm, &ws.h);
        encode_norm(encoder, &pipelines.norm_plain, &NormShape::packed(1, shape.width, eps), final_io)?;
        self.product(encoder, 1, &self.weights.lm_head, Operand::whole(&ws.h), &ws.logits, false)?;
        dispatches += 2;
        Ok(dispatches)
    }

    /// Whether every logit the last pass wrote is finite.
    fn logits_finite(&self) -> bool {
        // SAFETY: the caller waited for the pass that wrote the buffer.
        let bytes = unsafe { self.workspace.logits.bytes() };
        bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .all(f32::is_finite)
    }
}

// --- Timing -------------------------------------------------------------------------------

/// One run of `tokens` decoding steps, each its own command buffer waited
/// for before the next: the wall seconds, the GPU seconds and the
/// dispatches per token.
fn time_decode(device: &Device, forward: &Forward<'_>, tokens: usize) -> Result<(f64, f64, usize), Failure> {
    let mut gpu_seconds = [0.0; 5];
    let mut dispatches = 0;
    let started = Instant::now();
    for _ in 0..tokens {
        let mut encoder = Encoder::new(device, Mode::Batch);
        dispatches = forward.encode(&mut encoder, 1)?;
        encoder.commit()?;
        encoder.wait_all(&mut gpu_seconds)?;
    }
    Ok((started.elapsed().as_secs_f64(), gpu_seconds.iter().sum(), dispatches))
}

/// One pass over `m` tokens in `mode`: the wall seconds and the GPU seconds
/// by stage.
fn time_pass(device: &Device, forward: &Forward<'_>, m: u32, mode: Mode) -> Result<(f64, [f64; 5]), Failure> {
    let mut gpu_seconds = [0.0; 5];
    let started = Instant::now();
    let mut encoder = Encoder::new(device, mode);
    forward.encode(&mut encoder, m)?;
    encoder.commit()?;
    encoder.wait_all(&mut gpu_seconds)?;
    Ok((started.elapsed().as_secs_f64(), gpu_seconds))
}

/// The streaming read the vector form achieves alone on this machine: one
/// bf16 table of `rows` × `width`, read by `PROBE_DISPATCHES` products each
/// in its own command buffer, the median GB/s.
fn probe_streaming_read(device: &Device, libraries: &Libraries, rows: u32, width: u32) -> Result<Json, Failure> {
    let mut random = Random::new(0x5eed_b0be);
    let table = encoders::random_table(device, &mut random, WeightDtype::Bf16, rows as usize * width as usize, 1.0)?;
    let x = encoders::random_table(device, &mut random, WeightDtype::F32, width as usize, 1.0)?;
    let y = device.new_buffer(rows as usize * 4)?;
    let pipeline = QLinear::new(
        &libraries.qlinear,
        WeightFormat::Dense(WeightDtype::Bf16),
        false,
        Activation::None,
        QForm::VECTOR,
    )?;
    let mut samples = Vec::new();
    for _ in 0..2 + PROBE_DISPATCHES {
        let mut pass = device.begin_pass()?;
        pipeline.encode(
            &mut pass,
            &QLinearShape::packed(1, rows, width),
            &QLinearOperands {
                x: Operand::whole(&x),
                w: Operand::whole(&table),
                params: None,
                bias: None,
                y: Operand::whole(&y),
            },
        )?;
        samples.push(pass.commit()?.wait()?);
    }
    let seconds = median(&samples[2..]);
    let bytes = table.len() as f64;
    Ok(Json::object([
        ("table_bytes", Json::from(table.len())),
        ("shape", Json::from(format!("{rows} × {width} bf16"))),
        ("dispatches", Json::from(PROBE_DISPATCHES)),
        ("gpu_seconds_median", Json::from(seconds)),
        ("gb_per_second", Json::from(bytes / seconds / 1e9)),
        (
            "how",
            Json::from(
                "the vector form of qlinear on one bf16 table that exceeds the chip's cache, two warm-up dispatches, the median GPU time of the rest; what one streaming read achieves on this machine, against which the decoding bound's achieved rate is read",
            ),
        ),
    ]))
}

/// The nominal memory bandwidth of the chip, from Apple's specifications,
/// by the GPU's name; `None` for a chip not in the table.
fn nominal_bandwidth(gpu: &str) -> Option<f64> {
    // Apple's technical specifications of the M1 and M2 families, GB/s of
    // unified memory; the reference machine is the M2 Max. The longer
    // names stand first, so that "M2" does not match "M2 Max".
    let table: [(&str, f64); 8] = [
        ("M1 Ultra", 800.0),
        ("M1 Max", 400.0),
        ("M1 Pro", 200.0),
        ("M1", 68.25),
        ("M2 Ultra", 800.0),
        ("M2 Max", 400.0),
        ("M2 Pro", 200.0),
        ("M2", 100.0),
    ];
    table.iter().find(|(name, _)| gpu.contains(name)).map(|(_, gb)| gb * 1e9)
}

// --- The baseline -------------------------------------------------------------------------

/// The rung of a baseline record: the bits per weight its configuration
/// runs at, 16 for bf16.
fn rung_of(record: &Json) -> Option<u32> {
    let configuration = record.get("configuration").and_then(Json::as_str)?;
    let quantisation = record
        .get("project_details")
        .and_then(|details| details.get("quantisation"))
        .and_then(Json::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let name = if record.get("project").and_then(Json::as_str) == Some("ollama") {
        quantisation.as_str()
    } else {
        configuration
    };
    if name.contains("bf16") || name.contains("f16") {
        Some(16)
    } else if name.starts_with("q8") || name.contains("fp8") {
        Some(8)
    } else if name.starts_with("q4") || name.contains("fp4") {
        Some(4)
    } else {
        None
    }
}

/// The figures of one timed baseline record, as the step-19 report derived
/// them (module header).
fn baseline_record(root: &Path, path: &Path, record: &Json) -> Result<Json, Failure> {
    let median_seconds = record.number("median_seconds").map_err(failure)?;
    let project = record.string("project").map_err(failure)?;
    let first_piece: Vec<f64> = record
        .get("first_piece_seconds")
        .and_then(|value| value.get("per_request"))
        .and_then(Json::as_array)
        .map(|items| items.iter().filter_map(Json::as_f64).collect())
        .unwrap_or_default();
    let runs = record.array("runs").map_err(failure)?;
    let first_run = runs.first().ok_or_else(|| failure(format!("{}: no run", path.display())))?;
    let requests = first_run.array("requests").map_err(failure)?;
    let sum_of =
        |key: &str| requests.iter().filter_map(|request| request.get(key)).filter_map(Json::as_f64).sum::<f64>();
    let (generated, prompt) = (sum_of("generated_tokens"), sum_of("prompt_tokens"));
    let prefill_bound: f64 = first_piece.iter().sum();
    let generation_only = median_seconds - prefill_bound;
    let relative = path.strip_prefix(root).unwrap_or(path).to_string_lossy().to_string();
    let cached = project == "ollama";
    Ok(Json::object([
        ("project", Json::from(project)),
        ("configuration", Json::from(record.string("configuration").map_err(failure)?)),
        ("median_seconds", Json::from(median_seconds)),
        ("spread_seconds", Json::from(record.number("spread_seconds").map_err(failure)?)),
        ("runs", Json::from(record.array("run_seconds").map_err(failure)?.len())),
        ("record", Json::from(relative)),
        ("first_piece_seconds_per_request", Json::from(first_piece)),
        ("prefill_bound_seconds", Json::from(prefill_bound)),
        ("generation_only_seconds", Json::from(generation_only)),
        ("generated_tokens_per_run", Json::from(generated)),
        ("prompt_tokens_per_run", Json::from(prompt)),
        ("generation_tokens_per_second", Json::from(generated / generation_only)),
        ("prefill_tokens_per_second_at_least", Json::from(prompt / prefill_bound)),
        ("prompt_cached", Json::from(cached)),
        (
            "how",
            Json::from(if cached {
                "the step-19 report's derivation: the sum of the per-request times to the first piece bounds the prefill, the median minus it is the generation-only time; Ollama's timed runs were served from the server's prompt cache (finding 4 of the report), so its first-piece times are cache hits and its generation-only time is nearly the whole median"
            } else {
                "the step-19 report's derivation: the sum of the per-request times to the first piece bounds the prefill from above (it holds one generated token per request), the median minus it is the generation-only time, and the generated tokens over that time are the generation-only tokens per second"
            }),
        ),
    ]))
}

/// The fastest timed baseline record of a model at `bits`.
fn baseline_at_rung(root: &Path, dir: &str, bits: u32) -> Result<Option<Json>, Failure> {
    let directory = root.join("bench/results/baseline").join(dir);
    let Ok(entries) = std::fs::read_dir(&directory) else { return Ok(None) };
    let mut paths: Vec<_> = entries.filter_map(Result::ok).map(|entry| entry.path()).collect();
    paths.sort();
    let mut best: Option<(f64, Json)> = None;
    for path in paths {
        if path.extension().is_none_or(|extension| extension != "json") {
            continue;
        }
        let (record, _) = read_json(&path)?;
        if record.get("status").and_then(Json::as_str) != Some("timed") || rung_of(&record) != Some(bits) {
            continue;
        }
        let median_seconds = record.number("median_seconds").map_err(failure)?;
        if best.as_ref().is_some_and(|(fastest, _)| median_seconds >= *fastest) {
            continue;
        }
        best = Some((median_seconds, baseline_record(root, &path, &record)?));
    }
    Ok(best.map(|(_, record)| record))
}

// --- The run ------------------------------------------------------------------------------

/// What every size of one model shares.
struct ModelRun<'a> {
    device: &'a Device,
    libraries: &'a Libraries,
    root: &'a Path,
    shape: &'a DecoderShape,
    requests: &'a [GenerationRequest],
    nominal: Option<f64>,
    /// What the streaming-read probe achieved, bytes per second.
    probe: f64,
    options: &'a Options,
}

/// The decoding figures of one size.
struct DecodeResult {
    walls: Vec<f64>,
    gpus: Vec<f64>,
    dispatches: usize,
    stages: [f64; 5],
    logits_finite: bool,
}

impl DecodeResult {
    fn tokens_per_second(&self) -> Vec<f64> {
        self.walls.iter().map(|wall| DECODE_TOKENS as f64 / wall).collect()
    }

    fn seconds_per_token_median(&self) -> f64 {
        median(&self.walls) / DECODE_TOKENS as f64
    }

    fn to_json(&self, bytes_per_token: usize, run: &ModelRun<'_>) -> Json {
        let seconds_per_token = self.seconds_per_token_median();
        let achieved = bytes_per_token as f64 / seconds_per_token;
        Json::object([
            ("tokens_per_pass", Json::from(DECODE_TOKENS)),
            ("passes", Json::from(self.walls.len())),
            ("pass_seconds", Json::from(self.walls.clone())),
            ("gpu_seconds", Json::from(self.gpus.clone())),
            ("tokens_per_second_passes", Json::from(self.tokens_per_second())),
            ("tokens_per_second_median", Json::from(1.0 / seconds_per_token)),
            ("tokens_per_second_spread", Json::from(spread(&self.tokens_per_second()))),
            ("seconds_per_token_median", Json::from(seconds_per_token)),
            ("gpu_seconds_per_token_median", Json::from(median(&self.gpus) / DECODE_TOKENS as f64)),
            ("dispatches_per_token", Json::from(self.dispatches)),
            ("achieved_bytes_per_second", Json::from(achieved)),
            ("share_of_nominal_bandwidth", Json::from(run.nominal.map(|nominal| achieved / nominal))),
            ("share_of_probe_bandwidth", Json::from(achieved / run.probe)),
            ("memory_bound_tokens_per_second", Json::from(run.probe / bytes_per_token as f64)),
            (
                "memory_bound_how",
                Json::from(
                    "the bytes per token over what the streaming-read probe achieved: the rate this machine's memory allows for these bytes, above the measured rate by the dispatch overhead and the ramp of the small products; a lead is ruled out at a weight size when even this rate is below the baseline's",
                ),
            ),
            ("stages_one_token", crate::stage_record(&self.stages)),
            ("logits_finite", Json::from(self.logits_finite)),
        ])
    }
}

/// The prompt-pass figures of one request at one size.
struct PromptResult {
    id: String,
    tokens: u32,
    walls: Vec<f64>,
    gpus: Vec<f64>,
    stages: [f64; 5],
}

impl PromptResult {
    fn to_json(&self) -> Json {
        Json::object([
            ("id", Json::from(self.id.as_str())),
            ("prompt_tokens", Json::from(self.tokens)),
            ("pass_seconds", Json::from(self.walls.clone())),
            ("seconds_median", Json::from(median(&self.walls))),
            ("spread_seconds", Json::from(spread(&self.walls))),
            ("gpu_seconds_median", Json::from(median(&self.gpus))),
            ("tokens_per_second", Json::from(f64::from(self.tokens) / median(&self.walls))),
            ("stages", crate::stage_record(&self.stages)),
        ])
    }
}

/// Times the decoding step: warm-up passes, then the timed passes, then one
/// token in stage mode for the split.
fn time_decoding(run: &ModelRun<'_>, forward: &Forward<'_>, label: &str) -> Result<DecodeResult, Failure> {
    let options = run.options;
    let mut decode =
        DecodeResult { walls: Vec::new(), gpus: Vec::new(), dispatches: 0, stages: [0.0; 5], logits_finite: true };
    for pass in 0..options.warm_up + options.passes {
        let (wall, gpu, dispatches) = time_decode(run.device, forward, DECODE_TOKENS)?;
        decode.dispatches = dispatches;
        if pass == 0 {
            decode.logits_finite = forward.logits_finite();
            if !decode.logits_finite {
                eprintln!("  {label}: the logits are not finite");
            }
        }
        if pass >= options.warm_up {
            decode.walls.push(wall);
            decode.gpus.push(gpu);
        }
        eprintln!(
            "  {label}: decode pass {} {:.1} tokens/s ({:.4} s wall, {:.4} s GPU for {DECODE_TOKENS} tokens, {dispatches} dispatches per token){}",
            pass + 1,
            DECODE_TOKENS as f64 / wall,
            wall,
            gpu,
            if pass < options.warm_up { " (warm-up)" } else { "" }
        );
    }
    let (_, stages) = time_pass(run.device, forward, 1, Mode::Stage)?;
    decode.stages = stages;
    Ok(decode)
}

/// Times the prompt pass of every request: warm-up passes, then the timed
/// passes, then one pass per request in stage mode for the split.
fn time_prompts(run: &ModelRun<'_>, forward: &Forward<'_>, label: &str) -> Result<Vec<PromptResult>, Failure> {
    let options = run.options;
    let mut prompts: Vec<PromptResult> = run
        .requests
        .iter()
        .map(|request| PromptResult {
            id: request.id.clone(),
            tokens: request.prompt_tokens,
            walls: Vec::new(),
            gpus: Vec::new(),
            stages: [0.0; 5],
        })
        .collect();
    for pass in 0..options.warm_up + options.prompt_passes {
        for (request, result) in run.requests.iter().zip(&mut prompts) {
            let (wall, gpu) = time_pass(run.device, forward, request.prompt_tokens, Mode::Batch)?;
            let gpu: f64 = gpu.iter().sum();
            if pass >= options.warm_up {
                result.walls.push(wall);
                result.gpus.push(gpu);
            }
            eprintln!(
                "  {label}: prompt pass {} {} ({} tokens) {:.3} s wall, {:.3} s GPU{}",
                pass + 1,
                request.id,
                request.prompt_tokens,
                wall,
                gpu,
                if pass < options.warm_up { " (warm-up)" } else { "" }
            );
        }
    }
    for (request, result) in run.requests.iter().zip(&mut prompts) {
        let (_, stages) = time_pass(run.device, forward, request.prompt_tokens, Mode::Stage)?;
        result.stages = stages;
    }
    Ok(prompts)
}

/// The weights, caches, workspace and pipelines of one model at one size.
struct Built<'a> {
    weights: Weights,
    caches: Vec<KvCache>,
    workspace: Workspace,
    pipelines: Pipelines<'a>,
}

impl<'a> Built<'a> {
    fn new(run: &ModelRun<'a>, format: WeightFormat, cache_tokens: u32, label: &str) -> Result<Built<'a>, Failure> {
        let (device, shape) = (run.device, run.shape);
        eprintln!("  {label}: building the weights");
        let started = Instant::now();
        let weights = Weights::random(device, shape, format)?;
        let mut random = Random::new(0x5eed_cac4);
        let caches = (0..shape.attention_layers())
            .map(|_| KvCache::random(device, &mut random, cache_tokens, shape.kv_width()))
            .collect::<Result<Vec<_>, _>>()?;
        let built = Built {
            weights,
            caches,
            workspace: Workspace::new(device, shape, cache_tokens, cache_tokens)?,
            pipelines: Pipelines::new(run.libraries, format)?,
        };
        eprintln!(
            "  {label}: {:.2} GB of weights, {:.2} GB of cache for {cache_tokens} tokens, built in {:.1} s",
            built.weights.bytes() as f64 / 1e9,
            built.cache_bytes() as f64 / 1e9,
            started.elapsed().as_secs_f64()
        );
        Ok(built)
    }

    fn cache_bytes(&self) -> usize {
        self.caches.iter().map(KvCache::bytes).sum()
    }
}

/// Times one model at one size and returns the size's record.
fn bound_size(run: &ModelRun<'_>, format: WeightFormat) -> Result<Json, Failure> {
    let (shape, requests) = (run.shape, run.requests);
    let label = format!("{} at {}", shape.name, format.name());
    let cache_tokens = requests.iter().map(|request| request.prompt_tokens).max().expect("a request");
    let max_tokens = requests.iter().map(|request| request.max_tokens).max().expect("a request");
    let generated_per_run: f64 = requests.iter().map(|request| f64::from(request.max_tokens)).sum();
    let built = Built::new(run, format, cache_tokens, &label)?;
    let (weights, cache_bytes) = (&built.weights, built.cache_bytes());
    let forward = Forward {
        shape,
        weights,
        caches: &built.caches,
        workspace: &built.workspace,
        pipelines: &built.pipelines,
        cache_tokens,
    };
    let bytes_per_token = weights.bytes() + cache_bytes;

    let decode = time_decoding(run, &forward, &label)?;
    let seconds_per_token = decode.seconds_per_token_median();
    eprintln!(
        "  {label}: decode bound {:.1} tokens/s, {:.3} GB per token, {:.0} GB/s achieved, memory bound {:.1} tokens/s",
        1.0 / seconds_per_token,
        bytes_per_token as f64 / 1e9,
        bytes_per_token as f64 / seconds_per_token / 1e9,
        run.probe / bytes_per_token as f64
    );
    let prompts = time_prompts(run, &forward, &label)?;
    let prompt_set_seconds: f64 = prompts.iter().map(|result| median(&result.walls)).sum();
    let set_bound = prompt_set_seconds + generated_per_run * seconds_per_token;

    let bits = if format.is_quantised() { format.bits() } else { 16 };
    let baseline = baseline_at_rung(run.root, &shape.dir, bits)?;
    let number = |key: &str| baseline.as_ref().and_then(|record| record.get(key)).and_then(Json::as_f64);
    let baseline_generation = number("generation_tokens_per_second");
    let baseline_prefill = number("prefill_bound_seconds");
    let baseline_median = number("median_seconds");
    eprintln!(
        "  {label}: prompt pass {prompt_set_seconds:.3} s per set, set bound {set_bound:.1} s; baseline {}",
        baseline.as_ref().map_or("none at this rung".to_string(), |record| format!(
            "{} {} {:.1} s median, {:.1} tokens/s generation-only",
            record.get("project").and_then(Json::as_str).unwrap_or("?"),
            record.get("configuration").and_then(Json::as_str).unwrap_or("?"),
            baseline_median.unwrap_or(f64::NAN),
            baseline_generation.unwrap_or(f64::NAN)
        ))
    );

    Ok(Json::object([
        ("format", Json::from(format.name())),
        ("bits_per_weight", Json::from(if format.is_quantised() { f64::from(format.bits()) + 0.5 } else { 16.0 })),
        ("weights_bytes", Json::from(weights.bytes())),
        ("kv_cache_bytes", Json::from(cache_bytes)),
        ("kv_cache_tokens", Json::from(cache_tokens)),
        ("bytes_per_token", Json::from(bytes_per_token)),
        ("decode", decode.to_json(bytes_per_token, run)),
        (
            "prompt_pass",
            Json::object([
                ("passes", Json::from(run.options.prompt_passes)),
                ("requests", Json::from(prompts.iter().map(PromptResult::to_json).collect::<Vec<_>>())),
                ("set_seconds", Json::from(prompt_set_seconds)),
            ]),
        ),
        (
            "set_bound",
            Json::object([
                ("generated_tokens_per_run", Json::from(generated_per_run)),
                ("seconds", Json::from(set_bound)),
                (
                    "how",
                    Json::from(
                        "the prompt passes of the set plus the generated tokens at the decoding bound: a lower bound on asima's time per run at this weight size with these kernels",
                    ),
                ),
            ]),
        ),
        ("baseline_fastest_at_rung", Json::from(baseline)),
        (
            "against_baseline",
            Json::object([
                (
                    "decode_over_baseline_generation_tokens_per_second",
                    Json::from(baseline_generation.map(|rate| (1.0 / seconds_per_token) / rate)),
                ),
                (
                    "prompt_set_over_baseline_prefill_bound",
                    Json::from(baseline_prefill.map(|prefill| prompt_set_seconds / prefill)),
                ),
                ("set_bound_over_baseline_median", Json::from(baseline_median.map(|baseline| set_bound / baseline))),
            ]),
        ),
        ("leaves_out", Json::from(shape.leaves_out(cache_tokens, max_tokens))),
    ]))
}

/// Runs one model and returns its record.
fn bound_model(
    device: &Device,
    libraries: &Libraries,
    entry: &ModelEntry,
    bandwidth: (Option<f64>, f64),
    options: &Options,
) -> Result<Json, Failure> {
    let (nominal, probe) = bandwidth;
    let root = &options.root;
    let config_path = format!("models/{}/config.json", entry.dir);
    let (config, config_sha) = read_json(&root.join(&config_path))?;
    let shape = DecoderShape::read(entry, &config)?;
    let facts_path = format!("bench/requests/{}/facts.json", entry.dir);
    let (facts, facts_sha) = read_json(&root.join(&facts_path))?;
    let requests_path = format!("bench/requests/{}/requests.jsonl", entry.dir);
    let requests_file = read_file(&root.join(&requests_path))?;
    let requests = read_requests(&facts, &requests_file.text)?;
    eprintln!(
        "{}: {} layers ({} attention, {} linear attention) of {}, {} requests, prompts of {:?} tokens, {:?} generated",
        shape.name,
        shape.layers,
        shape.attention_layers(),
        shape.linear_layers(),
        shape.width,
        requests.len(),
        requests.iter().map(|request| request.prompt_tokens).collect::<Vec<_>>(),
        requests.iter().map(|request| request.max_tokens).collect::<Vec<_>>()
    );
    let run = ModelRun { device, libraries, root, shape: &shape, requests: &requests, nominal, probe, options };
    let mut sizes = Vec::new();
    for format in FORMATS {
        sizes.push(bound_size(&run, format)?);
    }
    let prompts = requests
        .iter()
        .map(|request| {
            Json::object([
                ("id", Json::from(request.id.as_str())),
                ("prompt_tokens", Json::from(request.prompt_tokens)),
                ("max_tokens", Json::from(request.max_tokens)),
            ])
        })
        .collect::<Vec<_>>();
    Ok(Json::object([
        ("model", Json::from(shape.name.as_str())),
        ("dir", Json::from(shape.dir.as_str())),
        ("config", file_record(&config_path, &config_sha)),
        ("shape", shape.to_json()),
        (
            "request_set",
            Json::object([
                ("facts", file_record(&facts_path, &facts_sha)),
                ("requests", file_record(&requests_path, &requests_file.sha256)),
                ("prompts", Json::from(prompts)),
            ]),
        ),
        ("sizes", Json::from(sizes)),
    ]))
}

/// The `method` member of the record.
fn method_record(options: &Options) -> Json {
    Json::object([
        ("warm_up_passes", Json::from(options.warm_up)),
        ("timed_passes", Json::from(options.passes)),
        ("prompt_passes", Json::from(options.prompt_passes)),
        ("decode_tokens_per_pass", Json::from(DECODE_TOKENS)),
        (
            "decode",
            Json::from(
                "one command buffer per token, committed and waited for before the next token is encoded, as a decoding loop that reads the logits must; the rate is tokens over the wall time of a pass, the median over the timed passes; every product of the token runs the vector form of qlinear, dense bf16 and quantised alike",
            ),
        ),
        (
            "prompt_pass",
            Json::from(
                "every request of the set at its reference prompt size as one sequence in one command buffer: the matrix form of qlinear (linear for bf16), attention_packed without a causal mask, the norms, the lm head for the last row; the median wall time per request over the timed passes, set_seconds their sum",
            ),
        ),
        (
            "statistic",
            Json::from(
                "median of the timed passes, spread as slowest minus fastest, as bench/harness/stats.py defines them",
            ),
        ),
        (
            "stages",
            Json::from(
                "GPU seconds of a separate pass with one command buffer per run of one stage; linear holds the products, attention the attention or its stand-in, norm the norms, pooling_head the lm head",
            ),
        ),
        ("gpu_seconds", Json::from("the sum over the command buffers of GPUEndTime minus GPUStartTime")),
    ])
}

/// The generation part: one bound per generative model and weight size.
pub fn run(options: &Options) -> Result<(), Failure> {
    let root = &options.root;
    let manifest_file = read_file(&root.join("bench/models.toml"))?;
    let entries: Vec<ModelEntry> = crate::manifest::read(&manifest_file.text)?
        .into_iter()
        .filter(|entry| entry.kind == "generate")
        .filter(|entry| options.models.is_empty() || options.models.contains(&entry.name))
        .collect();
    if entries.is_empty() {
        return Err("no generative model selected".into());
    }
    let device = Device::open()?;
    eprintln!("device: {}, Apple{} family", device.name(), device.gpu_family());
    let libraries = Libraries::compile(&device)?;
    let mut machine = crate::machine_record(&device);
    let nominal = nominal_bandwidth(&device.name());
    let probe = probe_streaming_read(&device, &libraries, 131_072, 4096)?;
    let probe_bytes_per_second = probe.get("gb_per_second").and_then(Json::as_f64).unwrap_or(f64::NAN) * 1e9;
    eprintln!(
        "streaming read probe: {:.0} GB/s; nominal {}",
        probe_bytes_per_second / 1e9,
        nominal.map_or("unknown for this chip".to_string(), |nominal| format!("{:.0} GB/s", nominal / 1e9))
    );
    if let Json::Object(members) = &mut machine {
        members.push((
            "memory_bandwidth".to_string(),
            Json::object([
                ("nominal_bytes_per_second", Json::from(nominal)),
                (
                    "nominal_source",
                    Json::from("Apple's technical specifications of the chip, by the GPU's name; not measured"),
                ),
                ("streaming_read_probe", probe),
            ]),
        ));
    }
    let date = crate::command_output("/bin/date", &["-u", "+%Y-%m-%dT%H:%M:%SZ"]);
    let commit = crate::command_output("git", &["-C", &root.to_string_lossy(), "rev-parse", "HEAD"]);

    let mut models = Vec::new();
    for entry in &entries {
        models.push(bound_model(&device, &libraries, entry, (nominal, probe_bytes_per_second), options)?);
    }
    let record = Json::object([
        ("schema", Json::from(1u32)),
        ("kind", Json::from("kernel_bound")),
        ("part", Json::from("generation")),
        ("date", Json::from(date)),
        (
            "reading",
            Json::from(
                "asima cannot decode faster than this with these kernels: per model and weight size, decode.tokens_per_second_median is the median rate of a synthetic decoding step with random weights that reads every weight once per token, an upper bound on the decoding rate; prompt_pass.set_seconds is the time of a synthetic prompt pass over every request of the frozen set, a lower bound on the prompt time with the exceptions each size's leaves_out names; baseline_fastest_at_rung is the fastest comparison project at the same bits per weight with the generation-only figures the step-19 report derived from its record",
            ),
        ),
        ("runtime_commit", Json::from(commit)),
        ("machine", machine),
        ("manifest", file_record("bench/models.toml", &manifest_file.sha256)),
        (
            "weight_layout",
            Json::object([
                ("group", Json::from(WeightFormat::GROUP)),
                (
                    "params",
                    Json::from(
                        "one fp16 scale and one fp16 offset per group, w = scale · code + offset; the layout runtime/gpu/kernels/qlinear.metal states",
                    ),
                ),
                (
                    "bits_per_weight",
                    Json::object([("bf16", Json::from(16.0)), ("q8", Json::from(8.5)), ("q4", Json::from(4.5))]),
                ),
            ]),
        ),
        ("method", method_record(options)),
        ("models", Json::from(models)),
    ]);
    if let Some(parent) = options.out.parent() {
        std::fs::create_dir_all(parent).map_err(|error| format!("{}: {error}", parent.display()))?;
    }
    std::fs::write(&options.out, record.to_pretty()).map_err(|error| format!("{}: {error}", options.out.display()))?;
    eprintln!("wrote {} with {} models at {} sizes each", options.out.display(), entries.len(), FORMATS.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rungs_are_read_off_the_configuration_or_ollamas_quantisation() {
        let record = |project: &str, configuration: &str, quantisation: &str| {
            Json::object([
                ("project", Json::from(project)),
                ("configuration", Json::from(configuration)),
                ("project_details", Json::object([("quantisation", Json::from(quantisation))])),
            ])
        };
        assert_eq!(rung_of(&record("llamacpp", "q4_k_m", "")), Some(4));
        assert_eq!(rung_of(&record("mlx", "q8_g64", "")), Some(8));
        assert_eq!(rung_of(&record("mlx", "bf16", "")), Some(16));
        assert_eq!(rung_of(&record("ollama", "default", "nvfp4")), Some(4));
        assert_eq!(rung_of(&record("ollama", "default", "Q4_K_M")), Some(4));
        assert_eq!(rung_of(&record("ollama", "default", "")), None);
        assert_eq!(rung_of(&record("llamacpp", "fp32", "")), None);
    }

    #[test]
    fn requests_join_the_facts_file_with_the_request_file() {
        let facts =
            Json::parse(r#"{"requests": [{"id": "g-001", "tokens": 1175}, {"id": "g-002", "tokens": 1184}]}"#).unwrap();
        let lines = "{\"id\": \"g-001\", \"max_tokens\": 1586}\n{\"id\": \"g-002\", \"max_tokens\": 1586}\n";
        let requests = read_requests(&facts, lines).unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[1].prompt_tokens, 1184);
        assert_eq!(requests[1].max_tokens, 1586);
        assert!(read_requests(&facts, "{\"id\": \"g-001\", \"max_tokens\": 1}\n").is_err(), "a request missing");
    }

    #[test]
    fn the_nominal_bandwidth_table_knows_the_reference_machine() {
        assert_eq!(nominal_bandwidth("Apple M2 Max"), Some(400e9));
        assert_eq!(nominal_bandwidth("Apple M2 Ultra"), Some(800e9));
        assert_eq!(nominal_bandwidth("Apple M2"), Some(100e9));
        assert_eq!(nominal_bandwidth("Apple M3 Max"), None);
    }
}

//! The encoder part of the kernel bound (plan step 23): the routines of
//! steps 21 and 22 assembled into a full forward pass with random weights at
//! the shape of one encoder model, run over the token lengths of that
//! model's frozen request set.
//!
//! # What runs
//!
//! Per packed batch, one command buffer (`### GPU routines` of the plan):
//! `embed_sum_norm`, then per layer the fused query-key-value product,
//! `attention_packed`, the output product, `norm_residual`, the up product
//! with the activation fused, the down product and the second
//! `norm_residual`; then `pool_normalise` for an embedder, the label product
//! for a token-label model, and pooling with the two dense products for the
//! pair classifier. The BERT family (BERT, XLM-RoBERTa, GTE) is post-norm
//! with `LayerNorm`, biases and GELU; the Qwen3 embedder is pre-norm with
//! RMS norm, no bias, `SiLU`, separate query, key and value products with the
//! per-head norms between them, and the residual stream carried through
//! `norm_residual`'s `write_sum`.
//!
//! # What the bound leaves out
//!
//! Tokenisation and every other CPU stage ([`ModelShape::leaves_out`] states
//! the per-model list that goes into the record). The weights are random at
//! the published precision: the time of a kernel does not depend on the
//! values, with one exception, the streaming attention's rescale, which is
//! skipped when no row maximum moved; the random weights are scaled so that
//! the activations stay of order one and the softmax is as mild as a real
//! model's.
//!
//! # The batch
//!
//! A request's texts are sorted by length and packed back to back
//! ([`Layout::Whole`]: the whole request as one batch) or cut into
//! sub-batches of a fixed number of sequences ([`Layout::Sorted`]). The
//! attention form of a batch follows the rule [`AttentionRule`] derived from
//! the sweep [`sweep_attention`] runs first: the tiled form up to a length,
//! the streaming form above and wherever the tiled scratch would exceed a cap.
//!
//! # The two paths (plan step 44)
//!
//! Step 23 bounded the fp32 path: fp32 activations, the weights at the
//! published precision. Since step 32 the runtime ships a measured path per
//! model (`PathOptions::measured` of `runtime/src/model/encoder_bert.rs`,
//! `DecoderQwen3::measured` for the Qwen3 embedder): fp16 activations with
//! the slices staged in half inside the products and the attention, and
//! the product weights copied to fp16 where the path copies them. The tool
//! asks the runtime which options the measured path takes for a shape
//! ([`PathChoice::measured`]) and times both paths with the same random
//! weights' values rounded to the path's weight type, so that the record
//! carries the bound of the path that ships beside the fp32 bound. The
//! routines' fp16 instantiations are the runtime's own, so the bound stays a
//! bound of asima's kernels and of nothing else.

use std::time::Instant;

use asima::gpu::reference::{f16_to_f32, f32_to_bf16, f32_to_f16};
use asima::gpu::routines::attention::{Attention, AttentionOperands, AttentionOptions, AttentionShape, Form};
use asima::gpu::routines::embed::{Embed, EmbedOperands, EmbedOptions, EmbedShape};
use asima::gpu::routines::linear::{Activation, Linear, LinearShape, Tile, WeightDtype};
use asima::gpu::routines::norm::{Norm, NormKind, NormOperands, NormOptions, NormShape};
use asima::gpu::routines::pool::{Pool, PoolOptions, PoolShape, Pooling};
use asima::gpu::routines::{Extent, Operand, Precision};
use asima::gpu::{Buffer, Device, Error, Library, Pass, SubmittedPass};
use asima::model::decoder_qwen3::DecoderQwen3;
use asima::model::encoder_bert::{BertShape, PathOptions, WeightCopy};

use crate::json::Json;
use crate::manifest::ModelEntry;

/// The error type of this module: the GPU layer's or a text.
pub type Failure = Box<dyn std::error::Error>;

fn failure(text: impl Into<String>) -> Failure {
    Box::<dyn std::error::Error>::from(text.into())
}

// --- The model shape -----------------------------------------------------------

/// The code path a model takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// BERT, XLM-RoBERTa and GTE: post-norm, `LayerNorm`, biases, GELU.
    Bert,
    /// Qwen3 as an embedder: pre-norm, RMS norm, no bias, `SiLU`, grouped keys.
    Qwen3,
}

/// The kind of the request set, `kind` of the manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Embeddings: pooling and unit length.
    Embed,
    /// One label per token: a label product over every row.
    LabelTokens,
    /// One label per pair: the first row, a dense product, the label product.
    LabelPairs,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Embed => "embed",
            Kind::LabelTokens => "label_tokens",
            Kind::LabelPairs => "label_pairs",
        }
    }
}

/// The shape of one encoder model, read from `models/<dir>/config.json` and
/// its manifest entry.
#[derive(Debug, Clone)]
pub struct ModelShape {
    /// The manifest name.
    pub name: String,
    /// The manifest directory.
    pub dir: String,
    /// The manifest architecture.
    pub architecture: String,
    /// The request kind.
    pub kind: Kind,
    /// The code path.
    pub family: Family,
    /// `num_hidden_layers`.
    pub layers: u32,
    /// `hidden_size`.
    pub width: u32,
    /// `num_attention_heads`.
    pub heads: u32,
    /// `num_key_value_heads`, or the heads.
    pub kv_heads: u32,
    /// `head_dim`, or the width over the heads.
    pub head_dim: u32,
    /// `intermediate_size`.
    pub intermediate: u32,
    /// `vocab_size`.
    pub vocab: u32,
    /// `max_position_embeddings`: the rows of the position table.
    pub positions: u32,
    /// `type_vocab_size`; 0 without a type table.
    pub type_rows: u32,
    /// Added to every position index: `pad_token_id + 1` for XLM-RoBERTa.
    pub position_offset: u32,
    /// `layer_norm_eps` or `rms_norm_eps`, as the file states it; the
    /// kernels take it as f32.
    pub eps: f64,
    /// Whether the positions are rotary in the model and absolute here.
    pub rotary: bool,
    /// The weight type, the manifest precision.
    pub dtype: WeightDtype,
    /// The pooling of an embedder or of the pair classifier.
    pub pooling: Option<Pooling>,
    /// The output width of an embedder.
    pub out_width: u32,
    /// The labels of a label model.
    pub labels: u32,
    /// The manifest token limit.
    pub token_limit: u32,
}

impl ModelShape {
    /// The shape from the manifest entry and the parsed `config.json`.
    pub fn read(entry: &ModelEntry, config: &Json) -> Result<ModelShape, Failure> {
        let number = |key: &str| config.number(key).map(|value| value as u32).map_err(failure);
        let kind = match entry.kind.as_str() {
            "embed" => Kind::Embed,
            "label_tokens" => Kind::LabelTokens,
            "label_pairs" => Kind::LabelPairs,
            other => return Err(failure(format!("{}: not an encoder kind: {other}", entry.name))),
        };
        let family = match entry.architecture.as_str() {
            "bert" | "xlm-roberta" | "gte" => Family::Bert,
            "qwen3" => Family::Qwen3,
            other => return Err(failure(format!("{}: no code path for the architecture {other}", entry.name))),
        };
        let dtype = match entry.precision.as_str() {
            "fp32" => WeightDtype::F32,
            "fp16" => WeightDtype::F16,
            "bf16" => WeightDtype::Bf16,
            other => return Err(failure(format!("{}: unknown precision {other}", entry.name))),
        };
        let heads = number("num_attention_heads")?;
        let width = number("hidden_size")?;
        let pooling = match (kind, entry.pooling.as_deref()) {
            (Kind::Embed, Some("mean")) => Some(Pooling::Mean),
            (Kind::Embed, Some("cls")) | (Kind::LabelPairs, _) => Some(Pooling::First),
            (Kind::Embed, Some("last_token")) => Some(Pooling::Last),
            (Kind::Embed, other) => {
                return Err(failure(format!("{}: unknown pooling {other:?}", entry.name)));
            }
            (Kind::LabelTokens, _) => None,
        };
        let labels = config.get("id2label").map_or(0, |labels| match labels {
            Json::Object(members) => members.len() as u32,
            _ => 0,
        });
        let position_type = config.get("position_embedding_type").and_then(Json::as_str).unwrap_or("absolute");
        let rotary = family == Family::Qwen3 || position_type == "rope";
        let position_offset = match entry.architecture.as_str() {
            "xlm-roberta" => number("pad_token_id")? + 1,
            _ => 0,
        };
        Ok(ModelShape {
            name: entry.name.clone(),
            dir: entry.dir.clone(),
            architecture: entry.architecture.clone(),
            kind,
            family,
            layers: number("num_hidden_layers")?,
            width,
            heads,
            kv_heads: config.get("num_key_value_heads").and_then(Json::as_f64).map_or(heads, |value| value as u32),
            head_dim: config.get("head_dim").and_then(Json::as_f64).map_or(width / heads, |value| value as u32),
            intermediate: number("intermediate_size")?,
            vocab: number("vocab_size")?,
            positions: number("max_position_embeddings")?,
            type_rows: if family == Family::Qwen3 { 0 } else { number("type_vocab_size")? },
            position_offset,
            eps: config
                .number(if family == Family::Qwen3 { "rms_norm_eps" } else { "layer_norm_eps" })
                .map_err(failure)?,
            rotary,
            dtype,
            pooling,
            out_width: entry.dimension.unwrap_or(width),
            labels,
            token_limit: entry.token_limit,
        })
    }

    fn norm_kind(&self) -> NormKind {
        match self.family {
            Family::Bert => NormKind::LayerNorm,
            Family::Qwen3 => NormKind::RmsNorm,
        }
    }

    fn activation(&self) -> Activation {
        match self.family {
            Family::Bert => Activation::Gelu,
            Family::Qwen3 => Activation::Silu,
        }
    }

    fn has_bias(&self) -> bool {
        self.family == Family::Bert
    }

    fn q_width(&self) -> u32 {
        self.heads * self.head_dim
    }

    fn kv_width(&self) -> u32 {
        self.kv_heads * self.head_dim
    }

    /// The shape as the record carries it.
    pub fn to_json(&self) -> Json {
        Json::object([
            ("architecture", Json::from(self.architecture.as_str())),
            ("kind", Json::from(self.kind.name())),
            ("layers", Json::from(self.layers)),
            ("hidden_size", Json::from(self.width)),
            ("heads", Json::from(self.heads)),
            ("kv_heads", Json::from(self.kv_heads)),
            ("head_dim", Json::from(self.head_dim)),
            ("intermediate_size", Json::from(self.intermediate)),
            ("vocab_size", Json::from(self.vocab)),
            ("positions", Json::from(self.positions)),
            ("type_rows", Json::from(self.type_rows)),
            ("position_offset", Json::from(self.position_offset)),
            ("positions_in_model", Json::from(if self.rotary { "rotary" } else { "absolute" })),
            ("norm", Json::from(format!("{:?}", self.norm_kind()))),
            ("eps", Json::from(self.eps)),
            ("activation", Json::from(format!("{:?}", self.activation()))),
            ("bias", Json::from(self.has_bias())),
            ("weights", Json::from(format!("{:?}", self.dtype).to_lowercase())),
            ("pooling", Json::from(self.pooling.map(|pooling| format!("{pooling:?}")))),
            ("out_width", Json::from(self.out_width)),
            ("labels", Json::from(self.labels)),
            ("token_limit", Json::from(self.token_limit)),
        ])
    }

    /// What this model's bound leaves out beside tokenisation, one line each.
    pub fn leaves_out(&self) -> Vec<String> {
        let mut out = vec![
            "tokenisation and every other CPU stage: sorting, packing, reading the result back".to_string(),
            "the weights are random at the published precision, not the model's".to_string(),
        ];
        if self.rotary {
            out.push(format!(
                "rotary positions (step 29): the bound looks up {} absolute positions in a table in their place",
                self.positions
            ));
        }
        match self.family {
            Family::Bert => {}
            Family::Qwen3 => {
                out.push("the causal mask (step 35): every query attends to every key of its sequence, which costs more than the causal form, not less".to_string());
                out.push("the gated MLP's elementwise product gate × up (step 49): the gate and up products run, the down product reads the gate alone".to_string());
                out.push("the embedding has no position table and no norm in the model; the bound runs the lookup through embed_sum_norm with a stand-in table and a unit LayerNorm, which costs more, not less".to_string());
            }
        }
        if self.kind == Kind::LabelPairs {
            out.push("the tanh between the two dense products of the classifier head".to_string());
        }
        if self.kind == Kind::LabelTokens {
            out.push("the softmax over the labels, which ax-k2-1 takes on the CPU".to_string());
        }
        out
    }
}

// --- The two paths -------------------------------------------------------------------

/// One path the tool times (module header, `# The two paths`): the
/// activation type, the type the product weights take, and the name the
/// record carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PathChoice {
    /// `fp32` or `measured`.
    pub name: &'static str,
    /// The type of every activation buffer.
    pub precision: Precision,
    /// The type of the product weights: the published one, or fp16 where
    /// the measured path copies them.
    pub weights: WeightDtype,
    /// Whether the three projections of a layer are one product (always,
    /// on the BERT family: the file's three tensors are fused by the copy
    /// the runtime makes; the Qwen3 path dispatches three).
    pub fused_projection: bool,
}

impl PathChoice {
    /// Step 23's path: fp32 activations, the weights at the published
    /// precision.
    pub fn fp32(shape: &ModelShape) -> PathChoice {
        PathChoice {
            name: "fp32",
            precision: Precision::F32,
            weights: shape.dtype,
            fused_projection: shape.family == Family::Bert,
        }
    }

    /// The path the runtime ships for `shape`, read from the runtime's own
    /// rule, so that the two never drift apart.
    pub fn measured(shape: &ModelShape) -> PathChoice {
        let bert = BertShape {
            width: shape.width,
            heads: shape.heads,
            head_dim: shape.head_dim,
            intermediate: shape.intermediate,
            layers: shape.layers,
            vocab: shape.vocab,
            positions: shape.positions,
            types: shape.type_rows.max(1),
            position_offset: shape.position_offset,
            eps: shape.eps as f32,
            activation: shape.activation(),
            dtype: shape.dtype,
        };
        let options = match shape.family {
            Family::Bert => PathOptions::measured(&bert),
            Family::Qwen3 => DecoderQwen3::measured(&bert),
        };
        let weights = match options.weights {
            WeightCopy::F16 => WeightDtype::F16,
            WeightCopy::None | WeightCopy::Aligned => shape.dtype,
        };
        PathChoice {
            name: "measured",
            precision: options.activations,
            weights,
            fused_projection: shape.family == Family::Bert,
        }
    }

    /// The bytes of one activation.
    fn element(self) -> usize {
        self.precision.size()
    }

    /// The path as the record carries it.
    pub fn to_json(self) -> Json {
        Json::object([
            ("name", Json::from(self.name)),
            ("activations", Json::from(format!("{:?}", self.precision).to_lowercase())),
            ("weights", Json::from(format!("{:?}", self.weights).to_lowercase())),
            ("projections", Json::from(if self.fused_projection { "fused" } else { "three" })),
        ])
    }
}

// --- The request set ----------------------------------------------------------------

/// The token lengths of one request set: one list of sequence lengths per
/// request, in request order.
#[derive(Debug, Clone)]
pub struct RequestSet {
    /// Per request, the length in tokens of each of its sequences.
    pub requests: Vec<Vec<u32>>,
    /// The counting rule the step-10 record states.
    pub counting_rule: String,
    /// The special tokens added to every length because the rule left them out.
    pub special_tokens_added: u32,
}

impl RequestSet {
    /// Reads the step-10 record `bench/reference/<dir>/request-lengths.json`:
    /// `requests[].per_item` is the per-sequence count under the record's
    /// `counting_rule`. A token-label set is counted without special tokens,
    /// and every window gets the two the model wraps it in, so two are added.
    pub fn read(record: &Json, kind: Kind) -> Result<RequestSet, Failure> {
        let counting_rule = record.string("counting_rule").map_err(failure)?.to_string();
        let special_tokens_added = match kind {
            Kind::LabelTokens => 2,
            Kind::Embed | Kind::LabelPairs => 0,
        };
        let mut requests = Vec::new();
        for request in record.array("requests").map_err(failure)? {
            let lengths: Vec<u32> = request
                .array("per_item")
                .map_err(failure)?
                .iter()
                .map(|item| item.as_f64().map(|value| value as u32 + special_tokens_added))
                .collect::<Option<_>>()
                .ok_or_else(|| failure("a per_item entry is not a number"))?;
            if lengths.is_empty() || lengths.contains(&0) {
                return Err(failure("a request with no sequence or an empty sequence"));
            }
            requests.push(lengths);
        }
        Ok(RequestSet { requests, counting_rule, special_tokens_added })
    }

    /// The sequences of the set.
    pub fn texts(&self) -> usize {
        self.requests.iter().map(Vec::len).sum()
    }

    /// The tokens of the set.
    pub fn tokens(&self) -> u64 {
        self.requests.iter().flatten().map(|&length| u64::from(length)).sum()
    }

    /// The longest sequence.
    pub fn longest(&self) -> u32 {
        self.requests.iter().flatten().copied().max().unwrap_or(0)
    }
}

/// How a request's sequences are cut into packed batches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// The whole request as one batch, sorted by length.
    Whole,
    /// Sorted by length and cut into batches of this many sequences.
    Sorted(u32),
}

impl Layout {
    /// The name the record carries.
    pub fn name(self) -> String {
        match self {
            Layout::Whole => "whole".to_string(),
            Layout::Sorted(size) => format!("sorted-s{size}"),
        }
    }
}

/// One packed batch: its sequence lengths in order and the derived extents.
#[derive(Debug, Clone)]
pub struct PackedBatch {
    /// The lengths, as packed.
    pub lengths: Vec<u32>,
    /// The extents, back to back from row 0.
    pub extents: Vec<Extent>,
    /// The rows.
    pub tokens: u32,
    /// The longest sequence.
    pub max_length: u32,
}

/// Packs every request of the set under `layout`.
pub fn pack(set: &RequestSet, layout: Layout) -> Vec<PackedBatch> {
    let mut batches = Vec::new();
    for lengths in &set.requests {
        let mut sorted = lengths.clone();
        sorted.sort_unstable();
        let size = match layout {
            Layout::Whole => sorted.len(),
            Layout::Sorted(size) => size as usize,
        };
        for chunk in sorted.chunks(size.max(1)) {
            let lengths = chunk.to_vec();
            batches.push(PackedBatch {
                extents: Extent::packed(&lengths),
                tokens: lengths.iter().sum(),
                max_length: lengths.iter().copied().max().unwrap_or(0),
                lengths,
            });
        }
    }
    batches
}

// --- Random data ------------------------------------------------------------------

/// xorshift64*, so a run is the same every time.
pub struct Random(u64);

impl Random {
    /// A generator from a seed.
    pub fn new(seed: u64) -> Self {
        Random(seed | 1)
    }

    /// The next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Uniform in [-scale, scale].
    pub fn uniform(&mut self, scale: f32) -> f32 {
        let unit = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        (2.0 * unit - 1.0) * scale
    }

    /// Uniform below `bound`.
    pub fn below(&mut self, bound: u32) -> u32 {
        (self.next_u64() % u64::from(bound.max(1))) as u32
    }

    /// Fills `bytes` with random bytes, eight at a time.
    pub fn fill_bytes(&mut self, bytes: &mut [u8]) {
        let mut chunks = bytes.chunks_exact_mut(8);
        for chunk in &mut chunks {
            chunk.copy_from_slice(&self.next_u64().to_ne_bytes());
        }
        let rest = chunks.into_remainder();
        if !rest.is_empty() {
            let word = self.next_u64().to_ne_bytes();
            rest.copy_from_slice(&word[..rest.len()]);
        }
    }
}

/// A buffer holding `bytes`.
pub(crate) fn bytes_of(device: &Device, bytes: &[u8]) -> Result<Buffer, Error> {
    let mut buffer = device.new_buffer(bytes.len().max(4))?;
    // SAFETY: no pass uses the fresh buffer.
    unsafe { buffer.bytes_mut()[..bytes.len()].copy_from_slice(bytes) };
    Ok(buffer)
}

/// A buffer of `count` values of `dtype`, uniform in [-scale, scale], written
/// straight into the shared storage.
pub(crate) fn random_table(
    device: &Device,
    random: &mut Random,
    dtype: WeightDtype,
    count: usize,
    scale: f32,
) -> Result<Buffer, Error> {
    let mut buffer = device.new_buffer((count * dtype.size()).max(4))?;
    // SAFETY: no pass uses the fresh buffer.
    let bytes = unsafe { buffer.bytes_mut() };
    match dtype {
        WeightDtype::F32 => {
            for chunk in bytes[..count * 4].chunks_exact_mut(4) {
                chunk.copy_from_slice(&random.uniform(scale).to_ne_bytes());
            }
        }
        WeightDtype::F16 => {
            for chunk in bytes[..count * 2].chunks_exact_mut(2) {
                chunk.copy_from_slice(&f32_to_f16(random.uniform(scale)).to_ne_bytes());
            }
        }
        WeightDtype::Bf16 => {
            for chunk in bytes[..count * 2].chunks_exact_mut(2) {
                chunk.copy_from_slice(&f32_to_bf16(random.uniform(scale)).to_ne_bytes());
            }
        }
    }
    Ok(buffer)
}

/// A buffer of `count` floats, all `value`.
pub(crate) fn constant_floats(device: &Device, count: usize, value: f32) -> Result<Buffer, Error> {
    let bytes: Vec<u8> = (0..count).flat_map(|_| value.to_ne_bytes()).collect();
    bytes_of(device, &bytes)
}

// --- The weights -------------------------------------------------------------------

/// A linear map's weight at the path's weight type and, for the BERT family,
/// its f32 bias. The weight is uniform with the variance 1/k, so that the
/// product keeps the activations of order one.
struct Map {
    weight: Buffer,
    bias: Option<Buffer>,
}

impl Map {
    fn new(
        device: &Device,
        random: &mut Random,
        shape: &ModelShape,
        dtype: WeightDtype,
        n: u32,
        k: u32,
    ) -> Result<Map, Error> {
        let scale = (3.0 / k as f32).sqrt();
        let weight = random_table(device, random, dtype, n as usize * k as usize, scale)?;
        let bias =
            shape.has_bias().then(|| random_table(device, random, WeightDtype::F32, n as usize, 0.02)).transpose()?;
        Ok(Map { weight, bias })
    }

    fn bytes(&self) -> usize {
        self.weight.len() + self.bias.as_ref().map_or(0, Buffer::len)
    }
}

/// A norm's gamma, at one, and its beta, at zero, for a `LayerNorm`.
struct NormWeights {
    gamma: Buffer,
    beta: Option<Buffer>,
}

impl NormWeights {
    fn new(device: &Device, width: u32, kind: NormKind) -> Result<NormWeights, Error> {
        Ok(NormWeights {
            gamma: constant_floats(device, width as usize, 1.0)?,
            beta: (kind == NormKind::LayerNorm).then(|| constant_floats(device, width as usize, 0.0)).transpose()?,
        })
    }
}

struct LayerWeights {
    /// The fused query-key-value map of the BERT family; the query map of Qwen3.
    q: Map,
    /// The key and value maps of Qwen3.
    k: Option<Map>,
    v: Option<Map>,
    /// The per-head norms of Qwen3's queries and keys.
    q_norm: Option<NormWeights>,
    k_norm: Option<NormWeights>,
    o: Map,
    norm1: NormWeights,
    up: Map,
    /// The gate of Qwen3's MLP; `up` is then the up map.
    gate: Option<Map>,
    down: Map,
    norm2: NormWeights,
}

/// Every weight of one model at its shape.
pub struct Weights {
    word: Buffer,
    position: Buffer,
    types: Option<Buffer>,
    embed_norm: NormWeights,
    first_norm: Option<NormWeights>,
    layers: Vec<LayerWeights>,
    /// The label map of a label model, or the dense map of the pair classifier.
    head: Option<Map>,
    /// The label map of the pair classifier after its dense map.
    head_out: Option<Map>,
}

impl Weights {
    /// Random weights at the model's shape, on the device: the tables at the
    /// published precision, every product weight at `dtype`, the type the
    /// path reads them in ([`PathChoice::weights`]).
    pub fn random(device: &Device, shape: &ModelShape, dtype: WeightDtype) -> Result<Weights, Error> {
        let mut random = Random::new(0x5eed_0023);
        let width = shape.width;
        let norm = shape.norm_kind();
        let mut layers = Vec::with_capacity(shape.layers as usize);
        for _ in 0..shape.layers {
            let qwen = shape.family == Family::Qwen3;
            let map = |random: &mut Random, n, k| Map::new(device, random, shape, dtype, n, k);
            layers.push(LayerWeights {
                q: if qwen {
                    map(&mut random, shape.q_width(), width)?
                } else {
                    map(&mut random, shape.q_width() + 2 * shape.kv_width(), width)?
                },
                k: qwen.then(|| map(&mut random, shape.kv_width(), width)).transpose()?,
                v: qwen.then(|| map(&mut random, shape.kv_width(), width)).transpose()?,
                q_norm: qwen.then(|| NormWeights::new(device, shape.head_dim, norm)).transpose()?,
                k_norm: qwen.then(|| NormWeights::new(device, shape.head_dim, norm)).transpose()?,
                o: map(&mut random, width, shape.q_width())?,
                norm1: NormWeights::new(device, width, norm)?,
                up: map(&mut random, shape.intermediate, width)?,
                gate: qwen.then(|| map(&mut random, shape.intermediate, width)).transpose()?,
                down: map(&mut random, width, shape.intermediate)?,
                norm2: NormWeights::new(device, width, norm)?,
            });
        }
        let (head, head_out) = match shape.kind {
            Kind::Embed => (None, None),
            Kind::LabelTokens => (Some(Map::new(device, &mut random, shape, dtype, shape.labels, width)?), None),
            Kind::LabelPairs => (
                Some(Map::new(device, &mut random, shape, dtype, width, width)?),
                Some(Map::new(device, &mut random, shape, dtype, shape.labels, width)?),
            ),
        };
        Ok(Weights {
            word: random_table(device, &mut random, shape.dtype, shape.vocab as usize * width as usize, 1.0)?,
            position: random_table(device, &mut random, shape.dtype, shape.positions as usize * width as usize, 0.5)?,
            types: (shape.type_rows > 0)
                .then(|| random_table(device, &mut random, shape.dtype, shape.type_rows as usize * width as usize, 0.5))
                .transpose()?,
            embed_norm: NormWeights::new(device, width, NormKind::LayerNorm)?,
            first_norm: (shape.family == Family::Qwen3).then(|| NormWeights::new(device, width, norm)).transpose()?,
            layers,
            head,
            head_out,
        })
    }

    /// The bytes of every weight buffer: what a pass reads at most.
    pub fn bytes(&self) -> usize {
        let layers: usize = self
            .layers
            .iter()
            .map(|layer| {
                layer.q.bytes()
                    + layer.k.as_ref().map_or(0, Map::bytes)
                    + layer.v.as_ref().map_or(0, Map::bytes)
                    + layer.o.bytes()
                    + layer.up.bytes()
                    + layer.gate.as_ref().map_or(0, Map::bytes)
                    + layer.down.bytes()
            })
            .sum();
        layers
            + self.word.len()
            + self.position.len()
            + self.types.as_ref().map_or(0, Buffer::len)
            + self.head.as_ref().map_or(0, Map::bytes)
            + self.head_out.as_ref().map_or(0, Map::bytes)
    }
}

// --- The activations ----------------------------------------------------------------

/// The activation buffers of one model, sized for the largest batch, in the
/// path's activation type; `pooled`, `dense` and the pair head's scores are
/// fp32, as the runtime's are (`runtime/src/model/heads.rs`).
pub struct Workspace {
    tokens: u32,
    sequences: u32,
    x: Buffer,
    x1: Buffer,
    qkv: Buffer,
    k: Buffer,
    v: Buffer,
    attention: Buffer,
    o: Buffer,
    ffn: Buffer,
    ffn_up: Buffer,
    down: Buffer,
    stream: [Buffer; 2],
    pooled: Buffer,
    /// The pair head's dense rows, fp32.
    dense: Buffer,
    head: Buffer,
    scratch: Option<Buffer>,
}

impl Workspace {
    /// Buffers for at most `tokens` rows and `sequences` sequences on
    /// `path`, with a tiled-attention scratch of `scratch_bytes` when that
    /// is not zero.
    pub fn new(
        device: &Device,
        shape: &ModelShape,
        path: PathChoice,
        tokens: u32,
        sequences: u32,
        scratch_bytes: usize,
    ) -> Result<Workspace, Error> {
        let element = path.element();
        let rows = |columns: u32| device.new_buffer((tokens as usize * columns as usize * element).max(4));
        let qwen = shape.family == Family::Qwen3;
        let qkv_width = if qwen { shape.q_width() } else { shape.q_width() + 2 * shape.kv_width() };
        let head_rows = match shape.kind {
            Kind::LabelTokens => tokens as usize,
            Kind::Embed | Kind::LabelPairs => sequences as usize,
        };
        Ok(Workspace {
            tokens,
            sequences,
            x: rows(shape.width)?,
            x1: rows(shape.width)?,
            qkv: rows(qkv_width)?,
            k: rows(if qwen { shape.kv_width() } else { 1 })?,
            v: rows(if qwen { shape.kv_width() } else { 1 })?,
            attention: rows(shape.q_width())?,
            o: rows(shape.width)?,
            ffn: rows(shape.intermediate)?,
            ffn_up: rows(if qwen { shape.intermediate } else { 1 })?,
            down: rows(shape.width)?,
            stream: [rows(if qwen { shape.width } else { 1 })?, rows(if qwen { shape.width } else { 1 })?],
            pooled: device.new_buffer((sequences as usize * shape.width as usize * 4).max(4))?,
            dense: device.new_buffer((sequences as usize * shape.width as usize * 4).max(4))?,
            head: device.new_buffer((head_rows * shape.labels.max(1) as usize * 4).max(4))?,
            scratch: (scratch_bytes > 0).then(|| device.new_buffer(scratch_bytes)).transpose()?,
        })
    }
}

/// The GPU side of one packed batch: its ids and extents.
pub struct BatchBuffers {
    ids: Buffer,
    extents: Buffer,
}

impl BatchBuffers {
    /// Random ids below the vocabulary and the batch's extents.
    pub fn new(device: &Device, batch: &PackedBatch, vocab: u32, random: &mut Random) -> Result<BatchBuffers, Error> {
        let ids: Vec<u8> = (0..batch.tokens).flat_map(|_| random.below(vocab).to_ne_bytes()).collect();
        let extents: Vec<u8> = batch
            .extents
            .iter()
            .flat_map(|extent| [extent.start.to_ne_bytes(), extent.length.to_ne_bytes()].concat())
            .collect();
        Ok(BatchBuffers { ids: bytes_of(device, &ids)?, extents: bytes_of(device, &extents)? })
    }
}

// --- The pass and its stages -----------------------------------------------------------

/// The stages of the split.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// `embed_sum_norm`.
    Embed,
    /// Every `linear` of the layers.
    Linear,
    /// `attention_packed`.
    Attention,
    /// Every `norm_residual`.
    Norm,
    /// `pool_normalise` and the head products.
    Pool,
}

impl Stage {
    /// Every stage, in the order the record lists them.
    pub const ALL: [Stage; 5] = [Stage::Embed, Stage::Linear, Stage::Attention, Stage::Norm, Stage::Pool];

    /// The key the record uses.
    pub fn key(self) -> &'static str {
        match self {
            Stage::Embed => "embedding",
            Stage::Linear => "linear",
            Stage::Attention => "attention",
            Stage::Norm => "norm",
            Stage::Pool => "pooling_head",
        }
    }

    fn index(self) -> usize {
        Stage::ALL.iter().position(|&stage| stage == self).expect("a stage of ALL")
    }
}

/// How a batch's dispatches are split into command buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// One command buffer per batch, the plan's rule; the timed mode.
    Batch,
    /// One command buffer per run of one stage, so that the GPU time of
    /// each stage can be read; the profiling mode.
    Stage,
}

/// Hands out the pass a dispatch goes into and keeps what was committed.
pub struct Encoder<'a> {
    device: &'a Device,
    mode: Mode,
    current: Option<(Stage, Pass)>,
    submitted: Vec<(Stage, SubmittedPass)>,
}

impl<'a> Encoder<'a> {
    /// An encoder in `mode`.
    pub fn new(device: &'a Device, mode: Mode) -> Self {
        Encoder { device, mode, current: None, submitted: Vec::new() }
    }

    /// The pass the next dispatch of `stage` goes into.
    pub(crate) fn pass(&mut self, stage: Stage) -> Result<&mut Pass, Error> {
        let split = match (&self.current, self.mode) {
            (Some((current, _)), Mode::Stage) => *current != stage,
            (Some(_), Mode::Batch) | (None, _) => false,
        };
        if split {
            self.commit()?;
        }
        if self.current.is_none() {
            self.current = Some((stage, self.device.begin_pass()?));
        }
        Ok(&mut self.current.as_mut().expect("a pass was begun").1)
    }

    /// Commits the pass being encoded, if any.
    pub fn commit(&mut self) -> Result<(), Error> {
        if let Some((stage, pass)) = self.current.take() {
            self.submitted.push((stage, pass.commit()?));
        }
        Ok(())
    }

    /// The committed passes, in order.
    pub fn in_flight(&self) -> usize {
        self.submitted.len()
    }

    /// Waits for the oldest committed pass and adds its GPU seconds to `stages`.
    pub fn wait_oldest(&mut self, stages: &mut [f64; 5]) -> Result<(), Error> {
        if self.submitted.is_empty() {
            return Ok(());
        }
        let (stage, pass) = self.submitted.remove(0);
        stages[stage.index()] += pass.wait()?;
        Ok(())
    }

    /// Waits for every committed pass.
    pub fn wait_all(&mut self, stages: &mut [f64; 5]) -> Result<(), Error> {
        while !self.submitted.is_empty() {
            self.wait_oldest(stages)?;
        }
        Ok(())
    }
}

// --- The forward pass -------------------------------------------------------------------

/// The compiled libraries, one per routine source.
pub struct Libraries {
    /// `linear`.
    pub linear: Library,
    /// `attention_packed`.
    pub attention: Library,
    /// `norm_residual`.
    pub norm: Library,
    /// `embed_sum_norm`.
    pub embed: Library,
    /// `pool_normalise`.
    pub pool: Library,
    /// `qlinear` (the generation part).
    pub qlinear: Library,
}

impl Libraries {
    /// Compiles every source once.
    pub fn compile(device: &Device) -> Result<Libraries, Error> {
        Ok(Libraries {
            linear: device.compile(asima::gpu::LINEAR_SOURCE)?,
            attention: device.compile(asima::gpu::ATTENTION_SOURCE)?,
            norm: device.compile(asima::gpu::NORM_SOURCE)?,
            embed: device.compile(asima::gpu::EMBED_SOURCE)?,
            pool: device.compile(asima::gpu::POOL_SOURCE)?,
            qlinear: device.compile(asima::gpu::QLINEAR_SOURCE)?,
        })
    }
}

/// The rule that picks the attention form of a batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionRule {
    /// The tiled form serves a batch whose longest sequence is at most this;
    /// `None` means the streaming form always.
    pub tiled_up_to: Option<u32>,
    /// The streaming form serves a batch whose tiled scratch would exceed this.
    pub scratch_cap_bytes: usize,
}

impl AttentionRule {
    /// The form of a batch under the rule.
    pub fn form(&self, tiled: &Attention<'_>, shape: &AttentionShape) -> Form {
        match self.tiled_up_to {
            Some(limit) if shape.max_length <= limit && tiled.scratch_bytes(shape) <= self.scratch_cap_bytes => {
                Form::Tiled
            }
            _ => Form::Streaming,
        }
    }

    /// The rule as the record carries it.
    pub fn to_json(self) -> Json {
        Json::object([
            ("tiled_up_to", Json::from(self.tiled_up_to)),
            ("scratch_cap_bytes", Json::from(self.scratch_cap_bytes)),
            (
                "statement",
                Json::from(match self.tiled_up_to {
                    Some(limit) => format!(
                        "the tiled form for a batch whose longest sequence is at most {limit} tokens and whose scratch fits the cap, the streaming form otherwise"
                    ),
                    None => "the streaming form always".to_string(),
                }),
            ),
        ])
    }
}

/// The attention shape of one batch of the model: the BERT family reads
/// q, k and v as column ranges of the fused projection, Qwen3 from three
/// buffers.
pub fn attention_shape(shape: &ModelShape, batch: &PackedBatch) -> AttentionShape {
    let mut attention =
        AttentionShape::packed(batch.tokens, batch.lengths.len() as u32, batch.max_length, shape.heads, shape.head_dim);
    attention.kv_heads = shape.kv_heads;
    if shape.family == Family::Qwen3 {
        attention.ldk = shape.kv_width();
        attention.ldv = shape.kv_width();
    } else {
        let fused = shape.q_width() + 2 * shape.kv_width();
        attention.ldq = fused;
        attention.ldk = fused;
        attention.ldv = fused;
    }
    attention
}

/// What a layout's batches need: the largest batch in tokens and in
/// sequences, the scratch of the largest tiled batch, and how many batches
/// take each form under `rule`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchNeeds {
    /// The most tokens in one batch.
    pub tokens: u32,
    /// The most sequences in one batch.
    pub sequences: u32,
    /// The scratch the largest tiled batch needs; 0 when none is tiled.
    pub scratch_bytes: usize,
    /// The batches the rule gives the tiled form.
    pub tiled: usize,
    /// The batches the rule gives the streaming form.
    pub streaming: usize,
}

impl BatchNeeds {
    /// The needs of `batches` for `shape` under `rule`.
    pub fn of(pipelines: &Pipelines<'_>, shape: &ModelShape, batches: &[PackedBatch], rule: AttentionRule) -> Self {
        let mut needs = BatchNeeds { tokens: 0, sequences: 0, scratch_bytes: 0, tiled: 0, streaming: 0 };
        for batch in batches {
            needs.tokens = needs.tokens.max(batch.tokens);
            needs.sequences = needs.sequences.max(batch.lengths.len() as u32);
            let attention = attention_shape(shape, batch);
            match rule.form(pipelines.tiled(), &attention) {
                Form::Tiled => {
                    needs.tiled += 1;
                    needs.scratch_bytes = needs.scratch_bytes.max(pipelines.tiled().scratch_bytes(&attention));
                }
                Form::Streaming => needs.streaming += 1,
            }
        }
        needs
    }
}

/// The pipelines of one model on one path, bound to the libraries.
pub struct Pipelines<'lib> {
    /// Indexed by [tile filling, activation fused].
    linear: [[Linear<'lib>; 2]; 2],
    /// The head's products: the token head in the path's activation type,
    /// the pair head's two dense products in fp32 over the pooled rows, as
    /// the runtime makes them.
    head_linear: Option<Linear<'lib>>,
    attention: [Attention<'lib>; 2],
    embed: Embed<'lib>,
    norm_plain: Norm<'lib>,
    norm_residual: Norm<'lib>,
    pool: Option<Pool<'lib>>,
    path: PathChoice,
}

impl<'lib> Pipelines<'lib> {
    /// Every pipeline the model's pass dispatches on `path`.
    pub fn new(libraries: &'lib Libraries, shape: &ModelShape, path: PathChoice) -> Result<Pipelines<'lib>, Error> {
        let precision = path.precision;
        let linear = |activation, tile, precision| {
            Linear::with_precision(&libraries.linear, path.weights, shape.has_bias(), activation, tile, precision)
        };
        let head_precision = match shape.kind {
            Kind::LabelTokens => precision,
            Kind::Embed | Kind::LabelPairs => Precision::F32,
        };
        let kind = shape.norm_kind();
        Ok(Pipelines {
            linear: [
                [
                    linear(Activation::None, Tile::T32X32, precision)?,
                    linear(shape.activation(), Tile::T32X32, precision)?,
                ],
                [
                    linear(Activation::None, Tile::DEFAULT, precision)?,
                    linear(shape.activation(), Tile::DEFAULT, precision)?,
                ],
            ],
            head_linear: (shape.kind != Kind::Embed)
                .then(|| linear(Activation::None, Tile::T32X32, head_precision))
                .transpose()?,
            attention: [
                Attention::with_precision(
                    &libraries.attention,
                    shape.head_dim,
                    AttentionOptions { form: Form::Streaming, ..AttentionOptions::default() },
                    precision,
                )?,
                Attention::with_precision(
                    &libraries.attention,
                    shape.head_dim,
                    AttentionOptions { form: Form::Tiled, ..AttentionOptions::default() },
                    precision,
                )?,
            ],
            embed: Embed::with_precision(
                &libraries.embed,
                EmbedOptions {
                    dtype: shape.dtype,
                    position_table: true,
                    type_table: shape.type_rows > 0,
                    type_ids: false,
                    norm: true,
                },
                precision,
            )?,
            norm_plain: Norm::with_precision(
                &libraries.norm,
                NormOptions { kind, residual: false, write_sum: false },
                precision,
            )?,
            norm_residual: Norm::with_precision(
                &libraries.norm,
                NormOptions { kind, residual: true, write_sum: shape.family == Family::Qwen3 },
                precision,
            )?,
            pool: shape
                .pooling
                .map(|pooling| {
                    Pool::with_precision(
                        &libraries.pool,
                        PoolOptions { pooling, normalise: shape.kind == Kind::Embed },
                        precision,
                    )
                })
                .transpose()?,
            path,
        })
    }

    /// The path the pipelines run.
    pub fn path(&self) -> PathChoice {
        self.path
    }

    fn linear_for(&self, m: u32, n: u32, activation: bool) -> &Linear<'lib> {
        let filling = usize::from(Tile::for_shape(m, n) == Tile::DEFAULT);
        &self.linear[filling][usize::from(activation)]
    }

    /// The tiled attention, for the scratch size.
    pub fn tiled(&self) -> &Attention<'lib> {
        &self.attention[1]
    }
}

/// One model's forward pass over packed batches.
pub struct Forward<'a> {
    shape: &'a ModelShape,
    weights: &'a Weights,
    pipelines: &'a Pipelines<'a>,
    workspace: &'a Workspace,
    rule: AttentionRule,
}

impl<'a> Forward<'a> {
    /// A forward pass over the model's weights, workspace and pipelines.
    pub fn new(
        shape: &'a ModelShape,
        weights: &'a Weights,
        pipelines: &'a Pipelines<'a>,
        workspace: &'a Workspace,
        rule: AttentionRule,
    ) -> Self {
        Forward { shape, weights, pipelines, workspace, rule }
    }

    fn attention_shape(&self, batch: &PackedBatch) -> AttentionShape {
        attention_shape(self.shape, batch)
    }

    /// Encodes one product of the layers or of the head.
    fn product(
        &self,
        encoder: &mut Encoder<'_>,
        stage: Stage,
        shape: LinearShape,
        io: ProductIo<'_>,
    ) -> Result<(), Error> {
        let pipeline = if stage == Stage::Pool {
            self.pipelines.head_linear.as_ref().expect("a head pipeline for a head product")
        } else {
            self.pipelines.linear_for(shape.m, shape.n, io.activation)
        };
        pipeline.encode(
            encoder.pass(stage)?,
            &shape,
            Operand::whole(io.x),
            Operand::whole(&io.map.weight),
            io.map.bias.as_ref().map(Operand::whole),
            Operand::whole(io.y),
        )
    }

    /// Encodes the whole pass of one batch into `encoder`; the batch's rows
    /// end up in the workspace's `x`, its pooled or labelled output in
    /// `pooled` or `head`.
    pub fn encode(
        &self,
        encoder: &mut Encoder<'_>,
        batch: &PackedBatch,
        buffers: &BatchBuffers,
    ) -> Result<(), Failure> {
        if batch.tokens > self.workspace.tokens || batch.lengths.len() as u32 > self.workspace.sequences {
            return Err(failure(format!(
                "a batch of {} tokens in {} sequences exceeds the workspace of {} tokens and {} sequences",
                batch.tokens,
                batch.lengths.len(),
                self.workspace.tokens,
                self.workspace.sequences
            )));
        }
        self.encode_embedding(encoder, batch, buffers)?;
        match self.shape.family {
            Family::Bert => {
                for layer in &self.weights.layers {
                    self.encode_bert_layer(encoder, batch, buffers, layer)?;
                }
            }
            Family::Qwen3 => self.encode_qwen3_layers(encoder, batch, buffers)?,
        }
        Ok(self.encode_head(encoder, batch, buffers)?)
    }

    fn encode_embedding(
        &self,
        encoder: &mut Encoder<'_>,
        batch: &PackedBatch,
        buffers: &BatchBuffers,
    ) -> Result<(), Error> {
        let shape = self.shape;
        let ws = self.workspace;
        let weights = self.weights;
        let embed_shape = EmbedShape {
            tokens: batch.tokens,
            sequences: batch.lengths.len() as u32,
            max_length: batch.max_length,
            width: shape.width,
            vocab: shape.vocab,
            positions: shape.positions,
            types: shape.type_rows,
            position_offset: shape.position_offset,
            ldy: shape.width,
            eps: if shape.family == Family::Qwen3 { 1e-5 } else { shape.eps as f32 },
        };
        // Qwen3's residual stream starts at the embedding; the BERT family's
        // layer input does.
        let target = if shape.family == Family::Qwen3 { &ws.stream[0] } else { &ws.x };
        self.pipelines.embed.encode(
            encoder.pass(Stage::Embed)?,
            &embed_shape,
            &EmbedOperands {
                ids: Operand::whole(&buffers.ids),
                extents: Operand::whole(&buffers.extents),
                word: Operand::whole(&weights.word),
                position: Some(Operand::whole(&weights.position)),
                types: weights.types.as_ref().map(Operand::whole),
                type_ids: None,
                gamma: Some(Operand::whole(&weights.embed_norm.gamma)),
                beta: Some(Operand::whole(
                    weights.embed_norm.beta.as_ref().expect("the embedding norm is a LayerNorm"),
                )),
                y: Operand::whole(target),
            },
        )
    }

    fn encode_attention(
        &self,
        encoder: &mut Encoder<'_>,
        batch: &PackedBatch,
        buffers: &BatchBuffers,
        qkv: [Operand<'_>; 3],
    ) -> Result<(), Error> {
        let shape = self.attention_shape(batch);
        let form = self.rule.form(self.pipelines.tiled(), &shape);
        let attention = &self.pipelines.attention[usize::from(form == Form::Tiled)];
        let scratch = match form {
            Form::Streaming => None,
            Form::Tiled => Some(Operand::whole(self.workspace.scratch.as_ref().expect("a scratch for the tiled form"))),
        };
        let [q, k, v] = qkv;
        attention.encode(
            encoder.pass(Stage::Attention)?,
            &shape,
            &AttentionOperands {
                q,
                k,
                v,
                o: Operand::whole(&self.workspace.attention),
                extents: Operand::whole(&buffers.extents),
                scratch,
            },
        )
    }

    fn encode_bert_layer(
        &self,
        encoder: &mut Encoder<'_>,
        batch: &PackedBatch,
        buffers: &BatchBuffers,
        layer: &LayerWeights,
    ) -> Result<(), Error> {
        let shape = self.shape;
        let ws = self.workspace;
        let t = batch.tokens;
        let (qw, kw) = (shape.q_width(), shape.kv_width());
        let fused = qw + 2 * kw;
        let element = self.pipelines.path.element();
        let norm_shape = NormShape::packed(t, shape.width, shape.eps as f32);
        let residual = &self.pipelines.norm_residual;
        let product = |encoder: &mut Encoder<'_>, n, k, io| {
            self.product(encoder, Stage::Linear, LinearShape::packed(t, n, k), io)
        };
        product(encoder, fused, shape.width, ProductIo::plain(&ws.x, &layer.q, &ws.qkv))?;
        self.encode_attention(
            encoder,
            batch,
            buffers,
            [
                Operand::whole(&ws.qkv),
                Operand { buffer: &ws.qkv, offset: qw as usize * element },
                Operand { buffer: &ws.qkv, offset: (qw + kw) as usize * element },
            ],
        )?;
        product(encoder, shape.width, qw, ProductIo::plain(&ws.attention, &layer.o, &ws.o))?;
        encode_norm(encoder, residual, &norm_shape, NormIo::residual(&ws.o, &ws.x, &layer.norm1, &ws.x1))?;
        product(encoder, shape.intermediate, shape.width, ProductIo::activated(&ws.x1, &layer.up, &ws.ffn))?;
        product(encoder, shape.width, shape.intermediate, ProductIo::plain(&ws.ffn, &layer.down, &ws.down))?;
        encode_norm(encoder, residual, &norm_shape, NormIo::residual(&ws.down, &ws.x1, &layer.norm2, &ws.x))
    }

    fn encode_qwen3_layers(
        &self,
        encoder: &mut Encoder<'_>,
        batch: &PackedBatch,
        buffers: &BatchBuffers,
    ) -> Result<(), Error> {
        let shape = self.shape;
        let ws = self.workspace;
        let t = batch.tokens;
        let (qw, kw) = (shape.q_width(), shape.kv_width());
        let norm_shape = NormShape::packed(t, shape.width, shape.eps as f32);
        let head_norm = |rows: u32| NormShape::packed(rows, shape.head_dim, shape.eps as f32);
        let (plain, residual) = (&self.pipelines.norm_plain, &self.pipelines.norm_residual);
        let product = |encoder: &mut Encoder<'_>, n, k, io| {
            self.product(encoder, Stage::Linear, LinearShape::packed(t, n, k), io)
        };
        // The residual stream alternates between the two stream buffers.
        let mut stream = 0;
        let first_norm = self.weights.first_norm.as_ref().expect("Qwen3 has a first norm");
        encode_norm(encoder, plain, &norm_shape, NormIo::plain(&ws.stream[0], first_norm, &ws.x))?;
        for layer in &self.weights.layers {
            let (k, v) =
                (layer.k.as_ref().expect("Qwen3 has a key map"), layer.v.as_ref().expect("Qwen3 has a value map"));
            let (q_norm, k_norm) = (
                layer.q_norm.as_ref().expect("Qwen3 has a query norm"),
                layer.k_norm.as_ref().expect("Qwen3 has a key norm"),
            );
            let gate = layer.gate.as_ref().expect("Qwen3 has a gate map");
            product(encoder, qw, shape.width, ProductIo::plain(&ws.x, &layer.q, &ws.qkv))?;
            product(encoder, kw, shape.width, ProductIo::plain(&ws.x, k, &ws.k))?;
            product(encoder, kw, shape.width, ProductIo::plain(&ws.x, v, &ws.v))?;
            encode_norm(encoder, plain, &head_norm(t * shape.heads), NormIo::plain(&ws.qkv, q_norm, &ws.qkv))?;
            encode_norm(encoder, plain, &head_norm(t * shape.kv_heads), NormIo::plain(&ws.k, k_norm, &ws.k))?;
            self.encode_attention(
                encoder,
                batch,
                buffers,
                [Operand::whole(&ws.qkv), Operand::whole(&ws.k), Operand::whole(&ws.v)],
            )?;
            product(encoder, shape.width, qw, ProductIo::plain(&ws.attention, &layer.o, &ws.o))?;
            let (carried, next) = (&ws.stream[stream], &ws.stream[1 - stream]);
            let io = NormIo { sum: Some(next), ..NormIo::residual(&ws.o, carried, &layer.norm1, &ws.x) };
            encode_norm(encoder, residual, &norm_shape, io)?;
            stream = 1 - stream;
            product(encoder, shape.intermediate, shape.width, ProductIo::activated(&ws.x, gate, &ws.ffn))?;
            product(encoder, shape.intermediate, shape.width, ProductIo::plain(&ws.x, &layer.up, &ws.ffn_up))?;
            product(encoder, shape.width, shape.intermediate, ProductIo::plain(&ws.ffn, &layer.down, &ws.down))?;
            let (carried, next) = (&ws.stream[stream], &ws.stream[1 - stream]);
            let io = NormIo { sum: Some(next), ..NormIo::residual(&ws.down, carried, &layer.norm2, &ws.x) };
            encode_norm(encoder, residual, &norm_shape, io)?;
            stream = 1 - stream;
        }
        Ok(())
    }

    fn encode_head(&self, encoder: &mut Encoder<'_>, batch: &PackedBatch, buffers: &BatchBuffers) -> Result<(), Error> {
        let shape = self.shape;
        let ws = self.workspace;
        let sequences = batch.lengths.len() as u32;
        let pool = |encoder: &mut Encoder<'_>, out_width: u32| -> Result<(), Error> {
            let pool_shape = PoolShape { out_width, ..PoolShape::packed(batch.tokens, sequences, shape.width) };
            self.pipelines.pool.as_ref().expect("a pooling pipeline").encode(
                encoder.pass(Stage::Pool)?,
                &pool_shape,
                Operand::whole(&ws.x),
                Operand::whole(&buffers.extents),
                Operand::whole(&ws.pooled),
            )
        };
        match shape.kind {
            Kind::Embed => pool(encoder, shape.out_width),
            Kind::LabelTokens => {
                let head = self.weights.head.as_ref().expect("a label map");
                let labels = LinearShape::packed(batch.tokens, shape.labels, shape.width);
                self.product(encoder, Stage::Pool, labels, ProductIo::plain(&ws.x, head, &ws.head))
            }
            Kind::LabelPairs => {
                pool(encoder, shape.width)?;
                let dense = self.weights.head.as_ref().expect("a dense map");
                let out = self.weights.head_out.as_ref().expect("a label map");
                let dense_shape = LinearShape::packed(sequences, shape.width, shape.width);
                self.product(encoder, Stage::Pool, dense_shape, ProductIo::plain(&ws.pooled, dense, &ws.dense))?;
                let labels = LinearShape::packed(sequences, shape.labels, shape.width);
                self.product(encoder, Stage::Pool, labels, ProductIo::plain(&ws.dense, out, &ws.head))
            }
        }
    }

    /// Whether every value of the output the last pass wrote for `batch` is
    /// finite: a check of the plumbing (a position beyond its table, a stride
    /// off by one) that the timing alone would not show. Call it after the
    /// pass that wrote the batch has completed.
    pub fn output_finite(&self, batch: &PackedBatch) -> bool {
        let ws = self.workspace;
        // The pooled rows and the pair head's scores are fp32 on every
        // path; the token head's scores take the path's activation type.
        let (buffer, count, precision) = match self.shape.kind {
            Kind::Embed => (&ws.pooled, batch.lengths.len() * self.shape.out_width as usize, Precision::F32),
            Kind::LabelTokens => {
                (&ws.head, batch.tokens as usize * self.shape.labels as usize, self.pipelines.path.precision)
            }
            Kind::LabelPairs => (&ws.head, batch.lengths.len() * self.shape.labels as usize, Precision::F32),
        };
        // SAFETY: the caller waited for the pass that wrote the buffer.
        let bytes = unsafe { buffer.bytes() };
        match precision {
            Precision::F32 => bytes[..count * 4]
                .chunks_exact(4)
                .map(|chunk| f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .all(f32::is_finite),
            Precision::F16 => bytes[..count * 2]
                .chunks_exact(2)
                .map(|chunk| f16_to_f32(u16::from_ne_bytes([chunk[0], chunk[1]])))
                .all(f32::is_finite),
        }
    }
}

/// The input, map and output of one product, and whether the model's
/// activation is fused into it.
#[derive(Clone, Copy)]
struct ProductIo<'b> {
    x: &'b Buffer,
    map: &'b Map,
    y: &'b Buffer,
    activation: bool,
}

impl<'b> ProductIo<'b> {
    fn plain(x: &'b Buffer, map: &'b Map, y: &'b Buffer) -> Self {
        ProductIo { x, map, y, activation: false }
    }

    fn activated(x: &'b Buffer, map: &'b Map, y: &'b Buffer) -> Self {
        ProductIo { x, map, y, activation: true }
    }
}

/// The operands of one norm: the input, an optional residual, the weights,
/// the output and the optional sum output.
#[derive(Clone, Copy)]
struct NormIo<'b> {
    x: &'b Buffer,
    residual: Option<&'b Buffer>,
    weights: &'b NormWeights,
    y: &'b Buffer,
    sum: Option<&'b Buffer>,
}

impl<'b> NormIo<'b> {
    fn plain(x: &'b Buffer, weights: &'b NormWeights, y: &'b Buffer) -> Self {
        NormIo { x, residual: None, weights, y, sum: None }
    }

    fn residual(x: &'b Buffer, residual: &'b Buffer, weights: &'b NormWeights, y: &'b Buffer) -> Self {
        NormIo { x, residual: Some(residual), weights, y, sum: None }
    }
}

fn encode_norm(encoder: &mut Encoder<'_>, pipeline: &Norm<'_>, shape: &NormShape, io: NormIo<'_>) -> Result<(), Error> {
    pipeline.encode(
        encoder.pass(Stage::Norm)?,
        shape,
        &NormOperands {
            x: Operand::whole(io.x),
            residual: io.residual.map(Operand::whole),
            gamma: Operand::whole(&io.weights.gamma),
            beta: io.weights.beta.as_ref().map(Operand::whole),
            y: Operand::whole(io.y),
            sum: io.sum.map(Operand::whole),
        },
    )
}

// --- Timing ----------------------------------------------------------------------------

/// The command buffers kept in flight before the oldest is waited for: the
/// CPU encodes ahead of the GPU as a runtime would, without running away.
const IN_FLIGHT: usize = 8;

/// One pass over a set: its wall seconds and the GPU seconds of its command
/// buffers, by stage.
#[derive(Debug, Clone, Copy)]
pub struct PassTiming {
    /// Seconds from the first encode to the last completion.
    pub wall_seconds: f64,
    /// GPU seconds per stage ([`Stage::ALL`]); in [`Mode::Batch`] all of it
    /// stands under the stage of the batch's first dispatch.
    pub gpu_seconds: [f64; 5],
}

impl PassTiming {
    /// The summed GPU seconds.
    pub fn gpu_total(&self) -> f64 {
        self.gpu_seconds.iter().sum()
    }
}

/// Runs every batch of the set once in `mode` and times the whole.
pub fn run_set(
    device: &Device,
    forward: &Forward<'_>,
    batches: &[PackedBatch],
    buffers: &[BatchBuffers],
    mode: Mode,
) -> Result<PassTiming, Failure> {
    let mut encoder = Encoder::new(device, mode);
    let mut gpu_seconds = [0.0; 5];
    let started = Instant::now();
    for (batch, batch_buffers) in batches.iter().zip(buffers) {
        forward.encode(&mut encoder, batch, batch_buffers)?;
        encoder.commit()?;
        while encoder.in_flight() > IN_FLIGHT {
            encoder.wait_oldest(&mut gpu_seconds)?;
        }
    }
    encoder.wait_all(&mut gpu_seconds)?;
    Ok(PassTiming { wall_seconds: started.elapsed().as_secs_f64(), gpu_seconds })
}

/// The median of `values`.
pub fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    if n % 2 == 1 { sorted[n / 2] } else { f64::midpoint(sorted[n / 2 - 1], sorted[n / 2]) }
}

/// Slowest minus fastest, the spread of the protocol.
pub fn spread(values: &[f64]) -> f64 {
    let fastest = values.iter().copied().fold(f64::INFINITY, f64::min);
    let slowest = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    slowest - fastest
}

// --- The attention sweep ------------------------------------------------------------------

/// One point of the sweep: a batch of equal sequences of one length.
#[derive(Debug, Clone)]
pub struct SweepPoint {
    /// The sequence length.
    pub length: u32,
    /// The sequences of the batch.
    pub sequences: u32,
    /// The streaming form's median GPU seconds of one dispatch.
    pub streaming_seconds: f64,
    /// The tiled form's, when its scratch fits the cap.
    pub tiled_seconds: Option<f64>,
    /// The tiled form's scratch.
    pub tiled_scratch_bytes: usize,
}

impl SweepPoint {
    /// Whether the tiled form was run and was faster.
    pub fn tiled_wins(&self) -> bool {
        self.tiled_seconds.is_some_and(|tiled| tiled < self.streaming_seconds)
    }

    /// The point as the record carries it.
    pub fn to_json(&self) -> Json {
        Json::object([
            ("length", Json::from(self.length)),
            ("sequences", Json::from(self.sequences)),
            ("streaming_ms", Json::from(self.streaming_seconds * 1e3)),
            ("tiled_ms", Json::from(self.tiled_seconds.map(|seconds| seconds * 1e3))),
            ("tiled_scratch_bytes", Json::from(self.tiled_scratch_bytes)),
            ("faster", Json::from(if self.tiled_wins() { "tiled" } else { "streaming" })),
        ])
    }
}

/// The lengths the sweep runs, up to the model's limit.
pub const SWEEP_LENGTHS: [u32; 9] = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192];

/// The tokens one sweep batch holds at most: the sequences of a point are
/// this over the length, at least one and at most sixteen.
const SWEEP_TOKENS: u32 = 8192;

/// Times one attention dispatch of each form at every sweep length the
/// model allows, on random operands at the model's head layout: two warm-up
/// dispatches, the median of `timed` by the GPU time of the command buffer.
pub fn sweep_attention(
    device: &Device,
    pipelines: &Pipelines<'_>,
    shape: &ModelShape,
    scratch_cap_bytes: usize,
    timed: usize,
) -> Result<Vec<SweepPoint>, Error> {
    let mut random = Random::new(0x5eed_a77e);
    let mut points = Vec::new();
    for length in SWEEP_LENGTHS.into_iter().filter(|&length| length <= shape.token_limit) {
        let sequences = (SWEEP_TOKENS / length).clamp(1, 16);
        let lengths = vec![length; sequences as usize];
        let batch =
            PackedBatch { extents: Extent::packed(&lengths), tokens: length * sequences, max_length: length, lengths };
        let tokens = batch.tokens as usize;
        let mut attention_shape = AttentionShape::packed(batch.tokens, sequences, length, shape.heads, shape.head_dim);
        attention_shape.kv_heads = shape.kv_heads;
        attention_shape.ldk = shape.kv_width();
        attention_shape.ldv = shape.kv_width();
        let q = random_table(device, &mut random, WeightDtype::F32, tokens * shape.q_width() as usize, 1.0)?;
        let k = random_table(device, &mut random, WeightDtype::F32, tokens * shape.kv_width() as usize, 1.0)?;
        let v = random_table(device, &mut random, WeightDtype::F32, tokens * shape.kv_width() as usize, 1.0)?;
        let o = device.new_buffer(tokens * shape.q_width() as usize * 4)?;
        let extents = BatchBuffers::new(device, &batch, 1, &mut random)?.extents;
        let tiled_scratch_bytes = pipelines.tiled().scratch_bytes(&attention_shape);
        let mut seconds = [None, None];
        for (index, attention) in pipelines.attention.iter().enumerate() {
            let scratch = match attention.options().form {
                Form::Streaming => None,
                Form::Tiled if tiled_scratch_bytes <= scratch_cap_bytes => {
                    Some(device.new_buffer(tiled_scratch_bytes)?)
                }
                Form::Tiled => continue,
            };
            let mut samples = Vec::with_capacity(timed);
            for dispatch in 0..2 + timed {
                let mut pass = device.begin_pass()?;
                attention.encode(
                    &mut pass,
                    &attention_shape,
                    &AttentionOperands {
                        q: Operand::whole(&q),
                        k: Operand::whole(&k),
                        v: Operand::whole(&v),
                        o: Operand::whole(&o),
                        extents: Operand::whole(&extents),
                        scratch: scratch.as_ref().map(Operand::whole),
                    },
                )?;
                let measured = pass.commit()?.wait()?;
                if dispatch >= 2 {
                    samples.push(measured);
                }
            }
            seconds[index] = Some(median(&samples));
        }
        points.push(SweepPoint {
            length,
            sequences,
            streaming_seconds: seconds[0].expect("the streaming form always runs"),
            tiled_seconds: seconds[1],
            tiled_scratch_bytes,
        });
    }
    Ok(points)
}

/// The rule the sweep supports: the tiled form up to the last length of an
/// unbroken run of tiled wins from the shortest length on.
pub fn rule_from_sweep(points: &[SweepPoint], scratch_cap_bytes: usize) -> AttentionRule {
    let mut tiled_up_to = None;
    for point in points {
        if point.tiled_wins() {
            tiled_up_to = Some(point.length);
        } else {
            break;
        }
    }
    AttentionRule { tiled_up_to, scratch_cap_bytes }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packing_sorts_and_cuts_a_request() {
        let set = RequestSet {
            requests: vec![vec![5, 1, 3, 2, 4], vec![7]],
            counting_rule: String::new(),
            special_tokens_added: 0,
        };
        let whole = pack(&set, Layout::Whole);
        assert_eq!(whole.len(), 2);
        assert_eq!(whole[0].lengths, vec![1, 2, 3, 4, 5]);
        assert_eq!(whole[0].tokens, 15);
        assert_eq!(whole[0].max_length, 5);
        assert_eq!(whole[0].extents[4], Extent { start: 10, length: 5 });
        let sorted = pack(&set, Layout::Sorted(2));
        assert_eq!(
            sorted.iter().map(|batch| batch.lengths.clone()).collect::<Vec<_>>(),
            vec![vec![1, 2], vec![3, 4], vec![5], vec![7]]
        );
        assert_eq!(set.texts(), 6);
        assert_eq!(set.tokens(), 22);
        assert_eq!(set.longest(), 7);
    }

    #[test]
    fn the_rule_takes_the_unbroken_run_of_tiled_wins() {
        let point = |length, tiled: Option<f64>| SweepPoint {
            length,
            sequences: 1,
            streaming_seconds: 1.0,
            tiled_seconds: tiled,
            tiled_scratch_bytes: 0,
        };
        let points = [point(32, Some(0.5)), point(64, Some(0.9)), point(128, Some(1.1)), point(256, Some(0.5))];
        assert_eq!(rule_from_sweep(&points, 1).tiled_up_to, Some(64));
        assert_eq!(rule_from_sweep(&[point(32, Some(2.0))], 1).tiled_up_to, None);
        assert_eq!(rule_from_sweep(&[point(32, None)], 1).tiled_up_to, None);
        assert_eq!(median(&[3.0, 1.0, 2.0]).to_bits(), 2.0f64.to_bits());
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]).to_bits(), 2.5f64.to_bits());
        assert_eq!(spread(&[4.0, 1.0, 2.0, 3.0]).to_bits(), 3.0f64.to_bits());
    }

    #[test]
    fn the_step_10_record_is_read_with_the_special_tokens_rule() {
        let record =
            Json::parse(r#"{"counting_rule": "the text alone", "requests": [{"id": "t-001", "per_item": [510, 16]}]}"#)
                .unwrap();
        let set = RequestSet::read(&record, Kind::LabelTokens).unwrap();
        assert_eq!(set.requests, vec![vec![512, 18]]);
        assert_eq!(set.special_tokens_added, 2);
        let set = RequestSet::read(&record, Kind::Embed).unwrap();
        assert_eq!(set.requests, vec![vec![510, 16]]);
        let empty = Json::parse(r#"{"counting_rule": "x", "requests": [{"per_item": []}]}"#).unwrap();
        assert!(RequestSet::read(&empty, Kind::Embed).is_err());
    }
}

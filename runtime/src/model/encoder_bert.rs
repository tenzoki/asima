//! The BERT model path: the fixed stage order of a post-norm encoder over a
//! packed batch, every weight bound at load to its offset in the mapped
//! weight file and read where it lies, every stage one dispatch of a routine
//! of `gpu::routines`, and the whole of a batch encoded into one command
//! buffer (`### GPU routines` of the plan).
//!
//! # The stages
//!
//! Level 0 is `embed_sum_norm`: `LayerNorm(word[id] + position[p] + type[0])`
//! into `x`. Every token is type 0 because the path takes single texts; the
//! position is the token's index in its sequence plus the family's offset
//! (0 for BERT, `pad_token_id + 1` for XLM-RoBERTa, step 35). Then per
//! layer, with `t` the batch's rows and `w` the hidden size:
//!
//! | Dispatch | Routine | Reads | Writes |
//! |---|---|---|---|
//! | query, key, value | `linear`, bias; one dispatch when fused, three otherwise | `x` | the column ranges `0..w`, `w..2w`, `2w..3w` of `qkv` (row stride `3w`) |
//! | self-attention | `attention_packed`, streaming form | `qkv` as three column ranges, the extent table | `attention` |
//! | output | `linear`, bias | `attention` | `o` |
//! | attention norm | `norm_residual` | `o` + `x` | `x1` |
//! | intermediate | `linear`, bias, fused GELU | `x1` | `ffn` |
//! | down | `linear`, bias | `ffn` | `down` |
//! | output norm | `norm_residual` | `down` + `x1` | `x` |
//!
//! The product's tile follows [`Tile::for_shape`]; a weight whose offset in
//! the file is not a multiple of 16 bytes is read element-wise by the kernel,
//! which the routine decides per dispatch (all-MiniLM-L6-v2's data section
//! starts 8 bytes off, so every one of its weights is such a weight unless
//! copied, below).
//!
//! After the last layer the hidden state lies in `x`, and what the caller
//! asked for at the end ([`BatchOutput`]) follows: the pooling of an
//! embedder as one `pool_normalise` dispatch, or the label head of a
//! classifier (`super::heads`, step 37) as the products of its head over
//! `x`.
//!
//! # The options of step 32
//!
//! Step 30 ran every model in fp32 with every weight where it lies and the
//! three projections as three dispatches. Step 32 measured three departures
//! ([`PathOptions`]), each kept per model only where the wall time over the
//! frozen request set improved and the closeness test still passed; the
//! measured choice per model is [`PathOptions::measured`], and the figures
//! stand in the step's commit message.
//!
//! - **fp16 activations** ([`PathOptions::activations`]): every activation
//!   buffer of the [`Workspace`] in binary16, every kernel in its `_f16`
//!   instantiation; the arithmetic inside the kernels stays fp32.
//! - **A copy of the product weights at load** ([`PathOptions::weights`]):
//!   either an aligned copy of the weights whose file offset is not a
//!   multiple of 16 bytes, so that `linear` takes its vector-load path, or a
//!   copy of every product weight converted to fp16, which halves what the
//!   products read. The copy breaks "weights where they lie" for those
//!   tensors only; the tables, biases and norm parameters are never copied.
//!   [`EncoderBert::own_weight_bytes`] is what the copy costs.
//! - **The fused projection** ([`PathOptions::fuse_qkv`]): the query, key
//!   and value weights of a layer concatenated into one `3w × w` weight with
//!   one `3w` bias in the copy, so a layer dispatches one product instead of
//!   three. The file holds three tensors, so fusing means copying them.
//!
//! # Binding
//!
//! [`EncoderBert::new`] looks every tensor up by the names the publishers'
//! files carry (`embeddings.word_embeddings.weight`,
//! `encoder.layer.N.attention.self.query.weight` and so on, under the
//! prefix the caller found: none in the files of the embedders, `roberta.`
//! in the files of the three label models, whose head tensors
//! (`classifier.*`) stand beside the prefix; read in the files of the model
//! set on 2026-11-12 and 2026-11-13) and checks its shape and its dtype; a
//! tensor that is missing is [`Code::Missing`](crate::error::Code::Missing)
//! naming it, one of another shape [`Code::Format`](crate::error::Code::Format)
//! naming it with both shapes. The tables and the product weights share one
//! dtype, the file's. Biases and norm parameters are fp32 on the GPU,
//! because the routines add them in fp32: where the file holds them in
//! fp32 they are read where they lie, and where it holds them in 16 bits
//! (the bf16 checkpoint of the named-entity model, the fp16 file of the
//! zero-shot classifier) each is widened exactly into the copy buffer at
//! load, a few kilobytes per layer. A bound tensor is kept as the index of
//! its buffer and its byte offset ([`Bound`]): the index of its file among
//! the model's weight files, or one past them for the path's own copy
//! buffer.
//!
//! # Levels and stages
//!
//! [`EncoderBert::encode`] reports the end of each level, the embedding and
//! every layer, to its [`Sink`], and names the [`GpuStage`] of every
//! dispatch it asks a pass for: the pipeline's sink ignores both and keeps
//! one pass, the layer test's sink commits the pass at each level and reads
//! `x` back, which is how the bring-up through the levels names the first
//! deviating layer (`runtime/tests/layers_exact.rs`), and the timers' sink
//! commits one command buffer per dispatch and attributes its GPU time to
//! the stage (`crate::pipeline::timers`).

use crate::config::{Activation as ConfigActivation, EncoderConfig, Head};
use crate::error::Error;
use crate::gpu::routines::attention::{Attention, AttentionOperands, AttentionOptions, AttentionShape, Form};
use crate::gpu::routines::embed::{Embed, EmbedOperands, EmbedOptions, EmbedShape};
use crate::gpu::routines::gate::{Gate, GateShape};
use crate::gpu::routines::linear::{Activation, Linear, LinearShape, Tile, WeightDtype};
use crate::gpu::routines::norm::{Norm, NormKind, NormOperands, NormOptions, NormShape};
use crate::gpu::routines::pool::{Pool, PoolOptions, PoolShape};
use crate::gpu::routines::{Operand, Precision};
use crate::gpu::{Buffer, Device, Pass, SubmittedPass};
use crate::pipeline::timers::{GpuStage, Timers};
use crate::weights::{Tensor, Weights};

use super::heads::{HeadOutput, HeadPath, HeadPipelines};
use super::{Libraries, ModelPath};

/// The dimensions of the path, read from `config.json`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BertShape {
    /// The hidden size.
    pub width: u32,
    /// The attention heads.
    pub heads: u32,
    /// The width over the heads.
    pub head_dim: u32,
    /// The width of the feed-forward block.
    pub intermediate: u32,
    /// The layers.
    pub layers: u32,
    /// The rows of the word table.
    pub vocab: u32,
    /// The rows of the position table.
    pub positions: u32,
    /// The rows of the type table.
    pub types: u32,
    /// Added to every position index.
    pub position_offset: u32,
    /// The epsilon of every `LayerNorm`.
    pub eps: f32,
    /// The activation of the feed-forward block.
    pub activation: Activation,
    /// The dtype of the tables and the product weights in the file.
    pub dtype: WeightDtype,
}

impl BertShape {
    /// The widest row the encoder routines hold in registers.
    const MAX_WIDTH: u32 = Norm::MAX_WIDTH;

    /// The shape of `config` with the family's position offset and the
    /// file's dtype, checked against what the routines take; the GTE path
    /// (`super::encoder_gte`) reads the same fields of its configuration.
    pub(super) fn of(config: &EncoderConfig, position_offset: u32, dtype: WeightDtype) -> Result<BertShape, Error> {
        let dimension = |name: &str, value: usize| -> Result<u32, Error> {
            u32::try_from(value)
                .ok()
                .filter(|&value| value > 0)
                .ok_or_else(|| Error::format(format!("{name} is {value}, which the model path cannot take")))
        };
        let width = dimension("hidden_size", config.hidden_size)?;
        let heads = dimension("num_attention_heads", config.num_attention_heads)?;
        if !width.is_multiple_of(heads) {
            return Err(Error::format(format!("hidden_size {width} is not a multiple of num_attention_heads {heads}")));
        }
        let head_dim = width / heads;
        if !Attention::HEAD_DIMS.contains(&head_dim) {
            return Err(Error::unsupported(format!(
                "a head dimension of {head_dim}; the attention routine is instantiated for {:?}",
                Attention::HEAD_DIMS
            )));
        }
        if width > Self::MAX_WIDTH {
            return Err(Error::unsupported(format!(
                "a hidden size of {width}; the encoder routines hold rows up to {} in registers",
                Self::MAX_WIDTH
            )));
        }
        let activation = match config.hidden_act {
            ConfigActivation::Gelu => Activation::Gelu,
            ConfigActivation::GeluTanh => Activation::GeluTanh,
            ConfigActivation::Relu => Activation::Relu,
            ConfigActivation::Silu => Activation::Silu,
        };
        Ok(BertShape {
            width,
            heads,
            head_dim,
            intermediate: dimension("intermediate_size", config.intermediate_size)?,
            layers: dimension("num_hidden_layers", config.num_hidden_layers)?,
            vocab: dimension("vocab_size", config.vocab_size)?,
            positions: dimension("max_position_embeddings", config.max_position_embeddings)?,
            types: dimension("type_vocab_size", config.type_vocab_size)?,
            position_offset,
            eps: config.layer_norm_eps as f32,
            activation,
            dtype,
        })
    }
}

/// Whether and how the product weights are copied at load (module header,
/// `# The options of step 32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WeightCopy {
    /// Every weight where it lies in the mapped file.
    #[default]
    None,
    /// The product weights whose file offset is not a multiple of 16 bytes
    /// are copied once into an aligned buffer, in the file's dtype.
    Aligned,
    /// Every product weight is copied once, converted to fp16.
    F16,
}

/// The choices of step 32 for one model (module header).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PathOptions {
    /// The type of every activation buffer.
    pub activations: Precision,
    /// The copy of the product weights at load.
    pub weights: WeightCopy,
    /// One product over the concatenated query, key and value weights per
    /// layer instead of three; the three tensors are copied for it.
    pub fuse_qkv: bool,
}

impl PathOptions {
    /// Step 30's path: fp32, every weight where it lies, three projections.
    pub const STEP_30: PathOptions =
        PathOptions { activations: Precision::F32, weights: WeightCopy::None, fuse_qkv: false };

    /// The choice step 32 measured for the model of `shape`, kept only where
    /// the wall time over the frozen request set improved and the closeness
    /// test still passed. Both BERT embedders brought up so far,
    /// all-MiniLM-L6-v2 and bge-small-en-v1.5, run with fp16 activations,
    /// the product weights copied to fp16 and the fused projection; the
    /// closeness run of 2026-11-13 passed on both with a minimum cosine of
    /// 0.999999140 and 0.999999280 against the bar of 0.999, and the layer
    /// test with a largest deviation of 8.6e-3 and 7.3e-3
    /// (`runtime/tests/layers_exact.rs`, `# The fp16 tolerance`). A
    /// model a later step brings up starts here as well and falls back to
    /// [`PathOptions::STEP_30`] in this function when its own closeness run
    /// fails, which is why the rule reads the shape and not a model name.
    ///
    /// multilingual-e5-base (step 35, the XLM-RoBERTa variant) keeps the
    /// same options: on 2026-11-13 its closeness run passed with a minimum
    /// cosine of 0.999983723 (1.000000000 under [`PathOptions::STEP_30`]),
    /// its layer test with a largest deviation of 2.7e-2 after layer 11 on
    /// hidden states of magnitude up to about 32, and the median wall time
    /// over its frozen request set fell from 8.187 s to 6.129 s.
    ///
    /// **bge-m3 (step 36, XLM-RoBERTa large: 24 layers of width 1 024)
    /// keeps its activations in fp32**, with the fp16 weight copy and the
    /// fused projection, and so does every model of that width, which is
    /// the rule's test. Measured on 2026-11-13 over its frozen request set
    /// (40 requests, 1 456 texts, 176 085 tokens): fp32 where the weights
    /// lie 25.297 s, fp32 with the fused projection 24.855 s, fp32 with the
    /// fp16 copy and the fusion 24.161 s, fp16 with both 20.053 s. The fp16
    /// path passes the closeness bar (minimum cosine 0.999957673 against
    /// 0.999999996 in fp32, both at the full 1 024 dimensions) but fails the
    /// layer test: on the 127-token text of the hidden-states record its
    /// deviation grows from layer 12 on to 8.5e-1 after layer 20 against a
    /// tolerance of 1e-1 + 1e-2 · |reference|, where the fp32 path deviates
    /// by 9.9e-4 and the recorded float32 reference itself lies 1.4e-3 from
    /// a float64 run (`runtime/tests/layers_exact.rs`, `# bge-m3`): the
    /// text's deep layers amplify every rounding a hundredfold, and the
    /// half's rounding becomes a deviation of the order of a wrong weight,
    /// which the layer test cannot tell apart. fp16 stays available through
    /// `ASIMA_PATH`; whether the closeness bar alone should decide for this
    /// model is put to the user with the step's report.
    ///
    /// snowflake-arctic-embed-m-v2.0 (step 38, the GTE path of
    /// `super::encoder_gte`: width 768, so fp16) measured on 2026-11-13 over
    /// its frozen request set (40 requests, 1 456 texts, 176 613 tokens):
    /// fp32 where the weights lie 10.405 s, fp32 with the fp16 copy 10.065 s,
    /// fp16 with the copy 8.265 s (the fused-projection flag changes nothing
    /// on that path, whose file packs the projections already). Its
    /// closeness run passed in fp16 with a minimum cosine of 0.999999449
    /// over the full 768 dimensions and 0.999999563 over the cut to 256
    /// (1.000000000 for both in fp32), and its layer test with a largest
    /// deviation of 1.10e-1 after layer 9 on the 127-token text in fp16
    /// (3.98e-4 in fp32; `runtime/tests/layers_exact.rs`, `# The GTE path`).
    ///
    /// The three label models of step 37 follow the same rule, measured on
    /// 2026-11-13: sat-3l-sm (width 768, fp16) passes its token-label bar
    /// with 28 467 of 28 468 labels identical and the named-entity model
    /// (width 768, bf16 weights, fp16 activations) with 27 953 of 27 953,
    /// against a bar of 99.9 percent; the zero-shot classifier (width
    /// 1 024, fp32 activations) passes its pair-label bar with 1 000 of
    /// 1 000 labels identical and a mean absolute probability difference
    /// below 1e-6 against a bar of 0.01.
    ///
    /// Measured on 2026-11-13 on the reference machine, median wall time
    /// over the frozen request set (`runtime/tests/closeness.rs`,
    /// `wall_time`), all-MiniLM-L6-v2 / bge-small-en-v1.5, one change at a
    /// time over step 30's 1.121 s / 1.974 s:
    ///
    /// - the aligned copy alone: 1.063 s / 2.061 s (bge-small copies
    ///   nothing, its file is aligned; the difference there is the
    ///   session's drift);
    /// - the fused projection alone, fp32: 1.168 s / 2.031 s, slower;
    /// - fp16 activations alone, staged in float: 1.192 s / 1.987 s, slower
    ///   or equal — fp16 in device memory alone pays nothing;
    /// - fp16 activations and the fp16 weight copy, staged in float: 1.013 s
    ///   / 1.969 s;
    /// - the same with the fused projection: 0.989 s / 1.959 s;
    /// - the same with the slices staged in half inside `linear`
    ///   (`staging` of `common.metal`): 0.889 s / 1.739 s — the lever;
    /// - half accumulation on `simdgroup_half8x8` besides: 0.897 s / 1.750 s,
    ///   no faster, so rejected on the wall time alone (its closeness was
    ///   not measured separately);
    /// - the attention staged in half as well: 0.855 s / 1.667 s;
    /// - without the fused projection at that point: 0.885 s / 1.730 s, so
    ///   the fusion stays;
    /// - [`Tile::for_shape`]'s threshold re-checked under the half kernels:
    ///   every product on the 64 × 64 tile 0.871 s / 1.711 s, every product
    ///   on the 32 × 32 tile 0.960 s / 2.036 s, the measured threshold
    ///   0.855 s / 1.667 s stands.
    #[must_use]
    pub fn measured(shape: &BertShape) -> PathOptions {
        let activations = if shape.width >= Self::F32_WIDTH { Precision::F32 } else { Precision::F16 };
        PathOptions { activations, weights: WeightCopy::F16, fuse_qkv: true }
    }

    /// The hidden size from which the activations stay in fp32
    /// ([`PathOptions::measured`], bge-m3).
    pub const F32_WIDTH: u32 = 1024;

    /// Options from a specification of comma-separated words, the form the
    /// tests take from `ASIMA_PATH`: `step30` (the whole of
    /// [`PathOptions::STEP_30`]), `f32` or `f16` (the activations), `aligned`
    /// or `copy-f16` (the weight copy), `fuse` (the fused projection).
    /// Words apply left to right over [`PathOptions::STEP_30`]; an unknown
    /// word is an error naming it.
    pub fn parse(spec: &str) -> Result<PathOptions, Error> {
        let mut options = PathOptions::STEP_30;
        for word in spec.split(',').map(str::trim).filter(|word| !word.is_empty()) {
            match word {
                "step30" => options = PathOptions::STEP_30,
                "f32" => options.activations = Precision::F32,
                "f16" => options.activations = Precision::F16,
                "aligned" => options.weights = WeightCopy::Aligned,
                "copy-f16" => options.weights = WeightCopy::F16,
                "fuse" => options.fuse_qkv = true,
                other => {
                    return Err(Error::argument(format!(
                        "the path option \"{other}\" is not one of step30, f32, f16, aligned, copy-f16, fuse"
                    )));
                }
            }
        }
        Ok(options)
    }

    /// The dtype the product weights have on the GPU under these options.
    pub(super) fn product_dtype(self, file_dtype: WeightDtype) -> WeightDtype {
        match self.weights {
            WeightCopy::F16 => WeightDtype::F16,
            WeightCopy::None | WeightCopy::Aligned => file_dtype,
        }
    }

    /// The options in words, for a record or a report.
    #[must_use]
    pub fn describe(self) -> String {
        format!(
            "{} activations, product weights {}, {} projections",
            self.activations.name(),
            match self.weights {
                WeightCopy::None => "where they lie",
                WeightCopy::Aligned => "copied where the file offset is unaligned",
                WeightCopy::F16 => "copied to fp16",
            },
            if self.fuse_qkv { "fused" } else { "three" }
        )
    }
}

/// A tensor bound at load: the index of its buffer among the weight files'
/// buffers followed by the path's own copy buffer, and the byte offset of
/// its first element inside that buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bound {
    buffer: usize,
    offset: usize,
}

impl Bound {
    /// The operand on the GPU, given the buffers in the order
    /// [`EncoderBert::buffers`] makes.
    pub(super) fn operand<'b>(self, buffers: &[&'b Buffer]) -> Operand<'b> {
        Operand { buffer: buffers[self.buffer], offset: self.offset }
    }
}

/// A linear map: its weight, `n` rows of `k`, and its bias of `n`.
#[derive(Debug, Clone, Copy)]
pub(super) struct Map {
    pub(super) weight: Bound,
    pub(super) bias: Bound,
}

/// A `LayerNorm`'s scale and shift.
#[derive(Debug, Clone, Copy)]
pub(super) struct NormWeights {
    pub(super) gamma: Bound,
    pub(super) beta: Bound,
}

/// The query, key and value maps of a layer: three, or one over the
/// concatenated weights.
#[derive(Debug, Clone, Copy)]
enum Projection {
    Separate([Map; 3]),
    Fused(Map),
}

/// The tensors of one layer, in the file's names.
#[derive(Debug, Clone, Copy)]
struct Layer {
    projection: Projection,
    output: Map,
    attention_norm: NormWeights,
    intermediate: Map,
    down: Map,
    output_norm: NormWeights,
}

/// The bytes of the path's own copy buffer while it is being filled: every
/// tensor starts at a multiple of 16 bytes, so that `linear` takes its
/// vector-load path, and is converted on the way where the caller asks.
struct Copy {
    bytes: Vec<u8>,
}

/// One element of `from` widened to f32, which is exact for every weight
/// dtype.
fn element_to_f32(chunk: &[u8], from: WeightDtype) -> f32 {
    match from {
        WeightDtype::F32 => f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
        WeightDtype::Bf16 => crate::gpu::reference::bf16_to_f32(u16::from_ne_bytes([chunk[0], chunk[1]])),
        WeightDtype::F16 => crate::gpu::reference::f16_to_f32(u16::from_ne_bytes([chunk[0], chunk[1]])),
    }
}

/// `bytes`, elements of `from`, as fp32 bytes.
fn widened_to_f32(bytes: &[u8], from: WeightDtype) -> Vec<u8> {
    if from == WeightDtype::F32 {
        return bytes.to_vec();
    }
    let mut out = Vec::with_capacity(bytes.len() / from.size() * 4);
    for chunk in bytes.chunks_exact(from.size()) {
        out.extend_from_slice(&element_to_f32(chunk, from).to_ne_bytes());
    }
    out
}

impl Copy {
    const ALIGNMENT: usize = 16;

    /// Appends `bytes`, elements of `from`, converted to `to`, and returns
    /// the offset of the first. Two conversions exist: a product weight to
    /// fp16 where the options ask for it, every element widened to f32
    /// exactly and rounded to the nearest half, and a bias or norm
    /// parameter the file holds in 16 bits to fp32, which is exact.
    fn push(&mut self, bytes: &[u8], from: WeightDtype, to: WeightDtype) -> usize {
        let pad = (Self::ALIGNMENT - self.bytes.len() % Self::ALIGNMENT) % Self::ALIGNMENT;
        self.bytes.extend(std::iter::repeat_n(0u8, pad));
        let offset = self.bytes.len();
        if from == to {
            self.bytes.extend_from_slice(bytes);
            return offset;
        }
        match to {
            WeightDtype::F16 => {
                self.bytes.reserve(bytes.len() / from.size() * 2);
                for chunk in bytes.chunks_exact(from.size()) {
                    let half = crate::gpu::reference::f32_to_f16(element_to_f32(chunk, from));
                    self.bytes.extend_from_slice(&half.to_ne_bytes());
                }
            }
            WeightDtype::F32 => self.bytes.extend(widened_to_f32(bytes, from)),
            WeightDtype::Bf16 => unreachable!("nothing is converted to bf16"),
        }
        offset
    }
}

/// Looks tensors up and checks them against what the path expects.
pub(super) struct Binder<'w> {
    weights: &'w Weights,
    files: Vec<&'w std::path::Path>,
    dtype: WeightDtype,
    options: PathOptions,
    /// The copy buffer being filled; its index among the buffers is
    /// `files.len()`, and no buffer is made when nothing was copied.
    copy: Copy,
    /// The dtype the product weights take in the copy.
    copy_dtype: WeightDtype,
}

impl<'w> Binder<'w> {
    /// A binder over `weights` whose tables and product weights are of
    /// `dtype`, copying under `options`.
    pub(super) fn new(weights: &'w Weights, dtype: WeightDtype, options: PathOptions) -> Binder<'w> {
        Binder {
            weights,
            files: weights.files().collect(),
            dtype,
            options,
            copy: Copy { bytes: Vec::new() },
            copy_dtype: options.product_dtype(dtype),
        }
    }

    /// The copy buffer on `device` once every tensor is bound: `None` when
    /// nothing was copied.
    pub(super) fn into_own_buffer(self, device: &Device) -> Result<Option<Buffer>, Error> {
        if self.copy.bytes.is_empty() {
            return Ok(None);
        }
        let mut buffer = device.new_buffer(self.copy.bytes.len())?;
        // SAFETY: a fresh buffer; no pass uses it yet.
        unsafe { buffer.bytes_mut() }.copy_from_slice(&self.copy.bytes);
        Ok(Some(buffer))
    }

    /// The tensor `name` checked against `shape`; a table or product weight
    /// (`parameter` false) must have the model's dtype, a bias or norm
    /// parameter may have any, because it is widened to fp32 where it is
    /// not. It borrows the weights, not the binder.
    fn tensor(&self, name: &str, shape: &[usize], parameter: bool) -> Result<Tensor<'w>, Error> {
        let tensor = self.weights.tensor(name)?;
        if tensor.shape() != shape {
            return Err(Error::format(format!(
                "tensor \"{name}\" has shape {:?}, the model path needs {shape:?}",
                tensor.shape()
            ))
            .in_file(tensor.file()));
        }
        if !parameter && tensor.weight_dtype() != self.dtype {
            return Err(Error::format(format!(
                "tensor \"{name}\" is {:?}, the model path needs {:?}: the word table is {:?} and every table and product weight shares its dtype",
                tensor.weight_dtype(),
                self.dtype,
                self.dtype
            ))
            .in_file(tensor.file()));
        }
        Ok(tensor)
    }

    /// The tensor where it lies in its file.
    fn in_place(&self, tensor: &Tensor<'_>) -> Result<Bound, Error> {
        let file = self.files.iter().position(|file| *file == tensor.file()).ok_or_else(|| {
            Error::format(format!("tensor \"{}\" lies in a file the weights do not list", tensor.name()))
        })?;
        Ok(Bound { buffer: file, offset: tensor.offset() })
    }

    /// Binds a table of the model's dtype where it lies.
    pub(super) fn table(&self, name: &str, shape: &[usize]) -> Result<Bound, Error> {
        let tensor = self.tensor(name, shape, false)?;
        self.in_place(&tensor)
    }

    /// Binds a bias or norm parameter in fp32: where it lies when the file
    /// holds it in fp32, widened exactly into the copy otherwise.
    pub(super) fn parameter(&mut self, name: &str, shape: &[usize]) -> Result<Bound, Error> {
        let tensor = self.tensor(name, shape, true)?;
        if tensor.weight_dtype() == WeightDtype::F32 {
            return self.in_place(&tensor);
        }
        Ok(self.copied(tensor.bytes(), tensor.weight_dtype(), WeightDtype::F32))
    }

    /// Binds a product weight under the options: in the copy when the
    /// options copy it, where it lies otherwise.
    pub(super) fn product_weight(&mut self, name: &str, n: usize, k: usize) -> Result<Bound, Error> {
        let tensor = self.tensor(name, &[n, k], false)?;
        let copied = match self.options.weights {
            WeightCopy::None => false,
            WeightCopy::Aligned => !tensor.offset().is_multiple_of(Copy::ALIGNMENT),
            WeightCopy::F16 => true,
        };
        if !copied {
            return self.in_place(&tensor);
        }
        let from = tensor.weight_dtype();
        let to = self.copy_dtype;
        Ok(self.copied(tensor.bytes(), from, to))
    }

    fn copied(&mut self, bytes: &[u8], from: WeightDtype, to: WeightDtype) -> Bound {
        Bound { buffer: self.files.len(), offset: self.copy.push(bytes, from, to) }
    }

    /// A linear map `prefix.weight` of `n` rows of `k` with its bias
    /// `prefix.bias`.
    pub(super) fn map(&mut self, prefix: &str, n: usize, k: usize) -> Result<Map, Error> {
        Ok(Map {
            weight: self.product_weight(&format!("{prefix}.weight"), n, k)?,
            bias: self.parameter(&format!("{prefix}.bias"), &[n])?,
        })
    }

    /// The three projections of a layer concatenated in the copy: the
    /// weights as one `3w × w` tensor, the biases as one `3w` vector in
    /// fp32.
    fn fused(&mut self, prefixes: [&str; 3], width: usize) -> Result<Map, Error> {
        let mut weight_bytes = Vec::with_capacity(3 * width * width * self.dtype.size());
        let mut bias_bytes = Vec::with_capacity(3 * width * 4);
        for prefix in prefixes {
            weight_bytes.extend_from_slice(self.tensor(&format!("{prefix}.weight"), &[width, width], false)?.bytes());
            let bias = self.tensor(&format!("{prefix}.bias"), &[width], true)?;
            bias_bytes.extend(widened_to_f32(bias.bytes(), bias.weight_dtype()));
        }
        let weight = self.copied(&weight_bytes, self.dtype, self.copy_dtype);
        let bias = self.copied(&bias_bytes, WeightDtype::F32, WeightDtype::F32);
        Ok(Map { weight, bias })
    }

    /// A `LayerNorm`'s `prefix.weight` and `prefix.bias` of `width`.
    pub(super) fn norm(&mut self, prefix: &str, width: usize) -> Result<NormWeights, Error> {
        Ok(NormWeights {
            gamma: self.parameter(&format!("{prefix}.weight"), &[width])?,
            beta: self.parameter(&format!("{prefix}.bias"), &[width])?,
        })
    }
}

/// The path of one model: its shape, its options and its bound tensors.
#[derive(Debug)]
pub struct EncoderBert {
    shape: BertShape,
    options: PathOptions,
    word: Bound,
    position: Bound,
    types: Bound,
    embed_norm: NormWeights,
    layers: Vec<Layer>,
    /// The label head, when the model carries one.
    head: Option<HeadPath>,
    /// The copy buffer: the product weights the options asked to copy, the
    /// fused projections, and the biases and norm parameters widened from
    /// 16 bits.
    own: Option<Buffer>,
}

impl EncoderBert {
    /// The prefixes under which the files of the model set name the
    /// encoder's tensors: none, or `roberta.`; [`EncoderBert::prefix`] finds
    /// the one a file uses.
    pub const PREFIXES: [&str; 2] = ["", "roberta."];

    /// The prefix under which `weights` name the encoder's tensors
    /// ([`EncoderBert::PREFIXES`]); [`Code::Missing`](crate::error::Code::Missing)
    /// naming the word table under both when neither fits.
    pub fn prefix(weights: &Weights) -> Result<&'static str, Error> {
        Self::PREFIXES
            .into_iter()
            .find(|prefix| weights.describe(&format!("{prefix}{}", Self::WORD_TABLE)).is_some())
            .ok_or_else(|| {
                Error::missing(format!(
                    "no weight file holds the word table under a known prefix: {}",
                    Self::PREFIXES
                        .iter()
                        .map(|prefix| format!("\"{prefix}{}\"", Self::WORD_TABLE))
                        .collect::<Vec<_>>()
                        .join(", ")
                ))
            })
    }

    const WORD_TABLE: &str = "embeddings.word_embeddings.weight";

    /// Binds the path of `config` to `weights`, which are wrapped on
    /// `device`; `position_offset` is the family's (module header), `prefix`
    /// the one [`EncoderBert::prefix`] found, `head` what `config.json`
    /// announces on top of the encoder, and `options` the choices of step
    /// 32, [`PathOptions::measured`] when none is given.
    pub fn new(
        config: &EncoderConfig,
        position_offset: u32,
        prefix: &str,
        head: &Head,
        weights: &Weights,
        device: &Device,
        options: Option<PathOptions>,
    ) -> Result<EncoderBert, Error> {
        let word_name = format!("{prefix}{}", Self::WORD_TABLE);
        let dtype = weights.tensor(&word_name)?.weight_dtype();
        let shape = BertShape::of(config, position_offset, dtype)?;
        let options = options.unwrap_or_else(|| PathOptions::measured(&shape));
        let mut binder = Binder::new(weights, dtype, options);
        let (width, intermediate) = (shape.width as usize, shape.intermediate as usize);
        let mut layers = Vec::with_capacity(shape.layers as usize);
        for index in 0..shape.layers {
            let at = |suffix: &str| format!("{prefix}encoder.layer.{index}.{suffix}");
            let projection = if options.fuse_qkv {
                Projection::Fused(binder.fused(
                    [&at("attention.self.query"), &at("attention.self.key"), &at("attention.self.value")],
                    width,
                )?)
            } else {
                Projection::Separate([
                    binder.map(&at("attention.self.query"), width, width)?,
                    binder.map(&at("attention.self.key"), width, width)?,
                    binder.map(&at("attention.self.value"), width, width)?,
                ])
            };
            layers.push(Layer {
                projection,
                output: binder.map(&at("attention.output.dense"), width, width)?,
                attention_norm: binder.norm(&at("attention.output.LayerNorm"), width)?,
                intermediate: binder.map(&at("intermediate.dense"), intermediate, width)?,
                down: binder.map(&at("output.dense"), width, intermediate)?,
                output_norm: binder.norm(&at("output.LayerNorm"), width)?,
            });
        }
        let word = binder.table(&word_name, &[shape.vocab as usize, width])?;
        let position = binder
            .table(&format!("{prefix}embeddings.position_embeddings.weight"), &[shape.positions as usize, width])?;
        let types = binder
            .table(&format!("{prefix}embeddings.token_type_embeddings.weight"), &[shape.types as usize, width])?;
        let embed_norm = binder.norm(&format!("{prefix}embeddings.LayerNorm"), width)?;
        let head = HeadPath::bind(&mut binder, head, width)?;
        let own = binder.into_own_buffer(device)?;
        Ok(EncoderBert { shape, options, word, position, types, embed_norm, layers, head, own })
    }

    /// The dimensions of the path.
    #[must_use]
    pub fn shape(&self) -> &BertShape {
        &self.shape
    }

    /// The label head, when the model carries one.
    #[must_use]
    pub fn head(&self) -> Option<&HeadPath> {
        self.head.as_ref()
    }

    /// The options the path runs with.
    #[must_use]
    pub fn options(&self) -> &PathOptions {
        &self.options
    }

    /// The bytes of the copy of the product weights, 0 without one: what
    /// the options cost in memory beyond the mapped files.
    #[must_use]
    pub fn own_weight_bytes(&self) -> usize {
        self.own.as_ref().map_or(0, Buffer::len)
    }

    /// The buffers a run binds its tensors against: the weight files'
    /// buffers in file order, then the copy buffer when there is one.
    #[must_use]
    pub fn buffers<'a>(&'a self, files: Vec<&'a Buffer>) -> Vec<&'a Buffer> {
        let mut buffers = files;
        buffers.extend(self.own.as_ref());
        buffers
    }

    /// The pipelines the path dispatches, bound to the compiled libraries;
    /// the library's cache makes a second call compile nothing.
    pub fn pipelines<'l>(
        &self,
        libraries: &'l Libraries,
        pooling: Option<PoolOptions>,
    ) -> Result<Pipelines<'l>, Error> {
        let shape = &self.shape;
        let precision = self.options.activations;
        let product_dtype = self.options.product_dtype(shape.dtype);
        let linear = |activation, tile| {
            Linear::with_precision(&libraries.linear, product_dtype, true, activation, tile, precision)
        };
        Ok(Pipelines {
            linear: [
                [linear(Activation::None, Tile::T32X32)?, linear(shape.activation, Tile::T32X32)?],
                [linear(Activation::None, Tile::DEFAULT)?, linear(shape.activation, Tile::DEFAULT)?],
            ],
            linear_no_bias: None,
            attention: Attention::with_precision(
                &libraries.attention,
                shape.head_dim,
                AttentionOptions { form: Form::MEASURED, rotary: None },
                precision,
            )?,
            embed: Embed::with_precision(
                &libraries.embed,
                EmbedOptions { dtype: shape.dtype, position_table: true, type_table: true, type_ids: false },
                precision,
            )?,
            norm: Norm::with_precision(
                &libraries.norm,
                NormOptions { kind: NormKind::LayerNorm, residual: true, write_sum: false },
                precision,
            )?,
            gate: None,
            pool: pooling.map(|options| Pool::with_precision(&libraries.pool, options, precision)).transpose()?,
            head: self.head.as_ref().map(|head| head.pipelines(libraries, product_dtype, precision)).transpose()?,
        })
    }

    /// Encodes the whole path over one batch: the embedding, every layer,
    /// and what `batch.output` asks for at the end. The hidden state after
    /// the last layer lies in the workspace's `x`.
    pub fn encode(&self, run: &Run<'_>, batch: &BatchInputs<'_>, sink: &mut dyn Sink) -> Result<(), Error> {
        let ws = run.workspace;
        if batch.tokens > ws.tokens || batch.sequences > ws.sequences {
            return Err(Error::argument(format!(
                "a batch of {} tokens in {} sequences exceeds the workspace of {} tokens and {} sequences",
                batch.tokens, batch.sequences, ws.tokens, ws.sequences
            )));
        }
        self.encode_embedding(run, batch, sink)?;
        sink.level_done(0, &ws.x, batch.tokens)?;
        for (index, layer) in self.layers.iter().enumerate() {
            self.encode_layer(run, batch, layer, sink)?;
            sink.level_done(index + 1, &ws.x, batch.tokens)?;
        }
        match &batch.output {
            None => Ok(()),
            Some(BatchOutput::Pool(output)) => {
                let pool = run.pipelines.pool.as_ref().ok_or_else(|| {
                    Error::argument("a pooled output was asked for and the pipelines were made without a pooling")
                })?;
                let shape = PoolShape {
                    out_width: output.width,
                    ldy: output.width,
                    ..PoolShape::packed(batch.tokens, batch.sequences, self.shape.width)
                };
                pool.encode(sink.pass(GpuStage::Pool)?, &shape, Operand::whole(&ws.x), batch.extents, output.rows)?;
                Ok(())
            }
            Some(BatchOutput::Head(output)) => {
                let head = self
                    .head
                    .as_ref()
                    .ok_or_else(|| Error::argument("a label output was asked for and the model carries no head"))?;
                head.encode(run, batch, output, sink)
            }
        }
    }

    fn encode_embedding(&self, run: &Run<'_>, batch: &BatchInputs<'_>, sink: &mut dyn Sink) -> Result<(), Error> {
        let shape = &self.shape;
        let embed_shape = EmbedShape {
            tokens: batch.tokens,
            sequences: batch.sequences,
            max_length: batch.max_length,
            width: shape.width,
            vocab: shape.vocab,
            positions: shape.positions,
            types: shape.types,
            position_offset: shape.position_offset,
            ldy: shape.width,
            eps: shape.eps,
        };
        let buffers = run.buffers;
        run.pipelines.embed.encode(
            sink.pass(GpuStage::Embedding)?,
            &embed_shape,
            &EmbedOperands {
                ids: batch.ids,
                extents: batch.extents,
                word: self.word.operand(buffers),
                position: Some(self.position.operand(buffers)),
                types: Some(self.types.operand(buffers)),
                type_ids: None,
                gamma: self.embed_norm.gamma.operand(buffers),
                beta: self.embed_norm.beta.operand(buffers),
                y: Operand::whole(&run.workspace.x),
            },
        )?;
        Ok(())
    }

    fn encode_layer(
        &self,
        run: &Run<'_>,
        batch: &BatchInputs<'_>,
        layer: &Layer,
        sink: &mut dyn Sink,
    ) -> Result<(), Error> {
        let shape = &self.shape;
        let ws = run.workspace;
        let (t, w) = (batch.tokens, shape.width);
        let element = self.options.activations.size();
        let column = |index: u32| Operand { buffer: &ws.qkv, offset: (index * w) as usize * element };

        // The projections into the column ranges of `qkv`: one product over
        // the fused weight, or three.
        match &layer.projection {
            Projection::Fused(map) => {
                let fused = LinearShape::packed(t, 3 * w, w);
                run.product(sink, GpuStage::Projection, &fused, Operand::whole(&ws.x), map, column(0), false)?;
            }
            Projection::Separate(maps) => {
                let projection = LinearShape { ldy: 3 * w, ..LinearShape::packed(t, w, w) };
                for (index, map) in maps.iter().enumerate() {
                    let y = column(index as u32);
                    run.product(sink, GpuStage::Projection, &projection, Operand::whole(&ws.x), map, y, false)?;
                }
            }
        }

        run.attention(sink, batch, shape.heads, shape.head_dim)?;

        let square = LinearShape::packed(t, w, w);
        let (x, y) = (Operand::whole(&ws.attention), Operand::whole(&ws.o));
        run.product(sink, GpuStage::Output, &square, x, &layer.output, y, false)?;
        let norm_shape = NormShape::packed(t, w, shape.eps);
        run.norm(sink, &norm_shape, &ws.o, &ws.x, &layer.attention_norm, &ws.x1)?;

        let up = LinearShape::packed(t, shape.intermediate, w);
        let (x, y) = (Operand::whole(&ws.x1), Operand::whole(&ws.ffn));
        run.product(sink, GpuStage::Intermediate, &up, x, &layer.intermediate, y, true)?;
        let down = LinearShape::packed(t, w, shape.intermediate);
        let (x, y) = (Operand::whole(&ws.ffn), Operand::whole(&ws.down));
        run.product(sink, GpuStage::Down, &down, x, &layer.down, y, false)?;
        run.norm(sink, &norm_shape, &ws.down, &ws.x1, &layer.output_norm, &ws.x)
    }
}

/// The pipelines of one model, bound to the libraries. The BERT path makes
/// the ones every encoder dispatches; the GTE path (`super::encoder_gte`)
/// adds the product without a bias and the gate of its feed-forward block.
#[derive(Debug)]
pub struct Pipelines<'l> {
    /// Indexed by [tile fills the GPU, activation fused].
    pub(super) linear: [[Linear<'l>; 2]; 2],
    /// The product without a bias, indexed by [tile fills the GPU]; the
    /// GTE path's `up_gate_proj`.
    pub(super) linear_no_bias: Option<[Linear<'l>; 2]>,
    pub(super) attention: Attention<'l>,
    pub(super) embed: Embed<'l>,
    pub(super) norm: Norm<'l>,
    /// The gate of a gated feed-forward block; the GTE path.
    pub(super) gate: Option<Gate<'l>>,
    pub(super) pool: Option<Pool<'l>>,
    /// The head's own pipelines, when the model carries a head.
    pub(super) head: Option<HeadPipelines<'l>>,
}

/// The activation buffers of one batch, sized for the largest batch they
/// take, in the path's activation type; the GPU writes them and nothing is
/// read back but `x` by a sink.
#[derive(Debug)]
pub struct Workspace {
    tokens: u32,
    sequences: u32,
    width: u32,
    x: Buffer,
    x1: Buffer,
    qkv: Buffer,
    attention: Buffer,
    o: Buffer,
    /// The feed-forward block's rows: `intermediate` columns on the BERT
    /// path, `2 · intermediate` on the GTE path ([`ModelPath::ffn_columns`]).
    ffn: Buffer,
    down: Buffer,
}

impl Workspace {
    /// Buffers for at most `tokens` rows and `sequences` sequences of
    /// `path`.
    pub fn new(device: &Device, path: &ModelPath, tokens: u32, sequences: u32) -> Result<Workspace, Error> {
        let shape = path.shape();
        let element = path.options().activations.size();
        let rows = |columns: u32| device.new_buffer((tokens as usize * columns as usize * element).max(4));
        Ok(Workspace {
            tokens,
            sequences,
            width: shape.width,
            x: rows(shape.width)?,
            x1: rows(shape.width)?,
            qkv: rows(3 * shape.width)?,
            attention: rows(shape.width)?,
            o: rows(shape.width)?,
            ffn: rows(path.ffn_columns())?,
            down: rows(shape.width)?,
        })
    }

    /// Whether a batch of `tokens` rows in `sequences` sequences fits.
    #[must_use]
    pub fn fits(&self, tokens: u32, sequences: u32) -> bool {
        tokens <= self.tokens && sequences <= self.sequences
    }

    /// The hidden state after the last level, `tokens` rows of the width.
    #[must_use]
    pub fn x(&self) -> &Buffer {
        &self.x
    }

    /// The buffers a layer runs through, for the GTE path's stage order
    /// (`super::encoder_gte`): the block input `x`, the attention-normed
    /// `x1`, the projections `qkv`, the attention output, the output
    /// projection `o`, the feed-forward rows `ffn` and the down projection.
    pub(super) fn layer_buffers(&self) -> LayerBuffers<'_> {
        LayerBuffers {
            x: &self.x,
            x1: &self.x1,
            qkv: &self.qkv,
            attention: &self.attention,
            o: &self.o,
            ffn: &self.ffn,
            down: &self.down,
        }
    }

    /// The width of a row of `x`.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// The bytes of every buffer.
    #[must_use]
    pub fn bytes(&self) -> usize {
        [&self.x, &self.x1, &self.qkv, &self.attention, &self.o, &self.ffn, &self.down].iter().map(|b| b.len()).sum()
    }
}

/// The workspace's buffers by their role in a layer ([`Workspace::layer_buffers`]).
#[derive(Debug, Clone, Copy)]
pub(super) struct LayerBuffers<'a> {
    pub(super) x: &'a Buffer,
    pub(super) x1: &'a Buffer,
    pub(super) qkv: &'a Buffer,
    pub(super) attention: &'a Buffer,
    pub(super) o: &'a Buffer,
    pub(super) ffn: &'a Buffer,
    pub(super) down: &'a Buffer,
}

/// What one run of the path works with: the pipelines, the workspace and
/// the buffers the tensors are bound against.
#[derive(Debug, Clone, Copy)]
pub struct Run<'a> {
    /// The pipelines of the model.
    pub pipelines: &'a Pipelines<'a>,
    /// The activation buffers.
    pub workspace: &'a Workspace,
    /// The buffers in the order [`EncoderBert::buffers`] makes them.
    pub buffers: &'a [&'a Buffer],
}

impl Run<'_> {
    /// One product `y = x · Wᵀ + b`, the activation fused when asked, on the
    /// tile the measurement picks for the shape.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn product(
        &self,
        sink: &mut dyn Sink,
        stage: GpuStage,
        shape: &LinearShape,
        x: Operand<'_>,
        map: &Map,
        y: Operand<'_>,
        activated: bool,
    ) -> Result<(), Error> {
        let filling = usize::from(Tile::for_shape(shape.m, shape.n) == Tile::DEFAULT);
        let pipeline = &self.pipelines.linear[filling][usize::from(activated)];
        pipeline.encode(
            sink.pass(stage)?,
            shape,
            x,
            map.weight.operand(self.buffers),
            Some(map.bias.operand(self.buffers)),
            y,
        )?;
        Ok(())
    }

    /// One product `y = x · Wᵀ` without a bias or activation, on the tile
    /// the measurement picks for the shape; the pipelines must carry the
    /// product without a bias ([`Pipelines::linear_no_bias`]).
    pub(super) fn product_no_bias(
        &self,
        sink: &mut dyn Sink,
        stage: GpuStage,
        shape: &LinearShape,
        x: Operand<'_>,
        weight: Bound,
        y: Operand<'_>,
    ) -> Result<(), Error> {
        let pipelines = self.pipelines.linear_no_bias.as_ref().ok_or_else(|| {
            Error::argument("a product without a bias was asked for and the pipelines were made without one")
        })?;
        let filling = usize::from(Tile::for_shape(shape.m, shape.n) == Tile::DEFAULT);
        pipelines[filling].encode(sink.pass(stage)?, shape, x, weight.operand(self.buffers), None, y)?;
        Ok(())
    }

    /// The self-attention of a layer over the three column ranges of the
    /// workspace's `qkv` into its attention buffer, under the pipeline's
    /// options (rotary positions for the GTE path).
    pub(super) fn attention(
        &self,
        sink: &mut dyn Sink,
        batch: &BatchInputs<'_>,
        heads: u32,
        head_dim: u32,
    ) -> Result<(), Error> {
        let ws = self.workspace;
        let w = ws.width;
        let element = self.pipelines.attention.precision().size();
        let column = |index: u32| Operand { buffer: &ws.qkv, offset: (index * w) as usize * element };
        let shape = AttentionShape {
            ldq: 3 * w,
            ldk: 3 * w,
            ldv: 3 * w,
            ..AttentionShape::packed(batch.tokens, batch.sequences, batch.max_length, heads, head_dim)
        };
        self.pipelines.attention.encode(
            sink.pass(GpuStage::Attention)?,
            &shape,
            &AttentionOperands {
                q: column(0),
                k: column(1),
                v: column(2),
                o: Operand::whole(&ws.attention),
                extents: batch.extents,
                scratch: None,
            },
        )?;
        Ok(())
    }

    /// The gate of a gated feed-forward block in place over the first half
    /// of every row of the workspace's `ffn` ([`GateShape::in_place`]); the
    /// pipelines must carry the gate ([`Pipelines::gate`]).
    pub(super) fn gate(&self, sink: &mut dyn Sink, rows: u32, n: u32) -> Result<(), Error> {
        let gate = self
            .pipelines
            .gate
            .as_ref()
            .ok_or_else(|| Error::argument("a gate was asked for and the pipelines were made without one"))?;
        let ffn = Operand::whole(&self.workspace.ffn);
        gate.encode(sink.pass(GpuStage::Gate)?, &GateShape::in_place(rows, n), ffn, ffn)?;
        Ok(())
    }

    /// One `y = LayerNorm(x + residual)`.
    pub(super) fn norm(
        &self,
        sink: &mut dyn Sink,
        shape: &NormShape,
        x: &Buffer,
        residual: &Buffer,
        weights: &NormWeights,
        y: &Buffer,
    ) -> Result<(), Error> {
        self.pipelines.norm.encode(
            sink.pass(GpuStage::Norm)?,
            shape,
            &NormOperands {
                x: Operand::whole(x),
                residual: Some(Operand::whole(residual)),
                gamma: weights.gamma.operand(self.buffers),
                beta: Some(weights.beta.operand(self.buffers)),
                y: Operand::whole(y),
                sum: None,
            },
        )?;
        Ok(())
    }
}

/// The pooled output of a batch: `sequences` rows of `width` at the operand,
/// in fp32 whatever the path's activation type.
#[derive(Debug, Clone, Copy)]
pub struct PoolOutput<'a> {
    /// The rows, back to back.
    pub rows: Operand<'a>,
    /// The columns kept of each row, at most the hidden size.
    pub width: u32,
}

/// What a batch writes after its last layer.
#[derive(Debug, Clone, Copy)]
pub enum BatchOutput<'a> {
    /// The pooling of an embedder.
    Pool(PoolOutput<'a>),
    /// The label head of a classifier.
    Head(HeadOutput<'a>),
}

/// One packed batch on the GPU.
#[derive(Debug, Clone, Copy)]
pub struct BatchInputs<'a> {
    /// The rows of the batch.
    pub tokens: u32,
    /// The sequences of the batch.
    pub sequences: u32,
    /// The longest sequence.
    pub max_length: u32,
    /// The token ids, `tokens` of `u32`.
    pub ids: Operand<'a>,
    /// The extent table, `sequences` entries, rows from 0.
    pub extents: Operand<'a>,
    /// What the batch writes after its last layer, when the caller wants
    /// more than the hidden state.
    pub output: Option<BatchOutput<'a>>,
}

/// Where the dispatches of a batch go, and what happens at the end of a
/// level (module header, `# Levels and stages`).
pub trait Sink {
    /// The pass the next dispatch, one of `stage`, goes into.
    fn pass(&mut self, stage: GpuStage) -> Result<&mut Pass, Error>;

    /// The dispatches of `level` are encoded: 0 is the embedding, `n` the
    /// layer `n`; the hidden state is in `x`, `tokens` rows, once the pass
    /// has run.
    fn level_done(&mut self, level: usize, x: &Buffer, tokens: u32) -> Result<(), Error>;
}

/// The sink of the pipeline: one pass for the whole batch, every level
/// inside it.
#[derive(Debug)]
pub struct OnePass {
    pass: Option<Pass>,
}

impl OnePass {
    /// A sink over `pass`.
    #[must_use]
    pub fn new(pass: Pass) -> Self {
        OnePass { pass: Some(pass) }
    }

    /// The pass, to commit.
    pub fn into_pass(self) -> Result<Pass, Error> {
        self.pass.ok_or_else(|| Error::gpu("the pass was taken before the batch was encoded"))
    }
}

impl Sink for OnePass {
    fn pass(&mut self, _stage: GpuStage) -> Result<&mut Pass, Error> {
        self.pass.as_mut().ok_or_else(|| Error::gpu("the pass was taken before the batch was encoded"))
    }

    fn level_done(&mut self, _level: usize, _x: &Buffer, _tokens: u32) -> Result<(), Error> {
        Ok(())
    }
}

/// The sink of the timers: one command buffer per dispatch, each committed
/// as the next is begun and attributed to its stage when the batch is
/// waited for ([`Timed::finish`]).
#[derive(Debug)]
pub struct Timed<'d> {
    device: &'d Device,
    current: Option<(GpuStage, Pass)>,
    submitted: Vec<(GpuStage, SubmittedPass)>,
}

impl<'d> Timed<'d> {
    /// A sink on `device`.
    #[must_use]
    pub fn new(device: &'d Device) -> Self {
        Timed { device, current: None, submitted: Vec::new() }
    }

    fn commit_current(&mut self) -> Result<(), Error> {
        if let Some((stage, pass)) = self.current.take() {
            self.submitted.push((stage, pass.commit()?));
        }
        Ok(())
    }

    /// Commits what is still open, waits for every command buffer in order
    /// and adds each one's GPU time to its stage.
    pub fn finish(mut self, timers: &mut Timers) -> Result<(), Error> {
        self.commit_current()?;
        for (stage, pass) in self.submitted.drain(..) {
            timers.add_dispatch(stage, pass.wait()?);
        }
        Ok(())
    }
}

impl Sink for Timed<'_> {
    fn pass(&mut self, stage: GpuStage) -> Result<&mut Pass, Error> {
        self.commit_current()?;
        self.current = Some((stage, self.device.begin_pass()?));
        Ok(&mut self.current.as_mut().expect("a pass was begun").1)
    }

    fn level_done(&mut self, _level: usize, _x: &Buffer, _tokens: u32) -> Result<(), Error> {
        Ok(())
    }
}

/// The sink of the layer test: a pass per level, committed and waited for
/// at the level's end, and the hidden state read back as fp32 whatever the
/// path's activation type.
#[derive(Debug)]
pub struct Trace<'d> {
    device: &'d Device,
    width: usize,
    precision: Precision,
    pass: Option<Pass>,
    /// The hidden state after each level, `tokens × width` row-major.
    pub states: Vec<Vec<f32>>,
}

impl<'d> Trace<'d> {
    /// A trace on `device` for rows of `width` in `precision`.
    #[must_use]
    pub fn new(device: &'d Device, width: u32, precision: Precision) -> Self {
        Trace { device, width: width as usize, precision, pass: None, states: Vec::new() }
    }

    /// Commits and waits for the pass being encoded, if any.
    pub fn finish(&mut self) -> Result<(), Error> {
        if let Some(pass) = self.pass.take() {
            pass.commit()?.wait()?;
        }
        Ok(())
    }
}

impl Sink for Trace<'_> {
    fn pass(&mut self, _stage: GpuStage) -> Result<&mut Pass, Error> {
        if self.pass.is_none() {
            self.pass = Some(self.device.begin_pass()?);
        }
        Ok(self.pass.as_mut().expect("a pass was begun"))
    }

    fn level_done(&mut self, _level: usize, x: &Buffer, tokens: u32) -> Result<(), Error> {
        self.finish()?;
        let count = tokens as usize * self.width;
        // SAFETY: the pass that wrote `x` has completed, and no other is in flight.
        let bytes = unsafe { x.bytes() };
        self.states.push(match self.precision {
            Precision::F32 => bytes[..count * 4]
                .chunks_exact(4)
                .map(|chunk| f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect(),
            Precision::F16 => bytes[..count * 2]
                .chunks_exact(2)
                .map(|chunk| crate::gpu::reference::f16_to_f32(u16::from_ne_bytes([chunk[0], chunk[1]])))
                .collect(),
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_copy_aligns_every_tensor_and_converts_to_half() {
        let mut copy = Copy { bytes: Vec::new() };
        let floats = [1.0f32, -2.5, 0.1].iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<_>>();
        let first = copy.push(&floats, WeightDtype::F32, WeightDtype::F16);
        assert_eq!(first, 0);
        assert_eq!(copy.bytes.len(), 6, "three halves");
        let halves: Vec<f32> = copy.bytes[..6]
            .chunks_exact(2)
            .map(|chunk| crate::gpu::reference::f16_to_f32(u16::from_ne_bytes([chunk[0], chunk[1]])))
            .collect();
        assert_eq!(halves[0].to_bits(), 1.0f32.to_bits());
        assert_eq!(halves[1].to_bits(), (-2.5f32).to_bits());
        assert!((halves[2] - 0.1).abs() < 1e-4);
        let second = copy.push(&[0u8; 4], WeightDtype::F16, WeightDtype::F16);
        assert_eq!(second, 16, "the next tensor starts on the next 16-byte boundary");
        assert_eq!(copy.bytes.len(), 20);
        let bf16 = crate::gpu::reference::f32_to_bf16(3.0).to_ne_bytes();
        let third = copy.push(&bf16, WeightDtype::Bf16, WeightDtype::F16);
        assert_eq!(third, 32);
        let widened = crate::gpu::reference::f16_to_f32(u16::from_ne_bytes([copy.bytes[32], copy.bytes[33]]));
        assert_eq!(widened.to_bits(), 3.0f32.to_bits());
        // A bias stays fp32 in a copy that converts the weights to fp16.
        let bias = copy.push(&floats, WeightDtype::F32, WeightDtype::F32);
        assert_eq!(bias, 48);
        assert_eq!(&copy.bytes[48..60], &floats[..]);
        // A 16-bit bias or norm parameter is widened to fp32 exactly.
        let halves: Vec<u8> =
            [1.5f32, -0.25].iter().flat_map(|v| crate::gpu::reference::f32_to_f16(*v).to_ne_bytes()).collect();
        let wide = copy.push(&halves, WeightDtype::F16, WeightDtype::F32);
        assert_eq!(wide, 64);
        assert_eq!(
            f32::from_ne_bytes([copy.bytes[64], copy.bytes[65], copy.bytes[66], copy.bytes[67]]).to_bits(),
            1.5f32.to_bits()
        );
        assert_eq!(
            f32::from_ne_bytes([copy.bytes[68], copy.bytes[69], copy.bytes[70], copy.bytes[71]]).to_bits(),
            (-0.25f32).to_bits()
        );
        assert_eq!(widened_to_f32(&bf16, WeightDtype::Bf16), 3.0f32.to_ne_bytes().to_vec());

        let mut same = Copy { bytes: vec![0; 3] };
        assert_eq!(same.push(&[7u8; 8], WeightDtype::F32, WeightDtype::F32), 16);
        assert_eq!(&same.bytes[16..], &[7u8; 8]);
    }

    #[test]
    fn the_options_describe_themselves() {
        assert_eq!(
            PathOptions::STEP_30.describe(),
            "fp32 activations, product weights where they lie, three projections"
        );
        assert_eq!(PathOptions::default(), PathOptions::STEP_30);
        let measured = PathOptions { activations: Precision::F16, weights: WeightCopy::F16, fuse_qkv: true };
        assert_eq!(measured.describe(), "fp16 activations, product weights copied to fp16, fused projections");
        assert_eq!(PathOptions::STEP_30.product_dtype(WeightDtype::Bf16), WeightDtype::Bf16);
        assert_eq!(measured.product_dtype(WeightDtype::F32), WeightDtype::F16);
        assert_eq!(PathOptions::parse("f16, copy-f16,fuse").unwrap(), measured);
        assert_eq!(PathOptions::parse("").unwrap(), PathOptions::STEP_30);
        assert_eq!(PathOptions::parse("f16,step30").unwrap(), PathOptions::STEP_30);
        assert_eq!(PathOptions::parse("aligned").unwrap().weights, WeightCopy::Aligned);
        assert!(PathOptions::parse("bf16").unwrap_err().to_string().contains("bf16"));
    }
}

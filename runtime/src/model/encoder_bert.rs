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
//! | query | `linear`, bias | `x` | columns `0..w` of `qkv` (row stride `3w`) |
//! | key | `linear`, bias | `x` | columns `w..2w` of `qkv` |
//! | value | `linear`, bias | `x` | columns `2w..3w` of `qkv` |
//! | self-attention | `attention_packed`, streaming form | `qkv` as three column ranges, the extent table | `attention` |
//! | output | `linear`, bias | `attention` | `o` |
//! | attention norm | `norm_residual` | `o` + `x` | `x1` |
//! | intermediate | `linear`, bias, fused GELU | `x1` | `ffn` |
//! | down | `linear`, bias | `ffn` | `down` |
//! | output norm | `norm_residual` | `down` + `x1` | `x` |
//!
//! The three projections are three dispatches and not the one fused product
//! the kernel bound of step 23 ran, because the file holds `query`, `key`
//! and `value` as three tensors and the weights are used where they lie:
//! fusing them would mean a copy at load. Each writes its column range of
//! one buffer, so the attention reads q, k and v at offsets of one buffer
//! with a row stride of `3w`, as the bound did. The product's tile follows
//! [`Tile::for_shape`]; a weight whose offset in the file is not a multiple
//! of 16 bytes (all-MiniLM-L6-v2, whose data section starts 8 bytes off) is
//! read element-wise by the kernel, which the routine decides per dispatch.
//!
//! After the last layer the hidden state lies in `x`, and the caller's
//! pooling, when it asked for one, is one `pool_normalise` dispatch over it.
//!
//! # Binding
//!
//! [`EncoderBert::new`] looks every tensor up by the names the publishers'
//! files carry (`embeddings.word_embeddings.weight`,
//! `encoder.layer.N.attention.self.query.weight` and so on, without a
//! prefix: read in the files of the model set on 2026-11-12) and checks its
//! shape and its dtype; a tensor that is missing is
//! [`Code::Missing`](crate::error::Code::Missing) naming it, one of another
//! shape [`Code::Format`](crate::error::Code::Format) naming it with both
//! shapes. The tables and the product weights share one dtype, the file's;
//! biases and norm parameters are fp32, because the routines add them in
//! fp32. A bound tensor is kept as the index of its file and its byte
//! offset ([`Bound`]), which is all a dispatch needs beside the file's
//! buffer.
//!
//! # Levels
//!
//! [`EncoderBert::encode`] reports the end of each level, the embedding and
//! every layer, to its [`Sink`]: the pipeline's sink ignores it and keeps
//! one pass, the layer test's sink commits the pass there and reads `x`
//! back, which is how the bring-up through the levels names the first
//! deviating layer (`runtime/tests/layers_exact.rs`).

use crate::config::{Activation as ConfigActivation, EncoderConfig};
use crate::error::Error;
use crate::gpu::routines::Operand;
use crate::gpu::routines::attention::{Attention, AttentionOperands, AttentionOptions, AttentionShape, Form};
use crate::gpu::routines::embed::{Embed, EmbedOperands, EmbedOptions, EmbedShape};
use crate::gpu::routines::linear::{Activation, Linear, LinearShape, Tile, WeightDtype};
use crate::gpu::routines::norm::{Norm, NormKind, NormOperands, NormOptions, NormShape};
use crate::gpu::routines::pool::{Pool, PoolOptions, PoolShape};
use crate::gpu::{Buffer, Device, Pass};
use crate::weights::Weights;

use super::Libraries;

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
    /// The dtype of the tables and the product weights.
    pub dtype: WeightDtype,
}

impl BertShape {
    /// The widest row the encoder routines hold in registers.
    const MAX_WIDTH: u32 = Norm::MAX_WIDTH;

    fn of(config: &EncoderConfig, position_offset: u32, dtype: WeightDtype) -> Result<BertShape, Error> {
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

/// A tensor bound at load: the index of its file among the model's weight
/// files and the byte offset of its first element inside that file, which
/// is its offset inside the file's GPU buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bound {
    file: usize,
    offset: usize,
}

impl Bound {
    /// The operand on the GPU, given the weight files' buffers in file order.
    fn operand<'b>(self, buffers: &[&'b Buffer]) -> Operand<'b> {
        Operand { buffer: buffers[self.file], offset: self.offset }
    }
}

/// A linear map: its weight, `n` rows of `k`, and its bias of `n`.
#[derive(Debug, Clone, Copy)]
struct Map {
    weight: Bound,
    bias: Bound,
}

/// A `LayerNorm`'s scale and shift.
#[derive(Debug, Clone, Copy)]
struct NormWeights {
    gamma: Bound,
    beta: Bound,
}

/// The tensors of one layer, in the file's names.
#[derive(Debug, Clone, Copy)]
struct Layer {
    query: Map,
    key: Map,
    value: Map,
    output: Map,
    attention_norm: NormWeights,
    intermediate: Map,
    down: Map,
    output_norm: NormWeights,
}

/// Looks tensors up and checks them against what the path expects.
struct Binder<'w> {
    weights: &'w Weights,
    files: Vec<&'w std::path::Path>,
    dtype: WeightDtype,
}

impl Binder<'_> {
    /// Binds `name` with `shape`, as a table or product weight of the
    /// model's dtype when `parameter` is false, as a bias or norm parameter
    /// in fp32 when it is true.
    fn bind(&self, name: &str, shape: &[usize], parameter: bool) -> Result<Bound, Error> {
        let tensor = self.weights.tensor(name)?;
        if tensor.shape() != shape {
            return Err(Error::format(format!(
                "tensor \"{name}\" has shape {:?}, the model path needs {shape:?}",
                tensor.shape()
            ))
            .in_file(tensor.file()));
        }
        let needed = if parameter { WeightDtype::F32 } else { self.dtype };
        if tensor.weight_dtype() != needed {
            let why = if parameter {
                "the routines add biases and norm parameters in fp32".to_string()
            } else {
                format!("the word table is {:?} and every table and product weight shares its dtype", self.dtype)
            };
            return Err(Error::format(format!(
                "tensor \"{name}\" is {:?}, the model path needs {needed:?}: {why}",
                tensor.weight_dtype()
            ))
            .in_file(tensor.file()));
        }
        let file = self
            .files
            .iter()
            .position(|file| *file == tensor.file())
            .ok_or_else(|| Error::format(format!("tensor \"{name}\" lies in a file the weights do not list")))?;
        Ok(Bound { file, offset: tensor.offset() })
    }

    fn map(&self, prefix: &str, n: usize, k: usize) -> Result<Map, Error> {
        Ok(Map {
            weight: self.bind(&format!("{prefix}.weight"), &[n, k], false)?,
            bias: self.bind(&format!("{prefix}.bias"), &[n], true)?,
        })
    }

    fn norm(&self, prefix: &str, width: usize) -> Result<NormWeights, Error> {
        Ok(NormWeights {
            gamma: self.bind(&format!("{prefix}.weight"), &[width], true)?,
            beta: self.bind(&format!("{prefix}.bias"), &[width], true)?,
        })
    }
}

/// The path of one model: its shape and its bound tensors.
#[derive(Debug, Clone)]
pub struct EncoderBert {
    shape: BertShape,
    word: Bound,
    position: Bound,
    types: Bound,
    embed_norm: NormWeights,
    layers: Vec<Layer>,
}

impl EncoderBert {
    /// Binds the path of `config` to `weights`, which are opened and may be
    /// wrapped later; `position_offset` is the family's (module header).
    pub fn new(config: &EncoderConfig, position_offset: u32, weights: &Weights) -> Result<EncoderBert, Error> {
        let word_name = "embeddings.word_embeddings.weight";
        let dtype = weights.tensor(word_name)?.weight_dtype();
        let shape = BertShape::of(config, position_offset, dtype)?;
        let binder = Binder { weights, files: weights.files().collect(), dtype };
        let (width, intermediate) = (shape.width as usize, shape.intermediate as usize);
        let mut layers = Vec::with_capacity(shape.layers as usize);
        for index in 0..shape.layers {
            let at = |suffix: &str| format!("encoder.layer.{index}.{suffix}");
            layers.push(Layer {
                query: binder.map(&at("attention.self.query"), width, width)?,
                key: binder.map(&at("attention.self.key"), width, width)?,
                value: binder.map(&at("attention.self.value"), width, width)?,
                output: binder.map(&at("attention.output.dense"), width, width)?,
                attention_norm: binder.norm(&at("attention.output.LayerNorm"), width)?,
                intermediate: binder.map(&at("intermediate.dense"), intermediate, width)?,
                down: binder.map(&at("output.dense"), width, intermediate)?,
                output_norm: binder.norm(&at("output.LayerNorm"), width)?,
            });
        }
        Ok(EncoderBert {
            shape,
            word: binder.bind(word_name, &[shape.vocab as usize, width], false)?,
            position: binder.bind(
                "embeddings.position_embeddings.weight",
                &[shape.positions as usize, width],
                false,
            )?,
            types: binder.bind("embeddings.token_type_embeddings.weight", &[shape.types as usize, width], false)?,
            embed_norm: binder.norm("embeddings.LayerNorm", width)?,
            layers,
        })
    }

    /// The dimensions of the path.
    #[must_use]
    pub fn shape(&self) -> &BertShape {
        &self.shape
    }

    /// The pipelines the path dispatches, bound to the compiled libraries;
    /// the library's cache makes a second call compile nothing.
    pub fn pipelines<'l>(
        &self,
        libraries: &'l Libraries,
        pooling: Option<PoolOptions>,
    ) -> Result<Pipelines<'l>, Error> {
        let shape = &self.shape;
        let linear = |activation, tile| Linear::new(&libraries.linear, shape.dtype, true, activation, tile);
        Ok(Pipelines {
            linear: [
                [linear(Activation::None, Tile::T32X32)?, linear(shape.activation, Tile::T32X32)?],
                [linear(Activation::None, Tile::DEFAULT)?, linear(shape.activation, Tile::DEFAULT)?],
            ],
            attention: Attention::new(&libraries.attention, shape.head_dim, AttentionOptions { form: Form::MEASURED })?,
            embed: Embed::new(
                &libraries.embed,
                EmbedOptions { dtype: shape.dtype, type_table: true, type_ids: false },
            )?,
            norm: Norm::new(
                &libraries.norm,
                NormOptions { kind: NormKind::LayerNorm, residual: true, write_sum: false },
            )?,
            pool: pooling.map(|options| Pool::new(&libraries.pool, options)).transpose()?,
        })
    }

    /// Encodes the whole path over one batch: the embedding, every layer,
    /// and the pooling when `batch.output` asks for one. The hidden state
    /// after the last layer lies in the workspace's `x`.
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
        if let Some(output) = &batch.output {
            let pool = run.pipelines.pool.as_ref().ok_or_else(|| {
                Error::argument("a pooled output was asked for and the pipelines were made without a pooling")
            })?;
            let shape = PoolShape {
                out_width: output.width,
                ldy: output.width,
                ..PoolShape::packed(batch.tokens, batch.sequences, self.shape.width)
            };
            pool.encode(sink.pass()?, &shape, Operand::whole(&ws.x), batch.extents, output.rows)?;
        }
        Ok(())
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
            sink.pass()?,
            &embed_shape,
            &EmbedOperands {
                ids: batch.ids,
                extents: batch.extents,
                word: self.word.operand(buffers),
                position: self.position.operand(buffers),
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
        let column = |index: u32| Operand { buffer: &ws.qkv, offset: (index * w) as usize * 4 };

        // The three projections into the column ranges of `qkv`.
        let projection = LinearShape { ldy: 3 * w, ..LinearShape::packed(t, w, w) };
        for (index, map) in [layer.query, layer.key, layer.value].iter().enumerate() {
            run.product(sink, &projection, Operand::whole(&ws.x), map, column(index as u32), false)?;
        }

        let attention = AttentionShape {
            ldq: 3 * w,
            ldk: 3 * w,
            ldv: 3 * w,
            ..AttentionShape::packed(t, batch.sequences, batch.max_length, shape.heads, shape.head_dim)
        };
        run.pipelines.attention.encode(
            sink.pass()?,
            &attention,
            &AttentionOperands {
                q: column(0),
                k: column(1),
                v: column(2),
                o: Operand::whole(&ws.attention),
                extents: batch.extents,
                scratch: None,
            },
        )?;

        let square = LinearShape::packed(t, w, w);
        run.product(sink, &square, Operand::whole(&ws.attention), &layer.output, Operand::whole(&ws.o), false)?;
        let norm_shape = NormShape::packed(t, w, shape.eps);
        run.norm(sink, &norm_shape, &ws.o, &ws.x, &layer.attention_norm, &ws.x1)?;

        let up = LinearShape::packed(t, shape.intermediate, w);
        run.product(sink, &up, Operand::whole(&ws.x1), &layer.intermediate, Operand::whole(&ws.ffn), true)?;
        let down = LinearShape::packed(t, w, shape.intermediate);
        run.product(sink, &down, Operand::whole(&ws.ffn), &layer.down, Operand::whole(&ws.down), false)?;
        run.norm(sink, &norm_shape, &ws.down, &ws.x1, &layer.output_norm, &ws.x)
    }
}

/// The pipelines of one model, bound to the libraries.
#[derive(Debug)]
pub struct Pipelines<'l> {
    /// Indexed by [tile fills the GPU, activation fused].
    linear: [[Linear<'l>; 2]; 2],
    attention: Attention<'l>,
    embed: Embed<'l>,
    norm: Norm<'l>,
    pool: Option<Pool<'l>>,
}

/// The activation buffers of one batch, sized for the largest batch they
/// take; the GPU writes them and nothing is read back but `x` by a sink.
#[derive(Debug)]
pub struct Workspace {
    tokens: u32,
    sequences: u32,
    x: Buffer,
    x1: Buffer,
    qkv: Buffer,
    attention: Buffer,
    o: Buffer,
    ffn: Buffer,
    down: Buffer,
}

impl Workspace {
    /// Buffers for at most `tokens` rows and `sequences` sequences of
    /// `shape`.
    pub fn new(device: &Device, shape: &BertShape, tokens: u32, sequences: u32) -> Result<Workspace, Error> {
        let rows = |columns: u32| device.new_buffer((tokens as usize * columns as usize * 4).max(4));
        Ok(Workspace {
            tokens,
            sequences,
            x: rows(shape.width)?,
            x1: rows(shape.width)?,
            qkv: rows(3 * shape.width)?,
            attention: rows(shape.width)?,
            o: rows(shape.width)?,
            ffn: rows(shape.intermediate)?,
            down: rows(shape.width)?,
        })
    }

    /// Whether a batch of `tokens` rows in `sequences` sequences fits.
    #[must_use]
    pub fn fits(&self, tokens: u32, sequences: u32) -> bool {
        tokens <= self.tokens && sequences <= self.sequences
    }

    /// The bytes of every buffer.
    #[must_use]
    pub fn bytes(&self) -> usize {
        [&self.x, &self.x1, &self.qkv, &self.attention, &self.o, &self.ffn, &self.down].iter().map(|b| b.len()).sum()
    }
}

/// What one run of the path works with: the pipelines, the workspace and
/// the weight files' buffers in file order.
#[derive(Debug, Clone, Copy)]
pub struct Run<'a> {
    /// The pipelines of the model.
    pub pipelines: &'a Pipelines<'a>,
    /// The activation buffers.
    pub workspace: &'a Workspace,
    /// The weight files' buffers, in the order [`Weights::files`] names them.
    pub buffers: &'a [&'a Buffer],
}

impl Run<'_> {
    /// One product `y = x · Wᵀ + b`, the activation fused when asked, on the
    /// tile the measurement picks for the shape.
    fn product(
        &self,
        sink: &mut dyn Sink,
        shape: &LinearShape,
        x: Operand<'_>,
        map: &Map,
        y: Operand<'_>,
        activated: bool,
    ) -> Result<(), Error> {
        let filling = usize::from(Tile::for_shape(shape.m, shape.n) == Tile::DEFAULT);
        let pipeline = &self.pipelines.linear[filling][usize::from(activated)];
        pipeline.encode(
            sink.pass()?,
            shape,
            x,
            map.weight.operand(self.buffers),
            Some(map.bias.operand(self.buffers)),
            y,
        )?;
        Ok(())
    }

    /// One `y = LayerNorm(x + residual)`.
    fn norm(
        &self,
        sink: &mut dyn Sink,
        shape: &NormShape,
        x: &Buffer,
        residual: &Buffer,
        weights: &NormWeights,
        y: &Buffer,
    ) -> Result<(), Error> {
        self.pipelines.norm.encode(
            sink.pass()?,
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

/// The pooled output of a batch: `sequences` rows of `width` at the operand.
#[derive(Debug, Clone, Copy)]
pub struct PoolOutput<'a> {
    /// The rows, back to back.
    pub rows: Operand<'a>,
    /// The columns kept of each row, at most the hidden size.
    pub width: u32,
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
    /// The pooled output, when the caller wants one.
    pub output: Option<PoolOutput<'a>>,
}

/// Where the dispatches of a batch go, and what happens at the end of a
/// level (module header, `# Levels`).
pub trait Sink {
    /// The pass the next dispatch goes into.
    fn pass(&mut self) -> Result<&mut Pass, Error>;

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
    fn pass(&mut self) -> Result<&mut Pass, Error> {
        self.pass.as_mut().ok_or_else(|| Error::gpu("the pass was taken before the batch was encoded"))
    }

    fn level_done(&mut self, _level: usize, _x: &Buffer, _tokens: u32) -> Result<(), Error> {
        Ok(())
    }
}

/// The sink of the layer test: a pass per level, committed and waited for
/// at the level's end, and the hidden state read back.
#[derive(Debug)]
pub struct Trace<'d> {
    device: &'d Device,
    width: usize,
    pass: Option<Pass>,
    /// The hidden state after each level, `tokens × width` row-major.
    pub states: Vec<Vec<f32>>,
}

impl<'d> Trace<'d> {
    /// A trace on `device` for rows of `width`.
    #[must_use]
    pub fn new(device: &'d Device, width: u32) -> Self {
        Trace { device, width: width as usize, pass: None, states: Vec::new() }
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
    fn pass(&mut self) -> Result<&mut Pass, Error> {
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
        self.states.push(
            bytes[..count * 4]
                .chunks_exact(4)
                .map(|chunk| f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect(),
        );
        Ok(())
    }
}

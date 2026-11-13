//! The GTE model path (plan step 38): the encoder of snowflake-arctic-embed-m-v2.0,
//! read from the model code the publisher ships beside the weights
//! (`models/snowflake-arctic-embed-m-v2.0/modeling_hf_alibaba_nlp_gte.py`,
//! classes `GteEmbeddings`, `GteAttention`, `GteGatedMLP`, `GteLayer`;
//! read on 2026-11-13). Every stage is a dispatch of a routine of
//! `gpu::routines` into the same command buffer as on the BERT path, whose
//! binder, workspace, sinks and products this path reuses
//! (`super::encoder_bert`); what differs is listed here.
//!
//! # What the publisher's code does
//!
//! - **Embedding** (`GteEmbeddings.forward`): `LayerNorm(word[id] +
//!   type[0])`. There is no position table (`position_embedding_type` is
//!   `rope`), the type table has one row (`type_vocab_size` 1), and the
//!   norm is the embedding's `LayerNorm` with the model's epsilon. The
//!   rotary cosines and sines are computed here in the publisher's code and
//!   handed to every layer; asima computes them inside the attention kernel.
//! - **Positions**: with `unpad_inputs` the positions of every sequence are
//!   `0 .. length` (`torch.cat([self.position_ids[:l] for l in length])`),
//!   and without it `0 .. seq_length` per padded row, the same numbering;
//!   a packed batch numbers every sequence from 0, so no offset exists.
//! - **Attention** (`GteAttention.forward`): one product over the packed
//!   `qkv_proj` weight (`3w × w`, with a bias) whose output splits into
//!   query, key and value column ranges of width `w`; `apply_rotary_pos_emb`
//!   rotates the query and the key in the rotate-half form (`rotate_half`:
//!   `cat(−x₂, x₁)` over the two halves of the head dimension, so the pair
//!   is `(i, i + d/2)`) with the inverse frequencies `base^(−2i/d)` over the
//!   whole head dimension `d = 64` and the base `rope_theta` (160 000;
//!   `rope_scaling` is null, and the configuration reader refuses a set
//!   one); the scores are scaled by `1/√d` after the rotation
//!   (`_attention`, `attention_scores / math.sqrt(self.attention_head_size)`);
//!   `logn_attention_scale` is false, so no further scaling; the output
//!   product is `o_proj` (`w × w`, with a bias).
//! - **Layer order** (`GteLayer.forward`): post-norm, as BERT: `x1 =
//!   attn_ln(x + attention(x))`, then `x = mlp_ln(x1 + mlp(x1))`, both
//!   `LayerNorm` (`layer_norm_type` is `layer_norm`; the reader refuses
//!   `rms_norm`).
//! - **The feed-forward block** (`GteGatedMLP.forward`) is gated: one
//!   product over `up_gate_proj` (`2i × w`, **no bias**) whose output
//!   splits into `up` (the first `i` columns) and `gate` (the last `i`),
//!   then `act(gate) · up` with `hidden_act` `gelu` (the erf form,
//!   `ACT2FN["gelu"]`), then `down_proj` (`w × i`, with a bias).
//! - **Pooling**: the sentence-transformers files prescribe the first
//!   token (`1_Pooling/config.json`, `pooling_mode_cls_token`) and a
//!   `Normalize` module; `config_sentence_transformers.json` names the
//!   query prefix `query: `, which the caller passes as on every embedder.
//!   The vector has 768 dimensions; the cut to 256 (`matryoshka_dimensions`)
//!   is the optional shortening of the embedding call, the first 256
//!   columns scaled to unit length, which `pool_normalise` does in one
//!   dispatch. The reference record of step 10 cut the normalised vector and
//!   normalised again (`closeness.json`, `cut_rule`), which is the same
//!   vector: a cut commutes with a uniform scaling.
//!
//! # The stages
//!
//! Level 0 is `embed_sum_norm` without a position table into `x`. Then per
//! layer, with `t` the batch's rows, `w` the hidden size and `i` the
//! intermediate size:
//!
//! | Dispatch | Routine | Reads | Writes |
//! |---|---|---|---|
//! | query, key, value | `linear`, bias; one product over the packed weight | `x` | `qkv` (row stride `3w`) |
//! | self-attention | `attention_packed`, streaming form, rotary positions | `qkv` as three column ranges, the extent table | `attention` |
//! | output | `linear`, bias | `attention` | `o` |
//! | attention norm | `norm_residual` | `o` + `x` | `x1` |
//! | up and gate | `linear`, no bias, no activation | `x1` | `ffn` (`t × 2i`) |
//! | gate | `gated_activation`, in place | `ffn` | the first `i` columns of `ffn` |
//! | down | `linear`, bias | the first `i` columns of `ffn` at stride `2i` | `down` |
//! | output norm | `norm_residual` | `down` + `x1` | `x` |
//!
//! # Binding and the options of step 32
//!
//! The tensor names are the file's (`embeddings.word_embeddings.weight`,
//! `embeddings.token_type_embeddings.weight`, `embeddings.LayerNorm.*`,
//! `encoder.layer.N.attention.qkv_proj.*`, `.attention.o_proj.*`,
//! `.attn_ln.*`, `.mlp.up_gate_proj.weight`, `.mlp.down_proj.*`,
//! `.mlp_ln.*`; read in `model.safetensors` on 2026-11-13), with no prefix.
//! [`PathOptions`] apply as on the BERT path: the activations in the type
//! the options name, every product weight copied to fp16 under
//! [`WeightCopy::F16`](super::encoder_bert::WeightCopy::F16), the packed
//! `qkv_proj` and the packed `up_gate_proj` among them as single tensors.
//! The fused-projection option has nothing to do here, because the file
//! already holds the three projections as one tensor: the path dispatches
//! one product per layer whatever the option says, and no fusion copy is
//! made. [`PathOptions::measured`] reads the shape: width 768, so fp16
//! activations as multilingual-e5-base; the figures stand in the step's
//! commit message and in `runtime/tests/layers_exact.rs`.

use crate::config::GteConfig;
use crate::error::Error;
use crate::gpu::routines::Operand;
use crate::gpu::routines::attention::{Attention, AttentionOptions, Form};
use crate::gpu::routines::embed::{Embed, EmbedOperands, EmbedOptions, EmbedShape};
use crate::gpu::routines::gate::Gate;
use crate::gpu::routines::linear::{Activation, Linear, LinearShape, Tile};
use crate::gpu::routines::norm::{Norm, NormKind, NormOptions, NormShape};
use crate::gpu::routines::pool::{Pool, PoolOptions, PoolShape};
use crate::gpu::{Buffer, Device};
use crate::pipeline::timers::GpuStage;
use crate::weights::Weights;

use super::Libraries;
use super::encoder_bert::{
    BatchInputs, BatchOutput, BertShape, Binder, Bound, Map, NormWeights, PathOptions, Pipelines, Run, Sink,
    WorkspaceNeeds, batch_exceeds,
};

/// The tensors of one layer, in the file's names (module header).
#[derive(Debug, Clone, Copy)]
struct Layer {
    /// `attention.qkv_proj`, `3w × w` with its bias.
    qkv: Map,
    /// `attention.o_proj`.
    output: Map,
    /// `attn_ln`.
    attention_norm: NormWeights,
    /// `mlp.up_gate_proj.weight`, `2i × w`, no bias.
    up_gate: Bound,
    /// `mlp.down_proj`.
    down: Map,
    /// `mlp_ln`.
    output_norm: NormWeights,
}

/// The path of one GTE model: its shape, its options and its bound tensors.
#[derive(Debug)]
pub struct EncoderGte {
    shape: BertShape,
    options: PathOptions,
    /// The base of the rotary position frequencies.
    rope_base: f32,
    word: Bound,
    types: Bound,
    embed_norm: NormWeights,
    layers: Vec<Layer>,
    /// The copy buffer, as on the BERT path.
    own: Option<Buffer>,
}

impl EncoderGte {
    /// Binds the path of `config` to `weights`, which are wrapped on
    /// `device`, under `options` ([`PathOptions::measured`] when none is
    /// given). The file must pack the three projections (`pack_qkv`), as
    /// the one GTE model of the model set does.
    pub fn new(
        config: &GteConfig,
        weights: &Weights,
        device: &Device,
        options: Option<PathOptions>,
    ) -> Result<EncoderGte, Error> {
        if !config.pack_qkv {
            return Err(Error::unsupported(
                "a GTE model whose query, key and value weights are three tensors (pack_qkv false); the path binds the packed qkv_proj the model set's file holds",
            ));
        }
        let dtype = weights.tensor(Self::WORD_TABLE)?.weight_dtype();
        let shape = BertShape::of(&config.encoder, 0, dtype)?;
        let options = options.unwrap_or_else(|| PathOptions::measured(&shape));
        let rope_base = config.rope_theta as f32;
        if !(rope_base.is_finite() && rope_base > 0.0) {
            return Err(Error::format(format!(
                "rope_theta is {}, which the model path cannot take",
                config.rope_theta
            )));
        }
        let mut binder = Binder::new(weights, dtype, options);
        let (width, intermediate) = (shape.width as usize, shape.intermediate as usize);
        let mut layers = Vec::with_capacity(shape.layers as usize);
        for index in 0..shape.layers {
            let at = |suffix: &str| format!("encoder.layer.{index}.{suffix}");
            layers.push(Layer {
                qkv: binder.map(&at("attention.qkv_proj"), 3 * width, width)?,
                output: binder.map(&at("attention.o_proj"), width, width)?,
                attention_norm: binder.norm(&at("attn_ln"), width)?,
                up_gate: binder.product_weight(&at("mlp.up_gate_proj.weight"), 2 * intermediate, width)?,
                down: binder.map(&at("mlp.down_proj"), width, intermediate)?,
                output_norm: binder.norm(&at("mlp_ln"), width)?,
            });
        }
        let word = binder.table(Self::WORD_TABLE, &[shape.vocab as usize, width])?;
        let types = binder.table("embeddings.token_type_embeddings.weight", &[shape.types as usize, width])?;
        let embed_norm = binder.norm("embeddings.LayerNorm", width)?;
        let own = binder.into_own_buffer(device)?;
        Ok(EncoderGte { shape, options, rope_base, word, types, embed_norm, layers, own })
    }

    const WORD_TABLE: &str = "embeddings.word_embeddings.weight";

    /// The dimensions of the path.
    #[must_use]
    pub fn shape(&self) -> &BertShape {
        &self.shape
    }

    /// The options the path runs with.
    #[must_use]
    pub fn options(&self) -> &PathOptions {
        &self.options
    }

    /// The base of the rotary position frequencies, `rope_theta`.
    #[must_use]
    pub fn rope_base(&self) -> f32 {
        self.rope_base
    }

    /// The bytes of the copy of the product weights, 0 without one.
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

    /// The pipelines the path dispatches, bound to the compiled libraries.
    pub fn pipelines<'l>(
        &self,
        libraries: &'l Libraries,
        pooling: Option<PoolOptions>,
    ) -> Result<Pipelines<'l>, Error> {
        let shape = &self.shape;
        let precision = self.options.activations;
        let product_dtype = self.options.product_dtype(shape.dtype);
        let linear = |has_bias, activation, tile| {
            Linear::with_precision(&libraries.linear, product_dtype, has_bias, activation, tile, precision)
        };
        Ok(Pipelines {
            linear: [
                [linear(true, Activation::None, Tile::T32X32)?, linear(true, shape.activation, Tile::T32X32)?],
                [linear(true, Activation::None, Tile::DEFAULT)?, linear(true, shape.activation, Tile::DEFAULT)?],
            ],
            linear_no_bias: Some([
                linear(false, Activation::None, Tile::T32X32)?,
                linear(false, Activation::None, Tile::DEFAULT)?,
            ]),
            attention: Attention::with_precision(
                &libraries.attention,
                shape.head_dim,
                AttentionOptions { form: Form::MEASURED, rotary: Some(self.rope_base), causal: false },
                precision,
            )?,
            embed: Embed::with_precision(
                &libraries.embed,
                EmbedOptions {
                    dtype: shape.dtype,
                    position_table: false,
                    type_table: true,
                    type_ids: false,
                    norm: true,
                },
                precision,
            )?,
            norm: Norm::with_precision(
                &libraries.norm,
                NormOptions { kind: NormKind::LayerNorm, residual: true, write_sum: false },
                precision,
            )?,
            norm_plain: None,
            gate: Some(Gate::with_precision(&libraries.gate, shape.activation, precision)?),
            gated_mlp: None,
            pool: pooling.map(|options| Pool::with_precision(&libraries.pool, options, precision)).transpose()?,
            head: None,
        })
    }

    /// Encodes the whole path over one batch: the embedding, every layer,
    /// and the pooling `batch.output` asks for at the end. The hidden state
    /// after the last layer lies in the workspace's `x`.
    pub fn encode(&self, run: &Run<'_>, batch: &BatchInputs<'_>, sink: &mut dyn Sink) -> Result<(), Error> {
        let ws = run.workspace;
        let needs = WorkspaceNeeds {
            tokens: batch.tokens,
            sequences: batch.sequences,
            max_length: batch.max_length,
            scratch_bytes: 0,
        };
        if !ws.fits(&needs) {
            return Err(batch_exceeds(&needs, ws));
        }
        self.encode_embedding(run, batch, sink)?;
        sink.level_done(0, ws.x(), batch.tokens)?;
        for (index, layer) in self.layers.iter().enumerate() {
            self.encode_layer(run, batch, layer, sink)?;
            sink.level_done(index + 1, ws.x(), batch.tokens)?;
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
                pool.encode(sink.pass(GpuStage::Pool)?, &shape, Operand::whole(ws.x()), batch.extents, output.rows)?;
                Ok(())
            }
            Some(BatchOutput::Head(_)) => {
                Err(Error::argument("a label output was asked for and the model carries no head"))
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
            positions: 0,
            types: shape.types,
            position_offset: 0,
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
                position: None,
                types: Some(self.types.operand(buffers)),
                type_ids: None,
                gamma: Some(self.embed_norm.gamma.operand(buffers)),
                beta: Some(self.embed_norm.beta.operand(buffers)),
                y: Operand::whole(run.workspace.x()),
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
        let ws = run.workspace.layer_buffers();
        let (t, w, i) = (batch.tokens, shape.width, shape.intermediate);

        // The one product over the packed weight into the three column
        // ranges of `qkv`.
        let packed = LinearShape::packed(t, 3 * w, w);
        run.product(
            sink,
            GpuStage::Projection,
            &packed,
            Operand::whole(ws.x),
            &layer.qkv,
            Operand::whole(ws.qkv),
            false,
        )?;
        run.attention(sink, batch, shape.heads, shape.head_dim)?;

        let square = LinearShape::packed(t, w, w);
        run.product(
            sink,
            GpuStage::Output,
            &square,
            Operand::whole(ws.attention),
            &layer.output,
            Operand::whole(ws.o),
            false,
        )?;
        let norm_shape = NormShape::packed(t, w, shape.eps);
        run.norm(sink, &norm_shape, ws.o, ws.x, &layer.attention_norm, ws.x1)?;

        // Up and gate side by side, the gate in place over the up half, the
        // down product reading that half at the row stride 2i.
        let up_gate = LinearShape::packed(t, 2 * i, w);
        run.product_no_bias(
            sink,
            GpuStage::Intermediate,
            &up_gate,
            Operand::whole(ws.x1),
            layer.up_gate,
            Operand::whole(ws.ffn),
        )?;
        run.gate(sink, t, i)?;
        let down = LinearShape { ldx: 2 * i, ..LinearShape::packed(t, w, i) };
        run.product(sink, GpuStage::Down, &down, Operand::whole(ws.ffn), &layer.down, Operand::whole(ws.down), false)?;
        run.norm(sink, &norm_shape, ws.down, ws.x1, &layer.output_norm, ws.x)
    }
}

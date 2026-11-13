//! The Qwen3 decoder path as an embedder (plan step 41): Qwen3-Embedding-0.6B,
//! read from the publisher's reference implementation
//! (`bench/.venv/lib/python3.11/site-packages/transformers/models/qwen3/modeling_qwen3.py`,
//! classes `Qwen3RMSNorm`, `Qwen3Attention`, `Qwen3MLP`, `Qwen3DecoderLayer`,
//! `Qwen3Model`; transformers 5.22.2, the version the reference record of
//! step 10 names; read on 2026-11-13). Every stage is a dispatch of a
//! routine of `gpu::routines` into the same command buffer as on the BERT
//! path, whose binder, workspace, sinks and products this path reuses
//! (`super::encoder_bert`); what differs is listed here.
//!
//! # What the publisher's code does
//!
//! - **Embedding** (`Qwen3Model.forward`): `embed_tokens(ids)` and nothing
//!   else: no position table, no type table, no norm. The residual stream
//!   starts at the raw lookup, and the hidden-states record of step 10
//!   holds that lookup as its level 0.
//! - **A layer** (`Qwen3DecoderLayer.forward`) is pre-norm: `h = h +
//!   attention(input_layernorm(h))`, then `h = h + mlp(post_attention_layernorm(h))`,
//!   both norms `Qwen3RMSNorm`: `x · rsqrt(mean(x²) + eps) · weight` in
//!   fp32, `eps` the configuration's `rms_norm_eps` (1e-6).
//! - **Attention** (`Qwen3Attention.forward`): `q_proj` (`heads · d × w`,
//!   no bias: `attention_bias` is false), `k_proj` and `v_proj`
//!   (`kv_heads · d × w`, no bias); the queries and keys then go through
//!   `q_norm` and `k_norm`, an RMS norm **over each head's `d` values**
//!   with one weight of `d` per layer, before the rotation; the rotation is
//!   `apply_rotary_pos_emb` in the rotate-half form over the whole head
//!   dimension with the base `rope_theta` (1 000 000; `rope_scaling` is
//!   null, and the configuration reader refuses a set one), the positions
//!   counted from 0 in every sequence; the attention is causal (the model
//!   is `Qwen3ForCausalLM`'s decoder, the reference ran `Qwen3Model` with
//!   the `sdpa` attention, which applies the causal mask), with the scale
//!   `d^-0.5` and head `h` reading key head `h / (heads / kv_heads)`; the
//!   output product is `o_proj` (`w × heads · d`, no bias). Here `w` is
//!   1 024, `heads` 16, `kv_heads` 8 and `d` 128, so the heads together are
//!   2 048 wide, twice the hidden size.
//! - **The feed-forward block** (`Qwen3MLP.forward`):
//!   `down_proj(silu(gate_proj(x)) · up_proj(x))`, three products of
//!   `i = 3 072` without a bias.
//! - **The final norm** (`Qwen3Model.forward`): `norm(h)` after the last
//!   layer, the same RMS norm with its own weight; the record's level 28
//!   is this normed state (checked on 2026-11-13: the cosine between the
//!   record's last-token row of level 28 and its vector is 0.99999997, and
//!   normalising that row again moves it to 0.95).
//! - **Pooling**: the sentence-transformers files prescribe the last token
//!   (`1_Pooling/config.json`, `pooling_mode_lasttoken`) and a `Normalize`
//!   module; `config_sentence_transformers.json` names the query prompt
//!   `Instruct: Given a web search query, retrieve relevant passages that
//!   answer the query\nQuery:` (it ends on the colon, no space), which the
//!   caller passes as on every embedder, and no document prompt. No
//!   `sentence_bert_config.json` ships, so the token limit is the
//!   configuration's 32 768 positions, the limit the reference record
//!   states. The vector has 1 024 dimensions.
//!
//! # The stages
//!
//! Level 0 is `embed_sum_norm` without the norm into `x`, which carries the
//! residual stream `h` through every layer; `x1` carries the normed value a
//! block reads. Then, with `t` the batch's rows, `w` the hidden size, `q`
//! the width of the query heads (`heads · d`), `kv` the width of the key
//! heads and `i` the intermediate size, the first layer's input norm as one
//! `norm_residual` without a residual from `x` into `x1`, and per layer:
//!
//! | Dispatch | Routine | Reads | Writes |
//! |---|---|---|---|
//! | query, key, value | `linear`, no bias; one product over the fused weight, three otherwise | `x1` | the column ranges `0..q`, `q..q + kv`, `q + kv..q + 2kv` of `qkv` (row stride `q + 2kv`) |
//! | query norm | `norm_residual`, RMS, no residual, `heads` groups of `d` | `qkv` columns `0..q` | the same, in place |
//! | key norm | `norm_residual`, RMS, no residual, `kv_heads` groups of `d` | `qkv` columns `q..q + kv` | the same, in place |
//! | self-attention | `attention_packed`, streaming form, rotary positions, causal mask; per head with the keys split over threadgroups for a batch with a sequence over `OnePass::SPLIT_LENGTH` tokens | `qkv` as three column ranges, the extent table | `attention` (`t × q`) |
//! | output | `linear`, no bias | `attention` | `o` |
//! | post-attention norm | `norm_residual`, RMS, residual, sum | `o` + `x` | `x1`, and the sum into `x` |
//! | gate and up | `gated_mlp`, `SiLU` | `x1` | `ffn` (`t × i`) |
//! | down | `linear`, no bias | `ffn` | `down` |
//! | next input norm | `norm_residual`, RMS, residual, sum | `down` + `x` | `x1`, and the sum into `x` |
//!
//! The norm that closes a layer is the next layer's `input_layernorm`, or
//! the model's final `norm` after the last layer, so a layer costs two norm
//! dispatches and the residual add rides on each: the kernel's `sum` output
//! writes the stream back into `x` in place, which is sound because every
//! element is read before it is written by the same thread. The sink is
//! told the end of level `n` with `x` (the stream after layer `n`, what the
//! record holds) and of the last level with `x1` (the normed state the
//! record holds there); the pooling reads `x1`.
//!
//! # The per-head norm: a dispatch, not a staging step
//!
//! The plan leaves open whether the queries and keys are normed inside the
//! attention kernel as they are staged or by a norm dispatch over the
//! projection, and asks for the measurement. The path dispatches: two
//! `norm_residual` calls over the head groups of `qkv` ([`NormShape::grouped`]),
//! which read and write the projection once. Inside the kernel every query
//! block would norm every key block again (a sequence of `L` tokens has
//! `L / 32` query blocks, each staging all `L` keys), so the in-kernel form
//! does `L / 32` times the key-norm work and adds a cross-SIMD-group
//! reduction per staged row to the kernel's hot loop. The stage timers put
//! the two dispatches at 2.2 percent of the GPU time over the frozen
//! request set ([`DecoderQwen3::measured`]); that share is the most the
//! in-kernel form could save and the reason it was not built.
//!
//! # Binding and the options of step 32
//!
//! The tensor names are the file's (`embed_tokens.weight`,
//! `layers.N.self_attn.{q,k,v,o}_proj.weight`, `layers.N.self_attn.{q,k}_norm.weight`,
//! `layers.N.mlp.{gate,up,down}_proj.weight`, `layers.N.input_layernorm.weight`,
//! `layers.N.post_attention_layernorm.weight`, `norm.weight`; read in
//! `model.safetensors` on 2026-11-13: the file carries no `model.` prefix,
//! which the configuration's class would suggest, so the path looks the
//! word table up under both spellings, [`DecoderQwen3::PREFIXES`]). The
//! weights are bf16 and are read where they lie: `linear` and `gated_mlp`
//! widen a bf16 value by placing its bits in the upper half of a float,
//! which is exact, and the norm weights are widened the same way into the
//! copy buffer at load. [`PathOptions`] apply with one reading of their
//! own ([`DecoderQwen3::measured`]): the activations are those of
//! [`PathOptions::measured`] (fp32 under the width rule of steps 36 to 43,
//! fp16 since step 44); the fp16 weight copy is
//! not made, because on a bf16 file it halves nothing (both hold two bytes
//! per weight) and is not exact (a bf16 value below 6.1e-5 in magnitude
//! loses bits as a half subnormal, one below 6e-8 becomes zero, one at
//! 65 504 or above becomes infinite, while every other bf16 value converts
//! exactly: 8 significand bits into 11); and the fused projection, which
//! would copy the three projections of a layer into one `(q + 2kv) × w`
//! weight in the file's own type at 8 MiB per layer, gains nothing on this
//! model and stays off; both stay available through the options, and the
//! figures stand at [`DecoderQwen3::measured`].
//!
//! The bf16 file holds the word table and every product weight in bf16, as
//! the binder requires; the norm weights (`q_norm`, `k_norm`, the two
//! layer norms and the final norm) are bf16 as well and are parameters,
//! widened exactly.

use crate::config::Qwen3Config;
use crate::error::Error;
use crate::gpu::routines::Operand;
use crate::gpu::routines::attention::{Attention, AttentionOperands, AttentionOptions, AttentionShape, Form};
use crate::gpu::routines::embed::{Embed, EmbedOperands, EmbedOptions, EmbedShape};
use crate::gpu::routines::linear::{Activation, Linear, LinearShape, Tile};
use crate::gpu::routines::mlp::GatedMlp;
use crate::gpu::routines::norm::{Norm, NormKind, NormOperands, NormOptions, NormShape};
use crate::gpu::routines::pool::{Pool, PoolOptions, PoolShape};
use crate::gpu::{Buffer, Device};
use crate::pipeline::timers::GpuStage;
use crate::weights::Weights;

use super::Libraries;
use super::encoder_bert::{
    BatchInputs, BatchOutput, BertShape, Binder, Bound, OnePass, PathOptions, Pipelines, Run, Sink, WeightCopy,
    WorkspaceColumns, WorkspaceNeeds, activation_of, batch_exceeds,
};

/// The query, key and value weights of a layer: three, or one over the
/// concatenated weights.
#[derive(Debug, Clone, Copy)]
enum Projection {
    Separate([Bound; 3]),
    Fused(Bound),
}

/// The tensors of one layer, in the file's names (module header).
#[derive(Debug, Clone, Copy)]
struct Layer {
    projection: Projection,
    /// `self_attn.q_norm.weight`, `d` values.
    q_norm: Bound,
    /// `self_attn.k_norm.weight`, `d` values.
    k_norm: Bound,
    /// `self_attn.o_proj.weight`, `w × q`.
    output: Bound,
    /// `input_layernorm.weight`.
    input_norm: Bound,
    /// `post_attention_layernorm.weight`.
    post_norm: Bound,
    /// `mlp.gate_proj.weight`, `i × w`.
    gate: Bound,
    /// `mlp.up_proj.weight`, `i × w`.
    up: Bound,
    /// `mlp.down_proj.weight`, `w × i`.
    down: Bound,
}

/// The path of one Qwen3 model: its shape, its options and its bound
/// tensors.
#[derive(Debug)]
pub struct DecoderQwen3 {
    /// The dimensions; `heads` and `head_dim` are the query heads, and
    /// their product is not the width ([`DecoderQwen3::columns`]).
    shape: BertShape,
    kv_heads: u32,
    options: PathOptions,
    /// The base of the rotary position frequencies.
    rope_base: f32,
    word: Bound,
    layers: Vec<Layer>,
    /// `norm.weight`.
    final_norm: Bound,
    /// The copy buffer: the fused projections and the norm weights widened
    /// to fp32.
    own: Option<Buffer>,
}

impl DecoderQwen3 {
    /// The prefixes under which a file may name the decoder's tensors:
    /// none (the published `model.safetensors`) or `model.` (a file saved
    /// from the causal-LM class).
    pub const PREFIXES: [&str; 2] = ["", "model."];

    const WORD_TABLE: &str = "embed_tokens.weight";

    /// The choices of step 32 as this path reads them (module header,
    /// `# Binding and the options of step 32`): the activations of
    /// [`PathOptions::measured`], no weight copy, the three projections
    /// where they lie. Measured on 2026-11-13 on the reference
    /// machine over the frozen request set of Qwen3-Embedding-0.6B (40
    /// requests, 1 456 texts, 180 683 tokens), median wall time of five
    /// passes (`runtime/tests/closeness.rs`, `wall_time`), beside the
    /// kernel bound of step 23 (35.571 s) and the fastest baseline (MLX,
    /// 23.703 s; llama.cpp 24.268 s):
    ///
    /// - fp32, weights where they lie, three projections: 36.337 s (spread
    ///   0.129 s), 1.02 × the bound, 1.53 × MLX;
    /// - fp32, the fused projection (a copy of 235 MB in bf16): 36.292 s
    ///   (spread 0.217 s), within the spread of the three, so the fusion
    ///   buys nothing here and the copy is not made;
    /// - fp32, the fp16 weight copy and the fusion (881 MB): 35.536 s, 2
    ///   percent faster, forgone: the copy changes 896 704 of the file's
    ///   440 401 920 product weights, the ones below the half's normal
    ///   range (the smallest is 1.5e-11; counted over the file on
    ///   2026-11-13), where every other bf16 value converts exactly;
    /// - fp16 activations, the bf16 weights still where they lie: 31.854 s
    ///   at step 41 and 32.277 s (spread 0.243 s) at step 44, 0.91 × the
    ///   fp32 bound, 1.36 × MLX, with a closeness minimum cosine of
    ///   0.999997187 against 1.000000000 in fp32 over the 257 compared
    ///   texts of the check set. Under the width rule of steps 36 to 43
    ///   the figure was for information only; **since step 44 this is the
    ///   path that ships**, as the closeness bar alone decides (decision
    ///   `261113-1030-…`, option 2), and the layer test holds the fp32
    ///   path to its record.
    ///
    /// The stage timers of the fp32 run (`ASIMA_TIMERS=1`, one command
    /// buffer per dispatch, 35.9 s of GPU time) put the products at 83.2
    /// percent (the fused gated block 30.9, the query-key-value projections
    /// 22.2, the down projection 18.0, the output projection 12.0), the
    /// attention at 13.2 percent, the two residual norms at 1.5 and the
    /// two per-head norms at 2.2 percent (0.78 s over 5 544 dispatches):
    /// the most an in-kernel form of the per-head norm could save (module
    /// header, `# The per-head norm`).
    #[must_use]
    pub fn measured(shape: &BertShape) -> PathOptions {
        PathOptions {
            activations: PathOptions::measured(shape).activations,
            weights: WeightCopy::None,
            fuse_qkv: false,
        }
    }

    /// Binds the path of `config` to `weights`, which are wrapped on
    /// `device`, under `options` ([`DecoderQwen3::measured`] when none is
    /// given).
    pub fn new(
        config: &Qwen3Config,
        weights: &Weights,
        device: &Device,
        options: Option<PathOptions>,
    ) -> Result<DecoderQwen3, Error> {
        if config.attention_bias {
            return Err(Error::unsupported(
                "a Qwen3 model whose attention projections carry a bias (attention_bias true); the path binds the bias-free projections the model set's file holds",
            ));
        }
        let prefix = Self::prefix(weights)?;
        let at = |name: &str| format!("{prefix}{name}");
        let dtype = weights.tensor(&at(Self::WORD_TABLE))?.weight_dtype();
        let shape = Self::shape_of(config, dtype)?;
        let kv_heads = u32::try_from(config.decoder.num_key_value_heads)
            .ok()
            .filter(|&value| value > 0 && shape.heads.is_multiple_of(value))
            .ok_or_else(|| {
                Error::format(format!(
                    "num_key_value_heads {} does not divide num_attention_heads {}",
                    config.decoder.num_key_value_heads, shape.heads
                ))
            })?;
        let options = options.unwrap_or_else(|| Self::measured(&shape));
        let rope_base = config.rope_theta as f32;
        if !(rope_base.is_finite() && rope_base > 0.0) {
            return Err(Error::format(format!(
                "rope_theta is {}, which the model path cannot take",
                config.rope_theta
            )));
        }
        let mut binder = Binder::new(weights, dtype, options);
        let (width, intermediate, d) = (shape.width as usize, shape.intermediate as usize, shape.head_dim as usize);
        let (q_width, kv_width) = (shape.heads as usize * d, kv_heads as usize * d);
        let mut layers = Vec::with_capacity(shape.layers as usize);
        for index in 0..shape.layers {
            let at = |suffix: &str| format!("{prefix}layers.{index}.{suffix}");
            let (q, k, v) =
                (at("self_attn.q_proj.weight"), at("self_attn.k_proj.weight"), at("self_attn.v_proj.weight"));
            let projection = if options.fuse_qkv {
                Projection::Fused(binder.fused_weight(&[(&q, q_width), (&k, kv_width), (&v, kv_width)], width)?)
            } else {
                Projection::Separate([
                    binder.product_weight(&q, q_width, width)?,
                    binder.product_weight(&k, kv_width, width)?,
                    binder.product_weight(&v, kv_width, width)?,
                ])
            };
            layers.push(Layer {
                projection,
                q_norm: binder.parameter(&at("self_attn.q_norm.weight"), &[d])?,
                k_norm: binder.parameter(&at("self_attn.k_norm.weight"), &[d])?,
                output: binder.product_weight(&at("self_attn.o_proj.weight"), width, q_width)?,
                input_norm: binder.parameter(&at("input_layernorm.weight"), &[width])?,
                post_norm: binder.parameter(&at("post_attention_layernorm.weight"), &[width])?,
                gate: binder.product_weight(&at("mlp.gate_proj.weight"), intermediate, width)?,
                up: binder.product_weight(&at("mlp.up_proj.weight"), intermediate, width)?,
                down: binder.product_weight(&at("mlp.down_proj.weight"), width, intermediate)?,
            });
        }
        let word = binder.table(&at(Self::WORD_TABLE), &[shape.vocab as usize, width])?;
        let final_norm = binder.parameter(&at("norm.weight"), &[width])?;
        let own = binder.into_own_buffer(device)?;
        Ok(DecoderQwen3 { shape, kv_heads, options, rope_base, word, layers, final_norm, own })
    }

    /// The prefix under which `weights` name the decoder's tensors
    /// ([`DecoderQwen3::PREFIXES`]); [`Code::Missing`](crate::error::Code::Missing)
    /// naming the word table under both when neither fits.
    fn prefix(weights: &Weights) -> Result<&'static str, Error> {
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

    /// The dimensions of `config` as a [`BertShape`], checked against what
    /// the routines take: the head dimension one the attention instantiates,
    /// the width within the norm's register row, no type table, no
    /// position offset.
    fn shape_of(config: &Qwen3Config, dtype: crate::gpu::routines::linear::WeightDtype) -> Result<BertShape, Error> {
        let decoder = &config.decoder;
        let dimension = |name: &str, value: usize| -> Result<u32, Error> {
            u32::try_from(value)
                .ok()
                .filter(|&value| value > 0)
                .ok_or_else(|| Error::format(format!("{name} is {value}, which the model path cannot take")))
        };
        let width = dimension("hidden_size", decoder.hidden_size)?;
        let head_dim = dimension("head_dim", decoder.head_dim)?;
        if !Attention::HEAD_DIMS.contains(&head_dim) {
            return Err(Error::unsupported(format!(
                "a head dimension of {head_dim}; the attention routine is instantiated for {:?}",
                Attention::HEAD_DIMS
            )));
        }
        if width > Norm::MAX_WIDTH {
            return Err(Error::unsupported(format!(
                "a hidden size of {width}; the embedder routines hold rows up to {} in registers",
                Norm::MAX_WIDTH
            )));
        }
        Ok(BertShape {
            width,
            heads: dimension("num_attention_heads", decoder.num_attention_heads)?,
            head_dim,
            intermediate: dimension("intermediate_size", decoder.intermediate_size)?,
            layers: dimension("num_hidden_layers", decoder.num_hidden_layers)?,
            vocab: dimension("vocab_size", decoder.vocab_size)?,
            positions: dimension("max_position_embeddings", decoder.max_position_embeddings)?,
            types: 0,
            position_offset: 0,
            eps: decoder.rms_norm_eps as f32,
            activation: activation_of(decoder.hidden_act),
            dtype,
        })
    }

    /// The dimensions of the path.
    #[must_use]
    pub fn shape(&self) -> &BertShape {
        &self.shape
    }

    /// The key and value heads.
    #[must_use]
    pub fn kv_heads(&self) -> u32 {
        self.kv_heads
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

    /// The width of the query heads together, `heads · d`.
    fn q_width(&self) -> u32 {
        self.shape.heads * self.shape.head_dim
    }

    /// The width of the key heads together, `kv_heads · d`.
    fn kv_width(&self) -> u32 {
        self.kv_heads * self.shape.head_dim
    }

    /// The columns of the workspace's buffers (module header, `# The stages`).
    #[must_use]
    pub fn columns(&self) -> WorkspaceColumns {
        WorkspaceColumns {
            qkv: self.q_width() + 2 * self.kv_width(),
            attention: self.q_width(),
            ffn: self.shape.intermediate,
        }
    }

    /// The shape of one attention dispatch of a long batch: one head, its
    /// key head, the keys in chunks of [`AttentionShape::LONG_KEY_CHUNK`]
    /// (module header, `# The stages`).
    fn long_attention_shape(&self, tokens: u32, sequences: u32, max_length: u32) -> AttentionShape {
        let qkv_width = self.q_width() + 2 * self.kv_width();
        AttentionShape {
            ldq: qkv_width,
            ldk: qkv_width,
            ldv: qkv_width,
            ldo: self.q_width(),
            key_chunk: AttentionShape::LONG_KEY_CHUNK,
            ..AttentionShape::packed(tokens, sequences, max_length, 1, self.shape.head_dim)
        }
    }

    /// The partials of the split attention a batch of `sequences`
    /// sequences, the longest of `max_length` tokens, needs: nothing below
    /// the split length ([`ModelPath::long_batch_scratch_bytes`]).
    #[must_use]
    pub fn long_batch_scratch_bytes(&self, sequences: u32, max_length: u32) -> usize {
        if !OnePass::splits_long_sequences(max_length) {
            return 0;
        }
        Attention::split_scratch_bytes(&self.long_attention_shape(max_length, sequences, max_length))
    }

    /// The bytes of the copy buffer, 0 without one.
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
        let rms = |residual, write_sum| {
            Norm::with_precision(
                &libraries.norm,
                NormOptions { kind: NormKind::RmsNorm, residual, write_sum },
                precision,
            )
        };
        Ok(Pipelines {
            // The biased products are the shared field's; this path never
            // dispatches one, because none of its projections has a bias.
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
                AttentionOptions { form: Form::MEASURED, rotary: Some(self.rope_base), causal: true },
                precision,
            )?,
            embed: Embed::with_precision(
                &libraries.embed,
                EmbedOptions {
                    dtype: shape.dtype,
                    position_table: false,
                    type_table: false,
                    type_ids: false,
                    norm: false,
                },
                precision,
            )?,
            norm: rms(true, true)?,
            norm_plain: Some(rms(false, false)?),
            gate: None,
            gated_mlp: Some(GatedMlp::with_precision(
                &libraries.mlp,
                product_dtype,
                shape.activation,
                GatedMlp::MEASURED,
                precision,
            )?),
            pool: pooling.map(|options| Pool::with_precision(&libraries.pool, options, precision)).transpose()?,
            head: None,
        })
    }

    /// Encodes the whole path over one batch: the lookup, every layer with
    /// the final norm after the last, and the pooling `batch.output` asks
    /// for at the end (module header, `# The stages`).
    pub fn encode(&self, run: &Run<'_>, batch: &BatchInputs<'_>, sink: &mut dyn Sink) -> Result<(), Error> {
        let ws = run.workspace;
        let needs = WorkspaceNeeds {
            tokens: batch.tokens,
            sequences: batch.sequences,
            max_length: batch.max_length,
            scratch_bytes: self.long_batch_scratch_bytes(batch.sequences, batch.max_length),
        };
        if !ws.fits(&needs) {
            return Err(batch_exceeds(&needs, ws));
        }
        let lb = ws.layer_buffers();
        let shape = &self.shape;
        let (t, w) = (batch.tokens, shape.width);
        self.encode_embedding(run, batch, sink)?;
        sink.level_done(0, lb.x, t)?;

        let norm_shape = NormShape::packed(t, w, shape.eps);
        let plain = run.pipelines.norm_plain.as_ref().ok_or_else(|| {
            Error::argument("the Qwen3 path needs the norm without a residual and the pipelines were made without it")
        })?;
        let first = self.layers.first().ok_or_else(|| Error::format("a model without layers"))?;
        plain.encode(
            sink.pass(GpuStage::Norm)?,
            &norm_shape,
            &NormOperands {
                x: Operand::whole(lb.x),
                residual: None,
                gamma: first.input_norm.operand(run.buffers),
                beta: None,
                y: Operand::whole(lb.x1),
                sum: None,
            },
        )?;
        for (index, layer) in self.layers.iter().enumerate() {
            let next_norm = self.layers.get(index + 1).map_or(self.final_norm, |next| next.input_norm);
            self.encode_layer(run, batch, layer, next_norm, sink)?;
            let last = index + 1 == self.layers.len();
            sink.level_done(index + 1, if last { lb.x1 } else { lb.x }, t)?;
        }

        match &batch.output {
            None => Ok(()),
            Some(BatchOutput::Pool(output)) => {
                let pool = run.pipelines.pool.as_ref().ok_or_else(|| {
                    Error::argument("a pooled output was asked for and the pipelines were made without a pooling")
                })?;
                let pool_shape = PoolShape {
                    out_width: output.width,
                    ldy: output.width,
                    ..PoolShape::packed(t, batch.sequences, w)
                };
                pool.encode(
                    sink.pass(GpuStage::Pool)?,
                    &pool_shape,
                    Operand::whole(lb.x1),
                    batch.extents,
                    output.rows,
                )?;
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
            types: 0,
            position_offset: 0,
            ldy: shape.width,
            eps: shape.eps,
        };
        run.pipelines.embed.encode(
            sink.pass(GpuStage::Embedding)?,
            &embed_shape,
            &EmbedOperands {
                ids: batch.ids,
                extents: batch.extents,
                word: self.word.operand(run.buffers),
                position: None,
                types: None,
                type_ids: None,
                gamma: None,
                beta: None,
                y: Operand::whole(run.workspace.x()),
            },
        )?;
        Ok(())
    }

    /// One layer (module header, `# The stages`), closed by the norm with
    /// the weight `closing_norm`: the next layer's input norm or the final
    /// norm.
    fn encode_layer(
        &self,
        run: &Run<'_>,
        batch: &BatchInputs<'_>,
        layer: &Layer,
        closing_norm: Bound,
        sink: &mut dyn Sink,
    ) -> Result<(), Error> {
        let shape = &self.shape;
        let lb = run.workspace.layer_buffers();
        let buffers = run.buffers;
        let (t, w, inter, head_dim) = (batch.tokens, shape.width, shape.intermediate, shape.head_dim);
        let (q_width, kv_width) = (self.q_width(), self.kv_width());
        let qkv_width = q_width + 2 * kv_width;
        let element = self.options.activations.size();
        let column = |columns: u32| Operand { buffer: lb.qkv, offset: columns as usize * element };

        // The projections into the column ranges of `qkv`: one product over
        // the fused weight, or three.
        match &layer.projection {
            Projection::Fused(weight) => {
                let fused = LinearShape::packed(t, qkv_width, w);
                run.product_no_bias(sink, GpuStage::Projection, &fused, Operand::whole(lb.x1), *weight, column(0))?;
            }
            Projection::Separate(weights) => {
                for (index, (weight, n)) in
                    [(weights[0], q_width), (weights[1], kv_width), (weights[2], kv_width)].into_iter().enumerate()
                {
                    let shape = LinearShape { ldy: qkv_width, ..LinearShape::packed(t, n, w) };
                    let y = column([0, q_width, q_width + kv_width][index]);
                    run.product_no_bias(sink, GpuStage::Projection, &shape, Operand::whole(lb.x1), weight, y)?;
                }
            }
        }

        // The per-head norms over the query and key column ranges, in place.
        let plain = run.pipelines.norm_plain.as_ref().ok_or_else(|| {
            Error::argument("the Qwen3 path needs the norm without a residual and the pipelines were made without it")
        })?;
        for (offset, groups, gamma) in [(0, shape.heads, layer.q_norm), (q_width, self.kv_heads, layer.k_norm)] {
            plain.encode(
                sink.pass(GpuStage::HeadNorm)?,
                &NormShape::grouped(t, groups, head_dim, qkv_width, shape.eps),
                &NormOperands {
                    x: column(offset),
                    residual: None,
                    gamma: gamma.operand(buffers),
                    beta: None,
                    y: column(offset),
                    sum: None,
                },
            )?;
        }

        self.encode_attention(run, batch, sink)?;

        let output = LinearShape::packed(t, w, q_width);
        run.product_no_bias(
            sink,
            GpuStage::Output,
            &output,
            Operand::whole(lb.attention),
            layer.output,
            Operand::whole(lb.o),
        )?;
        let norm_shape = NormShape::packed(t, w, shape.eps);
        Self::residual_norm(run, sink, &norm_shape, lb.o, layer.post_norm)?;

        let mlp = run.pipelines.gated_mlp.as_ref().ok_or_else(|| {
            Error::argument("the Qwen3 path needs the fused gated MLP and the pipelines were made without it")
        })?;
        mlp.encode(
            sink.pass(GpuStage::Intermediate)?,
            &LinearShape::packed(t, inter, w),
            Operand::whole(lb.x1),
            layer.gate.operand(buffers),
            layer.up.operand(buffers),
            Operand::whole(lb.ffn),
        )?;
        let down = LinearShape::packed(t, w, inter);
        run.product_no_bias(sink, GpuStage::Down, &down, Operand::whole(lb.ffn), layer.down, Operand::whole(lb.down))?;
        Self::residual_norm(run, sink, &norm_shape, lb.down, closing_norm)
    }

    /// The self-attention of a layer over the column ranges of the
    /// workspace's `qkv` into its attention buffer (module header, `# The
    /// stages`).
    fn encode_attention(&self, run: &Run<'_>, batch: &BatchInputs<'_>, sink: &mut dyn Sink) -> Result<(), Error> {
        let shape = &self.shape;
        let lb = run.workspace.layer_buffers();
        let (t, head_dim) = (batch.tokens, shape.head_dim);
        let (q_width, kv_width) = (self.q_width(), self.kv_width());
        let qkv_width = q_width + 2 * kv_width;
        let element = self.options.activations.size();
        let column = |columns: u32| Operand { buffer: lb.qkv, offset: columns as usize * element };
        // One dispatch, or, for a batch with a long
        // sequence, one dispatch per query head with its keys split over
        // threadgroups (`OnePass` of `super::encoder_bert`, `# Split keys
        // for long sequences` of `gpu::routines::attention`): the column
        // offsets of the operands select the head and its key head, and
        // the merge runs inside the same encode call.
        if OnePass::splits_long_sequences(batch.max_length) {
            let attention_shape = self.long_attention_shape(t, batch.sequences, batch.max_length);
            let scratch = run.workspace.attention_scratch().ok_or_else(|| {
                Error::argument("a batch with a long sequence and a workspace without the attention partials")
            })?;
            let ratio = shape.heads / self.kv_heads;
            for head in 0..shape.heads {
                let (q_at, kv_at) = (head * head_dim, (head / ratio) * head_dim);
                run.pipelines.attention.encode(
                    sink.pass(GpuStage::Attention)?,
                    &attention_shape,
                    &AttentionOperands {
                        q: column(q_at),
                        k: column(q_width + kv_at),
                        v: column(q_width + kv_width + kv_at),
                        o: Operand { buffer: lb.attention, offset: q_at as usize * element },
                        extents: batch.extents,
                        scratch: Some(Operand::whole(scratch)),
                    },
                )?;
            }
        } else {
            let attention_shape = AttentionShape {
                kv_heads: self.kv_heads,
                ldq: qkv_width,
                ldk: qkv_width,
                ldv: qkv_width,
                ldo: q_width,
                ..AttentionShape::packed(t, batch.sequences, batch.max_length, shape.heads, head_dim)
            };
            run.pipelines.attention.encode(
                sink.pass(GpuStage::Attention)?,
                &attention_shape,
                &AttentionOperands {
                    q: column(0),
                    k: column(q_width),
                    v: column(q_width + kv_width),
                    o: Operand::whole(lb.attention),
                    extents: batch.extents,
                    scratch: None,
                },
            )?;
        }

        Ok(())
    }

    /// `x1 = RMS(x + h) · gamma`, and the sum written back into the stream
    /// `h` (the workspace's `x`) in place.
    fn residual_norm(
        run: &Run<'_>,
        sink: &mut dyn Sink,
        shape: &NormShape,
        x: &Buffer,
        gamma: Bound,
    ) -> Result<(), Error> {
        let lb = run.workspace.layer_buffers();
        run.pipelines.norm.encode(
            sink.pass(GpuStage::Norm)?,
            shape,
            &NormOperands {
                x: Operand::whole(x),
                residual: Some(Operand::whole(lb.x)),
                gamma: gamma.operand(run.buffers),
                beta: None,
                y: Operand::whole(lb.x1),
                sum: Some(Operand::whole(lb.x)),
            },
        )?;
        Ok(())
    }
}

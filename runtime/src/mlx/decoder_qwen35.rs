//! Qwen3.5's text model over MLX (layer plan step 21): the hybrid stack of
//! the 9B in `layer_types`' order, loaded from the cached `nvfp4mo_mxfp8`
//! file (`crate::mlx::decoder`, `# The weights`).
//!
//! The forward is the publisher's (`transformers`, `modeling_qwen3_5.py`, at
//! the pinned revision's library), read against MLX's own port
//! (`mlx_lm/models/qwen3_next.py`, `qwen3_5.py`):
//!
//! - **A layer** is `h = x + mixer(norm₁(x))`, `out = h + mlp(norm₂(h))`,
//!   the MLP `down(silu(gate(x)) · up(x))`. The RMS norms of the residual
//!   stream, of the final hidden state and the query and key norms of the
//!   full attention carry `1 + w` in the published file; the cached file
//!   holds the sum (`crate::mlx::recipe`), so every one is applied as a
//!   plain weight here.
//! - **A linear-attention layer**: the projections `qkv`, `z`, `b` and `a`;
//!   the causal depthwise convolution of kernel `K` over the `qkv` columns,
//!   its last `K − 1` inputs kept as the state, then `SiLU`; the query and the
//!   key L2-normalised per head (`eps` 1e-6) and the query scaled by
//!   `1/√d_k`; `β = sigmoid(b)` and the decay `exp(−exp(A_log) ·
//!   softplus(a + dt_bias))`, both float32; the gated delta rule through
//!   `mlx_fast_gated_delta_update`, its recurrent state float32 and kept;
//!   then the gated RMS norm, `norm(out) · silu(z)`, and `out_proj`. The
//!   query, key and value enter the rule in float32, so that the decay and
//!   the state stay float32 (MLX casts the gates to the inputs' type).
//! - **A full-attention layer**: `q_proj` gives the query and its output
//!   gate side by side per head; the query and key norms; rotary positions
//!   over the first `head_dim · partial_rotary_factor` features (the
//!   halves form, base `rope_theta`); the key-value cache; causal attention
//!   at scale `1/√head_dim`; the output times `sigmoid(gate)`, then
//!   `o_proj`. The interleaved multimodal rotary sections reduce to the
//!   plain form for text, where the three position streams are equal.
//! - **The head** is `lm_head`, untied, scored in float32.
//!
//! # The activations' type
//!
//! The load's [`Activations`] (`crate::mlx::quantized_linear`, `# The
//! global scale`) sets the type the stack runs in after the embedding,
//! which is bfloat16 in both:
//!
//! - [`Activations::InputType`], the shipped path: every nvfp4 product is
//!   cast back to bfloat16, and so are the recurrence's output and the gated
//!   norm's, so the residual stream, the norms, the projections, the
//!   convolution and the attention run in bfloat16. The query, key, value
//!   and gates still enter the recurrence in float32.
//! - [`Activations::Float32`] (`ASIRL_MLX_F32_ACTIVATIONS=1`): none of
//!   those three casts is made, so from layer 0's first nvfp4 product on
//!   MLX's promotion carries float32 through the residual stream, the norms,
//!   the mxfp8 and dense projections, the convolution, the rotary positions
//!   and the attention. This is the type `mlx_lm`'s graph over the harness's
//!   `ScaledQuantizedLinear` runs in, its gated norm `precise_swiglu`
//!   returning the norm input's type (analysis `261128-0530-…`, E2). The
//!   key-value cache and the convolution state are then float32 as well.

use crate::Error;
use crate::config::{LayerType, Qwen3_5Config};
use crate::mlx::decoder::{KvCache, TensorFile};
use crate::mlx::quantized_linear::{Activations, Linear, QuantizedEmbedding};
use crate::mlx::{self, Array, Dtype, Mask, RopeFrequencies, Stream};

/// The prefix of the text model's tensors in the published file.
const PREFIX: &str = "model.language_model.";

/// The ε of the per-head L2 normalisation of the query and the key.
const L2_EPS: f32 = 1e-6;

struct Mlp {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Mlp {
    fn forward(&self, x: &Array, s: &Stream) -> Result<Array, Error> {
        let gated = mlx::multiply(&mlx::silu(&self.gate.forward(x, s)?, s)?, &self.up.forward(x, s)?, s)?;
        self.down.forward(&gated, s)
    }
}

struct LinearAttention {
    qkv: Linear,
    z: Linear,
    b: Linear,
    a: Linear,
    conv: Array,
    dt_bias: Array,
    /// `−exp(A_log)`, float32.
    neg_a: Array,
    norm: Array,
    out: Linear,
    /// The load's activation type (module header).
    activations: Activations,
}

struct FullAttention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    q_norm: Array,
    k_norm: Array,
}

enum Mixer {
    Linear(LinearAttention),
    Full(FullAttention),
}

struct Layer {
    input_norm: Array,
    post_norm: Array,
    mixer: Mixer,
    mlp: Mlp,
}

/// The state of one layer between calls.
enum LayerState {
    /// The convolution's last `K − 1` inputs and the recurrent state.
    Linear { conv: Option<Array>, recurrent: Option<Array> },
    /// The key-value cache.
    Full(KvCache),
}

/// The dimensions the forward reshapes by.
#[derive(Clone, Copy)]
struct Dims {
    width: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rotary: usize,
    rope_theta: f32,
    eps: f32,
    kernel: usize,
    key_heads: usize,
    key_dim: usize,
    value_heads: usize,
    value_dim: usize,
    vocab: usize,
}

impl Dims {
    fn conv_width(self) -> usize {
        2 * self.key_heads * self.key_dim + self.value_heads * self.value_dim
    }
}

/// The 9B's text model, bound to MLX arrays.
pub struct DecoderQwen35 {
    dims: Dims,
    embed: QuantizedEmbedding,
    layers: Vec<Layer>,
    norm: Array,
    head: Linear,
    state: Vec<LayerState>,
    /// Constants of the forward, made once.
    zero: Array,
}

impl DecoderQwen35 {
    /// Reads every tensor of the text model from `file`, the stack to run
    /// in `activations`' type (module header).
    pub fn load(
        config: &Qwen3_5Config,
        file: &TensorFile,
        activations: Activations,
        s: &Stream,
    ) -> Result<DecoderQwen35, Error> {
        let read = |stem: &str, rows: usize, columns: usize| {
            Linear::read(file, stem, rows, columns).map(|linear| linear.with_activations(activations))
        };
        let decoder = &config.decoder;
        if !config.attn_output_gate {
            return Err(Error::unsupported("a Qwen3.5 model without the attention output gate"));
        }
        if config.layer_types.len() != decoder.num_hidden_layers {
            return Err(Error::format(format!(
                "layer_types names {} layers and num_hidden_layers is {}",
                config.layer_types.len(),
                decoder.num_hidden_layers
            )));
        }
        #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)] // a small positive width
        let rotary = (decoder.head_dim as f64 * config.partial_rotary_factor).round() as usize;
        let dims = Dims {
            width: decoder.hidden_size,
            heads: decoder.num_attention_heads,
            kv_heads: decoder.num_key_value_heads,
            head_dim: decoder.head_dim,
            rotary,
            rope_theta: config.rope_theta as f32,
            eps: decoder.rms_norm_eps as f32,
            kernel: config.linear_conv_kernel_dim,
            key_heads: config.linear_num_key_heads,
            key_dim: config.linear_key_head_dim,
            value_heads: config.linear_num_value_heads,
            value_dim: config.linear_value_head_dim,
            vocab: decoder.vocab_size,
        };
        if dims.kernel < 2 || dims.rotary == 0 || dims.rotary > dims.head_dim || !dims.rotary.is_multiple_of(2) {
            return Err(Error::format(format!(
                "a convolution kernel of {} and {} rotary features of {} are no Qwen3.5 layer",
                dims.kernel, dims.rotary, dims.head_dim
            )));
        }
        let (width, intermediate) = (dims.width, decoder.intermediate_size);
        let mut layers = Vec::with_capacity(decoder.num_hidden_layers);
        for (index, kind) in config.layer_types.iter().enumerate() {
            let at = |suffix: &str| format!("{PREFIX}layers.{index}.{suffix}");
            let mixer = match kind {
                LayerType::LinearAttention => {
                    let conv_width = dims.conv_width();
                    let value_width = dims.value_heads * dims.value_dim;
                    let a_log = file.array(&at("linear_attn.A_log"), Some(&[dims.value_heads]))?;
                    let neg_a = mlx::negative(&mlx::exp(&mlx::astype(&a_log, Dtype::Float32, s)?, s)?, s)?;
                    neg_a.eval()?;
                    Mixer::Linear(LinearAttention {
                        qkv: read(&at("linear_attn.in_proj_qkv"), conv_width, width)?,
                        z: read(&at("linear_attn.in_proj_z"), value_width, width)?,
                        b: read(&at("linear_attn.in_proj_b"), dims.value_heads, width)?,
                        a: read(&at("linear_attn.in_proj_a"), dims.value_heads, width)?,
                        conv: file.array(&at("linear_attn.conv1d.weight"), Some(&[conv_width, dims.kernel, 1]))?,
                        dt_bias: file.vector(&at("linear_attn.dt_bias"), dims.value_heads)?,
                        neg_a,
                        norm: file.vector(&at("linear_attn.norm.weight"), dims.value_dim)?,
                        out: read(&at("linear_attn.out_proj"), width, value_width)?,
                        activations,
                    })
                }
                LayerType::FullAttention => {
                    let (q_width, kv_width) = (dims.heads * dims.head_dim, dims.kv_heads * dims.head_dim);
                    Mixer::Full(FullAttention {
                        q: read(&at("self_attn.q_proj"), 2 * q_width, width)?,
                        k: read(&at("self_attn.k_proj"), kv_width, width)?,
                        v: read(&at("self_attn.v_proj"), kv_width, width)?,
                        o: read(&at("self_attn.o_proj"), width, q_width)?,
                        q_norm: file.vector(&at("self_attn.q_norm.weight"), dims.head_dim)?,
                        k_norm: file.vector(&at("self_attn.k_norm.weight"), dims.head_dim)?,
                    })
                }
            };
            layers.push(Layer {
                input_norm: file.vector(&at("input_layernorm.weight"), width)?,
                post_norm: file.vector(&at("post_attention_layernorm.weight"), width)?,
                mixer,
                mlp: Mlp {
                    gate: read(&at("mlp.gate_proj"), intermediate, width)?,
                    up: read(&at("mlp.up_proj"), intermediate, width)?,
                    down: read(&at("mlp.down_proj"), width, intermediate)?,
                },
            });
        }
        let embed = QuantizedEmbedding::read(file, &format!("{PREFIX}embed_tokens"), dims.vocab, width)?;
        let norm = file.vector(&format!("{PREFIX}norm.weight"), width)?;
        if config.tie_word_embeddings {
            return Err(Error::unsupported("a Qwen3.5 model whose head is tied to its embedding table"));
        }
        let head = read("lm_head", dims.vocab, width)?;
        let mut model =
            DecoderQwen35 { dims, embed, layers, norm, head, state: Vec::new(), zero: Array::scalar_f32(0.0)? };
        model.reset();
        Ok(model)
    }

    /// The vocabulary.
    #[must_use]
    pub fn vocab(&self) -> usize {
        self.dims.vocab
    }

    /// Empties every layer's state.
    pub fn reset(&mut self) {
        self.state = self
            .layers
            .iter()
            .map(|layer| match layer.mixer {
                Mixer::Linear(_) => LayerState::Linear { conv: None, recurrent: None },
                Mixer::Full(_) => LayerState::Full(KvCache::default()),
            })
            .collect();
    }

    /// The arrays of the state, for evaluation.
    #[must_use]
    pub fn state(&self) -> Vec<&Array> {
        let mut arrays = Vec::new();
        for state in &self.state {
            match state {
                LayerState::Linear { conv, recurrent } => arrays.extend(conv.iter().chain(recurrent.iter())),
                LayerState::Full(cache) => arrays.extend(cache.arrays()),
            }
        }
        arrays
    }

    /// The scores of `x` (`[rows, width]`, float32) under the head.
    pub fn head(&self, x: &Array, s: &Stream) -> Result<Array, Error> {
        self.head.forward(x, s)
    }

    /// The final norm's output for `ids` (`[1, n]`) at positions `offset`
    /// on, `[1, n, width]`, the state advanced.
    pub fn hidden(&mut self, ids: &Array, offset: usize, s: &Stream) -> Result<Array, Error> {
        let mut x = self.embed.forward(ids, s)?;
        let dims = self.dims;
        for (layer, state) in self.layers.iter().zip(self.state.iter_mut()) {
            let normed = mlx::fast_rms_norm(&x, Some(&layer.input_norm), dims.eps, s)?;
            let mixed = match (&layer.mixer, state) {
                (Mixer::Linear(mixer), LayerState::Linear { conv, recurrent }) => {
                    linear_attention(mixer, &normed, conv, recurrent, dims, &self.zero, s)?
                }
                (Mixer::Full(mixer), LayerState::Full(cache)) => {
                    full_attention(mixer, &normed, cache, offset, dims, s)?
                }
                _ => return Err(Error::internal("a layer's state does not match its kind")),
            };
            let h = mlx::add(&x, &mixed, s)?;
            let normed = mlx::fast_rms_norm(&h, Some(&layer.post_norm), dims.eps, s)?;
            x = mlx::add(&h, &layer.mlp.forward(&normed, s)?, s)?;
        }
        mlx::fast_rms_norm(&x, Some(&self.norm), dims.eps, s)
    }
}

/// A linear-attention layer over `x` (`[1, n, width]`) (module header).
#[allow(clippy::many_single_char_names)] // the publisher's names: q, k, v, z, b, a
fn linear_attention(
    mixer: &LinearAttention,
    x: &Array,
    conv_state: &mut Option<Array>,
    recurrent: &mut Option<Array>,
    dims: Dims,
    zero: &Array,
    s: &Stream,
) -> Result<Array, Error> {
    let n = x.shape()[1];
    let conv_width = dims.conv_width();
    let key_width = dims.key_heads * dims.key_dim;
    let qkv = mixer.qkv.forward(x, s)?;
    let z = mixer.z.forward(x, s)?;
    let b = mixer.b.forward(x, s)?;
    let a = mixer.a.forward(x, s)?;

    // The causal convolution over the held inputs and the new ones.
    let held = match conv_state.take() {
        Some(held) => held,
        None => mlx::zeros(&[1, dims.kernel - 1, conv_width], qkv.dtype()?, s)?,
    };
    let input = mlx::concatenate_axis(&[&held, &qkv], 1, s)?;
    let total = n + dims.kernel - 1;
    *conv_state = Some(mlx::slice(&input, &[0, n, 0], &[1, total, conv_width], &[1, 1, 1], s)?);
    let convolved = mlx::silu(&mlx::conv1d(&input, &mixer.conv, conv_width, s)?, s)?;

    let part = |begin: usize, end: usize| mlx::slice(&convolved, &[0, 0, begin], &[1, n, end], &[1, 1, 1], s);
    let to_f32 = |array: &Array| mlx::astype(array, Dtype::Float32, s);
    let q = mlx::reshape(&to_f32(&part(0, key_width)?)?, &[1, n, dims.key_heads, dims.key_dim], s)?;
    let k = mlx::reshape(&to_f32(&part(key_width, 2 * key_width)?)?, &[1, n, dims.key_heads, dims.key_dim], s)?;
    let v = mlx::reshape(&to_f32(&part(2 * key_width, conv_width)?)?, &[1, n, dims.value_heads, dims.value_dim], s)?;

    // L2 normalisation as an RMS norm: x / √(Σx² + ε) is the RMS norm with
    // ε / d, divided by √d; the query takes 1/√d once more.
    let d = dims.key_dim as f32;
    let rms_eps = L2_EPS / d;
    let inv_root = Array::scalar_f32(1.0 / d.sqrt())?;
    let inv_d = Array::scalar_f32(1.0 / d)?;
    let k = mlx::multiply(&mlx::fast_rms_norm(&k, None, rms_eps, s)?, &inv_root, s)?;
    let q = mlx::multiply(&mlx::fast_rms_norm(&q, None, rms_eps, s)?, &inv_d, s)?;

    let beta = mlx::sigmoid(&to_f32(&b)?, s)?;
    let shifted = mlx::add(&to_f32(&a)?, &to_f32(&mixer.dt_bias)?, s)?;
    let softplus = mlx::logaddexp(&shifted, zero, s)?;
    let decay = mlx::exp(&mlx::multiply(&mixer.neg_a, &softplus, s)?, s)?;

    let (out, state) = mlx::fast_gated_delta_update(&q, &k, &v, &decay, &beta, recurrent.as_ref(), s)?;
    *recurrent = Some(state);

    // The gated RMS norm: the norm in the activations' type, then times
    // silu(z) in float32, the product in the activations' type (module
    // header, `# The activations' type`).
    let float32 = mixer.activations == Activations::Float32;
    let out = if float32 { out } else { mlx::astype(&out, Dtype::Bfloat16, s)? };
    let normed = mlx::fast_rms_norm(&out, Some(&mixer.norm), dims.eps, s)?;
    let z = mlx::reshape(&z, &[1, n, dims.value_heads, dims.value_dim], s)?;
    let gated = mlx::multiply(&to_f32(&normed)?, &mlx::silu(&to_f32(&z)?, s)?, s)?;
    let gated = if float32 { gated } else { mlx::astype(&gated, Dtype::Bfloat16, s)? };
    let flat = mlx::reshape(&gated, &[1, n, dims.value_heads * dims.value_dim], s)?;
    mixer.out.forward(&flat, s)
}

/// A full-attention layer over `x` (`[1, n, width]`) at positions `offset`
/// on (module header).
fn full_attention(
    mixer: &FullAttention,
    x: &Array,
    cache: &mut KvCache,
    offset: usize,
    dims: Dims,
    s: &Stream,
) -> Result<Array, Error> {
    let n = x.shape()[1];
    let (heads, kv_heads, d) = (dims.heads, dims.kv_heads, dims.head_dim);
    let both = mlx::reshape(&mixer.q.forward(x, s)?, &[1, n, heads, 2 * d], s)?;
    let queries = mlx::slice(&both, &[0, 0, 0, 0], &[1, n, heads, d], &[1, 1, 1, 1], s)?;
    let gate = mlx::slice(&both, &[0, 0, 0, d], &[1, n, heads, 2 * d], &[1, 1, 1, 1], s)?;
    let gate = mlx::reshape(&gate, &[1, n, heads * d], s)?;
    let keys = mlx::reshape(&mixer.k.forward(x, s)?, &[1, n, kv_heads, d], s)?;
    let values = mlx::reshape(&mixer.v.forward(x, s)?, &[1, n, kv_heads, d], s)?;

    let heads_first = [0, 2, 1, 3];
    let queries =
        mlx::transpose_axes(&mlx::fast_rms_norm(&queries, Some(&mixer.q_norm), dims.eps, s)?, &heads_first, s)?;
    let keys = mlx::transpose_axes(&mlx::fast_rms_norm(&keys, Some(&mixer.k_norm), dims.eps, s)?, &heads_first, s)?;
    let values = mlx::transpose_axes(&values, &heads_first, s)?;
    let frequencies = RopeFrequencies::Base(dims.rope_theta);
    let queries = mlx::fast_rope(&queries, dims.rotary, false, frequencies, offset, s)?;
    let keys = mlx::fast_rope(&keys, dims.rotary, false, frequencies, offset, s)?;

    let (keys, values) = cache.append(keys, values, s)?;
    let mask = if n > 1 { Mask::Causal } else { Mask::None };
    let scale = 1.0 / (d as f32).sqrt();
    let out = mlx::fast_scaled_dot_product_attention(&queries, keys, values, scale, mask, s)?;
    let out = mlx::reshape(&mlx::transpose_axes(&out, &heads_first, s)?, &[1, n, heads * d], s)?;
    let gated = mlx::multiply(&out, &mlx::sigmoid(&gate, s)?, s)?;
    mixer.o.forward(&gated, s)
}

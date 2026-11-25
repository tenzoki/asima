//! Ministral 3's text model over MLX (layer plan step 21): the Mistral
//! stack of the 14B, loaded from the cached `q8_g64` file
//! (`crate::mlx::decoder`, `# The weights`).
//!
//! The forward is the publisher's (`transformers`, `modeling_ministral3.py`),
//! read against MLX's port (`mlx_lm/models/ministral3.py`):
//!
//! - **A layer** is `h = x + attention(norm₁(x))`, `out = h + mlp(norm₂(h))`,
//!   with plain RMS norms (`eps` from the file) and the MLP `down(silu(gate(x))
//!   · up(x))`.
//! - **The attention**: grouped queries over the key-value heads, rotary
//!   positions over the whole head in the halves form with the `YaRN`
//!   periods of `rope_parameters` ([`yarn_periods`]) and their attention
//!   factor on the query and the key, the query then scaled by `1 + β ·
//!   ln(1 + ⌊p / original_max_position_embeddings⌋)` per position `p`
//!   where the file names `llama_4_scaling_beta` (1 below that length), the
//!   key-value cache, and causal attention at scale `1/√head_dim`.
//! - **The head** is `language_model.lm_head`, untied, its own tensor,
//!   scored in float32.

use crate::Error;
use crate::config::{Mistral3Config, RopeScaling};
use crate::mlx::decoder::{KvCache, TensorFile};
use crate::mlx::quantized_linear::{Linear, QuantizedEmbedding};
use crate::mlx::{self, Array, Dtype, Mask, RopeFrequencies, Stream};

/// The prefix of the text model's tensors in the published file.
const PREFIX: &str = "language_model.model.";

/// The head's name in the published file.
const HEAD: &str = "language_model.lm_head";

struct Layer {
    input_norm: Array,
    post_norm: Array,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
}

/// The rotary positions of the model.
struct Rope {
    /// The period of each pair of features, `head_dim / 2` of them.
    periods: Array,
    /// `YaRN`'s attention factor, applied to the query and the key; `None`
    /// where it is 1.
    factor: Option<Array>,
    /// `llama_4_scaling_beta` and the length it counts in.
    llama4: Option<(f64, usize)>,
}

/// The 14B's text model, bound to MLX arrays.
pub struct DecoderMistral {
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    vocab: usize,
    eps: f32,
    embed: QuantizedEmbedding,
    layers: Vec<Layer>,
    norm: Array,
    head: Linear,
    rope: Rope,
    state: Vec<KvCache>,
}

/// The `YaRN` inverse frequencies as `transformers` computes them
/// (`_compute_yarn_parameters`, truncated correction range), as periods,
/// and the attention factor; `dims` is the rotated width.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn yarn_periods(
    dims: usize,
    base: f64,
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
    original: usize,
    mscale: f64,
    mscale_all_dim: f64,
) -> (Vec<f32>, f64) {
    let get_mscale = |scale: f64, m: f64| if scale <= 1.0 { 1.0 } else { 0.1 * m * scale.ln() + 1.0 };
    let attention = if mscale != 0.0 && mscale_all_dim != 0.0 {
        get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim)
    } else {
        get_mscale(factor, 1.0)
    };
    let d = dims as f64;
    let correction =
        |rotations: f64| d * (original as f64 / (rotations * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln());
    let low = correction(beta_fast).floor().max(0.0);
    let mut high = correction(beta_slow).ceil().min(d - 1.0);
    if (high - low).abs() < f64::EPSILON {
        high += 0.001;
    }
    let periods = (0..dims / 2)
        .map(|i| {
            let position = base.powf(2.0 * i as f64 / d);
            let extrapolation = 1.0 / position;
            let interpolation = 1.0 / (factor * position);
            let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
            let extrapolated = 1.0 - ramp;
            let inverse = interpolation * (1.0 - extrapolated) + extrapolation * extrapolated;
            (1.0 / inverse) as f32
        })
        .collect();
    (periods, attention)
}

impl DecoderMistral {
    /// Reads every tensor of the text model from `file` (module header).
    pub fn load(config: &Mistral3Config, file: &TensorFile, s: &Stream) -> Result<DecoderMistral, Error> {
        let decoder = &config.decoder;
        if config.sliding_window.is_some() {
            return Err(Error::unsupported("a Ministral 3 model with a sliding window"));
        }
        if config.tie_word_embeddings {
            return Err(Error::unsupported("a Ministral 3 model whose head is tied to its embedding table"));
        }
        let (width, heads, kv_heads, head_dim) =
            (decoder.hidden_size, decoder.num_attention_heads, decoder.num_key_value_heads, decoder.head_dim);
        let intermediate = decoder.intermediate_size;
        let (q_width, kv_width) = (heads * head_dim, kv_heads * head_dim);
        let mut layers = Vec::with_capacity(decoder.num_hidden_layers);
        for index in 0..decoder.num_hidden_layers {
            let at = |suffix: &str| format!("{PREFIX}layers.{index}.{suffix}");
            layers.push(Layer {
                input_norm: file.vector(&at("input_layernorm.weight"), width)?,
                post_norm: file.vector(&at("post_attention_layernorm.weight"), width)?,
                q: Linear::read(file, &at("self_attn.q_proj"), q_width, width)?,
                k: Linear::read(file, &at("self_attn.k_proj"), kv_width, width)?,
                v: Linear::read(file, &at("self_attn.v_proj"), kv_width, width)?,
                o: Linear::read(file, &at("self_attn.o_proj"), width, q_width)?,
                gate: Linear::read(file, &at("mlp.gate_proj"), intermediate, width)?,
                up: Linear::read(file, &at("mlp.up_proj"), intermediate, width)?,
                down: Linear::read(file, &at("mlp.down_proj"), width, intermediate)?,
            });
        }
        let embed = QuantizedEmbedding::read(file, &format!("{PREFIX}embed_tokens"), decoder.vocab_size, width)?;
        let norm = file.vector(&format!("{PREFIX}norm.weight"), width)?;
        let head = Linear::read(file, HEAD, decoder.vocab_size, width)?;
        let rope = match &config.rope_scaling {
            RopeScaling::None => {
                let periods: Vec<f32> = (0..head_dim / 2)
                    .map(|i| config.rope_theta.powf(2.0 * i as f64 / head_dim as f64) as f32)
                    .collect();
                Rope { periods: Array::from_f32(&periods, &[head_dim / 2])?, factor: None, llama4: None }
            }
            RopeScaling::Yarn {
                factor,
                beta_fast,
                beta_slow,
                original_max_position_embeddings,
                mscale,
                mscale_all_dim,
                llama_4_scaling_beta,
            } => {
                let (periods, attention) = yarn_periods(
                    head_dim,
                    config.rope_theta,
                    *factor,
                    *beta_fast,
                    *beta_slow,
                    *original_max_position_embeddings,
                    *mscale,
                    *mscale_all_dim,
                );
                let factor = if (attention - 1.0).abs() > f64::EPSILON {
                    Some(mlx::astype(&Array::scalar_f32(attention as f32)?, Dtype::Bfloat16, s)?)
                } else {
                    None
                };
                Rope {
                    periods: Array::from_f32(&periods, &[head_dim / 2])?,
                    factor,
                    llama4: llama_4_scaling_beta.map(|beta| (beta, *original_max_position_embeddings)),
                }
            }
        };
        rope.periods.eval()?;
        let mut model = DecoderMistral {
            heads,
            kv_heads,
            head_dim,
            vocab: decoder.vocab_size,
            eps: decoder.rms_norm_eps as f32,
            embed,
            layers,
            norm,
            head,
            rope,
            state: Vec::new(),
        };
        model.reset();
        Ok(model)
    }

    /// The vocabulary.
    #[must_use]
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// Empties every layer's cache.
    pub fn reset(&mut self) {
        self.state = self.layers.iter().map(|_| KvCache::default()).collect();
    }

    /// The arrays of the state, for evaluation.
    #[must_use]
    pub fn state(&self) -> Vec<&Array> {
        self.state.iter().flat_map(KvCache::arrays).collect()
    }

    /// The scores of `x` (`[rows, width]`, float32) under the head.
    pub fn head(&self, x: &Array, s: &Stream) -> Result<Array, Error> {
        self.head.forward(x, s)
    }

    /// The query scale of `llama_4_scaling_beta` for `n` positions from
    /// `offset`, `[1, 1, n, 1]` in bfloat16; `None` where it is 1 at every
    /// one of them.
    fn query_scale(&self, offset: usize, n: usize, s: &Stream) -> Result<Option<Array>, Error> {
        let Some((beta, original)) = self.rope.llama4 else { return Ok(None) };
        if offset + n <= original {
            return Ok(None);
        }
        let scales: Vec<f32> = (offset..offset + n)
            .map(|position| (1.0 + beta * (1.0 + (position / original) as f64).ln()) as f32)
            .collect();
        Ok(Some(mlx::astype(&Array::from_f32(&scales, &[1, 1, n, 1])?, Dtype::Bfloat16, s)?))
    }

    /// The final norm's output for `ids` (`[1, n]`) at positions `offset`
    /// on, `[1, n, width]`, the caches advanced.
    #[allow(clippy::many_single_char_names)] // the publisher's names: x, q, k, v, d, n
    pub fn hidden(&mut self, ids: &Array, offset: usize, s: &Stream) -> Result<Array, Error> {
        let n = ids.shape()[1];
        let (heads, kv_heads, d) = (self.heads, self.kv_heads, self.head_dim);
        let heads_first = [0, 2, 1, 3];
        let query_scale = self.query_scale(offset, n, s)?;
        let scale = 1.0 / (d as f32).sqrt();
        let mask = if n > 1 { Mask::Causal } else { Mask::None };
        let frequencies = RopeFrequencies::Periods(&self.rope.periods);
        let mut x = self.embed.forward(ids, s)?;
        for (layer, cache) in self.layers.iter().zip(self.state.iter_mut()) {
            let normed = mlx::fast_rms_norm(&x, Some(&layer.input_norm), self.eps, s)?;
            let project = |linear: &Linear, count: usize| -> Result<Array, Error> {
                let projected = mlx::reshape(&linear.forward(&normed, s)?, &[1, n, count, d], s)?;
                mlx::transpose_axes(&projected, &heads_first, s)
            };
            let mut queries = project(&layer.q, heads)?;
            let mut keys = project(&layer.k, kv_heads)?;
            let values = project(&layer.v, kv_heads)?;
            if let Some(factor) = &self.rope.factor {
                queries = mlx::multiply(&queries, factor, s)?;
                keys = mlx::multiply(&keys, factor, s)?;
            }
            let mut queries = mlx::fast_rope(&queries, d, false, frequencies, offset, s)?;
            let keys = mlx::fast_rope(&keys, d, false, frequencies, offset, s)?;
            if let Some(query_scale) = &query_scale {
                queries = mlx::multiply(&queries, query_scale, s)?;
            }
            let (keys, values) = cache.append(keys, values, s)?;
            let out = mlx::fast_scaled_dot_product_attention(&queries, keys, values, scale, mask, s)?;
            let out = mlx::reshape(&mlx::transpose_axes(&out, &heads_first, s)?, &[1, n, heads * d], s)?;
            let h = mlx::add(&x, &layer.o.forward(&out, s)?, s)?;
            let normed = mlx::fast_rms_norm(&h, Some(&layer.post_norm), self.eps, s)?;
            let gated =
                mlx::multiply(&mlx::silu(&layer.gate.forward(&normed, s)?, s)?, &layer.up.forward(&normed, s)?, s)?;
            x = mlx::add(&h, &layer.down.forward(&gated, s)?, s)?;
        }
        mlx::fast_rms_norm(&x, Some(&self.norm), self.eps, s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_yarn_periods_of_ministral_3_follow_the_ramp() {
        // Ministral 3 14B: head 128, θ 1e9, factor 16, β 32 and 1 over 16384.
        let (periods, attention) = yarn_periods(128, 1e9, 16.0, 32.0, 1.0, 16384, 1.0, 1.0);
        assert_eq!(periods.len(), 64);
        assert!((attention - 1.0).abs() < 1e-12);
        // Below the ramp the period is θ's own, above it `factor` times it.
        assert!((periods[0] - 1.0).abs() < 1e-6);
        let last = 1e9f64.powf(126.0 / 128.0);
        assert!(((f64::from(periods[63]) / (16.0 * last)) - 1.0).abs() < 1e-5);
    }
}

//! A model's `config.json` as a typed description of its architecture.
//!
//! [`ModelConfig::read`] reads the file of a model directory; the result
//! names the architecture family with the fields its model path needs, and
//! the head the model carries. The families are the ones of the model set
//! (`bench/models.toml`), each read from the publisher's file:
//!
//! | `model_type` | Family | Read from |
//! |---|---|---|
//! | `bert` | [`Architecture::Bert`] | all-MiniLM-L6-v2, bge-small-en-v1.5 |
//! | `xlm-roberta`, `xlm-token` | [`Architecture::XlmRoberta`] | multilingual-e5-base, bge-m3, bge-m3-zeroshot-v2.0-c, xlm-roberta-base-mapa_coarse-ner, sat-3l-sm (`xlm-token`, wtpsplit's name for the same encoder) |
//! | `gte` | [`Architecture::Gte`] | snowflake-arctic-embed-m-v2.0 |
//! | `qwen3` | [`Architecture::Qwen3`] | Qwen3-Embedding-0.6B |
//! | `mistral3` | [`Architecture::Mistral3`], from `text_config` | ministral-3-14b |
//! | `qwen3_5` | [`Architecture::Qwen3_5`], from `text_config` | qwen3.5-9b |
//!
//! The two generative models publish a vision tower beside the text model;
//! its `vision_config` is not read, because the runtime loads no images.
//!
//! What the reader refuses, and with which code. A `model_type` outside the
//! table is [`Code::Unsupported`](crate::error::Code::Unsupported) naming it.
//! A field a family needs that the file lacks is
//! [`Code::Missing`](crate::error::Code::Missing) naming the field by its
//! path (`text_config.hidden_size`). A field of the wrong kind, a label table
//! with a gap, or a `layer_types` list that disagrees with the layer count is
//! [`Code::Format`](crate::error::Code::Format). A variant the model path does
//! not implement (an activation, a position-embedding type, a rope scaling)
//! is `Unsupported` naming the variant, so that a model with such a file is
//! refused when it is loaded and not when it computes.
//!
//! Fields the publishers' files carry for training or for other frameworks
//! (dropouts, `torch_dtype`, `transformers_version`, `use_cache`, `auto_map`)
//! are not read.

use std::path::Path;

use crate::error::Error;
use crate::json::Value;

/// The file this module reads inside a model directory.
pub const FILE_NAME: &str = "config.json";

/// A model's architecture and head, as `config.json` describes them.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    /// The `model_type` of the file.
    pub model_type: String,
    /// The first entry of `architectures`, the publisher's class name.
    pub class: String,
    /// The family and its dimensions.
    pub architecture: Architecture,
    /// The head on top of the encoder, if the class names one.
    pub head: Head,
}

/// The architecture family with the fields its model path needs.
#[derive(Debug, Clone, PartialEq)]
pub enum Architecture {
    /// BERT: absolute positions, token types, post-norm layers.
    Bert(EncoderConfig),
    /// XLM-RoBERTa: BERT's layers with positions counted from
    /// `pad_token_id + 1`.
    XlmRoberta(EncoderConfig),
    /// The GTE encoder: rotary positions and packed query-key-value weights.
    Gte(GteConfig),
    /// The Qwen3 decoder, used as an embedder with last-token pooling.
    Qwen3(Qwen3Config),
    /// The Mistral decoder of the 14B model.
    Mistral3(Mistral3Config),
    /// The hybrid decoder of the 9B model: linear-attention layers with a
    /// recurrent state beside full-attention layers.
    Qwen3_5(Qwen3_5Config),
    /// A GGUF file a caller brings, which has no `config.json`: its model
    /// as its own header states it, an embedder where it names a pooling
    /// and a generative model otherwise (`crate::gguf::read::ModelHeader`;
    /// `crate::model`, `# A GGUF file a caller brings`).
    Gguf(crate::gguf::read::ModelHeader),
}

/// What the model computes on top of its encoder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Head {
    /// Hidden states only; pooling is the pipeline's.
    None,
    /// One label per sequence, from `id2label` in id order.
    SequenceLabels(Vec<String>),
    /// One label per token, from `id2label` in id order.
    TokenLabels(Vec<String>),
}

/// The activation `hidden_act` names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    /// `gelu`: the erf form.
    Gelu,
    /// `gelu_new` or `gelu_pytorch_tanh`: the tanh form.
    GeluTanh,
    /// `relu`.
    Relu,
    /// `silu`.
    Silu,
}

/// The dimensions BERT and XLM-RoBERTa share.
#[derive(Debug, Clone, PartialEq)]
pub struct EncoderConfig {
    /// Width of the hidden states.
    pub hidden_size: usize,
    /// Number of layers.
    pub num_hidden_layers: usize,
    /// Attention heads per layer.
    pub num_attention_heads: usize,
    /// Width of the feed-forward block.
    pub intermediate_size: usize,
    /// Size of the token embedding table.
    pub vocab_size: usize,
    /// Size of the position embedding table.
    pub max_position_embeddings: usize,
    /// Size of the token-type embedding table.
    pub type_vocab_size: usize,
    /// Epsilon of the layer norms.
    pub layer_norm_eps: f64,
    /// Activation of the feed-forward block.
    pub hidden_act: Activation,
    /// The padding token's id; XLM-RoBERTa counts positions from the next id.
    pub pad_token_id: u32,
}

/// The dimensions of the GTE encoder.
#[derive(Debug, Clone, PartialEq)]
pub struct GteConfig {
    /// The BERT-shaped fields.
    pub encoder: EncoderConfig,
    /// Base of the rotary position frequencies.
    pub rope_theta: f64,
    /// Whether query, key and value share one weight tensor.
    pub pack_qkv: bool,
}

/// The dimensions of the Qwen3 decoder.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3Config {
    /// The fields every decoder of the model set shares.
    pub decoder: DecoderConfig,
    /// Base of the rotary position frequencies.
    pub rope_theta: f64,
    /// Whether the attention projections carry a bias.
    pub attention_bias: bool,
    /// Whether the output head shares the token embedding.
    pub tie_word_embeddings: bool,
}

/// The dimensions of the Mistral decoder.
#[derive(Debug, Clone, PartialEq)]
pub struct Mistral3Config {
    /// The fields every decoder of the model set shares.
    pub decoder: DecoderConfig,
    /// Base of the rotary position frequencies.
    pub rope_theta: f64,
    /// The scaling of the rotary positions.
    pub rope_scaling: RopeScaling,
    /// Width of the sliding attention window, if the model has one.
    pub sliding_window: Option<usize>,
    /// Whether the output head shares the token embedding.
    pub tie_word_embeddings: bool,
}

/// The dimensions of the Qwen3.5 hybrid decoder.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3_5Config {
    /// The fields every decoder of the model set shares.
    pub decoder: DecoderConfig,
    /// The kind of every layer, in order; as many entries as layers.
    pub layer_types: Vec<LayerType>,
    /// Whether the attention output is gated.
    pub attn_output_gate: bool,
    /// Width of the causal convolution of a linear-attention layer.
    pub linear_conv_kernel_dim: usize,
    /// Key heads of a linear-attention layer.
    pub linear_num_key_heads: usize,
    /// Width of a key head of a linear-attention layer.
    pub linear_key_head_dim: usize,
    /// Value heads of a linear-attention layer.
    pub linear_num_value_heads: usize,
    /// Width of a value head of a linear-attention layer.
    pub linear_value_head_dim: usize,
    /// Base of the rotary position frequencies.
    pub rope_theta: f64,
    /// The share of a head's width the rotation covers.
    pub partial_rotary_factor: f64,
    /// The split of the rotary dimensions over the three position axes.
    pub mrope_section: Vec<usize>,
    /// Whether the three axes' dimensions are interleaved.
    pub mrope_interleaved: bool,
    /// Whether the output head shares the token embedding.
    pub tie_word_embeddings: bool,
}

/// The fields every decoder of the model set shares.
#[derive(Debug, Clone, PartialEq)]
pub struct DecoderConfig {
    /// Width of the hidden states.
    pub hidden_size: usize,
    /// Number of layers.
    pub num_hidden_layers: usize,
    /// Query heads per layer.
    pub num_attention_heads: usize,
    /// Key and value heads per layer.
    pub num_key_value_heads: usize,
    /// Width of one head.
    pub head_dim: usize,
    /// Width of the gated feed-forward block.
    pub intermediate_size: usize,
    /// Size of the token embedding table.
    pub vocab_size: usize,
    /// Longest position the model was trained for.
    pub max_position_embeddings: usize,
    /// Epsilon of the RMS norms.
    pub rms_norm_eps: f64,
    /// Activation of the feed-forward gate.
    pub hidden_act: Activation,
}

/// The scaling applied to rotary positions.
#[derive(Debug, Clone, PartialEq)]
pub enum RopeScaling {
    /// Positions as they are.
    None,
    /// `YaRN`: frequencies interpolated by `factor` between the two ramp
    /// bounds, as `rope_parameters` of the Mistral file states them.
    Yarn {
        /// The length factor over `original_max_position_embeddings`.
        factor: f64,
        /// Lower ramp bound, in rotations.
        beta_fast: f64,
        /// Upper ramp bound, in rotations.
        beta_slow: f64,
        /// The length the model was trained for.
        original_max_position_embeddings: usize,
        /// The attention scale factor.
        mscale: f64,
        /// The attention scale factor over all dimensions.
        mscale_all_dim: f64,
        /// The attention scaling with the position's logarithm, where the
        /// file carries it.
        llama_4_scaling_beta: Option<f64>,
    },
}

/// The kind of a layer of the hybrid decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerType {
    /// The gated delta rule over a recurrent state.
    LinearAttention,
    /// Attention over the key-value cache.
    FullAttention,
}

impl ModelConfig {
    /// Reads `config.json` in the model directory `dir`.
    pub fn read(dir: &Path) -> Result<ModelConfig, Error> {
        let path = dir.join(FILE_NAME);
        let value = Value::read_file(&path)?;
        ModelConfig::from_value(&value).map_err(|error| error.in_file(&path))
    }

    /// The description of the document `value`.
    pub fn from_value(value: &Value) -> Result<ModelConfig, Error> {
        let root = Fields::root(value)?;
        let model_type = root.string("model_type")?;
        let class = root.class()?;
        let architecture = match model_type {
            "bert" => {
                root.absolute_positions()?;
                Architecture::Bert(root.encoder()?)
            }
            "xlm-roberta" | "xlm-token" => {
                root.absolute_positions()?;
                Architecture::XlmRoberta(root.encoder()?)
            }
            "gte" => Architecture::Gte(root.gte()?),
            "qwen3" => Architecture::Qwen3(root.qwen3()?),
            "mistral3" => Architecture::Mistral3(root.mistral3()?),
            "qwen3_5" => Architecture::Qwen3_5(root.qwen3_5()?),
            other => {
                return Err(Error::unsupported(format!("unknown architecture \"{other}\" (class {class})")));
            }
        };
        let head = root.head(class)?;
        Ok(ModelConfig { model_type: model_type.to_string(), class: class.to_string(), architecture, head })
    }
}

/// An object of the file with the path that names it in a message.
struct Fields<'a> {
    members: &'a [(String, Value)],
    path: String,
}

impl<'a> Fields<'a> {
    fn root(value: &'a Value) -> Result<Self, Error> {
        match value.as_object() {
            Some(members) => Ok(Fields { members, path: String::new() }),
            None => Err(Error::format(format!("the document must be an object, found {}", value.kind()))),
        }
    }

    fn name(&self, key: &str) -> String {
        if self.path.is_empty() { key.to_string() } else { format!("{}.{key}", self.path) }
    }

    /// The member, if present and not `null`; the files write `null` for a
    /// setting that is off.
    fn get(&self, key: &str) -> Option<&'a Value> {
        self.members.iter().find(|(name, _)| name == key).map(|(_, value)| value).filter(|value| !value.is_null())
    }

    fn required(&self, key: &str) -> Result<&'a Value, Error> {
        self.get(key).ok_or_else(|| Error::missing(format!("the field `{}` is required and absent", self.name(key))))
    }

    fn wrong_kind(&self, key: &str, wanted: &str, found: &Value) -> Error {
        Error::format(format!("the field `{}` must be {wanted}, found {}", self.name(key), found.kind()))
    }

    fn usize(&self, key: &str) -> Result<usize, Error> {
        let value = self.required(key)?;
        value
            .as_u64()
            .and_then(|number| usize::try_from(number).ok())
            .ok_or_else(|| self.wrong_kind(key, "a non-negative integer", value))
    }

    fn usize_or(&self, key: &str, default: usize) -> Result<usize, Error> {
        if self.get(key).is_some() { self.usize(key) } else { Ok(default) }
    }

    fn optional_usize(&self, key: &str) -> Result<Option<usize>, Error> {
        if self.get(key).is_some() { self.usize(key).map(Some) } else { Ok(None) }
    }

    fn u32(&self, key: &str) -> Result<u32, Error> {
        let value = self.required(key)?;
        value
            .as_u64()
            .and_then(|number| u32::try_from(number).ok())
            .ok_or_else(|| self.wrong_kind(key, "a non-negative integer within 32 bits", value))
    }

    fn f64(&self, key: &str) -> Result<f64, Error> {
        let value = self.required(key)?;
        value.as_f64().ok_or_else(|| self.wrong_kind(key, "a number", value))
    }

    fn optional_f64(&self, key: &str) -> Result<Option<f64>, Error> {
        if self.get(key).is_some() { self.f64(key).map(Some) } else { Ok(None) }
    }

    fn bool_or(&self, key: &str, default: bool) -> Result<bool, Error> {
        match self.get(key) {
            None => Ok(default),
            Some(value) => value.as_bool().ok_or_else(|| self.wrong_kind(key, "a boolean", value)),
        }
    }

    fn string(&self, key: &str) -> Result<&'a str, Error> {
        let value = self.required(key)?;
        value.as_str().ok_or_else(|| self.wrong_kind(key, "a string", value))
    }

    fn string_or(&self, key: &str, default: &'a str) -> Result<&'a str, Error> {
        if self.get(key).is_some() { self.string(key) } else { Ok(default) }
    }

    fn object(&self, key: &str) -> Result<Fields<'a>, Error> {
        let value = self.required(key)?;
        match value.as_object() {
            Some(members) => Ok(Fields { members, path: self.name(key) }),
            None => Err(self.wrong_kind(key, "an object", value)),
        }
    }

    /// The first entry of `architectures`.
    fn class(&self) -> Result<&'a str, Error> {
        let value = self.required("architectures")?;
        let Some(entries) = value.as_array() else {
            return Err(self.wrong_kind("architectures", "an array of strings", value));
        };
        match entries.first() {
            Some(first) => first.as_str().ok_or_else(|| self.wrong_kind("architectures", "an array of strings", value)),
            None => Err(Error::format("the field `architectures` must name at least one class")),
        }
    }

    fn activation(&self, key: &str) -> Result<Activation, Error> {
        match self.string(key)? {
            "gelu" => Ok(Activation::Gelu),
            "gelu_new" | "gelu_pytorch_tanh" => Ok(Activation::GeluTanh),
            "relu" => Ok(Activation::Relu),
            "silu" => Ok(Activation::Silu),
            other => Err(Error::unsupported(format!("unknown activation \"{other}\" in `{}`", self.name(key)))),
        }
    }

    /// BERT and XLM-RoBERTa: positions must be absolute, the only kind the
    /// encoder path implements.
    fn absolute_positions(&self) -> Result<(), Error> {
        match self.string_or("position_embedding_type", "absolute")? {
            "absolute" => Ok(()),
            other => Err(Error::unsupported(format!("unknown position embedding type \"{other}\""))),
        }
    }

    fn encoder(&self) -> Result<EncoderConfig, Error> {
        Ok(EncoderConfig {
            hidden_size: self.usize("hidden_size")?,
            num_hidden_layers: self.usize("num_hidden_layers")?,
            num_attention_heads: self.usize("num_attention_heads")?,
            intermediate_size: self.usize("intermediate_size")?,
            vocab_size: self.usize("vocab_size")?,
            max_position_embeddings: self.usize("max_position_embeddings")?,
            type_vocab_size: self.usize_or("type_vocab_size", 1)?,
            layer_norm_eps: self.f64("layer_norm_eps")?,
            hidden_act: self.activation("hidden_act")?,
            pad_token_id: self.u32("pad_token_id")?,
        })
    }

    fn gte(&self) -> Result<GteConfig, Error> {
        match self.string("position_embedding_type")? {
            "rope" => {}
            other => return Err(Error::unsupported(format!("unknown position embedding type \"{other}\""))),
        }
        match self.string_or("layer_norm_type", "layer_norm")? {
            "layer_norm" => {}
            other => return Err(Error::unsupported(format!("unknown layer norm type \"{other}\""))),
        }
        if self.get("rope_scaling").is_some() {
            return Err(Error::unsupported("rope scaling is set and the GTE path implements none"));
        }
        Ok(GteConfig {
            encoder: self.encoder()?,
            rope_theta: self.f64("rope_theta")?,
            pack_qkv: self.bool_or("pack_qkv", false)?,
        })
    }

    fn decoder(&self) -> Result<DecoderConfig, Error> {
        let hidden_size = self.usize("hidden_size")?;
        let num_hidden_layers = self.usize("num_hidden_layers")?;
        let num_attention_heads = self.usize("num_attention_heads")?;
        Ok(DecoderConfig {
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads: self.usize_or("num_key_value_heads", num_attention_heads)?,
            head_dim: self.usize_or("head_dim", hidden_size / num_attention_heads.max(1))?,
            intermediate_size: self.usize("intermediate_size")?,
            vocab_size: self.usize("vocab_size")?,
            max_position_embeddings: self.usize("max_position_embeddings")?,
            rms_norm_eps: self.f64("rms_norm_eps")?,
            hidden_act: self.activation("hidden_act")?,
        })
    }

    fn qwen3(&self) -> Result<Qwen3Config, Error> {
        if self.get("rope_scaling").is_some() {
            return Err(Error::unsupported("rope scaling is set and the Qwen3 path implements none"));
        }
        if self.bool_or("use_sliding_window", false)? {
            return Err(Error::unsupported("sliding-window attention is on and the Qwen3 path implements none"));
        }
        Ok(Qwen3Config {
            decoder: self.decoder()?,
            rope_theta: self.f64("rope_theta")?,
            attention_bias: self.bool_or("attention_bias", false)?,
            tie_word_embeddings: self.bool_or("tie_word_embeddings", false)?,
        })
    }

    fn mistral3(&self) -> Result<Mistral3Config, Error> {
        let text = self.object("text_config")?;
        let decoder = text.decoder()?;
        let rope = text.object("rope_parameters")?;
        let rope_scaling = match rope.string_or("rope_type", "default")? {
            "default" => RopeScaling::None,
            "yarn" => RopeScaling::Yarn {
                factor: rope.f64("factor")?,
                beta_fast: rope.f64("beta_fast")?,
                beta_slow: rope.f64("beta_slow")?,
                original_max_position_embeddings: rope.usize("original_max_position_embeddings")?,
                mscale: rope.f64("mscale")?,
                mscale_all_dim: rope.f64("mscale_all_dim")?,
                llama_4_scaling_beta: rope.optional_f64("llama_4_scaling_beta")?,
            },
            other => {
                return Err(Error::unsupported(format!(
                    "unknown rope type \"{other}\" in `{}`",
                    rope.name("rope_type")
                )));
            }
        };
        Ok(Mistral3Config {
            decoder,
            rope_theta: rope.f64("rope_theta")?,
            rope_scaling,
            sliding_window: text.optional_usize("sliding_window")?,
            tie_word_embeddings: self.bool_or("tie_word_embeddings", false)?,
        })
    }

    fn qwen3_5(&self) -> Result<Qwen3_5Config, Error> {
        let text = self.object("text_config")?;
        let decoder = text.decoder()?;
        let layer_types = text.layer_types(decoder.num_hidden_layers)?;
        if let Some(only) = text.get("mlp_only_layers")
            && only.as_array().is_none_or(|layers| !layers.is_empty())
        {
            return Err(Error::unsupported(
                "`text_config.mlp_only_layers` is set and the Qwen3.5 path implements none",
            ));
        }
        let rope = text.object("rope_parameters")?;
        match rope.string_or("rope_type", "default")? {
            "default" => {}
            other => {
                return Err(Error::unsupported(format!(
                    "unknown rope type \"{other}\" in `{}`",
                    rope.name("rope_type")
                )));
            }
        }
        let mrope_section = rope.usize_list("mrope_section")?;
        Ok(Qwen3_5Config {
            decoder,
            layer_types,
            attn_output_gate: text.bool_or("attn_output_gate", false)?,
            linear_conv_kernel_dim: text.usize("linear_conv_kernel_dim")?,
            linear_num_key_heads: text.usize("linear_num_key_heads")?,
            linear_key_head_dim: text.usize("linear_key_head_dim")?,
            linear_num_value_heads: text.usize("linear_num_value_heads")?,
            linear_value_head_dim: text.usize("linear_value_head_dim")?,
            rope_theta: rope.f64("rope_theta")?,
            partial_rotary_factor: rope.f64("partial_rotary_factor")?,
            mrope_section,
            mrope_interleaved: rope.bool_or("mrope_interleaved", false)?,
            tie_word_embeddings: self.bool_or("tie_word_embeddings", false)?,
        })
    }

    fn usize_list(&self, key: &str) -> Result<Vec<usize>, Error> {
        let value = self.required(key)?;
        let Some(entries) = value.as_array() else {
            return Err(self.wrong_kind(key, "an array of non-negative integers", value));
        };
        entries
            .iter()
            .map(|entry| {
                entry
                    .as_u64()
                    .and_then(|number| usize::try_from(number).ok())
                    .ok_or_else(|| self.wrong_kind(key, "an array of non-negative integers", value))
            })
            .collect()
    }

    fn layer_types(&self, num_hidden_layers: usize) -> Result<Vec<LayerType>, Error> {
        let value = self.required("layer_types")?;
        let Some(entries) = value.as_array() else {
            return Err(self.wrong_kind("layer_types", "an array of strings", value));
        };
        if entries.len() != num_hidden_layers {
            return Err(Error::format(format!(
                "`{}` names {} layers and `{}` says {num_hidden_layers}",
                self.name("layer_types"),
                entries.len(),
                self.name("num_hidden_layers")
            )));
        }
        entries
            .iter()
            .map(|entry| match entry.as_str() {
                Some("linear_attention") => Ok(LayerType::LinearAttention),
                Some("full_attention") => Ok(LayerType::FullAttention),
                Some(other) => {
                    Err(Error::unsupported(format!("unknown layer type \"{other}\" in `{}`", self.name("layer_types"))))
                }
                None => Err(self.wrong_kind("layer_types", "an array of strings", value)),
            })
            .collect()
    }

    /// The head the class name announces, with its labels where it has them.
    fn head(&self, class: &str) -> Result<Head, Error> {
        if class.ends_with("ForSequenceClassification") {
            Ok(Head::SequenceLabels(self.labels()?))
        } else if class.ends_with("ForTokenClassification") {
            Ok(Head::TokenLabels(self.labels()?))
        } else if class.ends_with("Model")
            || class.ends_with("ForCausalLM")
            || class.ends_with("ForConditionalGeneration")
        {
            Ok(Head::None)
        } else {
            Err(Error::unsupported(format!("unknown model class \"{class}\"")))
        }
    }

    /// The labels of `id2label`, in id order; the ids must be `0..n` without
    /// a gap.
    fn labels(&self) -> Result<Vec<String>, Error> {
        let table = self.object("id2label")?;
        let mut labels = vec![None; table.members.len()];
        for (id, label) in table.members {
            let index =
                id.parse::<usize>().ok().filter(|&index| index < labels.len()).ok_or_else(|| {
                    Error::format(format!("`id2label` has the id \"{id}\" outside 0..{}", labels.len()))
                })?;
            let Some(label) = label.as_str() else {
                return Err(Error::format(format!("`id2label` names {} for id {id}, not a string", label.kind())));
            };
            if labels[index].replace(label.to_string()).is_some() {
                return Err(Error::format(format!("`id2label` names id {id} twice")));
            }
        }
        Ok(labels.into_iter().map(|label| label.expect("every id in 0..n was set once")).collect())
    }
}

#[cfg(test)]
// The floats compared here are literals of the file, read exactly.
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;
    use crate::error::Code;

    fn read(text: &str) -> Result<ModelConfig, Error> {
        ModelConfig::from_value(&Value::parse(text.as_bytes()).expect("valid JSON"))
    }

    fn expect(text: &str) -> ModelConfig {
        read(text).unwrap_or_else(|error| panic!("{error}"))
    }

    const BERT: &str = r#"{"architectures": ["BertModel"], "model_type": "bert", "hidden_size": 384,
        "num_hidden_layers": 6, "num_attention_heads": 12, "intermediate_size": 1536, "vocab_size": 30522,
        "max_position_embeddings": 512, "type_vocab_size": 2, "layer_norm_eps": 1e-12, "hidden_act": "gelu",
        "pad_token_id": 0, "position_embedding_type": "absolute", "attention_probs_dropout_prob": 0.1}"#;

    #[test]
    fn bert_is_read_with_its_dimensions() {
        let config = expect(BERT);
        assert_eq!(config.model_type, "bert");
        assert_eq!(config.class, "BertModel");
        assert_eq!(config.head, Head::None);
        let Architecture::Bert(encoder) = &config.architecture else { panic!("{:?}", config.architecture) };
        assert_eq!(encoder.hidden_size, 384);
        assert_eq!(encoder.num_hidden_layers, 6);
        assert_eq!(encoder.type_vocab_size, 2);
        assert_eq!(encoder.layer_norm_eps, 1e-12);
        assert_eq!(encoder.hidden_act, Activation::Gelu);
        assert_eq!(encoder.pad_token_id, 0);
    }

    #[test]
    fn xlm_roberta_reads_the_heads_from_the_class_and_the_labels_in_id_order() {
        let text = r#"{"architectures": ["XLMRobertaForTokenClassification"], "model_type": "xlm-roberta",
            "hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12, "intermediate_size": 3072,
            "vocab_size": 250002, "max_position_embeddings": 514, "type_vocab_size": 1, "layer_norm_eps": 1e-05,
            "hidden_act": "gelu", "pad_token_id": 1, "id2label": {"1": "B-X", "0": "O", "2": "I-X"},
            "classifier_dropout": null}"#;
        let config = expect(text);
        assert!(matches!(config.architecture, Architecture::XlmRoberta(_)));
        assert_eq!(config.head, Head::TokenLabels(vec!["O".into(), "B-X".into(), "I-X".into()]));

        let pairs = text.replace("XLMRobertaForTokenClassification", "XLMRobertaForSequenceClassification");
        assert!(matches!(expect(&pairs).head, Head::SequenceLabels(labels) if labels.len() == 3));

        let token_model = text
            .replace("\"xlm-roberta\"", "\"xlm-token\"")
            .replace("XLMRobertaForTokenClassification", "SubwordXLMForTokenClassification");
        assert!(matches!(expect(&token_model).architecture, Architecture::XlmRoberta(_)));

        let gap = text.replace(r#""2": "I-X""#, r#""3": "I-X""#);
        let error = read(&gap).unwrap_err();
        assert_eq!(error.code(), Code::Format);
        assert!(error.reason().contains("\"3\" outside 0..3"), "{error}");
    }

    #[test]
    fn gte_reads_rotary_positions_and_the_packed_projection() {
        let text = r#"{"architectures": ["GteModel"], "model_type": "gte", "hidden_size": 768,
            "num_hidden_layers": 12, "num_attention_heads": 12, "intermediate_size": 3072, "vocab_size": 250048,
            "max_position_embeddings": 8192, "type_vocab_size": 1, "layer_norm_eps": 1e-12, "hidden_act": "gelu",
            "pad_token_id": 1, "position_embedding_type": "rope", "rope_theta": 160000, "rope_scaling": null,
            "pack_qkv": true, "layer_norm_type": "layer_norm", "unpad_inputs": "true"}"#;
        let Architecture::Gte(gte) = expect(text).architecture else { panic!() };
        assert_eq!(gte.rope_theta, 160_000.0);
        assert!(gte.pack_qkv);
        assert_eq!(gte.encoder.max_position_embeddings, 8192);

        let scaled = text.replace("\"rope_scaling\": null", "\"rope_scaling\": {\"type\": \"ntk\"}");
        assert_eq!(read(&scaled).unwrap_err().code(), Code::Unsupported);
    }

    #[test]
    fn qwen3_reads_the_decoder_fields() {
        let text = r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 1024,
            "num_hidden_layers": 28, "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
            "intermediate_size": 3072, "vocab_size": 151669, "max_position_embeddings": 32768,
            "rms_norm_eps": 1e-06, "rope_theta": 1000000, "rope_scaling": null, "hidden_act": "silu",
            "attention_bias": false, "tie_word_embeddings": true, "use_sliding_window": false}"#;
        let Architecture::Qwen3(qwen) = expect(text).architecture else { panic!() };
        assert_eq!(qwen.decoder.num_key_value_heads, 8);
        assert_eq!(qwen.decoder.head_dim, 128);
        assert_eq!(qwen.decoder.hidden_act, Activation::Silu);
        assert_eq!(qwen.rope_theta, 1e6);
        assert!(qwen.tie_word_embeddings);
        assert!(!qwen.attention_bias);
    }

    #[test]
    fn mistral3_reads_the_text_configuration_and_yarn() {
        let text = r#"{"architectures": ["Mistral3ForConditionalGeneration"], "model_type": "mistral3",
            "text_config": {"hidden_size": 5120, "num_hidden_layers": 40, "num_attention_heads": 32,
            "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 16384, "vocab_size": 131072,
            "max_position_embeddings": 262144, "rms_norm_eps": 1e-05, "hidden_act": "silu", "sliding_window": null,
            "rope_parameters": {"rope_type": "yarn", "rope_theta": 1000000000.0, "factor": 16.0, "beta_fast": 32.0,
            "beta_slow": 1.0, "original_max_position_embeddings": 16384, "mscale": 1.0, "mscale_all_dim": 1.0,
            "llama_4_scaling_beta": 0.1}}, "vision_config": {"hidden_size": 1024}}"#;
        let Architecture::Mistral3(mistral) = expect(text).architecture else { panic!() };
        assert_eq!(mistral.decoder.hidden_size, 5120);
        assert_eq!(mistral.rope_theta, 1e9);
        assert_eq!(mistral.sliding_window, None);
        assert!(!mistral.tie_word_embeddings);
        let RopeScaling::Yarn { factor, original_max_position_embeddings, llama_4_scaling_beta, .. } =
            mistral.rope_scaling
        else {
            panic!()
        };
        assert_eq!(factor, 16.0);
        assert_eq!(original_max_position_embeddings, 16384);
        assert_eq!(llama_4_scaling_beta, Some(0.1));

        let unknown = text.replace("\"yarn\"", "\"longrope\"");
        let error = read(&unknown).unwrap_err();
        assert_eq!(error.code(), Code::Unsupported);
        assert!(error.reason().contains("longrope"), "{error}");
    }

    #[test]
    fn qwen3_5_reads_the_layer_kinds_and_the_linear_attention_widths() {
        let text = r#"{"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
            "tie_word_embeddings": false, "text_config": {"hidden_size": 4096, "num_hidden_layers": 4,
            "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 256, "intermediate_size": 12288,
            "vocab_size": 248320, "max_position_embeddings": 262144, "rms_norm_eps": 1e-06, "hidden_act": "silu",
            "attn_output_gate": true, "layer_types": ["linear_attention", "linear_attention", "linear_attention",
            "full_attention"], "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
            "linear_num_value_heads": 32, "linear_value_head_dim": 128, "mlp_only_layers": [],
            "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "rope_type": "default",
            "rope_theta": 10000000, "partial_rotary_factor": 0.25}}}"#;
        let Architecture::Qwen3_5(qwen) = expect(text).architecture else { panic!() };
        assert_eq!(qwen.layer_types.len(), 4);
        assert_eq!(qwen.layer_types[3], LayerType::FullAttention);
        assert_eq!(qwen.linear_num_value_heads, 32);
        assert_eq!(qwen.partial_rotary_factor, 0.25);
        assert_eq!(qwen.mrope_section, [11, 11, 10]);
        assert!(qwen.mrope_interleaved);
        assert!(qwen.attn_output_gate);

        let short = text.replace(r#""num_hidden_layers": 4"#, r#""num_hidden_layers": 5"#);
        let error = read(&short).unwrap_err();
        assert_eq!(error.code(), Code::Format);
        assert!(error.reason().contains("names 4 layers"), "{error}");
    }

    #[test]
    fn an_unknown_architecture_is_named() {
        let error = read(r#"{"architectures": ["T5Model"], "model_type": "t5"}"#).unwrap_err();
        assert_eq!(error.code(), Code::Unsupported);
        assert_eq!(error.reason(), "unknown architecture \"t5\" (class T5Model)");
    }

    #[test]
    fn a_missing_field_is_named_by_its_path() {
        let error = read(&BERT.replace(r#""intermediate_size": 1536,"#, "")).unwrap_err();
        assert_eq!(error.code(), Code::Missing);
        assert_eq!(error.reason(), "the field `intermediate_size` is required and absent");

        let nested = r#"{"architectures": ["Mistral3ForConditionalGeneration"], "model_type": "mistral3",
            "text_config": {"hidden_size": 5120}}"#;
        let error = read(nested).unwrap_err();
        assert_eq!(error.code(), Code::Missing);
        assert_eq!(error.reason(), "the field `text_config.num_hidden_layers` is required and absent");

        let error = read(r#"{"model_type": "bert"}"#).unwrap_err();
        assert_eq!(error.reason(), "the field `architectures` is required and absent");
    }

    #[test]
    fn a_field_of_the_wrong_kind_and_an_unknown_activation_are_named() {
        let error = read(&BERT.replace(r#""hidden_size": 384"#, r#""hidden_size": "384""#)).unwrap_err();
        assert_eq!(error.code(), Code::Format);
        assert_eq!(error.reason(), "the field `hidden_size` must be a non-negative integer, found a string");

        let error = read(&BERT.replace(r#""hidden_act": "gelu""#, r#""hidden_act": "swish""#)).unwrap_err();
        assert_eq!(error.code(), Code::Unsupported);
        assert_eq!(error.reason(), "unknown activation \"swish\" in `hidden_act`");

        let error = read(
            &BERT.replace(r#""position_embedding_type": "absolute""#, r#""position_embedding_type": "relative_key""#),
        )
        .unwrap_err();
        assert_eq!(error.code(), Code::Unsupported);
    }

    #[test]
    fn a_missing_file_names_the_file() {
        let error = ModelConfig::read(Path::new("/nonexistent/model")).unwrap_err();
        assert_eq!(error.code(), Code::Io);
        assert_eq!(error.file(), Some(Path::new("/nonexistent/model/config.json")));
    }

    /// Every `config.json` under `$ASIRL_MODELS` reads into a known
    /// architecture. Run with `ASIRL_MODELS=models cargo test --offline config -- --ignored`.
    #[test]
    #[ignore = "needs the downloaded models; run with ASIRL_MODELS=models and --ignored"]
    fn every_config_of_the_model_set_is_read() {
        // A relative value is read from the workspace root, where `make`
        // runs, not from the crate directory cargo runs the tests in.
        let root = std::env::var_os("ASIRL_MODELS").expect("ASIRL_MODELS names the models directory");
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("the crate lies in the workspace").join(root);
        let mut read = Vec::new();
        for entry in std::fs::read_dir(&root).expect("the models directory is listed") {
            let dir = entry.expect("an entry").path();
            if !dir.join(FILE_NAME).is_file() {
                continue;
            }
            let config = ModelConfig::read(&dir).unwrap_or_else(|error| panic!("{error}"));
            read.push(format!("{}: {} ({})", dir.display(), config.model_type, config.class));
        }
        assert!(!read.is_empty(), "no model directory with a config.json under {}", root.display());
        for line in read {
            println!("{line}");
        }
    }
}

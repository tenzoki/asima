//! The converter for `model_type` `mistral3` (layer plan `261115-1524-…`,
//! step 22): the text model of a model directory's published safetensors,
//! `config.json` and `tokenizer.json` written as the quantised GGUF
//! llama.cpp loads, in a file type of [`FileType`]: the keys, values,
//! tensor names and shapes the Python converter writes at the pinned
//! llama.cpp commit (`conversion/mistral3.py` `Ministral3Model` over
//! `LlamaModel` and `TextModel`), and the types and bytes `llama-quantize`
//! writes from that file without an importance matrix, its type choice
//! reproduced by [`crate::gguf::recipe`] and its rows quantised by
//! `ggml_quantize_chunk` ([`crate::gguf::quantise`]).
//!
//! **The tensors.** The text model's tensors under their GGUF names:
//! `language_model.model.embed_tokens` is `token_embd`,
//! `language_model.model.norm` is `output_norm`, `language_model.lm_head`
//! is `output`, and per layer `N` the names of [`LAYER_NAMES`]. The vision
//! tower's and the projector's tensors (`vision_tower.`,
//! `multi_modal_projector.`) are the multimodal projector's file in the
//! Python converter and no part of this one; any other published name is
//! refused naming it, so no tensor is dropped in silence. The dimensions
//! are reversed into ggml's order. `attn_q` and `attn_k` are permuted as
//! `LlamaModel.permute` does (`undo_permute`): the rows of each head, two
//! halves of `head_dim / 2`, interleaved, with 32 heads for the query and
//! the 8 key-value heads for the key. A norm (`_norm.weight`) is F32; every
//! other tensor takes the recipe's type, from its bf16 values widened to
//! f32 exactly, as `llama-quantize` widens the Python converter's bf16
//! file. The tensors stand in `llama-quantize`'s order, the model loader's
//! (`weight_name_comparer`: outside a block first, then block by block,
//! each by name).
//!
//! **The metadata,** in the order of `llama-quantize`'s file: the Python
//! converter's keys with `general.file_type` and
//! `general.quantization_version` moved to the end, where `llama-quantize`
//! sets them; `general.name` is the directory's name (the Python
//! converter's name, basename and size label come from its model-card
//! heuristics and are provenance, not read by llama.cpp's loader); the
//! architecture keys from `config.json`'s `text_config`, `YaRN`'s scaling
//! among them, `vocab_size`, `rope.dimension_count`, and the two Ministral
//! 3 keys `rope.scaling.yarn_log_multiplier` (`mscale_all_dim`) and
//! `attention.temperature_scale` (`llama_4_scaling_beta`); then the
//! byte-level BPE vocabulary of [`crate::gguf::qwen3::tokenizer_metadata`],
//! whose check-text hash names `tekken`.

use std::io::Write;
use std::path::Path;

use super::quantise::write_quantised;
use super::recipe::{self, FileType, Input};
use super::{GgmlType, Plan, TensorSpec, Value, WRITER_VERSION, bf16_to_f32, f16_to_f32, write_cast};
use crate::cache::{CachedFormat, Stamp};
use crate::config::{Architecture, ModelConfig, RopeScaling};
use crate::error::Error;
use crate::weights::Weights;
use crate::weights::safetensors::Dtype;

/// The architecture's name in the file.
pub const ARCHITECTURE: &str = "mistral3";

/// The version of the quantised tensors, stamped as
/// `asirl.quantiser_version`: the recipe's type choice and the quantiser's
/// rows together. A change to either raises it.
pub const QUANTISER_VERSION: u32 = 1;

/// The per-layer tensors: the published name after
/// `language_model.model.layers.N.` and the GGUF name after `blk.N.`.
pub const LAYER_NAMES: [(&str, &str); 9] = [
    ("input_layernorm", "attn_norm"),
    ("mlp.down_proj", "ffn_down"),
    ("mlp.gate_proj", "ffn_gate"),
    ("mlp.up_proj", "ffn_up"),
    ("post_attention_layernorm", "ffn_norm"),
    ("self_attn.k_proj", "attn_k"),
    ("self_attn.o_proj", "attn_output"),
    ("self_attn.q_proj", "attn_q"),
    ("self_attn.v_proj", "attn_v"),
];

/// The prefixes of the tensors that are not the text model's.
const OTHER_MODELS: [&str; 2] = ["vision_tower.", "multi_modal_projector."];

/// A model directory read for conversion into one file type.
#[derive(Debug)]
pub struct Mistral3Gguf {
    weights: Weights,
    file_type: FileType,
    metadata: Vec<(String, Value)>,
    tensors: Vec<TensorSpec>,
    sources: Vec<Source>,
}

/// Where a tensor's values come from.
#[derive(Debug, Clone)]
struct Source {
    /// The published name.
    name: String,
    /// The heads of `LlamaModel.permute`, for `attn_q` and `attn_k`.
    permute_heads: Option<usize>,
}

impl Mistral3Gguf {
    /// Reads the model directory `dir` for a file of `file_type`: its
    /// `config.json` (which must name `mistral3` with `YaRN` scaling), its
    /// weights and its tokenizer files.
    pub fn open(dir: &Path, file_type: FileType) -> Result<Mistral3Gguf, Error> {
        let config = ModelConfig::read(dir)?;
        let config_path = dir.join(crate::config::FILE_NAME);
        let Architecture::Mistral3(mistral) = &config.architecture else {
            return Err(Error::unsupported(format!(
                "the model_type is \"{}\"; this converter writes mistral3",
                config.model_type
            ))
            .in_file(&config_path));
        };
        let RopeScaling::Yarn {
            factor,
            beta_fast,
            beta_slow,
            original_max_position_embeddings,
            mscale_all_dim,
            llama_4_scaling_beta: Some(temperature_scale),
            ..
        } = mistral.rope_scaling
        else {
            return Err(Error::unsupported(
                "the rope scaling is not YaRN with llama_4_scaling_beta, which the mistral3 converter writes",
            )
            .in_file(&config_path));
        };
        if mistral.sliding_window.is_some() {
            return Err(Error::unsupported("a sliding window, which the mistral3 converter does not write")
                .in_file(&config_path));
        }
        let decoder = &mistral.decoder;
        let weights = Weights::open(dir)?;
        let (inputs, sources) = tensor_table(&weights, decoder.num_attention_heads, decoder.num_key_value_heads)?;
        let types = {
            let views: Vec<Input<'_>> = inputs
                .iter()
                .map(|(name, dims, unquantised)| Input { name, dims, unquantised: *unquantised })
                .collect();
            recipe::types(file_type, &views, decoder.num_hidden_layers)?
        };
        let tensors =
            inputs.into_iter().zip(types).map(|((name, dims, _), ty)| TensorSpec { name, dims, ty }).collect();

        let mut metadata: Vec<(String, Value)> = Vec::new();
        let mut put = |key: &str, value: Value| metadata.push((key.to_owned(), value));
        let arch = |key: &str| format!("{ARCHITECTURE}.{key}");
        let dir_name = dir.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default();
        put("general.architecture", Value::String(ARCHITECTURE.to_owned()));
        put("general.type", Value::String("model".to_owned()));
        if !dir_name.is_empty() {
            put("general.name", Value::String(dir_name));
        }
        put(&arch("block_count"), u32_value(decoder.num_hidden_layers, "num_hidden_layers")?);
        put(&arch("context_length"), u32_value(decoder.max_position_embeddings, "max_position_embeddings")?);
        put(&arch("embedding_length"), u32_value(decoder.hidden_size, "hidden_size")?);
        put(&arch("feed_forward_length"), u32_value(decoder.intermediate_size, "intermediate_size")?);
        put(&arch("attention.head_count"), u32_value(decoder.num_attention_heads, "num_attention_heads")?);
        put(&arch("attention.head_count_kv"), u32_value(decoder.num_key_value_heads, "num_key_value_heads")?);
        put(&arch("rope.scaling.type"), Value::String("yarn".to_owned()));
        put(&arch("rope.scaling.factor"), Value::F32(factor as f32));
        put(
            &arch("rope.scaling.original_context_length"),
            u32_value(original_max_position_embeddings, "original_max_position_embeddings")?,
        );
        put(&arch("rope.scaling.yarn_beta_fast"), Value::F32(beta_fast as f32));
        put(&arch("rope.scaling.yarn_beta_slow"), Value::F32(beta_slow as f32));
        put(&arch("rope.freq_base"), Value::F32(mistral.rope_theta as f32));
        put(&arch("attention.layer_norm_rms_epsilon"), Value::F32(decoder.rms_norm_eps as f32));
        put(&arch("attention.key_length"), u32_value(decoder.head_dim, "head_dim")?);
        put(&arch("attention.value_length"), u32_value(decoder.head_dim, "head_dim")?);
        put(&arch("vocab_size"), u32_value(decoder.vocab_size, "vocab_size")?);
        put(&arch("rope.dimension_count"), u32_value(decoder.head_dim, "head_dim")?);
        put(&arch("rope.scaling.yarn_log_multiplier"), Value::F32(mscale_all_dim as f32));
        put(&arch("attention.temperature_scale"), Value::F32(temperature_scale as f32));
        super::qwen3::tokenizer_metadata(dir, decoder.vocab_size, &mut metadata)?;
        metadata.push(("general.quantization_version".to_owned(), Value::U32(super::qwen3::QUANTIZATION_VERSION)));
        metadata.push(("general.file_type".to_owned(), Value::U32(file_type.id())));
        Ok(Mistral3Gguf { weights, file_type, metadata, tensors, sources })
    }

    /// The weights the file is written from.
    #[must_use]
    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    /// The file type.
    #[must_use]
    pub fn file_type(&self) -> FileType {
        self.file_type
    }

    /// The metadata the converter writes, before any key a caller adds.
    #[must_use]
    pub fn metadata(&self) -> &[(String, Value)] {
        &self.metadata
    }

    /// The tensors in file order, with the types the recipe chose.
    #[must_use]
    pub fn tensors(&self) -> &[TensorSpec] {
        &self.tensors
    }

    /// The file with `extra` appended to the metadata: the cache's
    /// `asirl.` keys.
    pub fn plan(&self, extra: &[(String, Value)]) -> Result<Plan, Error> {
        let mut metadata = self.metadata.clone();
        metadata.extend_from_slice(extra);
        Plan::new(metadata, self.tensors.clone())
    }

    /// Writes `plan`, which [`Mistral3Gguf::plan`] made, one tensor at a
    /// time through [`Mistral3Gguf::write_tensor`].
    pub fn write(&self, plan: &Plan, out: &mut dyn Write) -> Result<u64, Error> {
        plan.write(out, |index, _, sink| self.write_tensor(index, sink))
    }

    /// Writes the bytes of tensor `index` of [`Mistral3Gguf::tensors`],
    /// without its padding: a norm cast to F32, every other tensor
    /// quantised from its widened rows.
    pub fn write_tensor(&self, index: usize, sink: &mut dyn Write) -> Result<(), Error> {
        let spec = &self.tensors[index];
        let source = &self.sources[index];
        let named = |error: Error| Error::new(error.code(), format!("tensor \"{}\": {}", spec.name, error.reason()));
        let tensor = self.weights.tensor(&source.name)?;
        if matches!(spec.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16) {
            return write_cast(tensor.dtype(), tensor.bytes(), spec.ty, sink).map_err(named);
        }
        let widen: fn(&[u8], &mut [f32]) = match tensor.dtype() {
            Dtype::BF16 => |bytes, out| {
                for (value, element) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                    *value = bf16_to_f32(u16::from_le_bytes([element[0], element[1]]));
                }
            },
            Dtype::F16 => |bytes, out| {
                for (value, element) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                    *value = f16_to_f32(u16::from_le_bytes([element[0], element[1]]));
                }
            },
            Dtype::F32 => |bytes, out| {
                for (value, element) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                    *value = f32::from_le_bytes([element[0], element[1], element[2], element[3]]);
                }
            },
            other => {
                return Err(named(Error::unsupported(format!("a tensor of {other} has no quantisation"))));
            }
        };
        let shape = tensor.shape();
        let [rows, columns] = shape else {
            return Err(named(Error::unsupported(format!("a quantised tensor of {} dimensions", shape.len()))));
        };
        let (rows, columns) = (*rows, *columns);
        let row_len = columns * tensor.dtype().element_size();
        let bytes = tensor.bytes();
        let permute = source.permute_heads.map(|heads| Permutation::new(rows, heads)).transpose().map_err(named)?;
        let fill = |row: usize, out: &mut [f32]| -> Result<(), Error> {
            let from = permute.as_ref().map_or(row, |permutation| permutation.source_row(row));
            widen(&bytes[from * row_len..(from + 1) * row_len], out);
            Ok(())
        };
        write_quantised(spec.ty, rows, columns, &fill, sink).map_err(named)
    }
}

/// `LlamaModel.permute` as a map of rows: output row `r` of a tensor of
/// `rows` rows over `heads` heads takes the source row this names
/// (module header).
#[derive(Debug, Clone, Copy)]
struct Permutation {
    rows_per_head: usize,
    half: usize,
}

impl Permutation {
    fn new(rows: usize, heads: usize) -> Result<Permutation, Error> {
        if heads == 0 || !rows.is_multiple_of(2 * heads) {
            return Err(Error::format(format!("{rows} rows do not split into {heads} heads of two halves")));
        }
        let rows_per_head = rows / heads;
        Ok(Permutation { rows_per_head, half: rows_per_head / 2 })
    }

    /// `reshape(heads, 2, half, …).swapaxes(1, 2)`: output `(h, j, i)`
    /// is source `(h, i, j)`.
    fn source_row(self, row: usize) -> usize {
        let (head, within) = (row / self.rows_per_head, row % self.rows_per_head);
        let (j, i) = (within / 2, within % 2);
        head * self.rows_per_head + i * self.half + j
    }
}

/// The quantised GGUF as a cached file: the stamp's keys appended to the
/// converter's metadata.
impl CachedFormat for Mistral3Gguf {
    fn extension(&self) -> &'static str {
        "gguf"
    }

    fn format_version(&self) -> u32 {
        WRITER_VERSION
    }

    fn quantiser_version(&self) -> u32 {
        QUANTISER_VERSION
    }

    fn total_len(&self, stamp: &Stamp) -> Result<u64, Error> {
        Ok(self.plan(&super::stamp_metadata(stamp))?.total_len())
    }

    fn write(&self, stamp: &Stamp, out: &mut dyn Write) -> Result<(), Error> {
        let plan = self.plan(&super::stamp_metadata(stamp))?;
        Mistral3Gguf::write(self, &plan, out).map(|_| ())
    }

    fn read_stamp(&self, path: &Path) -> Result<Stamp, Error> {
        super::read_stamp(path)
    }
}

/// The value as a `u32`, or a format error naming the field.
fn u32_value(value: usize, field: &str) -> Result<Value, Error> {
    u32::try_from(value)
        .map(Value::U32)
        .map_err(|_| Error::format(format!("`{field}` is {value}, which does not fit 32 bits")))
}

/// The GGUF name of a published tensor name of the text model.
fn gguf_name(published: &str) -> Option<String> {
    let name = published.strip_prefix("language_model.")?;
    let (stem, suffix) = name.rsplit_once('.')?;
    let mapped = match stem {
        "model.embed_tokens" => "token_embd".to_owned(),
        "model.norm" => "output_norm".to_owned(),
        "lm_head" => "output".to_owned(),
        _ => {
            let rest = stem.strip_prefix("model.layers.")?;
            let (layer, inner) = rest.split_once('.')?;
            layer.parse::<u32>().ok()?;
            let (_, gguf) = LAYER_NAMES.iter().find(|(known, _)| *known == inner)?;
            format!("blk.{layer}.{gguf}")
        }
    };
    Some(format!("{mapped}.{suffix}"))
}

/// The block number of a GGUF name, `-1` outside a block.
fn block_of(name: &str) -> i64 {
    name.strip_prefix("blk.")
        .and_then(|rest| rest.split('.').next())
        .and_then(|number| number.parse::<i64>().ok())
        .unwrap_or(-1)
}

/// The text model's tensors in `llama-quantize`'s order (module header):
/// per tensor its GGUF name, its dimensions and its unquantised type, and
/// its source.
#[allow(clippy::type_complexity)]
fn tensor_table(
    weights: &Weights,
    heads: usize,
    kv_heads: usize,
) -> Result<(Vec<(String, Vec<u64>, GgmlType)>, Vec<Source>), Error> {
    let mut table: Vec<((String, Vec<u64>, GgmlType), Source)> = Vec::new();
    for name in weights.names() {
        if OTHER_MODELS.iter().any(|prefix| name.starts_with(prefix)) {
            continue;
        }
        let info = weights.describe(name).expect("a listed name is described");
        let Some(gguf) = gguf_name(name) else {
            return Err(Error::unsupported(format!(
                "the published tensor \"{name}\" has no mistral3 name in the converter's table"
            )));
        };
        let permute_heads = if gguf.ends_with(".attn_q.weight") {
            Some(heads)
        } else if gguf.ends_with(".attn_k.weight") {
            Some(kv_heads)
        } else {
            None
        };
        // A norm is written as F32; every other tensor is quantised, so its
        // unquantised type is never written.
        let unquantised =
            if info.shape.len() <= 1 || gguf.ends_with("_norm.weight") { GgmlType::F32 } else { GgmlType::Bf16 };
        let dims = info.shape.iter().rev().map(|&dim| dim as u64).collect();
        table.push(((gguf, dims, unquantised), Source { name: name.to_owned(), permute_heads }));
    }
    table.sort_by(|((a, _, _), _), ((b, _, _), _)| block_of(a).cmp(&block_of(b)).then_with(|| a.cmp(b)));
    Ok(table.into_iter().unzip())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_permutation_interleaves_the_two_halves_of_each_head() {
        // Two heads of 8 rows: halves 0..4 and 4..8 interleaved.
        let permutation = Permutation::new(16, 2).unwrap();
        let rows: Vec<usize> = (0..16).map(|row| permutation.source_row(row)).collect();
        assert_eq!(rows, [0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15]);
        assert!(Permutation::new(12, 4).is_err());
    }

    #[test]
    fn the_names_map_the_text_model_and_refuse_the_rest() {
        assert_eq!(gguf_name("language_model.lm_head.weight").as_deref(), Some("output.weight"));
        assert_eq!(gguf_name("language_model.model.embed_tokens.weight").as_deref(), Some("token_embd.weight"));
        assert_eq!(
            gguf_name("language_model.model.layers.39.self_attn.q_proj.weight").as_deref(),
            Some("blk.39.attn_q.weight")
        );
        assert_eq!(gguf_name("language_model.model.layers.3.mlp.fc.weight"), None);
        assert_eq!(gguf_name("model.layers.0.mlp.down_proj.weight"), None);
    }
}

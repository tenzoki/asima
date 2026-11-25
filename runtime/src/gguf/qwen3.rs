//! The converter for `model_type` `qwen3`: a model directory's published
//! safetensors, `config.json` and `tokenizer.json` written as the GGUF
//! llama.cpp loads, the same keys, values, tensor names, shapes, types and
//! bytes the Python converter writes at the pinned llama.cpp commit
//! (`convert_hf_to_gguf.py`, `conversion/qwen.py` `Qwen3Model` over
//! `Qwen2Model` and `TextModel`, `gguf-py/gguf/vocab.py` `SpecialVocab`,
//! `gguf-py/gguf/constants.py`), for the file type `MOSTLY_F16`.
//!
//! **The tensors.** Each published tensor in the source's name order (the
//! order the Python converter takes from the safetensors header) under its
//! GGUF name: `embed_tokens` is `token_embd`, `norm` is `output_norm`,
//! `lm_head` is `output`, and per layer `N` the names of [`LAYER_NAMES`];
//! a leading `model.` is dropped. A tensor of one dimension or whose GGUF
//! name ends in `_norm.weight` is written as F32, every other as F16, its
//! dimensions reversed into ggml's order. A published name outside the
//! table is refused naming it, so no tensor is dropped in silence.
//!
//! **The metadata,** in the Python converter's order: `general.architecture`
//! and `general.type`; `general.name` (the directory's name: the Python
//! converter's name, basename and size label come from its model-card
//! heuristics and are provenance, not read by llama.cpp's loader); the
//! architecture keys from `config.json` (`TextModel.set_gguf_parameters`);
//! `general.file_type`; `qwen3.pooling_type` where `modules.json` names a
//! pooling module (`_try_set_pooling_type`); `general.quantization_version`;
//! and the tokenizer: `tokenizer.ggml.model` `gpt2`, `tokenizer.ggml.pre`
//! by the hash of the check text's ids (`get_vocab_base_pre`, [`PRE_HASHES`]),
//! the tokens and their types over `vocab_size` ids (`get_vocab_base`), the
//! merges, and what `SpecialVocab` reads from `tokenizer.json`,
//! `tokenizer_config.json` and `config.json`: the special ids, the
//! `add_*_token` flags, the chat template, the normaliser flags and
//! `clean_spaces`.
//!
//! **Where this reading is narrower than the Python one.** An added token
//! that is not `normalized` is taken as its content; the Python converter
//! puts it through `decode(encode(token))`, which gives back the content for
//! every added token of the model set's byte-level files. A list of named
//! chat templates and a `Metaspace` pre-tokeniser are refused as
//! unsupported rather than written in a form not tested here. Each such
//! case is an error, never a silently different file; the test of
//! `runtime/tests/gguf.rs` holds the whole output to the Python file.

use std::io::Write;
use std::path::{Path, PathBuf};

use super::{CAST_VERSION, GgmlType, Plan, TensorSpec, Value, ValueType, WRITER_VERSION, write_cast};
use crate::cache::{CachedFormat, Stamp};
use crate::config::{Architecture, ModelConfig};
use crate::error::Error;
use crate::json::Value as Json;
use crate::sha256;
use crate::tokenizer::file::TokenizerFile;
use crate::tokenizer::{AddedToken, Model, Normalizer, PostProcessor, PreTokenizer, Tokenizer};
use crate::weights::Weights;

/// The architecture's name in the file.
pub const ARCHITECTURE: &str = "qwen3";

/// `general.file_type` of `MOSTLY_F16` (`gguf.LlamaFileType`).
pub const FILE_TYPE_F16: u32 = 1;

/// `general.quantization_version` (`GGML_QUANT_VERSION`).
pub const QUANTIZATION_VERSION: u32 = 2;

/// The per-layer tensors: the published name after `layers.N.` and the
/// GGUF name after `blk.N.` (`gguf-py/gguf/tensor_mapping.py`).
pub const LAYER_NAMES: [(&str, &str); 11] = [
    ("input_layernorm", "attn_norm"),
    ("mlp.down_proj", "ffn_down"),
    ("mlp.gate_proj", "ffn_gate"),
    ("mlp.up_proj", "ffn_up"),
    ("post_attention_layernorm", "ffn_norm"),
    ("self_attn.k_norm", "attn_k_norm"),
    ("self_attn.k_proj", "attn_k"),
    ("self_attn.o_proj", "attn_output"),
    ("self_attn.q_norm", "attn_q_norm"),
    ("self_attn.q_proj", "attn_q"),
    ("self_attn.v_proj", "attn_v"),
];

/// The check text of `get_vocab_base_pre`, whose ids' hash names the
/// pre-tokeniser.
pub const CHECK_TEXT: &str = "\n \n\n \n\n\n \t \t\t \t\n  \n   \n    \n     \n\u{1f680} (normal) \u{1f636}\u{200d}\u{1f32b}\u{fe0f} (multiple emojis concatenated) \u{2705} \u{1f999}\u{1f999} 3 33 333 3333 33333 333333 3333333 33333333 3.3 3..3 3...3 \u{1780}\u{17b6}\u{1793}\u{17cb}\u{178f}\u{17c2}\u{1796}\u{17b7}\u{179f}\u{17c1}\u{179f}\u{17a2}\u{17b6}\u{1785}\u{1f601} ?\u{6211}\u{60f3}\u{5728}apple\u{5de5}\u{4f5c}1314151\u{5929}\u{ff5e} ------======= \u{43d}\u{435}\u{449}\u{43e} \u{43d}\u{430} \u{411}\u{44a}\u{43b}\u{433}\u{430}\u{440}\u{441}\u{43a}\u{438} ''''''```````\"\"\"\"......!!!!!!?????? I've been 'told he's there, 'RE you sure? 'M not sure I'll make it, 'D you like some tea? We'Ve a'lL";

/// The hashes of `get_vocab_base_pre` the converters name, each with the
/// model its table cites (`conversion/base.py` at the pinned commit): the
/// three the pinned table maps to `qwen2`, for this converter, and the one it
/// maps to `tekken`, for the `mistral3` converter (`crate::gguf::mistral3`),
/// which writes its vocabulary through [`tokenizer_metadata`]. A tokenizer of
/// another hash is refused naming the hash.
pub const PRE_HASHES: [(&str, &str); 4] = [
    ("d4540891389ea895b53b399da6ac824becc30f2fba0e9ddbb98f92e55ca0e97c", "qwen2"), // Qwen/Qwen3-Embedding-0.6B
    ("e636dc30a262dcc0d8c323492e32ae2b70728f4df7dfe9737d9f920a282b8aea", "qwen2"), // Qwen/Qwen1.5-7B
    ("6e040dfe72e4b85855588c53acf4909ac4e98e55bc3a33cd7db499180dc42a78", "qwen2"), // Aleph-Alpha/Kolibri-1
    ("63b97e4253352e6f357cc59ea5b583e3a680eaeaf2632188c2b952de2588485e", "tekken"), // mistralai/Mistral-Nemo-Base-2407
];

/// `gguf.TokenType`.
const NORMAL: i32 = 1;
const CONTROL: i32 = 3;
const USER_DEFINED: i32 = 4;
const UNUSED: i32 = 5;

/// `gguf.PoolingType`.
const POOLING_MEAN: u32 = 1;
const POOLING_CLS: u32 = 2;
const POOLING_LAST: u32 = 3;

/// A model directory read for conversion: the mapped weights, and the
/// metadata and tensors of its GGUF.
#[derive(Debug)]
pub struct Qwen3Gguf {
    weights: Weights,
    metadata: Vec<(String, Value)>,
    tensors: Vec<TensorSpec>,
    /// Per tensor, the published name its bytes come from.
    sources: Vec<String>,
}

impl Qwen3Gguf {
    /// Reads the model directory `dir`: its `config.json` (which must name
    /// `qwen3`), its weights, its `tokenizer.json` and, where present,
    /// `tokenizer_config.json` and `modules.json`.
    pub fn open(dir: &Path) -> Result<Qwen3Gguf, Error> {
        let config = ModelConfig::read(dir)?;
        let Architecture::Qwen3(qwen) = &config.architecture else {
            return Err(Error::unsupported(format!(
                "the model_type is \"{}\"; this converter writes qwen3",
                config.model_type
            ))
            .in_file(&dir.join(crate::config::FILE_NAME)));
        };
        let weights = Weights::open(dir)?;
        let (tensors, sources) = tensor_table(&weights)?;
        let decoder = &qwen.decoder;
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
        put(&arch("rope.freq_base"), Value::F32(qwen.rope_theta as f32));
        put(&arch("attention.layer_norm_rms_epsilon"), Value::F32(decoder.rms_norm_eps as f32));
        put(&arch("attention.key_length"), u32_value(decoder.head_dim, "head_dim")?);
        put(&arch("attention.value_length"), u32_value(decoder.head_dim, "head_dim")?);
        put("general.file_type", Value::U32(FILE_TYPE_F16));
        if let Some(pooling) = pooling_type(dir)? {
            put(&arch("pooling_type"), Value::U32(pooling));
        }
        put("general.quantization_version", Value::U32(QUANTIZATION_VERSION));
        tokenizer_metadata(dir, decoder.vocab_size, &mut metadata)?;
        Ok(Qwen3Gguf { weights, metadata, tensors, sources })
    }

    /// The weights the file is written from; their files, in index order,
    /// are what the cache hashes.
    #[must_use]
    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    /// The metadata the converter writes, before any key a caller adds.
    #[must_use]
    pub fn metadata(&self) -> &[(String, Value)] {
        &self.metadata
    }

    /// The file with `extra` appended to the metadata: the cache's
    /// `asirl.` keys.
    pub fn plan(&self, extra: &[(String, Value)]) -> Result<Plan, Error> {
        let mut metadata = self.metadata.clone();
        metadata.extend_from_slice(extra);
        Plan::new(metadata, self.tensors.clone())
    }

    /// Writes `plan`, which [`Qwen3Gguf::plan`] made, streaming every
    /// tensor from the mapped weights through its cast.
    pub fn write(&self, plan: &Plan, out: &mut dyn Write) -> Result<u64, Error> {
        plan.write(out, |index, spec, sink| {
            let tensor = self.weights.tensor(&self.sources[index])?;
            write_cast(tensor.dtype(), tensor.bytes(), spec.ty, sink)
                .map_err(|error| Error::new(error.code(), format!("tensor \"{}\": {}", spec.name, error.reason())))
        })
    }
}

/// The f16 GGUF as a cached file: the stamp's keys appended to the
/// converter's metadata.
impl CachedFormat for Qwen3Gguf {
    fn extension(&self) -> &'static str {
        "gguf"
    }

    fn format_version(&self) -> u32 {
        WRITER_VERSION
    }

    fn quantiser_version(&self) -> u32 {
        CAST_VERSION
    }

    fn total_len(&self, stamp: &Stamp) -> Result<u64, Error> {
        Ok(self.plan(&super::stamp_metadata(stamp))?.total_len())
    }

    fn write(&self, stamp: &Stamp, out: &mut dyn Write) -> Result<(), Error> {
        let plan = self.plan(&super::stamp_metadata(stamp))?;
        Qwen3Gguf::write(self, &plan, out).map(|_| ())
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

/// The GGUF name of a published tensor name.
fn gguf_name(published: &str) -> Option<String> {
    let name = published.strip_prefix("model.").unwrap_or(published);
    let (stem, suffix) = name.rsplit_once('.')?;
    let mapped = match stem {
        "embed_tokens" => "token_embd".to_owned(),
        "norm" => "output_norm".to_owned(),
        "lm_head" => "output".to_owned(),
        _ => {
            let rest = stem.strip_prefix("layers.")?;
            let (layer, inner) = rest.split_once('.')?;
            layer.parse::<u32>().ok()?;
            let (_, gguf) = LAYER_NAMES.iter().find(|(known, _)| *known == inner)?;
            format!("blk.{layer}.{gguf}")
        }
    };
    Some(format!("{mapped}.{suffix}"))
}

/// The tensors of the file and the published name each comes from.
fn tensor_table(weights: &Weights) -> Result<(Vec<TensorSpec>, Vec<String>), Error> {
    let mut tensors = Vec::with_capacity(weights.len());
    let mut sources = Vec::with_capacity(weights.len());
    for name in weights.names() {
        let info = weights.describe(name).expect("a listed name is described");
        let Some(gguf) = gguf_name(name) else {
            return Err(Error::unsupported(format!(
                "the published tensor \"{name}\" has no qwen3 name in the converter's table"
            )));
        };
        let ty = if info.shape.len() <= 1 || gguf.ends_with("_norm.weight") { GgmlType::F32 } else { GgmlType::F16 };
        let dims = info.shape.iter().rev().map(|&dim| dim as u64).collect();
        tensors.push(TensorSpec { name: gguf, dims, ty });
        sources.push(name.to_owned());
    }
    Ok((tensors, sources))
}

/// The pooling of the sentence-transformers module list, where the
/// directory has one with a pooling module.
fn pooling_type(dir: &Path) -> Result<Option<u32>, Error> {
    let modules_path = dir.join("modules.json");
    if !modules_path.is_file() {
        return Ok(None);
    }
    let modules = Json::read_file(&modules_path)?;
    let Some(entries) = modules.as_array() else {
        return Err(Error::format("modules.json is not an array").in_file(&modules_path));
    };
    let pooling_dir = entries.iter().find_map(|entry| {
        let kind = entry.get("type")?.as_str()?;
        kind.ends_with("Pooling").then(|| entry.get("path").and_then(Json::as_str).unwrap_or("").to_owned())
    });
    let Some(pooling_dir) = pooling_dir else {
        return Ok(None);
    };
    let config_path = dir.join(pooling_dir).join("config.json");
    let pooling = Json::read_file(&config_path)?;
    let on = |key: &str| pooling.get(key).and_then(Json::as_bool).unwrap_or(false);
    let kind = if on("pooling_mode_mean_tokens") {
        POOLING_MEAN
    } else if on("pooling_mode_cls_token") {
        POOLING_CLS
    } else if on("pooling_mode_lasttoken") {
        POOLING_LAST
    } else {
        match pooling.get("pooling_mode").and_then(Json::as_str) {
            Some("mean") => POOLING_MEAN,
            Some("cls") => POOLING_CLS,
            Some("lasttoken") => POOLING_LAST,
            _ => {
                return Err(Error::unsupported("the pooling is none of mean, cls and last token").in_file(&config_path));
            }
        }
    };
    Ok(Some(kind))
}

/// `does_token_look_special` of the Python converter.
fn looks_special(token: &str) -> bool {
    matches!(token, "<pad>" | "<mask>" | "<2mass>" | "[@BOS@]")
        || (token.starts_with("<|") && token.ends_with("|>"))
        || (token.starts_with("<\u{ff5c}") && token.ends_with("\u{ff5c}>"))
        || (token.starts_with("<unused") && token.ends_with('>'))
}

/// The tokenizer's keys of a byte-level BPE vocabulary, appended to
/// `metadata` in the Python converter's order (`_set_vocab_gpt2`, then
/// `SpecialVocab.add_to_gguf`); the `mistral3` converter writes its
/// vocabulary through it as well (`LlamaModel.set_vocab` falls through to
/// `_set_vocab_gpt2` for a directory with a `tokenizer.json`).
pub(crate) fn tokenizer_metadata(
    dir: &Path,
    vocab_size: usize,
    metadata: &mut Vec<(String, Value)>,
) -> Result<(), Error> {
    let tokenizer_path = dir.join("tokenizer.json");
    let file = TokenizerFile::read(&tokenizer_path)?;
    let added_tokens = file.added_tokens.clone();
    let tokenizer = Tokenizer::from_file(file).map_err(|error| error.in_file(&tokenizer_path))?;
    let Model::Bpe(bpe) = tokenizer.model() else {
        return Err(
            Error::unsupported("the tokenizer is not a BPE model; the converter writes gpt2").in_file(&tokenizer_path)
        );
    };
    let pre = pre_tokenizer_name(&tokenizer).map_err(|error| error.in_file(&tokenizer_path))?;

    let mut tokens = Vec::with_capacity(vocab_size);
    let mut types = Vec::with_capacity(vocab_size);
    for id in 0..vocab_size {
        let id32 = u32::try_from(id).map_err(|_| Error::format("the vocabulary exceeds 32-bit ids"))?;
        // The added tokens are part of the vocabulary the Python converter reads, and win.
        if let Some(added) = added_tokens.iter().find(|token| token.id == id32) {
            if added.special || looks_special(&added.content) {
                tokens.push(added.content.clone());
                types.push(Value::I32(CONTROL));
            } else {
                tokens.push(added.content.replace('\u{2581}', " "));
                types.push(Value::I32(USER_DEFINED));
            }
        } else if let Some(token) = bpe.id_to_token(id32) {
            tokens.push(token.to_owned());
            types.push(Value::I32(NORMAL));
        } else {
            tokens.push(format!("[PAD{id}]"));
            types.push(Value::I32(UNUSED));
        }
    }
    let merges: Vec<String> = bpe
        .merges()
        .into_iter()
        .map(|(a, b)| format!("{} {}", a.replace(' ', "\u{120}"), b.replace(' ', "\u{120}")))
        .collect();

    let mut put = |key: &str, value: Value| metadata.push((key.to_owned(), value));
    put("tokenizer.ggml.model", Value::String("gpt2".to_owned()));
    put("tokenizer.ggml.pre", Value::String(pre.to_owned()));
    put("tokenizer.ggml.tokens", Value::strings(tokens));
    put("tokenizer.ggml.token_type", Value::Array(ValueType::I32, types));
    if !merges.is_empty() {
        put("tokenizer.ggml.merges", Value::strings(merges));
    }
    let special = SpecialVocab::read(dir, &tokenizer, &added_tokens)?;
    for (kind, id) in &special.ids {
        put(&format!("tokenizer.ggml.{}", id_key(kind)), Value::U32(*id));
    }
    for (kind, on) in &special.add {
        // gguf-py has a handler for these three alone and skips the others.
        if matches!(kind.as_str(), "bos" | "eos" | "sep") {
            put(&format!("tokenizer.ggml.add_{kind}_token"), Value::Bool(*on));
        }
    }
    if let Some(template) = special.chat_template {
        put("tokenizer.chat_template", Value::String(template));
    }
    if let Some(normalizer) = tokenizer.normalizer() {
        let flags = normalizer_flags(normalizer);
        if let Some(nfc) = flags.nfc {
            put("tokenizer.ggml.normalizer.nfc", Value::Bool(nfc));
        }
        if let Some(lowercase) = flags.lowercase {
            put("tokenizer.ggml.normalizer.lowercase", Value::Bool(lowercase));
        }
        if let Some(strip_accents) = flags.strip_accents {
            put("tokenizer.ggml.normalizer.strip_accents", Value::Bool(strip_accents));
        }
    }
    if let Some(clean_spaces) = special.clean_spaces {
        put("tokenizer.ggml.clean_spaces", Value::Bool(clean_spaces));
    }
    if tokenizer.pre_tokenizer().is_some_and(has_metaspace) {
        return Err(Error::unsupported("a Metaspace pre-tokeniser in a gpt2 vocabulary").in_file(&tokenizer_path));
    }
    Ok(())
}

/// The key of a special token's id (`gguf.Keys.Tokenizer`, the spelling
/// `seperator` included).
fn id_key(kind: &str) -> String {
    match kind {
        "unk" => "unknown_token_id".to_owned(),
        "sep" => "seperator_token_id".to_owned(),
        "pad" => "padding_token_id".to_owned(),
        other => format!("{other}_token_id"),
    }
}

fn has_metaspace(pre: &PreTokenizer) -> bool {
    match pre {
        PreTokenizer::Metaspace(_) => true,
        PreTokenizer::Sequence(stages) => stages.iter().any(has_metaspace),
        _ => false,
    }
}

/// The name of the pre-tokeniser: the SHA-256 of the check text's ids,
/// written as Python writes a list (`str(chktok)`), looked up in
/// [`PRE_HASHES`].
fn pre_tokenizer_name(tokenizer: &Tokenizer) -> Result<&'static str, Error> {
    let ids = tokenizer.encode(CHECK_TEXT, None).ids;
    let listed: Vec<String> = ids.iter().map(u32::to_string).collect();
    let hash = sha256::hex(format!("[{}]", listed.join(", ")).as_bytes());
    PRE_HASHES.iter().find(|(known, _)| *known == hash).map(|(_, name)| *name).ok_or_else(|| {
        Error::unsupported(format!("the check text's ids hash to {hash}, a pre-tokeniser the converters do not name"))
    })
}

/// The normaliser flags `SpecialVocab._parse_normalizer` reads.
#[derive(Debug, Default)]
struct NormalizerFlags {
    nfc: Option<bool>,
    lowercase: Option<bool>,
    strip_accents: Option<bool>,
}

fn normalizer_flags(normalizer: &Normalizer) -> NormalizerFlags {
    let mut flags = NormalizerFlags::default();
    collect_flags(normalizer, &mut flags);
    flags
}

fn collect_flags(normalizer: &Normalizer, flags: &mut NormalizerFlags) {
    match normalizer {
        Normalizer::Nfc => flags.nfc = Some(true),
        Normalizer::Bert(bert) => {
            flags.lowercase = Some(bert.lowercase);
            if let Some(strip) = bert.strip_accents {
                flags.strip_accents = Some(strip);
            }
        }
        Normalizer::Sequence(stages) => stages.iter().for_each(|stage| collect_flags(stage, flags)),
        Normalizer::Precompiled(_) | Normalizer::Replace(_) => {}
    }
}

/// What `SpecialVocab` reads for a byte-level BPE vocabulary: the special
/// ids and the `add_*_token` flags in the order they are first set, the
/// chat template and `clean_spaces`.
#[derive(Debug, Default)]
struct SpecialVocab {
    ids: Vec<(String, u32)>,
    add: Vec<(String, bool)>,
    chat_template: Option<String>,
    clean_spaces: Option<bool>,
}

/// The state `SpecialVocab._try_load_from_tokenizer_json` keeps while it
/// reads the post-processor: `tokenizer_config.json` as it rewrites it, the
/// special tokens it names, and the token kinds it looks up.
struct Reading<'a> {
    config: Option<Vec<(String, Json)>>,
    bos: Option<String>,
    cls: Option<String>,
    eos: Option<String>,
    sep: Option<String>,
    kinds: Vec<&'static str>,
    added_tokens: &'a [AddedToken],
    vocab: SpecialVocab,
}

impl Reading<'_> {
    /// Sets a key of the configuration, where there is one.
    fn set(&mut self, key: &str, value: &str) {
        if let Some(pairs) = self.config.as_mut() {
            let new = Json::String(value.to_owned());
            match pairs.iter_mut().find(|(known, _)| known == key) {
                Some(slot) => slot.1 = new,
                None => pairs.push((key.to_owned(), new)),
            }
        }
    }

    fn content(&self, id: u32) -> Option<String> {
        self.added_tokens.iter().find(|token| token.id == id).map(|token| token.content.clone())
    }

    /// A `TemplateProcessing` stage: the leading and trailing special
    /// tokens of the single template, then the separator of the pair.
    fn template(&mut self, stage: &PostProcessor) {
        let (before, after) = template_ends(stage);
        let first = before.first().and_then(|&id| self.content(id));
        let last = after.last().and_then(|&id| self.content(id));
        if let Some(first) = &first {
            if self.config.is_none() {
                self.bos = Some(first.clone());
            } else if Some(first) != self.bos.as_ref() && Some(first) != self.cls.as_ref() {
                if self.bos.is_none() {
                    self.set("bos_token", first);
                    self.bos = Some(first.clone());
                }
                if self.cls.is_none() {
                    self.set("cls_token", first);
                    self.cls = Some(first.clone());
                }
            }
            let on = Some(first) == self.bos.as_ref() || Some(first) == self.cls.as_ref();
            put_flag(&mut self.vocab.add, "bos", on);
        }
        if let Some(last) = &last {
            if self.config.is_none() {
                self.eos = Some(last.clone());
            } else if Some(last) != self.eos.as_ref() {
                let old = self.eos.clone().unwrap_or_default();
                if !self.kinds.contains(&"eot") {
                    self.kinds.push("eot");
                    self.set("eot_token", &old);
                } else if !self.kinds.contains(&"eom") {
                    self.kinds.push("eom");
                    self.set("eom_token", &old);
                }
                self.set("eos_token", last);
                self.eos = Some(last.clone());
            }
            let on = Some(last) == self.eos.as_ref();
            put_flag(&mut self.vocab.add, "eos", on);
        }
        let Some(middle) = template_pair_middle(stage).filter(|middle| !middle.is_empty()) else {
            return;
        };
        let separates = |id: u32| {
            let text = self.content(id);
            text.is_some() && (text == self.sep || text == self.eos)
        };
        let mut add_sep = separates(middle[0]) && last.is_none();
        if middle.len() == 2 && separates(middle[1]) {
            add_sep = true;
        }
        put_flag(&mut self.vocab.add, "sep", add_sep);
        if add_sep
            && self.sep.is_none()
            && let Some(eos) = self.eos.clone()
        {
            self.set("sep_token", &eos);
        }
    }

    /// The configuration's chat template, `clean_up_tokenization_spaces`,
    /// `add_*_token` flags and token entries, then `config.json`'s ids.
    fn finish(mut self, dir: &Path, config_path: &Path) -> Result<SpecialVocab, Error> {
        let Some(config) = self.config.take() else {
            return Ok(self.vocab);
        };
        let value = |key: &str| config.iter().find(|(known, _)| known == key).map(|(_, value)| value);
        self.vocab.chat_template = match value("chat_template") {
            Some(Json::String(text)) => Some(text.clone()),
            Some(Json::Array(_)) => {
                return Err(Error::unsupported("a list of named chat templates").in_file(config_path));
            }
            Some(_) => None,
            None => chat_template_file(dir)?,
        };
        self.vocab.clean_spaces = value("clean_up_tokenization_spaces").and_then(Json::as_bool);
        for kind in &self.kinds {
            if let Some(on) = value(&format!("add_{kind}_token")).and_then(Json::as_bool) {
                set_default(&mut self.vocab.add, kind, on);
            }
            if let Some(text) = entry(Some(&config), &format!("{kind}_token"))
                && let Some(token) = self.added_tokens.iter().find(|token| token.content == text)
            {
                set_id(&mut self.vocab.ids, kind, token.id);
            }
        }
        let model_config = Json::read_file(&dir.join(crate::config::FILE_NAME))?;
        for kind in &self.kinds {
            let key = format!("{kind}_token_id");
            let id = model_config.get(&key).or_else(|| model_config.get("text_config")?.get(&key));
            if let Some(id) = id.and_then(Json::as_u64).and_then(|id| u32::try_from(id).ok()) {
                set_id(&mut self.vocab.ids, kind, id);
            }
        }
        Ok(self.vocab)
    }
}

impl SpecialVocab {
    fn read(dir: &Path, tokenizer: &Tokenizer, added_tokens: &[AddedToken]) -> Result<SpecialVocab, Error> {
        let config_path = dir.join("tokenizer_config.json");
        let config: Option<Vec<(String, Json)>> = if config_path.is_file() {
            let value = Json::read_file(&config_path)?;
            Some(
                value
                    .as_object()
                    .map(<[(String, Json)]>::to_vec)
                    .ok_or_else(|| Error::format("tokenizer_config.json is not an object").in_file(&config_path))?,
            )
        } else {
            None
        };
        let mut reading = Reading {
            bos: entry(config.as_deref(), "bos_token"),
            cls: entry(config.as_deref(), "cls_token"),
            eos: entry(config.as_deref(), "eos_token"),
            sep: entry(config.as_deref(), "sep_token"),
            config,
            kinds: vec!["bos", "eos", "unk", "sep", "pad", "cls", "mask"],
            added_tokens,
            vocab: SpecialVocab::default(),
        };
        if reading.bos.is_none()
            && reading.config.is_some()
            && let Some(cls) = reading.cls.clone()
        {
            reading.set("bos_token", &cls);
            reading.bos = Some(cls);
        }
        if reading.eos.is_none()
            && reading.config.is_some()
            && let Some(sep) = reading.sep.clone()
        {
            reading.set("eos_token", &sep);
            reading.eos = Some(sep);
        }
        if let Some(post) = tokenizer.post_processor() {
            let stages: Vec<&PostProcessor> = match post {
                PostProcessor::Sequence(stages) => stages.iter().collect(),
                single => vec![single],
            };
            for stage in stages {
                match stage {
                    PostProcessor::ByteLevel(_) => {
                        set_default(&mut reading.vocab.add, "bos", false);
                        set_default(&mut reading.vocab.add, "eos", false);
                    }
                    PostProcessor::Template(_) => reading.template(stage),
                    PostProcessor::Sequence(_) => {}
                }
            }
        }
        reading.finish(dir, &config_path)
    }
}

/// A token entry of `tokenizer_config.json`: a string, or an object's
/// `content`.
fn entry(config: Option<&[(String, Json)]>, key: &str) -> Option<String> {
    let value = &config?.iter().find(|(known, _)| known == key)?.1;
    value.as_str().map(str::to_owned).or_else(|| value.get("content")?.as_str().map(str::to_owned))
}

/// `chat_template.jinja`, else the `chat_template` of `chat_template.json`.
fn chat_template_file(dir: &Path) -> Result<Option<String>, Error> {
    let jinja: PathBuf = dir.join("chat_template.jinja");
    if jinja.is_file() {
        if dir.join("additional_chat_templates").is_dir() {
            return Err(Error::unsupported("additional chat templates").in_file(dir));
        }
        return std::fs::read_to_string(&jinja).map(Some).map_err(|error| Error::io(error.to_string()).in_file(&jinja));
    }
    let json = dir.join("chat_template.json");
    if json.is_file() {
        return Ok(Json::read_file(&json)?.get("chat_template").and_then(Json::as_str).map(str::to_owned));
    }
    Ok(None)
}

/// The first value of a kind wins (`_set_special_token`).
fn set_id(ids: &mut Vec<(String, u32)>, kind: &str, id: u32) {
    if !ids.iter().any(|(known, _)| known == kind) {
        ids.push((kind.to_owned(), id));
    }
}

/// `dict.setdefault`.
fn set_default(flags: &mut Vec<(String, bool)>, kind: &str, on: bool) {
    if !flags.iter().any(|(known, _)| known == kind) {
        flags.push((kind.to_owned(), on));
    }
}

/// `dict[kind] = on`, keeping the first position of the key.
fn put_flag(flags: &mut Vec<(String, bool)>, kind: &str, on: bool) {
    match flags.iter_mut().find(|(known, _)| known == kind) {
        Some(slot) => slot.1 = on,
        None => flags.push((kind.to_owned(), on)),
    }
}

/// A marker id no vocabulary holds, standing for a text's ids.
const MARK_A: u32 = u32::MAX;
const MARK_B: u32 = u32::MAX - 1;

/// The ids a single-text template puts before and after the text. The
/// Python converter reads the template's first and last pieces where it
/// has more than one; applying the template to a marker gives the same
/// pieces as ids.
fn template_ends(stage: &PostProcessor) -> (Vec<u32>, Vec<u32>) {
    let mut encoding = crate::tokenizer::Encoding::default();
    stage.apply(&[MARK_A], None, &mut encoding);
    let at = encoding.ids.iter().position(|&id| id == MARK_A).unwrap_or(0);
    (encoding.ids[..at].to_vec(), encoding.ids[at + 1..].to_vec())
}

/// The ids a pair template puts between the two texts, which is the
/// Python converter's middle once the pair's leading and trailing special
/// tokens are cut off; `None` where the pair does not read A before B.
fn template_pair_middle(stage: &PostProcessor) -> Option<Vec<u32>> {
    let mut encoding = crate::tokenizer::Encoding::default();
    stage.apply(&[MARK_A], Some(&[MARK_B]), &mut encoding);
    let ids = &encoding.ids;
    match (ids.iter().position(|&id| id == MARK_A), ids.iter().position(|&id| id == MARK_B)) {
        (Some(a), Some(b)) if a < b => Some(ids[a + 1..b].to_vec()),
        _ => None,
    }
}

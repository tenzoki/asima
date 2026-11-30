//! A loaded model: the files of a model directory read, checked against the
//! memory budget, mapped and bound to the typed path of its architecture,
//! ready for the pipelines of `crate::pipeline`.
//!
//! [`Model::load`] reads, in this order: `config.json` ([`crate::config`]),
//! `tokenizer.json` ([`crate::tokenizer`]), the sentence-transformers
//! modules ([`SentenceModules`]) of an embedder, and the weight files
//! ([`crate::weights`], headers only). Then the budget check of step 27
//! runs on the file sizes and the configuration, **before any GPU buffer is
//! created**, so that a model the machine cannot hold is refused without a
//! byte of it mapped into the GPU. Only then are the files wrapped as
//! buffers, the routine sources compiled, and the tensors bound to the
//! path.
//!
//! Before any of that, the load runs the GPU floor check of
//! [`crate::device`]: a GPU below the Apple8 family is refused naming the
//! chip, before the router, the budget check or any call into mlx-c or
//! llama.cpp, and the chip class it answers is the model's
//! ([`Model::chip_class`]).
//!
//! The paths are the enum [`ModelPath`], one variant per code path of the
//! plan; [`ModelPath::EncoderBert`] serves `model_type` `bert` (step 30),
//! `xlm-roberta` (step 35) and wtpsplit's `xlm-token` (step 37), the last
//! two as the same path with the position offset `pad_token_id + 1` and
//! the single token type their configuration states (`encoder_bert`,
//! module header), with the label head the class name announces bound on
//! top where there is one (`heads`, step 37); [`ModelPath::EncoderGte`]
//! serves `gte` (step 38: rotary positions, the packed projection and the
//! gated feed-forward block, `encoder_gte`). The pipelines run a path through the enum's
//! own methods, which delegate to the variant, so a pipeline names no
//! variant. Every other architecture of the model set loads its
//! configuration and is then refused as unsupported, naming the plan step
//! that brings it up.
//!
//! What a model answers follows its head ([`crate::config::Head`]), which
//! makes the three calls disjoint: an embedder ([`Head::None`], with the
//! sentence-transformers files) answers [`Model::embed`]; a token
//! classifier [`Model::label_tokens`]; a sequence classifier
//! [`Model::label_pairs`]. A call that does not fit the head is
//! [`Code::Argument`](crate::error::Code::Argument) naming the call the
//! model takes.
//!
//! # The backend
//!
//! A third variant, `ModelPath::EncoderBertMlx`
//! (`crate::mlx::encoder_bert_mlx`), runs the BERT family over MLX's kernels
//! through mlx-c: the embedders, and since layer plan step 9 the token-label
//! and the sequence-label head on top (that module's `# The heads`), which
//! end at the scores the label pipelines decide from as they do for the own
//! path. Which [`Backend`] a load takes is the router's answer
//! ([`route_load`], `crate::route`, `# The choice`): the caller's override
//! in [`LoadOptions::backend`] where set, else the routing entry of the
//! device's chip class for a model of the set, recognised by the SHA-256 of
//! its `config.json`, else the family rule of that class. The load takes
//! the chip class first ([`crate::device`]), then the class's entry, so the
//! same model can run another backend on an M3 class device than on an M2
//! class one. No environment variable chooses the backend; the override is
//! the load option alone. A backend without model code for the
//! configuration is refused as
//! [`Code::Unsupported`](crate::error::Code::Unsupported) naming the backend
//! and the architecture (spec C6): the predicate is [`Backend::serves`],
//! the `model_type` among [`Backend::model_types`] and the kind among
//! [`Backend::kinds`]: the own path serves every encoder architecture built
//! so far (`bert`, `xlm-roberta`, `xlm-token` and `gte`; its Qwen3 decoder
//! path was removed by layer plan step 15), the MLX path `model_type` `bert`, `xlm-roberta` and
//! `xlm-token` with any of the three head kinds, and
//! the llama.cpp path `model_type` `qwen3` as an embedder (layer plan step
//! 11, below) and `mistral3` as a generative model (layer plan step 22,
//! `# The quantised GGUF`). The router asks the same predicate, and holds it to the
//! capability list of the generated routing table. The load option
//! [`LoadOptions::weights`] names the weights in place of the routed ones
//! where the backend offers them ([`Backend::weights_for`]; `f16` on every
//! encoder backend, `q8_0` and `q5_k_m` for `mistral3` on llama.cpp). [`Model::chip_class`], [`Model::backend`],
//! [`Model::weights_name`] and [`Model::reason`] report what the load took
//! and why (spec C9). Nothing falls back: a load whose chosen backend then
//! fails returns that failure with the backend, the chip class and the
//! route's reason in front of it ([`routed_failure`]), and no other backend
//! is tried (C9, "7:1").
//! On the MLX path the shader library's location is set before any MLX operation, from
//! [`LoadOptions::shader_library`] or beside the executable (`crate::mlx`,
//! `# The shader library`); the weight files stay mapped and are wrapped as
//! no GPU buffer, since every parameter is copied into MLX arrays, and the
//! budget check runs before the copy as it runs before any Metal buffer.
//! The budget check of the MLX path holds the path's own terms
//! (`crate::weights::budget`, `# The MLX path`), and the same estimate sets
//! MLX's memory limit (the budget's available amount) and its cache limit
//! (the rule [`CacheRule::RULE`], a multiple of the model's activation
//! term), which [`Model::backend_limits`] reports. Two variables are read
//! here for that path alone: `ASIRL_MLX_MASK_FORM` selects the attention's
//! mask form, and `ASIRL_MLX_CACHE_MULTIPLE` replaces the cache rule for the
//! measurement the rule was chosen by (a multiple, or `none` for a cache
//! limit equal to the memory limit); unset applies the rule. The
//! experiment's `ASIRL_MLX_CACHE_LIMIT` is retired and no longer read.
//!
//! # The llama.cpp path and the cache
//!
//! A fourth variant, `ModelPath::EmbedderLlama` (`crate::llama::embedder`),
//! runs Qwen3-Embedding over llama.cpp from an f16 GGUF file asirl's own
//! converter writes (`crate::gguf::qwen3`) into the cache directory the
//! caller names in [`LoadOptions::cache_dir`], the one directory for every
//! path that derives a file (`crate::cache`). Without a directory the load
//! is refused as [`Code::Argument`](crate::error::Code::Argument); the cache
//! refuses a missing or unusable one naming the location and the reason.
//! The load runs four checks against the budget, each before what it
//! guards: the path's estimate (the GGUF's length read before anything is
//! hashed or built, the key-value cache of the context, the estimated
//! compute buffers, llama.cpp's runtime state) before the cache is touched;
//! the build term, on a miss, before the build starts
//! ([`crate::cache::Cache::open_or_build_within`]); and, once the context
//! exists, the estimate with the buffers llama.cpp reported in place of the
//! estimated ones, which frees the model and refuses where it does not fit
//! (`crate::weights::budget`, `# The llama.cpp path`). How the load used the
//! cache is [`Model::cache_state`], with the build's duration in
//! [`Model::cache_build_seconds`] (C5.9); a load over the other paths
//! reports [`CacheState::Unused`]. `ASIRL_LLAMACPP_UBATCH` replaces the
//! measured physical batch for the screening it was chosen by
//! ([`crate::llama::embedder::Ubatch`]); unset applies the measured value.
//!
//! # The quantised MLX file
//!
//! A generative model the routing sends to the MLX path in a quantised
//! configuration (`nvfp4mo_mxfp8` for `qwen3_5`, `q8_g64` for `mistral3`
//! on the M3 class) is loaded from a file the cache holds, built from the
//! published weights by the recipe of its architecture
//! (`crate::mlx::recipe`, `crate::mlx::cache_build`; companion plan
//! `261116-1028-…`, step 25). [`mlx_cached_file`] is the one way to that
//! file: it reads the configuration and the weight headers, takes the
//! recipe, and opens the file or builds it, with the budget's build term
//! checked on a miss before the build starts (`crate::weights::budget`, `#
//! The build`) and the shader library set before MLX is reached. The load
//! of either family over MLX calls it (`load_mlx_generate`, layer plan step
//! 21): the budget is checked first with the generative terms
//! (`crate::weights::budget`, `# The generative MLX path`) at
//! [`generate_context`] positions, then the file is opened or built, its
//! tensors copied into MLX arrays, and the family's decoder bound over them
//! (`crate::mlx::decoder`); [`Model::decoder`] gives its two calls, and the
//! encoders' calls are refused on it. The load reads
//! `ASIRL_MLX_F32_ACTIVATIONS` once for the `qwen3_5` stack: `1` keeps its
//! activations float32 as the harness's MLX configuration computes them,
//! unset or any other value keeps the shipped bfloat16 path
//! (`crate::mlx::quantized_linear::Activations`, analysis `261128-0530-…`,
//! E2). It is a measurement switch: the budget's estimate stays the
//! bfloat16 one.
//!
//! # The quantised GGUF
//!
//! Ministral 3 routed to the llama.cpp path (the M2 class's `q8_0`, and
//! `q5_k_m` by the load option `weights`) is loaded from a quantised GGUF
//! the cache holds, written by asirl's own converter and recipe
//! (`crate::gguf::mistral3`, `crate::gguf::recipe`; layer plan step 22) in
//! the file type the weights name (`load_llama_generate`). The three checks
//! of `# The llama.cpp path and the cache` run with the generative terms
//! (`crate::weights::budget`, `Need::estimate_llama_generate`, at
//! [`generate_context`] cells) and the quantising build term
//! (`Need::estimate_quantise_build`), and the decoder
//! (`crate::llama::decoder`) answers the same two calls through
//! [`Model::decoder`] as the MLX decoder.
//!
//! # A GGUF file a caller brings
//!
//! A path ending in `.gguf` names a GGUF file a caller brings for a model
//! outside the set (spec C5.6, C5.7, C9; companion plan `261116-1028-…`,
//! step 27). It has no `config.json`, so the router's table does not route
//! it: it loads over llama.cpp alone, and a `backend` option naming another
//! backend is refused (`crate::route`, `# A GGUF file a caller brings`).
//! Before libllama sees the file, asirl's own header reader reads its model
//! (`crate::gguf::read::ModelHeader`): the architecture, its dimensions,
//! its context length, and its pooling type, which decides the kind: an
//! embedder where it names mean, cls or last-token pooling, served by the
//! embedder path (`crate::llama::embedder`) with that pooling and the pooled
//! vector scaled to unit length, and otherwise a generative model, served by
//! the decoder path (`crate::llama::decoder`) and the generation loop. The
//! configuration the model reports is [`Architecture::Gguf`], its
//! `model_type` the file's architecture and its class the file's name.
//!
//! Beside the file, in its directory, `tokenizer.json` must lie, and for a
//! generative file `chat_template.jinja`, the template the set's generative
//! models are read with (`crate::pipeline::generate::Chat`), with its end
//! token from `tokenizer_config.json`, `generation_config.json` or
//! `config.json` beside it. asirl's own tokenizer and template interpreter
//! read them; the file's own vocabulary and template are never read, and
//! llama.cpp is fed asirl's ids (spec C4). A missing file is refused as
//! [`Code::Missing`](crate::error::Code::Missing) naming the file and the
//! directory it was looked for in, before the budget and before any GPU
//! memory exists. The budget estimates the need from the header's
//! dimensions and the file's length with the llama.cpp terms
//! (`crate::weights::budget`, `# The llama.cpp path`) and refuses a file that
//! does not fit before libllama is called (C5.5), then holds the buffers the
//! library reported to it. Nothing is converted and nothing is written to
//! the cache: [`Model::cache_state`] is [`CacheState::Unused`], and the
//! weights are the file's own, reported as `gguf`.

pub mod encoder_bert;
pub mod encoder_gte;
pub mod heads;

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::cache::{Cache, CacheState, Request};
use crate::config::{Architecture, Head, ModelConfig};
use crate::device::ChipClass;
use crate::error::Error;
use crate::gguf::mistral3::Mistral3Gguf;
use crate::gguf::qwen3::Qwen3Gguf;
use crate::gguf::read::{GgufFile, ModelHeader};
use crate::gguf::recipe::FileType;
use crate::gpu::routines::pool::{PoolOptions, Pooling};
use crate::gpu::variants::{self, Kernel, VariantSet};
use crate::gpu::{Buffer, Device, Library};
use crate::json::Value;
use crate::llama::decoder::{BATCH as LLAMA_BATCH, DecoderLlama};
use crate::llama::embedder::{ContextSettings, EmbedderLlama, UBATCH, Ubatch};
use crate::mlx::cache_build::{BuildReport, MlxQuantisedFile};
use crate::mlx::decoder::{Bound, DecoderMlx, GENERATE_CONTEXT, TensorFile};
use crate::mlx::decoder_mistral::DecoderMistral;
use crate::mlx::decoder_qwen35::DecoderQwen35;
use crate::mlx::encoder_bert_mlx::{EncoderBertMlx, MaskForm};
use crate::mlx::quantized_linear::Activations;
use crate::mlx::recipe::{NVFP4MO_MXFP8, Recipe};
use crate::pipeline::generate::{Chat, GenerateOptions, Generated, Generation, Lease, Prompt};
use crate::pipeline::timers::Timers;
use crate::pipeline::{EmbedOptions, EmbedResult, LabelOptions, LabelPairsResult, LabelTokensResult};
use crate::route::{Reason, Route, Table};
use crate::tokenizer::Tokenizer;
use crate::weights::Weights;
use crate::weights::budget::{Budget, CacheRule, MlxLimits, Need};
use encoder_bert::{
    BatchInputs, BertShape, EncoderBert, PathOptions, Pipelines, Run, Sink, Workspace, WorkspaceColumns,
};
use encoder_gte::EncoderGte;
use heads::HeadPath;

/// The code the model path runs on (module header, `# The backend`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// The own Metal routines.
    Own,
    /// MLX's kernels through mlx-c.
    Mlx,
    /// llama.cpp as a linked library: the Qwen3 embedder and the Ministral
    /// decoder.
    LlamaCpp,
}

impl Backend {
    /// The backend's name in errors, in the routing entries and in the
    /// harness's configuration names.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Backend::Own => "own",
            Backend::Mlx => "mlx",
            Backend::LlamaCpp => "llamacpp",
        }
    }

    /// The backend `word` names: `own`, `mlx` or `llamacpp`.
    pub fn parse(word: &str) -> Result<Backend, Error> {
        [Backend::Own, Backend::Mlx, Backend::LlamaCpp]
            .into_iter()
            .find(|backend| backend.name() == word)
            .ok_or_else(|| Error::argument(format!("the backend \"{word}\" is none of own, mlx and llamacpp")))
    }

    /// The three backends, in the order of the C interface's numbers and of
    /// the generator's capability list (`bench/harness/manifest.py`,
    /// `BACKENDS`).
    pub const ALL: [Backend; 3] = [Backend::Own, Backend::Mlx, Backend::LlamaCpp];

    /// The `model_type`s the backend has model code for. With
    /// [`Backend::kinds`] and [`Backend::weights`] this is the predicate the
    /// load and the router ask ([`Backend::serves`]), and
    /// `crate::route` holds the three to the capability list the routing
    /// table carries from the generator. `xlm-token` is wtpsplit's name for
    /// the XLM-RoBERTa encoder (`crate::config`). `qwen3` is the llama.cpp
    /// path's alone; the two generative families are the MLX path's (layer
    /// plan step 21), and `mistral3` is the llama.cpp path's as well (layer
    /// plan step 22).
    #[must_use]
    pub fn model_types(self) -> &'static [&'static str] {
        match self {
            Backend::Own => &["bert", "xlm-roberta", "xlm-token", "gte"],
            Backend::Mlx => &["bert", "xlm-roberta", "xlm-token", "qwen3_5", "mistral3"],
            Backend::LlamaCpp => &["qwen3", "mistral3"],
        }
    }

    /// The kinds of model the backend answers, by the names of the request
    /// sets: `embed`, `label_tokens`, `label_pairs`, `generate`
    /// ([`model_kind`]); the union of [`Backend::kinds_of`] over its
    /// families.
    #[must_use]
    pub fn kinds(self) -> &'static [&'static str] {
        match self {
            Backend::Own => &[KIND_EMBED, KIND_LABEL_TOKENS, KIND_LABEL_PAIRS],
            Backend::Mlx => &[KIND_EMBED, KIND_LABEL_TOKENS, KIND_LABEL_PAIRS, KIND_GENERATE],
            Backend::LlamaCpp => &[KIND_EMBED, KIND_GENERATE],
        }
    }

    /// The weights the backend offers, the union of [`Backend::weights_of`]
    /// over its families: `f16`, the one configuration every encoder path
    /// runs (the own path's measured options, the MLX path's fp16 copy, the
    /// llama.cpp path's f16 GGUF), on the MLX path the one quantised
    /// configuration of each generative family, and on the llama.cpp path
    /// the two file types of Ministral's quantised GGUF.
    #[must_use]
    pub fn weights(self) -> &'static [&'static str] {
        match self {
            Backend::Own => &["f16"],
            Backend::Mlx => &["f16", NVFP4MO_MXFP8, MISTRAL_MLX_WEIGHTS],
            Backend::LlamaCpp => &["f16", MISTRAL_LLAMA_WEIGHTS[0], MISTRAL_LLAMA_WEIGHTS[1]],
        }
    }

    /// The kinds the backend answers `model_type` as: `generate` for the
    /// generative families on the MLX path and for `mistral3` on the
    /// llama.cpp path, else the backend's encoder kinds. Keyed by family as the generator's groups are
    /// (`bench/harness/manifest.py`, `BACKEND_MODEL_CODE`).
    #[must_use]
    pub fn kinds_of(self, model_type: &str) -> &'static [&'static str] {
        match (self, model_type) {
            (Backend::Mlx, "qwen3_5" | "mistral3") | (Backend::LlamaCpp, "mistral3") => &[KIND_GENERATE],
            (Backend::Own | Backend::Mlx, _) => &[KIND_EMBED, KIND_LABEL_TOKENS, KIND_LABEL_PAIRS],
            (Backend::LlamaCpp, _) => &[KIND_EMBED],
        }
    }

    /// The weights the backend offers `model_type` in, the first its
    /// default: on the MLX path `nvfp4mo_mxfp8` for `qwen3_5` and `q8_g64`
    /// for `mistral3`, the configurations their cached files are built in
    /// (`crate::mlx::recipe`); on the llama.cpp path `q8_0` and `q5_k_m`
    /// for `mistral3`, the file types of its quantised GGUF
    /// (`crate::gguf::recipe`); else `f16`. A weights name is a family's
    /// own: `nvfp4mo_mxfp8` is no weights of `bert`.
    #[must_use]
    pub fn weights_of(self, model_type: &str) -> &'static [&'static str] {
        match (self, model_type) {
            (Backend::Mlx, "qwen3_5") => &[NVFP4MO_MXFP8],
            (Backend::Mlx, "mistral3") => &[MISTRAL_MLX_WEIGHTS],
            (Backend::LlamaCpp, "mistral3") => &MISTRAL_LLAMA_WEIGHTS,
            _ => &["f16"],
        }
    }

    /// Whether the backend has model code for `config` (module header, `#
    /// The backend`): its `model_type` among [`Backend::model_types`] and its
    /// kind among [`Backend::kinds_of`] that family; `Ok` where it has, else
    /// the error naming both.
    pub fn serves(self, config: &ModelConfig) -> Result<(), Error> {
        let kind = model_kind(config);
        let model_type = config.model_type.as_str();
        if self.model_types().contains(&model_type) && self.kinds_of(model_type).contains(&kind) {
            return Ok(());
        }
        Err(Error::unsupported(format!(
            "the backend {} has no model code for model_type {} (class {}) of kind {kind}; it serves model_type {} of kind {}",
            self.name(),
            config.model_type,
            config.class,
            self.model_types().join(", "),
            self.kinds().join(", ")
        )))
    }

    /// The weights a load of `model_type` over this backend runs:
    /// `requested` where the caller names one the backend offers the
    /// family in, else `routed` (the routing entry's) where given, else the
    /// first it offers the family in ([`Backend::weights_of`]). A name it
    /// does not offer is [`Code::Argument`](crate::error::Code::Argument)
    /// naming what it offers.
    pub fn weights_for(
        self,
        model_type: &str,
        requested: Option<&str>,
        routed: Option<&str>,
    ) -> Result<&'static str, Error> {
        let offered = self.weights_of(model_type);
        let (name, whose) = match (requested, routed) {
            (Some(name), _) => (name, "the load option weights"),
            (None, Some(name)) => (name, "the routing entry"),
            (None, None) => return Ok(offered[0]),
        };
        offered.iter().copied().find(|weights| *weights == name).ok_or_else(|| {
            Error::argument(format!(
                "{whose} names the weights \"{name}\"; the backend {} offers {} for model_type {model_type}",
                self.name(),
                offered.join(", ")
            ))
        })
    }
}

/// The tokenizer file of a model directory, and beside a GGUF file a caller
/// brings.
pub const TOKENIZER_FILE: &str = "tokenizer.json";

/// The request sets' name of a model's kind (`bench/harness/requests.py`).
pub const KIND_EMBED: &str = "embed";
/// A token classifier.
pub const KIND_LABEL_TOKENS: &str = "label_tokens";
/// A sequence classifier, called with pairs.
pub const KIND_LABEL_PAIRS: &str = "label_pairs";
/// A generative model.
pub const KIND_GENERATE: &str = "generate";

/// The configuration of the 14B's MLX path, `q8_g64`
/// (`crate::mlx::recipe`, `AFFINE`).
const MISTRAL_MLX_WEIGHTS: &str = "q8_g64";

/// The configurations of the 14B's llama.cpp path, the file types of
/// `crate::gguf::recipe::FileType` by name: `q8_0`, the M2 class's routed
/// one, then `q5_k_m`, the 16 GB evidence's.
const MISTRAL_LLAMA_WEIGHTS: [&str; 2] = ["q8_0", "q5_k_m"];

/// The kind a model of this head answers, for an encoder.
#[must_use]
pub fn kind_name(head: &Head) -> &'static str {
    match head {
        Head::None => KIND_EMBED,
        Head::TokenLabels(_) => KIND_LABEL_TOKENS,
        Head::SequenceLabels(_) => KIND_LABEL_PAIRS,
    }
}

/// Whether `config` is a generative model: Qwen3.5, Ministral 3, or a GGUF
/// file a caller brings whose header names no pooling (module header, `# A
/// GGUF file a caller brings`).
#[must_use]
pub fn is_generative(config: &ModelConfig) -> bool {
    match &config.architecture {
        Architecture::Qwen3_5(_) | Architecture::Mistral3(_) => true,
        Architecture::Gguf(header) => header.is_generative(),
        Architecture::Bert(_) | Architecture::XlmRoberta(_) | Architecture::Gte(_) | Architecture::Qwen3(_) => false,
    }
}

/// The kind `config` answers: `generate` for a generative model, else the
/// kind of its head ([`kind_name`]).
#[must_use]
pub fn model_kind(config: &ModelConfig) -> &'static str {
    if is_generative(config) { KIND_GENERATE } else { kind_name(&config.head) }
}

/// What a caller may set when loading.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoadOptions {
    /// Lowers the memory the model may take below what the machine
    /// provides, in bytes; the budget check of step 27 is held to it.
    pub memory_limit: Option<u64>,
    /// The choices of step 32 for the model path, in place of the measured
    /// ones ([`PathOptions::measured`]); the tests set it from `ASIRL_PATH`
    /// to compare the paths, a caller leaves it unset.
    pub path: Option<PathOptions>,
    /// The backend the caller names in place of the route (module header,
    /// `# The backend`); unset, the load is routed.
    pub backend: Option<Backend>,
    /// The location of MLX's shader library `mlx.metallib`; unset, beside
    /// the caller's executable (`crate::mlx`, `# The shader library`). Read
    /// by a load over the MLX path alone.
    pub shader_library: Option<PathBuf>,
    /// The cache directory, the one directory for every path that derives a
    /// file from the published weights (module header, `# The llama.cpp
    /// path and the cache`); a load whose path needs a cached file is
    /// refused without one.
    pub cache_dir: Option<PathBuf>,
    /// The weights the load runs, in place of the routing entry's, where
    /// the backend offers them ([`Backend::weights_for`]); unset, the
    /// entry's, or the backend's first.
    pub weights: Option<String>,
    /// The kernel variants of the own path in place of the routing entry's
    /// (`crate::gpu::variants`, `# Selection`): `m2`, or
    /// `apple9:<kernel>,<kernel>`; unset, the entry's. Refused on a load
    /// over another backend.
    pub kernel_variants: Option<String>,
}

/// What the sentence-transformers files of an embedder prescribe:
/// `modules.json` names the modules, `1_Pooling/config.json` the pooling,
/// `sentence_bert_config.json` the token limit. Every embedder of the model
/// set ships the three (read on 2026-11-12 under `models/`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SentenceModules {
    /// The pooling of the `Pooling` module.
    pub pooling: Pooling,
    /// Whether a `Normalize` module follows the pooling.
    pub normalise: bool,
    /// `max_seq_length` of `sentence_bert_config.json`, when the file is there.
    pub max_seq_length: Option<usize>,
}

impl SentenceModules {
    /// The pooling dispatch the files prescribe.
    #[must_use]
    pub fn pooling(&self) -> PoolOptions {
        PoolOptions { pooling: self.pooling, normalise: self.normalise }
    }

    /// Reads the three files of the model directory `dir`.
    pub fn read(dir: &Path) -> Result<SentenceModules, Error> {
        let modules_path = dir.join("modules.json");
        let modules = Value::read_file(&modules_path)?;
        let entries = modules
            .as_array()
            .ok_or_else(|| Error::format(format!("the document must be an array, found {}", modules.kind())))
            .map_err(|error| error.in_file(&modules_path))?;
        let mut pooling_path = None;
        let mut normalise = false;
        for entry in entries {
            let kind = entry.get("type").and_then(Value::as_str).unwrap_or("");
            let path = entry.get("path").and_then(Value::as_str).unwrap_or("");
            match kind {
                "sentence_transformers.models.Pooling" => pooling_path = Some(path.to_string()),
                "sentence_transformers.models.Normalize" => normalise = true,
                _ => {}
            }
        }
        let Some(pooling_path) = pooling_path else {
            return Err(Error::missing("no module of type sentence_transformers.models.Pooling").in_file(&modules_path));
        };
        let pooling_file = dir.join(pooling_path).join("config.json");
        let pooling_config = Value::read_file(&pooling_file)?;
        let flag = |key: &str| pooling_config.get(key).and_then(Value::as_bool).unwrap_or(false);
        let pooling = match (
            flag("pooling_mode_cls_token"),
            flag("pooling_mode_mean_tokens"),
            flag("pooling_mode_lasttoken"),
        ) {
            (true, false, false) => Pooling::First,
            (false, true, false) => Pooling::Mean,
            (false, false, true) => Pooling::Last,
            _ => {
                return Err(Error::unsupported(
                    "a pooling other than exactly one of cls, mean and last token (pooling_mode_cls_token, pooling_mode_mean_tokens, pooling_mode_lasttoken)",
                )
                .in_file(&pooling_file));
            }
        };
        let sentence_bert = dir.join("sentence_bert_config.json");
        let max_seq_length = if sentence_bert.is_file() {
            let config = Value::read_file(&sentence_bert)?;
            Some(
                config
                    .get("max_seq_length")
                    .and_then(Value::as_u64)
                    .and_then(|value| usize::try_from(value).ok())
                    .ok_or_else(|| Error::missing("max_seq_length").in_file(&sentence_bert))?,
            )
        } else {
            None
        };
        Ok(SentenceModules { pooling, normalise, max_seq_length })
    }
}

/// The compiled routine sources, one library each, under one variant set
/// (`crate::gpu::variants`).
#[derive(Debug)]
pub struct Libraries {
    /// The variant every library below was compiled with.
    pub variants: VariantSet,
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
    /// `gated_activation`.
    pub gate: Library,
}

impl Libraries {
    /// Compiles the encoder sources on `device`, each kernel with the macro
    /// set `variants` gives it; the host's cache returns a library an
    /// earlier load compiled for the same kernel and variant.
    pub fn compile(device: &Device, variants: VariantSet) -> Result<Libraries, Error> {
        let compile = |kernel: Kernel| -> Result<Library, Error> {
            let variant = variants.variant(kernel);
            Ok(device.compile_variant(kernel, variant.name(), &kernel.macros(variant)?)?)
        };
        Ok(Libraries {
            variants,
            linear: compile(Kernel::Linear)?,
            attention: compile(Kernel::Attention)?,
            norm: compile(Kernel::Norm)?,
            embed: compile(Kernel::Embed)?,
            pool: compile(Kernel::Pool)?,
            gate: compile(Kernel::Gate)?,
        })
    }
}

/// The typed path of a model. Its methods are what the pipelines run a
/// model through (module header); each delegates to the variant.
#[derive(Debug)]
pub enum ModelPath {
    /// BERT and, from step 35, XLM-RoBERTa.
    EncoderBert(EncoderBert),
    /// GTE, from step 38.
    EncoderGte(EncoderGte),
    /// The BERT family over MLX's kernels, embedders and label heads (module
    /// header, `# The backend`). The pipelines run this variant through its
    /// own methods and not through the Metal pipelines below
    /// (`crate::pipeline::embed`, `label_tokens`, `label_pairs`).
    EncoderBertMlx(EncoderBertMlx),
    /// Qwen3 as an embedder over llama.cpp (module header, `# The llama.cpp
    /// path and the cache`); the embed pipeline runs it through its own
    /// call per batch.
    EmbedderLlama(EmbedderLlama),
    /// A generative model over MLX, loaded from the cached quantised file
    /// (layer plan step 21, `crate::mlx::decoder`): Qwen3.5 and Ministral 3.
    /// No pipeline of the encoders runs it; [`Model::decoder`] gives its two
    /// calls.
    DecoderMlx(Box<DecoderMlx>),
    /// Ministral 3 over llama.cpp, loaded from the cached quantised GGUF
    /// (layer plan step 22, `crate::llama::decoder`); [`Model::decoder`]
    /// gives its two calls.
    DecoderLlama(Box<DecoderLlama>),
}

impl ModelPath {
    /// The dimensions of the path.
    #[must_use]
    pub fn shape(&self) -> &BertShape {
        match self {
            ModelPath::EncoderBert(path) => path.shape(),
            ModelPath::EncoderGte(path) => path.shape(),
            ModelPath::EncoderBertMlx(path) => path.shape(),
            ModelPath::EmbedderLlama(path) => path.shape(),
            ModelPath::DecoderMlx(path) => path.shape(),
            ModelPath::DecoderLlama(path) => path.shape(),
        }
    }

    /// The options the path runs with.
    #[must_use]
    pub fn options(&self) -> &PathOptions {
        match self {
            ModelPath::EncoderBert(path) => path.options(),
            ModelPath::EncoderGte(path) => path.options(),
            ModelPath::EncoderBertMlx(path) => path.options(),
            ModelPath::EmbedderLlama(path) => path.options(),
            ModelPath::DecoderMlx(path) => path.options(),
            ModelPath::DecoderLlama(path) => path.options(),
        }
    }

    /// The own path's bound label head, when the model carries one; `None`
    /// on the MLX path, whose head is its own (`crate::mlx::encoder_bert_mlx`,
    /// `# The heads`). Which head a model carries, whatever its backend, is
    /// [`Model::config`]'s.
    #[must_use]
    pub fn head(&self) -> Option<&HeadPath> {
        match self {
            ModelPath::EncoderBert(path) => path.head(),
            ModelPath::EncoderGte(_)
            | ModelPath::EncoderBertMlx(_)
            | ModelPath::EmbedderLlama(_)
            | ModelPath::DecoderMlx(_)
            | ModelPath::DecoderLlama(_) => None,
        }
    }

    /// The bytes of the copy of the product weights, 0 without one; on the
    /// MLX path the float16 copies of every parameter.
    #[must_use]
    pub fn own_weight_bytes(&self) -> usize {
        match self {
            ModelPath::EncoderBert(path) => path.own_weight_bytes(),
            ModelPath::EncoderGte(path) => path.own_weight_bytes(),
            ModelPath::EncoderBertMlx(path) => path.own_weight_bytes(),
            ModelPath::DecoderMlx(path) => path.own_weight_bytes(),
            ModelPath::EmbedderLlama(_) | ModelPath::DecoderLlama(_) => 0,
        }
    }

    /// The error of a Metal-pipeline method called on the MLX or the
    /// llama.cpp path, which the pipelines run through the variant's own
    /// methods instead.
    fn no_metal_pipelines() -> Error {
        Error::internal(
            "the MLX and the llama.cpp path have no Metal pipelines; crate::pipeline runs them through EncoderBertMlx and EmbedderLlama, Model::load refuses a generative model to them, and none reaches this",
        )
    }

    /// The columns of a row of the workspace's buffers that differ between
    /// the paths: the projections (`3w` on the encoders), the attention
    /// output (`w` on the encoders) and the feed-forward rows (the
    /// intermediate size, or twice it where the up and gate halves lie side
    /// by side, `encoder_gte`).
    #[must_use]
    pub fn columns(&self) -> WorkspaceColumns {
        match self {
            ModelPath::EncoderBert(path) => {
                let shape = path.shape();
                WorkspaceColumns { qkv: 3 * shape.width, attention: shape.width, ffn: shape.intermediate }
            }
            ModelPath::EncoderGte(path) => {
                let shape = path.shape();
                WorkspaceColumns { qkv: 3 * shape.width, attention: shape.width, ffn: 2 * shape.intermediate }
            }
            // The encoder's columns, for the budget's figure; no workspace
            // is made for this path.
            ModelPath::EncoderBertMlx(path) => {
                let shape = path.shape();
                WorkspaceColumns { qkv: 3 * shape.width, attention: shape.width, ffn: shape.intermediate }
            }
            // No workspace is made for this path either; the decoder's
            // columns stand for the figure.
            ModelPath::EmbedderLlama(path) => {
                let shape = path.shape();
                WorkspaceColumns { qkv: 3 * shape.width, attention: shape.width, ffn: 2 * shape.intermediate }
            }
            ModelPath::DecoderMlx(path) => {
                let shape = path.shape();
                WorkspaceColumns { qkv: 3 * shape.width, attention: shape.width, ffn: 2 * shape.intermediate }
            }
            ModelPath::DecoderLlama(path) => {
                let shape = path.shape();
                WorkspaceColumns { qkv: 3 * shape.width, attention: shape.width, ffn: 2 * shape.intermediate }
            }
        }
    }

    /// The buffers a run binds its tensors against: the weight files'
    /// buffers in file order, then the copy buffer when there is one.
    #[must_use]
    pub fn buffers<'a>(&'a self, files: Vec<&'a Buffer>) -> Vec<&'a Buffer> {
        match self {
            ModelPath::EncoderBert(path) => path.buffers(files),
            ModelPath::EncoderGte(path) => path.buffers(files),
            ModelPath::EncoderBertMlx(_)
            | ModelPath::EmbedderLlama(_)
            | ModelPath::DecoderMlx(_)
            | ModelPath::DecoderLlama(_) => files,
        }
    }

    /// The pipelines the path dispatches, bound to the compiled libraries.
    pub fn pipelines<'l>(
        &self,
        libraries: &'l Libraries,
        pooling: Option<PoolOptions>,
    ) -> Result<Pipelines<'l>, Error> {
        match self {
            ModelPath::EncoderBert(path) => path.pipelines(libraries, pooling),
            ModelPath::EncoderGte(path) => path.pipelines(libraries, pooling),
            ModelPath::EncoderBertMlx(_)
            | ModelPath::EmbedderLlama(_)
            | ModelPath::DecoderMlx(_)
            | ModelPath::DecoderLlama(_) => Err(Self::no_metal_pipelines()),
        }
    }

    /// Encodes the whole path over one batch (`encoder_bert`, `encoder_gte`).
    pub fn encode(&self, run: &Run<'_>, batch: &BatchInputs<'_>, sink: &mut dyn Sink) -> Result<(), Error> {
        match self {
            ModelPath::EncoderBert(path) => path.encode(run, batch, sink),
            ModelPath::EncoderGte(path) => path.encode(run, batch, sink),
            ModelPath::EncoderBertMlx(_)
            | ModelPath::EmbedderLlama(_)
            | ModelPath::DecoderMlx(_)
            | ModelPath::DecoderLlama(_) => Err(Self::no_metal_pipelines()),
        }
    }
}

/// The calls of a generative model, whatever its backend: the MLX decoder
/// (`crate::mlx::decoder`, `# The two calls`) and the llama.cpp decoder
/// (`crate::llama::decoder`) answer them alike.
pub trait Decoder: Send + Sync + std::fmt::Debug {
    /// The most likely next token at every position of `ids`, run from
    /// position 0; the lowest id on an exact tie. The state then holds
    /// `ids`.
    fn prompt(&self, ids: &[u32]) -> Result<Vec<u32>, Error>;
    /// The float32 scores of the token after `id`, appended to the state.
    fn step(&self, id: u32) -> Result<Vec<f32>, Error>;
    /// Empties the state.
    fn reset(&self) -> Result<(), Error>;
    /// The positions a call may reach, prompt and steps together.
    fn context(&self) -> usize;
}

impl Decoder for DecoderMlx {
    fn prompt(&self, ids: &[u32]) -> Result<Vec<u32>, Error> {
        DecoderMlx::prompt(self, ids)
    }
    fn step(&self, id: u32) -> Result<Vec<f32>, Error> {
        DecoderMlx::step(self, id)
    }
    fn reset(&self) -> Result<(), Error> {
        DecoderMlx::reset(self)
    }
    fn context(&self) -> usize {
        DecoderMlx::context(self)
    }
}

impl Decoder for DecoderLlama {
    fn prompt(&self, ids: &[u32]) -> Result<Vec<u32>, Error> {
        DecoderLlama::prompt(self, ids)
    }
    fn step(&self, id: u32) -> Result<Vec<f32>, Error> {
        DecoderLlama::step(self, id)
    }
    fn reset(&self) -> Result<(), Error> {
        DecoderLlama::reset(self)
    }
    fn context(&self) -> usize {
        DecoderLlama::context(self)
    }
}

/// A model loaded on a device.
#[derive(Debug)]
pub struct Model {
    dir: PathBuf,
    config: ModelConfig,
    tokenizer: Tokenizer,
    /// The sentence-transformers files of an embedder; a classifier has
    /// none.
    modules: Option<SentenceModules>,
    weights: Weights,
    device: Device,
    libraries: Libraries,
    path: ModelPath,
    token_limit: usize,
    load_seconds: f64,
    /// The chip class the load ran under ([`crate::device`]).
    chip_class: ChipClass,
    /// The kernel variants of the forward, `<kernel>=<m2|apple9>,…` over
    /// the kernels it dispatches; `""` off the own path.
    kernel_variants: String,
    /// The backend the load took, the weights it runs, and why the backend
    /// was taken (module header, `# The backend`).
    backend: Backend,
    weights_name: &'static str,
    reason: Option<Reason>,
    /// How the load used the cache (module header, `# The llama.cpp path
    /// and the cache`).
    cache_state: CacheState,
    /// The build's duration in seconds, where the load built.
    cache_build_seconds: Option<f64>,
    /// The activation buffers, made on the first call and grown when a
    /// batch needs more; one per model, so calls on one model run one at a
    /// time.
    workspace: Mutex<Option<Workspace>>,
    /// A generative model's template, special tokens and end ids
    /// (`crate::pipeline::generate`, `# The input`), read before the
    /// weights; `None` on an encoder.
    chat: Option<Chat>,
    /// One generation or scoring call at a time over the decoder's one
    /// state (`crate::pipeline::generate`, `# One generation at a time per
    /// model`).
    lease: Lease,
}

impl Model {
    /// Loads the model of directory `dir` on `device` (module header).
    pub fn load(dir: &Path, device: Device, options: &LoadOptions) -> Result<Model, Error> {
        let started = std::time::Instant::now();
        // The GPU floor first, before any file is read and before the router,
        // the budget or any foreign call (module header).
        let chip_class = crate::device::chip_class()?;
        if crate::route::is_caller_gguf(dir) {
            return Model::load_caller_gguf(dir, device, options, chip_class, started);
        }
        let config = ModelConfig::read(dir)?;
        let tokenizer = Tokenizer::load(&dir.join(TOKENIZER_FILE))?;
        let weights = Weights::open(dir)?;

        let (positions, position_offset) = positions_of(&config)?;
        // An embedder's pooling stands in its sentence-transformers files; a
        // classifier's head stands in its class name and it ships no such
        // files (the three label models of the set, read on 2026-11-13).
        // A generative model ships neither; its token limit is the context
        // its load is sized for (`crate::mlx::decoder`, GENERATE_CONTEXT).
        let generative = is_generative(&config);
        let modules = if config.head == Head::None && !generative { Some(SentenceModules::read(dir)?) } else { None };
        // A generative model's template and end ids are read before the
        // weights, so that a missing template refuses the load early.
        let chat = if generative { Some(Chat::read(dir, &tokenizer)?) } else { None };
        // The sequences the position table takes: XLM-RoBERTa's offset
        // leaves `pad_token_id + 1` rows unused at its start.
        let usable = positions.saturating_sub(position_offset as usize).max(1);
        let token_limit = if generative {
            generate_context(positions)
        } else {
            modules.as_ref().and_then(|modules| modules.max_seq_length).unwrap_or(usable).min(usable)
        };

        // The route: the caller's override, else the entry of the device's
        // chip class, else the family rule (module header, `# The backend`).
        // What follows runs over the chosen backend alone; its failure names
        // the backend and the route, and nothing else is tried.
        let route = route_load(crate::route::embedded()?, chip_class, dir, &config, options)
            .map_err(|error| error.in_file(dir))?;
        let variants = select_variants(&route, chip_class, options)?;
        let parts = Parts {
            dir,
            config: &config,
            position_offset,
            positions,
            options,
            modules: modules.as_ref(),
            weights_name: route.weights,
        };
        let Loaded { path, weights, libraries, kernels, cache_state, cache_build_seconds } =
            load_over(route.backend, &parts, weights, &device, variants)
                .map_err(|error| routed_failure(&error, &route, chip_class))?;
        let kernel_variants = libraries.variants.text(&kernels);
        let Route { backend, weights: weights_name, reason, .. } = route;
        let reason = Some(reason);

        Ok(Model {
            dir: dir.to_path_buf(),
            config,
            tokenizer,
            modules,
            weights,
            device,
            libraries,
            path,
            token_limit,
            load_seconds: started.elapsed().as_secs_f64(),
            chip_class,
            kernel_variants,
            backend,
            weights_name,
            reason,
            cache_state,
            cache_build_seconds,
            workspace: Mutex::new(None),
            chat,
            lease: Lease::default(),
        })
    }

    /// Loads the GGUF file a caller brings at `path` (module header, `# A
    /// GGUF file a caller brings`): the route, the header, the tokenizer and
    /// the template beside it, the budget, and only then libllama.
    fn load_caller_gguf(
        path: &Path,
        device: Device,
        options: &LoadOptions,
        chip_class: ChipClass,
        started: std::time::Instant,
    ) -> Result<Model, Error> {
        let route = crate::route::caller_gguf(options).map_err(|error| error.in_file(path))?;
        let variants = select_variants(&route, chip_class, options)?;
        let header = ModelHeader::of(&GgufFile::read(path)?).map_err(|error| error.in_file(path))?;
        let dir = match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent,
            _ => Path::new("."),
        };
        let tokenizer_path = dir.join(TOKENIZER_FILE);
        if !tokenizer_path.is_file() {
            return Err(Error::missing(format!(
                "a GGUF file a caller brings loads only with the model's {TOKENIZER_FILE} beside it, and there is no {TOKENIZER_FILE} in {}",
                dir.display()
            ))
            .in_file(&tokenizer_path));
        }
        let tokenizer = Tokenizer::load(&tokenizer_path)?;
        let generative = header.is_generative();
        // The template is read before any GPU memory exists, so that a
        // generative file without it is refused naming it.
        let chat = if generative { Some(Chat::read(dir, &tokenizer)?) } else { None };
        let positions = header.decoder.max_position_embeddings.max(1);
        let token_limit = if generative { generate_context(positions) } else { positions };
        // llama.cpp's own embedding tool scales a pooled vector to unit
        // length by default (`common_params::embd_normalize`, euclidean).
        let modules = header.pooling.map(|pooling| SentenceModules { pooling, normalise: true, max_seq_length: None });
        let config = ModelConfig {
            model_type: header.architecture.clone(),
            class: path
                .file_name()
                .map_or_else(|| path.display().to_string(), |name| name.to_string_lossy().into_owned()),
            architecture: Architecture::Gguf(header),
            head: Head::None,
        };
        let (model_path, libraries) =
            load_caller_gguf_path(path, &config, modules.as_ref(), options, &device, variants)
                .map_err(|error| routed_failure(&error, &route, chip_class))?;
        let kernel_variants = libraries.variants.text(&[]);
        let Route { backend, weights: weights_name, reason, .. } = route;
        Ok(Model {
            dir: path.to_path_buf(),
            config,
            tokenizer,
            modules,
            weights: Weights::none(path),
            device,
            libraries,
            path: model_path,
            token_limit,
            load_seconds: started.elapsed().as_secs_f64(),
            chip_class,
            kernel_variants,
            backend,
            weights_name,
            reason: Some(reason),
            cache_state: CacheState::Unused,
            cache_build_seconds: None,
            workspace: Mutex::new(None),
            chat,
            lease: Lease::default(),
        })
    }

    /// The chip class the load ran under: `M2` on a GPU of the Apple8
    /// family, `M3` on Apple9 and later ([`crate::device`]).
    #[must_use]
    pub fn chip_class(&self) -> ChipClass {
        self.chip_class
    }

    /// The kernel variants the forward dispatches, `<kernel>=<m2|apple9>,…`
    /// sorted by kernel over every kernel with tunables it dispatches;
    /// `""` on the MLX and llama.cpp paths (`crate::gpu::variants`).
    #[must_use]
    pub fn kernel_variants(&self) -> &str {
        &self.kernel_variants
    }

    /// The backend the load took.
    #[must_use]
    pub fn backend(&self) -> Backend {
        self.backend
    }

    /// The weights the load runs: `f16` on every encoder path
    /// ([`Backend::weights`]).
    #[must_use]
    pub fn weights_name(&self) -> &'static str {
        self.weights_name
    }

    /// Why the load took its backend ([`crate::route::Reason`]): the
    /// override where the caller named one, the member's entry of the chip
    /// class, or the family rule. Every load is routed, so a loaded model
    /// always has one; the C interface answers `ASIRL_ROUTE_NONE` for NULL
    /// alone.
    #[must_use]
    pub fn reason(&self) -> Option<Reason> {
        self.reason
    }

    /// The limits the model's backend applied at load: MLX's memory and
    /// cache limits on the MLX path, `None` on a path that sets none (module
    /// header, `# The backend`).
    #[must_use]
    pub fn backend_limits(&self) -> Option<MlxLimits> {
        match &self.path {
            ModelPath::EncoderBertMlx(path) => Some(path.limits()),
            ModelPath::DecoderMlx(path) => Some(path.limits()),
            ModelPath::EncoderBert(_)
            | ModelPath::EncoderGte(_)
            | ModelPath::EmbedderLlama(_)
            | ModelPath::DecoderLlama(_) => None,
        }
    }

    /// How the load used the cache: [`CacheState::Hit`] or
    /// [`CacheState::Built`] on a path that loads a cached file,
    /// [`CacheState::Unused`] on the others (module header, `# The
    /// llama.cpp path and the cache`).
    #[must_use]
    pub fn cache_state(&self) -> CacheState {
        self.cache_state
    }

    /// The build's duration in seconds where the load built the cached
    /// file, `None` otherwise.
    #[must_use]
    pub fn cache_build_seconds(&self) -> Option<f64> {
        self.cache_build_seconds
    }

    /// The model directory.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The architecture and head as `config.json` describes them.
    #[must_use]
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// The tokenizer.
    #[must_use]
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// What the sentence-transformers files prescribe; `None` for a
    /// classifier, which ships none.
    #[must_use]
    pub fn modules(&self) -> Option<&SentenceModules> {
        self.modules.as_ref()
    }

    /// The names of the labels the head decides between, in id order;
    /// empty for an embedder.
    #[must_use]
    pub fn label_names(&self) -> &[String] {
        match &self.config.head {
            Head::None => &[],
            Head::TokenLabels(names) | Head::SequenceLabels(names) => names,
        }
    }

    /// The typed path.
    #[must_use]
    pub fn path(&self) -> &ModelPath {
        &self.path
    }

    /// The device the model is loaded on.
    #[must_use]
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The width of a hidden state, the dimension of an uncut embedding.
    #[must_use]
    pub fn width(&self) -> usize {
        self.path.shape().width as usize
    }

    /// The longest sequence the path takes: the rows of the position table
    /// (`max_position_embeddings` for a model whose positions are rotations)
    /// less the family's position offset.
    #[must_use]
    pub fn positions(&self) -> usize {
        let shape = self.path.shape();
        shape.positions.saturating_sub(shape.position_offset).max(1) as usize
    }

    /// The token limit a text is shortened to unless the caller sets one:
    /// the publisher's `max_seq_length`, at most the position table.
    #[must_use]
    pub fn token_limit(&self) -> usize {
        self.token_limit
    }

    /// The seconds the load took, files to bound path.
    #[must_use]
    pub fn load_seconds(&self) -> f64 {
        self.load_seconds
    }

    /// The weights, wrapped.
    pub(crate) fn weights(&self) -> &Weights {
        &self.weights
    }

    /// The compiled routines.
    pub(crate) fn libraries(&self) -> &Libraries {
        &self.libraries
    }

    /// The workspace, locked for one call.
    pub(crate) fn workspace(&self) -> &Mutex<Option<Workspace>> {
        &self.workspace
    }

    /// The two calls of a generative model, `prompt` and `step`
    /// ([`Decoder`]), over whichever backend the load took; `None` on an
    /// encoder.
    #[must_use]
    pub fn decoder(&self) -> Option<&dyn Decoder> {
        match &self.path {
            ModelPath::DecoderMlx(decoder) => Some(decoder.as_ref()),
            ModelPath::DecoderLlama(decoder) => Some(decoder.as_ref()),
            _ => None,
        }
    }

    /// A generative model's chat setup (`crate::pipeline::generate::Chat`);
    /// `None` on an encoder.
    #[must_use]
    pub fn chat(&self) -> Option<&Chat> {
        self.chat.as_ref()
    }

    /// The lease a generation or a scoring call holds
    /// (`crate::pipeline::generate::Lease`).
    #[must_use]
    pub fn lease(&self) -> &Lease {
        &self.lease
    }

    /// Starts a generation: the loop of [`crate::pipeline::generate`],
    /// pulled piece by piece. An encoder refuses it with
    /// [`Code::Argument`] naming the call it takes.
    pub fn generate_start(&self, prompt: Prompt<'_>, options: &GenerateOptions) -> Result<Generation<'_>, Error> {
        Generation::start(self, prompt, options)
    }

    /// Generates to the end and returns the text with the token count and
    /// the stop cause.
    pub fn generate(&self, prompt: Prompt<'_>, options: &GenerateOptions) -> Result<Generated, Error> {
        Generation::start(self, prompt, options)?.complete()
    }

    /// The most likely next token after every position of `ids`, from one
    /// prompt pass ([`crate::pipeline::generate::score`]).
    pub fn score(&self, ids: &[u32]) -> Result<Vec<u32>, Error> {
        crate::pipeline::generate::score(self, ids)
    }

    /// Refuses `call`, an encoder's, on a generative model with
    /// [`Code::Argument`] naming the call the model takes.
    fn encoder(&self, call: &str) -> Result<(), Error> {
        if is_generative(&self.config) {
            return Err(Error::argument(format!(
                "{} is a generative model; it takes generate, not {call}",
                self.config.model_type
            )));
        }
        Ok(())
    }

    /// Embeds `texts`: the pipeline of [`crate::pipeline::embed`].
    pub fn embed(&self, texts: &[&str], options: &EmbedOptions) -> Result<EmbedResult, Error> {
        self.encoder("embed")?;
        crate::pipeline::embed::embed(self, texts, options)
    }

    /// [`Model::embed`] with every stage timed into `timers`
    /// ([`crate::pipeline::timers`]): a measurement, slower than the plain
    /// call because every dispatch gets its own command buffer.
    pub fn embed_timed(
        &self,
        texts: &[&str],
        options: &EmbedOptions,
        timers: &mut Timers,
    ) -> Result<EmbedResult, Error> {
        self.encoder("embed")?;
        crate::pipeline::embed::embed_timed(self, texts, options, timers)
    }

    /// Labels every token of `texts`: the pipeline of
    /// [`crate::pipeline::label_tokens`].
    pub fn label_tokens(&self, texts: &[&str], options: &LabelOptions) -> Result<LabelTokensResult, Error> {
        self.encoder("label_tokens")?;
        crate::pipeline::label_tokens::label_tokens(self, texts, options)
    }

    /// [`Model::label_tokens`] with every stage timed into `timers`, as
    /// [`Model::embed_timed`] times the embedding call (plan step 44).
    pub fn label_tokens_timed(
        &self,
        texts: &[&str],
        options: &LabelOptions,
        timers: &mut Timers,
    ) -> Result<LabelTokensResult, Error> {
        self.encoder("label_tokens")?;
        crate::pipeline::label_tokens::label_tokens_timed(self, texts, options, timers)
    }

    /// [`Model::label_pairs`] with every stage timed into `timers`, as
    /// [`Model::embed_timed`] times the embedding call (plan step 44).
    pub fn label_pairs_timed(
        &self,
        pairs: &[(&str, &str)],
        options: &LabelOptions,
        timers: &mut Timers,
    ) -> Result<LabelPairsResult, Error> {
        self.encoder("label_pairs")?;
        crate::pipeline::label_pairs::label_pairs_timed(self, pairs, options, timers)
    }

    /// Labels every pair of `pairs`: the pipeline of
    /// [`crate::pipeline::label_pairs`].
    pub fn label_pairs(&self, pairs: &[(&str, &str)], options: &LabelOptions) -> Result<LabelPairsResult, Error> {
        self.encoder("label_pairs")?;
        crate::pipeline::label_pairs::label_pairs(self, pairs, options)
    }

    /// The hidden state of one sequence of token ids after the embedding
    /// (entry 0) and after each layer (entry `n`), each `ids.len() × width`
    /// row-major: the bring-up through the levels.
    pub fn hidden_states(&self, ids: &[u32]) -> Result<Vec<Vec<f32>>, Error> {
        self.encoder("hidden_states")?;
        crate::pipeline::embed::hidden_states(self, ids)
    }
}

/// The rows of the position table of `config`, or the longest position a
/// model whose positions are rotations was trained for, and the family's
/// position offset: the length a load estimates its budget at and, on the
/// llama.cpp path, sizes its context by (`LlamaLoad::prepare`).
pub fn positions_of(config: &ModelConfig) -> Result<(usize, u32), Error> {
    Ok(match &config.architecture {
        Architecture::Bert(encoder) => (encoder.max_position_embeddings, 0),
        // XLM-RoBERTa numbers the positions of the non-padding tokens
        // from padding_idx + 1 on (transformers,
        // create_position_ids_from_input_ids); a packed batch has no
        // padding, so the offset is all that remains of that rule.
        Architecture::XlmRoberta(encoder) => (encoder.max_position_embeddings, encoder.pad_token_id + 1),
        // GTE's and Qwen3's positions are rotations inside the attention,
        // counted from 0 in every sequence (`encoder_gte`, and llama.cpp's
        // graph for Qwen3); no table, no offset.
        Architecture::Gte(gte) => (gte.encoder.max_position_embeddings, 0),
        Architecture::Qwen3(qwen) => (qwen.decoder.max_position_embeddings, 0),
        // The generative models' positions are rotations too: their MLX
        // path is layer plan step 21's, Ministral's llama.cpp path L22's.
        Architecture::Mistral3(mistral) => (mistral.decoder.max_position_embeddings, 0),
        Architecture::Qwen3_5(qwen) => (qwen.decoder.max_position_embeddings, 0),
        // A caller's GGUF: the context length its header states.
        Architecture::Gguf(header) => (header.decoder.max_position_embeddings, 0),
    })
}

/// The positions a generative load is sized for: [`GENERATE_CONTEXT`], or
/// fewer where the model was trained for fewer (`positions`).
#[must_use]
pub fn generate_context(positions: usize) -> usize {
    GENERATE_CONTEXT.min(positions).max(1)
}

/// The route of a load of the model directory `dir`, whose parsed
/// `config.json` is `config`, under `options` on chip class `class`, read
/// from `table` (module header, `# The backend`; `crate::route`, `# The
/// choice`). [`Model::load`] asks it with the embedded table and the
/// device's class; a test hands in a table and a class of its own.
pub fn route_load(
    table: &Table,
    class: ChipClass,
    dir: &Path,
    config: &ModelConfig,
    options: &LoadOptions,
) -> Result<Route, Error> {
    let key = crate::route::config_key(dir)?;
    table.choose(class, config, &key, options)
}

/// The route a load of `dir` under `options` takes on this device: the
/// device's chip class, the embedded table and the directory's
/// `config.json`, the answer [`Model::load`] acts on, without loading.
pub fn route_of(dir: &Path, options: &LoadOptions) -> Result<Route, Error> {
    let class = crate::device::chip_class()?;
    if crate::route::is_caller_gguf(dir) {
        return crate::route::caller_gguf(options).map_err(|error| error.in_file(dir));
    }
    let config = ModelConfig::read(dir)?;
    route_load(crate::route::embedded()?, class, dir, &config, options).map_err(|error| error.in_file(dir))
}

/// The words a failure of the routed load carries in front of its reason:
/// the backend, why it was taken and on which chip class (module header,
/// `# The backend`). The code and the file stay the failure's own.
#[must_use]
pub fn routed_failure(error: &Error, route: &Route, class: ChipClass) -> Error {
    let why = match (route.reason, route.member.as_deref()) {
        (Reason::Override, _) => "named by the load option backend".to_string(),
        (Reason::Member, Some(member)) => format!("the routing entry of {member} for chip class {}", class.name()),
        (Reason::Member, None) => format!("a routing entry for chip class {}", class.name()),
        (Reason::Family, _) => format!("the family rule of chip class {}", class.name()),
        (Reason::File, _) => "the one backend that reads a GGUF file a caller brings".to_string(),
    };
    let reason = format!(
        "the load over the backend {} ({why}, route {}) failed, and no other backend is tried: {}",
        route.backend.name(),
        route.reason.name(),
        error.reason()
    );
    let failure = Error::new(error.code(), reason);
    match error.file() {
        Some(file) => failure.in_file(file),
        None => failure,
    }
}

/// What a load over one backend reads besides the weights and the device.
struct Parts<'a> {
    dir: &'a Path,
    config: &'a ModelConfig,
    position_offset: u32,
    positions: usize,
    options: &'a LoadOptions,
    modules: Option<&'a SentenceModules>,
    /// The weights the route runs.
    weights_name: &'static str,
}

/// What a load over one backend gives the model.
struct Loaded {
    path: ModelPath,
    weights: Weights,
    libraries: Libraries,
    /// The kernels with tunables the forward dispatches; none off the own
    /// path.
    kernels: Vec<Kernel>,
    cache_state: CacheState,
    cache_build_seconds: Option<f64>,
}

/// The load over `backend`, the route's (module header, `# The backend`):
/// on the MLX path the shader library located and checked before any MLX
/// operation, the budget check with the backend's terms before any GPU
/// buffer exists, then the path itself.
fn load_over(
    backend: Backend,
    parts: &Parts<'_>,
    weights: Weights,
    device: &Device,
    variants: VariantSet,
) -> Result<Loaded, Error> {
    let Parts { dir, config, position_offset, positions, options, modules, .. } = *parts;
    if backend == Backend::Mlx {
        crate::mlx::set_shader_library(options.shader_library.as_deref())?;
    }
    if is_generative(config) {
        if backend == Backend::LlamaCpp {
            return load_llama_generate(parts, weights, device, variants);
        }
        return load_mlx_generate(backend, parts, weights, device, variants);
    }

    // The budget check, before any GPU buffer exists, with the terms of
    // the backend the load takes; on the MLX path the same estimate gives
    // MLX's two limits (module header, `# The backend`).
    let mut budget = Budget::of_machine()?;
    if let Some(limit) = options.memory_limit {
        budget = budget.cap(limit);
    }
    let mut llama = None;
    let (need, mlx_limits) = match backend {
        Backend::Own => (Need::estimate(config, weights.file_bytes(), positions)?, None),
        Backend::Mlx => {
            let (need, limits) = Need::estimate_mlx(config, positions, cache_rule()?, budget.available())?;
            (need, Some(limits))
        }
        Backend::LlamaCpp => {
            let prepared = LlamaLoad::prepare(dir, config, positions, options)?;
            let need = prepared.need;
            llama = Some(prepared);
            (need, None)
        }
    };
    budget.admit(&need)?;

    let mut weights = weights;
    let libraries = Libraries::compile(device, variants)?;
    let (mut cache_state, mut cache_build_seconds) = (CacheState::Unused, None);
    let mut kernels = Vec::new();
    let path = match backend {
        Backend::Own => {
            let (path, dispatched) =
                load_own_path(config, position_offset, &mut weights, device, options, &libraries, modules)
                    .map_err(|error| error.in_file(dir))?;
            kernels = dispatched;
            path
        }
        // The files stay mapped and unwrapped: the MLX path copies every
        // parameter (module header, `# The backend`).
        Backend::Mlx => {
            let limits = mlx_limits.ok_or_else(|| Error::internal("the MLX estimate gave no limits"))?;
            load_mlx_path(config, position_offset, &weights, options, limits).map_err(|error| error.in_file(dir))?
        }
        Backend::LlamaCpp => {
            let prepared = llama.take().ok_or_else(|| Error::internal("the llama.cpp load was not prepared"))?;
            let (path, state, seconds) = prepared.load(config, modules, &budget)?;
            cache_state = state;
            cache_build_seconds = seconds;
            path
        }
    };
    Ok(Loaded { path, weights, libraries, kernels, cache_state, cache_build_seconds })
}

/// The kernel variants of a load over `route` (`crate::gpu::variants`,
/// `# Selection`): on the own path the entry's `apple9_kernels` or the
/// caller's `kernel_variants`, held to the device's GPU family; off it the
/// M2 defaults, which the libraries compile and nothing dispatches, and a
/// caller's `kernel_variants` is refused.
fn select_variants(route: &Route, chip_class: ChipClass, options: &LoadOptions) -> Result<VariantSet, Error> {
    if route.backend != Backend::Own {
        return match &options.kernel_variants {
            Some(text) => Err(Error::argument(format!(
                "kernel_variants {text:?} applies to the own backend, and this load runs {}",
                route.backend.name()
            ))),
            None => Ok(VariantSet::M2),
        };
    }
    variants::select(
        chip_class,
        crate::device::gpu_family()?,
        &route.apple9_kernels,
        options.kernel_variants.as_deref(),
    )
}

/// The configuration of the cached file of the llama.cpp embedder: f16,
/// the cast of the published weights (`crate::gguf::qwen3`).
const LLAMA_WEIGHTS: &str = "f16";

/// A load over the llama.cpp path between its estimate and its context
/// (module header, `# The llama.cpp path and the cache`).
/// The own Metal path of `config`: the mapped files wrapped as GPU buffers,
/// the typed path of the architecture bound to them, and every pipeline it
/// runs made (module header, `# The backend`).
fn load_own_path(
    config: &ModelConfig,
    position_offset: u32,
    weights: &mut Weights,
    device: &Device,
    options: &LoadOptions,
    libraries: &Libraries,
    modules: Option<&SentenceModules>,
) -> Result<(ModelPath, Vec<Kernel>), Error> {
    weights.wrap(device)?;
    let path = match &config.architecture {
        Architecture::Gte(gte) => ModelPath::EncoderGte(EncoderGte::new(gte, weights, device, options.path)?),
        Architecture::Bert(encoder) | Architecture::XlmRoberta(encoder) => {
            let prefix = EncoderBert::prefix(weights)?;
            ModelPath::EncoderBert(EncoderBert::new(
                encoder,
                position_offset,
                prefix,
                &config.head,
                weights,
                device,
                options.path,
            )?)
        }
        // The router admits no qwen3 to the own path (`Backend::serves`),
        // and a caller's GGUF never reaches the router.
        Architecture::Qwen3(_) | Architecture::Gguf(_) => {
            return Err(Backend::Own.serves(config).err().unwrap_or_else(|| Error::internal("served and refused")));
        }
        Architecture::Mistral3(_) | Architecture::Qwen3_5(_) => {
            unreachable!("load_over sends a generative model to load_mlx_generate")
        }
    };
    // Every pipeline is made once here, so that a routine the GPU
    // cannot run fails the load and not the first call.
    // The kernels they dispatch are what the load reports its variants
    // over.
    let kernels = path.pipelines(libraries, modules.map(SentenceModules::pooling))?.kernels();
    Ok((path, kernels))
}

struct LlamaLoad {
    /// The converter over the model directory, which the cache builds from.
    converter: Qwen3Gguf,
    /// The model's name, the first part of the cached file's name.
    name: String,
    /// The published weight files in index order.
    sources: Vec<PathBuf>,
    /// The cache over the caller's directory.
    cache: Cache,
    /// What the context is made with.
    settings: ContextSettings,
    /// The path's estimate before the context exists.
    need: Need,
}

impl LlamaLoad {
    /// Reads what the load needs and estimates it, before any file is
    /// hashed, built or loaded.
    fn prepare(dir: &Path, config: &ModelConfig, positions: usize, options: &LoadOptions) -> Result<LlamaLoad, Error> {
        let cache_dir = options.cache_dir.as_deref().ok_or_else(|| {
            Error::argument(
                "the llama.cpp path loads a GGUF file it builds into the cache directory, and no cache directory is named (asirl_load_options.cache_dir)",
            )
        })?;
        let name = cache_name(dir)?;
        let converter = Qwen3Gguf::open(dir)?;
        let sources: Vec<PathBuf> = converter.weights().files().map(Path::to_path_buf).collect();
        let settings = ContextSettings::for_length(positions, llama_ubatch()?)?;
        let request = Request { model_name: &name, weights: LLAMA_WEIGHTS, source_files: &sources };
        let gguf_bytes = Cache::expected_len(&request, &converter)?;
        let need = Need::estimate_llama(config, gguf_bytes, positions, u64::from(settings.ubatch))?;
        // The estimate's key-value cache and compute bound are sized for
        // the context the load makes: its rows are `n_ctx` (issue
        // 261122-1607). Both follow from `positions` by the same `R`; a
        // change to one that missed the other is refused here.
        if need.batch_tokens != settings.rows as usize {
            return Err(Error::internal(format!(
                "the llama.cpp estimate is sized for {} context cells and the load makes a context of n_ctx {}",
                need.batch_tokens, settings.rows
            )));
        }
        Ok(LlamaLoad { converter, name, sources, cache: Cache::new(cache_dir), settings, need })
    }

    /// Opens or builds the cached file under the build term, loads it into
    /// the context and holds the reported buffers to the budget.
    fn load(
        self,
        config: &ModelConfig,
        modules: Option<&SentenceModules>,
        budget: &Budget,
    ) -> Result<(ModelPath, CacheState, Option<f64>), Error> {
        let Architecture::Qwen3(qwen) = &config.architecture else {
            return Err(Error::internal("the llama.cpp load reached a model other than qwen3"));
        };
        let modules = modules.ok_or_else(|| Error::internal("the llama.cpp path serves embedders alone"))?;
        if modules.pooling != Pooling::Last {
            return Err(Error::unsupported(
                "a Qwen3 embedder whose Pooling module is not last-token pooling; the llama.cpp context pools the last token",
            ));
        }
        let build = Need::estimate_build(config)?;
        let request = Request { model_name: &self.name, weights: LLAMA_WEIGHTS, source_files: &self.sources };
        let admit_build = || {
            budget.admit(&build).map_err(|error| {
                Error::new(
                    error.code(),
                    format!("the build of the cached GGUF file does not fit the budget: {}", error.reason()),
                )
            })
        };
        let cached = self.cache.open_or_build_within(&request, &self.converter, &admit_build)?;
        drop(self.converter);
        let shape = decoder_shape(&qwen.decoder, crate::gpu::routines::linear::WeightDtype::F16)?;
        let embedder = EmbedderLlama::load(&cached.path, shape, self.settings, Pooling::Last, modules.normalise)?;
        admit_reported(budget, &self.need, embedder.buffers())?;
        Ok((ModelPath::EmbedderLlama(embedder), cached.state, cached.build_seconds))
    }
}

/// The physical batch of a llama.cpp embedder's context:
/// `ASIRL_LLAMACPP_UBATCH`'s where set, else the measured [`UBATCH`] (module
/// header, `# The llama.cpp path and the cache`).
fn llama_ubatch() -> Result<Ubatch, Error> {
    match std::env::var(Ubatch::VARIABLE) {
        Ok(word) => Ubatch::parse(&word),
        Err(std::env::VarError::NotPresent) => Ok(UBATCH),
        Err(std::env::VarError::NotUnicode(_)) => Err(Error::argument(format!("{} is not UTF-8", Ubatch::VARIABLE))),
    }
}

/// The third check of a load over llama.cpp (module header, `# The
/// llama.cpp path and the cache`): `need` with the buffers the library
/// reported once the context exists in place of the estimated ones.
fn admit_reported(budget: &Budget, need: &Need, reported: crate::llama::BufferSizes) -> Result<(), Error> {
    budget.admit(&need.with_reported_buffers(reported.kv, reported.compute, reported.output)).map_err(|error| {
        Error::new(error.code(), format!("with the buffers llama.cpp reported for the context: {}", error.reason()))
    })
}

/// A decoder's dimensions in the form the model reports them: no token
/// types and no position offset, the weights of type `dtype`.
fn decoder_shape(
    decoder: &crate::config::DecoderConfig,
    dtype: crate::gpu::routines::linear::WeightDtype,
) -> Result<BertShape, Error> {
    let dimension = |name: &str, value: usize| -> Result<u32, Error> {
        u32::try_from(value)
            .ok()
            .filter(|&value| value > 0)
            .ok_or_else(|| Error::format(format!("{name} is {value}, which the model path cannot take")))
    };
    Ok(BertShape {
        width: dimension("hidden_size", decoder.hidden_size)?,
        heads: dimension("num_attention_heads", decoder.num_attention_heads)?,
        head_dim: dimension("head_dim", decoder.head_dim)?,
        intermediate: dimension("intermediate_size", decoder.intermediate_size)?,
        layers: dimension("num_hidden_layers", decoder.num_hidden_layers)?,
        vocab: dimension("vocab_size", decoder.vocab_size)?,
        positions: dimension("max_position_embeddings", decoder.max_position_embeddings)?,
        types: 0,
        position_offset: 0,
        eps: decoder.rms_norm_eps as f32,
        activation: encoder_bert::activation_of(decoder.hidden_act),
        dtype,
    })
}

/// The model's name in a cached file's name: the model directory's own
/// name.
fn cache_name(dir: &Path) -> Result<String, Error> {
    dir.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty())
        .ok_or_else(|| Error::argument("the model directory has no name to key the cached file by").in_file(dir))
}

/// The quantised MLX file of a generative model in the cache, opened or
/// built (module header, `# The quantised MLX file`).
#[derive(Debug)]
pub struct MlxCached {
    /// The cached file, open, with how the cache was used.
    pub cached: crate::cache::Cached,
    /// What the build measured, where this call built the file.
    pub build: Option<BuildReport>,
    /// The build term the budget admitted the build under.
    pub build_need: Need,
}

/// Opens the quantised MLX file of the model in `dir` in the configuration
/// `weights_name` from the cache `options.cache_dir` names, building it on a
/// miss (module header, `# The quantised MLX file`). The budget's build
/// term is checked on a miss before the build starts, under
/// `options.memory_limit` where set; the shader library is set from
/// `options.shader_library` before MLX is reached.
pub fn mlx_cached_file(dir: &Path, weights_name: &str, options: &LoadOptions) -> Result<MlxCached, Error> {
    let config = ModelConfig::read(dir)?;
    let weights = Weights::open(dir)?;
    let recipe = Recipe::for_model(&config, weights_name, &weights).map_err(|error| error.in_file(dir))?;
    let vocab = match &config.architecture {
        Architecture::Qwen3_5(qwen) => qwen.decoder.vocab_size,
        Architecture::Mistral3(mistral) => mistral.decoder.vocab_size,
        _ => return Err(Error::internal("a recipe for a family without one")),
    };
    let cache_dir = options.cache_dir.as_deref().ok_or_else(|| {
        Error::argument(format!(
            "the MLX path loads the weights {weights_name} from a file it builds into the cache directory, and no cache directory is named (asirl_load_options.cache_dir)"
        ))
    })?;
    crate::mlx::set_shader_library(options.shader_library.as_deref())?;
    let name = cache_name(dir)?;
    let sources: Vec<PathBuf> = weights.files().map(Path::to_path_buf).collect();
    let mut budget = Budget::of_machine()?;
    if let Some(limit) = options.memory_limit {
        budget = budget.cap(limit);
    }
    let build_need = Need::estimate_mlx_build(&recipe.build_terms(crate::gpu::page_size() as u64, vocab as u64));
    let admit_build = || {
        budget.admit(&build_need).map_err(|error| {
            Error::new(
                error.code(),
                format!("the build of the cached MLX file does not fit the budget: {}", error.reason()),
            )
        })
    };
    let format = MlxQuantisedFile::new(&weights, recipe);
    let request = Request { model_name: &name, weights: weights_name, source_files: &sources };
    let cached = Cache::new(cache_dir).open_or_build_within(&request, &format, &admit_build)?;
    let build = if cached.state == CacheState::Built { format.report() } else { None };
    Ok(MlxCached { cached, build, build_need })
}

/// The cache rule of a load over the MLX path: `ASIRL_MLX_CACHE_MULTIPLE`'s
/// where set, else [`CacheRule::RULE`] (module header, `# The backend`).
fn cache_rule() -> Result<CacheRule, Error> {
    match std::env::var(CacheRule::VARIABLE) {
        Ok(word) if !word.is_empty() => CacheRule::parse(&word),
        _ => Ok(CacheRule::RULE),
    }
}

/// The MLX path of `config`, a model of the BERT family that
/// `Backend::serves` admitted, with the head it carries bound on top (layer
/// plan step 9); the own path's options are refused naming
/// the path. The mask form is `ASIRL_MLX_MASK_FORM`'s where set, the limits
/// those of the estimate the budget check admitted (module header, `# The
/// backend`).
fn load_mlx_path(
    config: &ModelConfig,
    position_offset: u32,
    weights: &Weights,
    options: &LoadOptions,
    limits: MlxLimits,
) -> Result<ModelPath, Error> {
    let (Architecture::Bert(encoder) | Architecture::XlmRoberta(encoder)) = &config.architecture else {
        return Err(Backend::Mlx.serves(config).err().unwrap_or_else(|| Error::internal("served and refused")));
    };
    if options.path.is_some() {
        return Err(Error::argument(
            "the MLX path runs fp16 with every parameter copied and the fused projection; the path options (ASIRL_PATH) do not apply to it",
        ));
    }
    let mask_form = match std::env::var(MaskForm::VARIABLE) {
        Ok(word) if !word.is_empty() => MaskForm::parse(&word)?,
        _ => MaskForm::DEFAULT,
    };
    let prefix = EncoderBert::prefix(weights)?;
    let dtype = weights.tensor(&format!("{prefix}{}", EncoderBertMlx::WORD_TABLE))?.weight_dtype();
    let shape = BertShape::of(encoder, position_offset, dtype)?;
    Ok(ModelPath::EncoderBertMlx(EncoderBertMlx::new(shape, prefix, &config.head, weights, mask_form, limits)?))
}

/// The llama.cpp path of Ministral 3 (layer plan step 22; module header,
/// `# The quantised GGUF`): the budget checked with the generative terms
/// and the cached file's length before the cache is touched, the cached
/// quantised GGUF opened or built under the quantising build term, the
/// decoder's context made, and the buffers the library reported held to the
/// budget.
fn load_llama_generate(
    parts: &Parts<'_>,
    weights: Weights,
    device: &Device,
    variants: VariantSet,
) -> Result<Loaded, Error> {
    let Parts { dir, config, positions, options, weights_name, .. } = *parts;
    let Architecture::Mistral3(mistral) = &config.architecture else {
        return Err(Backend::LlamaCpp.serves(config).err().unwrap_or_else(|| {
            Error::internal("a generative model other than mistral3 reached the load over llamacpp")
        }));
    };
    if options.path.is_some() {
        return Err(Error::argument(
            "the llama.cpp decoder runs the cached quantised GGUF; the path options (ASIRL_PATH) do not apply to it",
        ));
    }
    let cache_dir = options.cache_dir.as_deref().ok_or_else(|| {
        Error::argument(format!(
            "the llama.cpp path loads the weights {weights_name} from a GGUF file it builds into the cache directory, and no cache directory is named (asirl_load_options.cache_dir)"
        ))
    })?;
    let file_type = FileType::parse(weights_name)?;
    let context = generate_context(positions);
    let converter = Mistral3Gguf::open(dir, file_type).map_err(|error| error.in_file(dir))?;
    let name = cache_name(dir)?;
    let sources: Vec<PathBuf> = converter.weights().files().map(Path::to_path_buf).collect();
    let request = Request { model_name: &name, weights: weights_name, source_files: &sources };
    let gguf_bytes = Cache::expected_len(&request, &converter)?;
    let mut budget = Budget::of_machine()?;
    if let Some(limit) = options.memory_limit {
        budget = budget.cap(limit);
    }
    let need = Need::estimate_llama_generate(config, gguf_bytes, context, u64::from(LLAMA_BATCH))?;
    budget.admit(&need)?;

    let libraries = Libraries::compile(device, variants)?;
    let build = Need::estimate_quantise_build(config, crate::gguf::quantise::buffer_bytes())?;
    let admit_build = || {
        budget.admit(&build).map_err(|error| {
            Error::new(
                error.code(),
                format!("the build of the cached quantised GGUF file does not fit the budget: {}", error.reason()),
            )
        })
    };
    let cached = Cache::new(cache_dir).open_or_build_within(&request, &converter, &admit_build)?;
    drop(converter);
    let shape = decoder_shape(&mistral.decoder, crate::gpu::routines::linear::WeightDtype::F16)?;
    let decoder = DecoderLlama::load(&cached.path, shape, context)?;
    admit_reported(&budget, &need, decoder.buffers())?;
    Ok(Loaded {
        path: ModelPath::DecoderLlama(Box::new(decoder)),
        weights,
        libraries,
        kernels: Vec::new(),
        cache_state: cached.state,
        cache_build_seconds: cached.build_seconds,
    })
}

/// The llama.cpp path of a GGUF file a caller brings (module header, `# A
/// GGUF file a caller brings`): the budget checked with the llama.cpp terms
/// over the header's dimensions and the file's length before libllama sees
/// the file, the file loaded as it is over the embedder or the decoder, and
/// the buffers the library reported held to the budget. Nothing is built.
fn load_caller_gguf_path(
    path: &Path,
    config: &ModelConfig,
    modules: Option<&SentenceModules>,
    options: &LoadOptions,
    device: &Device,
    variants: VariantSet,
) -> Result<(ModelPath, Libraries), Error> {
    let Architecture::Gguf(header) = &config.architecture else {
        return Err(Error::internal("the load of a caller's GGUF reached another configuration"));
    };
    if options.path.is_some() {
        return Err(Error::argument(
            "a GGUF file a caller brings runs over llama.cpp; the path options (ASIRL_PATH) do not apply to it",
        ));
    }
    let file_bytes = std::fs::metadata(path).map_err(|error| Error::io(error.to_string()).in_file(path))?.len();
    let shape = decoder_shape(&header.decoder, crate::gpu::routines::linear::WeightDtype::F16)
        .map_err(|error| error.in_file(path))?;
    let positions = header.decoder.max_position_embeddings.max(1);
    let mut budget = Budget::of_machine()?;
    if let Some(limit) = options.memory_limit {
        budget = budget.cap(limit);
    }
    match (header.pooling, modules) {
        (None, _) => {
            let context = generate_context(positions);
            let need = Need::estimate_llama_generate(config, file_bytes, context, u64::from(LLAMA_BATCH))?;
            budget.admit(&need)?;
            let libraries = Libraries::compile(device, variants)?;
            let decoder = DecoderLlama::load(path, shape, context)?;
            admit_reported(&budget, &need, decoder.buffers())?;
            Ok((ModelPath::DecoderLlama(Box::new(decoder)), libraries))
        }
        (Some(pooling), Some(modules)) => {
            let settings = ContextSettings::for_length(positions, llama_ubatch()?)?;
            let need = Need::estimate_llama(config, file_bytes, positions, u64::from(settings.ubatch))?;
            budget.admit(&need)?;
            let libraries = Libraries::compile(device, variants)?;
            let embedder = EmbedderLlama::load(path, shape, settings, pooling, modules.normalise)?;
            admit_reported(&budget, &need, embedder.buffers())?;
            Ok((ModelPath::EmbedderLlama(embedder), libraries))
        }
        (Some(_), None) => Err(Error::internal("a caller's GGUF embedder without its pooling")),
    }
}

/// What binds a family's stack over the cached file's tensors, on the
/// decoder's stream.
type Bind<'a> = Box<dyn FnOnce(&TensorFile, &crate::mlx::Stream) -> Result<Bound, Error> + 'a>;

/// The MLX path of a generative model (layer plan step 21; module header,
/// `# The quantised MLX file`): the budget checked with the generative
/// terms at [`generate_context`] positions and the cached file's length the
/// recipe gives, before the cache is touched; then the cached file opened
/// or built ([`mlx_cached_file`], whose build term is checked on a miss),
/// its tensors copied into MLX arrays one at a time, and the family's stack
/// bound over them (`crate::mlx::decoder`).
fn load_mlx_generate(
    backend: Backend,
    parts: &Parts<'_>,
    weights: Weights,
    device: &Device,
    variants: VariantSet,
) -> Result<Loaded, Error> {
    let Parts { dir, config, positions, options, weights_name, .. } = *parts;
    if backend != Backend::Mlx {
        return Err(backend.serves(config).err().unwrap_or_else(|| {
            Error::internal(format!("a generative model reached the load over {}", backend.name()))
        }));
    }
    if options.path.is_some() {
        return Err(Error::argument(
            "the MLX decoders run the cached quantised file; the path options (ASIRL_PATH) do not apply to them",
        ));
    }
    let context = generate_context(positions);
    let (file_bytes, largest) = {
        let recipe = Recipe::for_model(config, weights_name, &weights).map_err(|error| error.in_file(dir))?;
        let largest = recipe
            .outputs()
            .iter()
            .map(|spec| (spec.shape.iter().product::<usize>() * spec.dtype.element_size()) as u64)
            .max()
            .unwrap_or(0);
        let name = cache_name(dir)?;
        let sources: Vec<PathBuf> = weights.files().map(Path::to_path_buf).collect();
        let format = MlxQuantisedFile::new(&weights, recipe);
        let request = Request { model_name: &name, weights: weights_name, source_files: &sources };
        (Cache::expected_len(&request, &format)?, largest)
    };
    let mut budget = Budget::of_machine()?;
    if let Some(limit) = options.memory_limit {
        budget = budget.cap(limit);
    }
    let (need, limits) =
        Need::estimate_mlx_generate(config, file_bytes, largest, context, cache_rule()?, budget.available())?;
    budget.admit(&need)?;

    let libraries = Libraries::compile(device, variants)?;
    let cached = mlx_cached_file(dir, weights_name, options)?;
    let path = &cached.cached.path;
    let file = TensorFile::open(path)?;
    let dtype = crate::gpu::routines::linear::WeightDtype::Bf16;
    let activations = Activations::from_env();
    let (shape, bind): (BertShape, Bind<'_>) = match &config.architecture {
        Architecture::Qwen3_5(qwen) => (
            decoder_shape(&qwen.decoder, dtype)?,
            Box::new(move |file, s| Ok(Bound::Qwen35(DecoderQwen35::load(qwen, file, activations, s)?))),
        ),
        Architecture::Mistral3(mistral) => (
            decoder_shape(&mistral.decoder, dtype)?,
            Box::new(|file, s| Ok(Bound::Mistral(DecoderMistral::load(mistral, file, s)?))),
        ),
        _ => return Err(Error::internal("a generative load of an encoder")),
    };
    let decoder = DecoderMlx::new(&file, shape, context, limits, bind).map_err(|error| error.in_file(path))?;
    drop(file);
    Ok(Loaded {
        path: ModelPath::DecoderMlx(Box::new(decoder)),
        weights,
        libraries,
        kernels: Vec::new(),
        cache_state: cached.cached.state,
        cache_build_seconds: cached.cached.build_seconds,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(dir: &Path, name: &str, text: &str) {
        let path = dir.join(name);
        std::fs::create_dir_all(path.parent().expect("a parent")).expect("the directory is made");
        std::fs::write(path, text).expect("the file is written");
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("asirl-model-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("the scratch directory is made");
        dir
    }

    /// Qwen3-Embedding-0.6B's `config.json` in the fields the estimate and
    /// the context read (`models/Qwen3-Embedding-0.6B/config.json`).
    const QWEN3: &str = r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 1024,
        "num_hidden_layers": 28, "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
        "intermediate_size": 3072, "vocab_size": 151669, "max_position_embeddings": 32768,
        "rms_norm_eps": 1e-06, "rope_theta": 1000000, "rope_scaling": null, "hidden_act": "silu",
        "attention_bias": false, "tie_word_embeddings": true, "use_sliding_window": false}"#;

    #[test]
    fn the_llama_estimate_is_sized_for_the_context_the_load_makes() {
        // Issue 261122-1607: the estimate's cells are the context's n_ctx,
        // and its physical batch the context's n_ubatch, for the length the
        // load takes and for lengths on either side of the token bound.
        let config = ModelConfig::from_value(&Value::parse(QWEN3.as_bytes()).expect("json")).expect("qwen3");
        let (positions, offset) = positions_of(&config).expect("qwen3 has a length");
        assert_eq!((positions, offset), (32_768, 0), "the model's own length, with no smaller token limit");
        for length in [1, 512, 8191, 8192, 8193, positions, 40_000] {
            for ubatch in [UBATCH, Ubatch::Rows, Ubatch::Fixed(512)] {
                let settings = ContextSettings::for_length(length, ubatch).expect("settings");
                let need = Need::estimate_llama(&config, 0, length, u64::from(settings.ubatch)).expect("an estimate");
                assert_eq!(need.batch_tokens, settings.rows as usize, "n_ctx at {length} tokens");
                assert_eq!(need.max_length, length);
                let reference = Need::estimate_llama(&config, 0, length, u64::from(ubatch.rows(settings.rows)))
                    .expect("an estimate");
                assert_eq!(need, reference, "n_ubatch at {length} tokens");
            }
        }
        let settings = ContextSettings::for_length(positions, UBATCH).expect("settings");
        assert_eq!((settings.rows, settings.ubatch), (32_768, 2048), "the context of the load of record");
    }

    #[test]
    fn the_sentence_modules_are_read_from_the_three_files() {
        let dir = scratch("modules");
        write(
            &dir,
            "modules.json",
            r#"[{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"}, {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"}, {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"}]"#,
        );
        write(
            &dir,
            "1_Pooling/config.json",
            r#"{"word_embedding_dimension": 384, "pooling_mode_cls_token": false, "pooling_mode_mean_tokens": true, "pooling_mode_max_tokens": false, "pooling_mode_mean_sqrt_len_tokens": false}"#,
        );
        write(&dir, "sentence_bert_config.json", r#"{"max_seq_length": 256, "do_lower_case": false}"#);
        let modules = SentenceModules::read(&dir).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(modules, SentenceModules { pooling: Pooling::Mean, normalise: true, max_seq_length: Some(256) });

        write(
            &dir,
            "1_Pooling/config.json",
            r#"{"pooling_mode_cls_token": true, "pooling_mode_mean_tokens": false, "pooling_mode_max_tokens": false}"#,
        );
        std::fs::remove_file(dir.join("sentence_bert_config.json")).expect("removed");
        let modules = SentenceModules::read(&dir).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(modules, SentenceModules { pooling: Pooling::First, normalise: true, max_seq_length: None });

        write(&dir, "1_Pooling/config.json", r#"{"pooling_mode_max_tokens": true}"#);
        let error = SentenceModules::read(&dir).unwrap_err();
        assert_eq!(error.code(), crate::error::Code::Unsupported);
        assert!(error.to_string().contains("1_Pooling"), "{error}");

        write(
            &dir,
            "modules.json",
            r#"[{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"}]"#,
        );
        let error = SentenceModules::read(&dir).unwrap_err();
        assert_eq!(error.code(), crate::error::Code::Missing);
        std::fs::remove_dir_all(&dir).expect("the scratch directory is removed");
    }

    #[test]
    fn a_backend_is_named_by_one_of_three_words_and_no_variable_names_one() {
        assert_eq!(Backend::parse("mlx").unwrap(), Backend::Mlx);
        assert_eq!(Backend::parse("own").unwrap(), Backend::Own);
        assert_eq!(Backend::parse("llamacpp").unwrap(), Backend::LlamaCpp);
        let error = Backend::parse("metal").unwrap_err();
        assert_eq!(error.code(), crate::error::Code::Argument);
        assert!(error.to_string().contains("\"metal\" is none of own, mlx and llamacpp"), "{error}");
        assert_eq!(LoadOptions::default().backend, None);
        assert_eq!(LoadOptions::default().shader_library, None);
    }

    /// A BERT embedder's `config.json`, the text the fixture's member is
    /// keyed by.
    const MEMBER_CONFIG: &str = r#"{"architectures": ["BertModel"], "model_type": "bert", "hidden_size": 384,
        "num_hidden_layers": 6, "num_attention_heads": 12, "intermediate_size": 1536, "vocab_size": 30522,
        "max_position_embeddings": 512, "type_vocab_size": 2, "layer_norm_eps": 1e-12, "hidden_act": "gelu",
        "pad_token_id": 0, "position_embedding_type": "absolute"}"#;

    /// A routing table in the generator's shape whose one member names
    /// another backend on each class: the own path on the M2 class, MLX on
    /// the M3 class.
    fn two_class_fixture() -> Table {
        let key = crate::sha256::hex(MEMBER_CONFIG.as_bytes());
        let member = |backend: &str| {
            format!(
                r#"{{"{key}": {{"name": "tiny-bert", "model_type": "bert", "backend": "{backend}", "weights": "f16", "apple9_kernels": []}}}}"#
            )
        };
        let text = format!(
            r#"{{"schema": 1, "capabilities": {{}}, "pending": {{}}, "classes": {{
                "m2": {{"machine": "apple-m2-max-64gb", "members": {}, "families": {{"bert": ["own", "mlx"]}}}},
                "m3": {{"machine": "apple-m3-max-128gb", "members": {}, "families": {{"bert": ["own", "mlx"]}}}}}}}}"#,
            member("own"),
            member("mlx")
        );
        Table::parse(&text).unwrap_or_else(|error| panic!("{error}"))
    }

    #[test]
    fn a_load_on_the_m3_class_takes_the_members_m3_entry() {
        let dir = scratch("route-class");
        write(&dir, "config.json", MEMBER_CONFIG);
        let config = ModelConfig::read(&dir).unwrap_or_else(|error| panic!("{error}"));
        let table = two_class_fixture();
        let routed = LoadOptions::default();
        // The class injected as m3: the member's m3 entry, not its m2 one.
        let on_m3 = route_load(&table, ChipClass::M3, &dir, &config, &routed).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!((on_m3.backend, on_m3.reason, on_m3.weights), (Backend::Mlx, Reason::Member, "f16"));
        assert_eq!(on_m3.member.as_deref(), Some("tiny-bert"));
        let on_m2 = route_load(&table, ChipClass::M2, &dir, &config, &routed).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!((on_m2.backend, on_m2.reason), (Backend::Own, Reason::Member));
        // The override wins on either class.
        let own = LoadOptions { backend: Some(Backend::Own), ..LoadOptions::default() };
        let overridden =
            route_load(&table, ChipClass::M3, &dir, &config, &own).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!((overridden.backend, overridden.reason), (Backend::Own, Reason::Override));
        // One byte more in the file: no member, the family rule of the class.
        write(&dir, "config.json", &format!("{MEMBER_CONFIG} "));
        let family =
            route_load(&table, ChipClass::M3, &dir, &config, &routed).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!((family.backend, family.reason, family.member), (Backend::Own, Reason::Family, None));
        std::fs::remove_dir_all(&dir).expect("the scratch directory is removed");
    }

    #[test]
    fn a_routed_failure_names_the_backend_the_route_and_the_class_and_keeps_code_and_file() {
        let route = Route {
            backend: Backend::Mlx,
            weights: "f16",
            reason: Reason::Member,
            member: Some("multilingual-e5-base".to_string()),
            apple9_kernels: Vec::new(),
        };
        let cause = Error::missing("the shader library /nowhere/mlx.metallib is missing").in_file(Path::new("/m"));
        let failure = routed_failure(&cause, &route, ChipClass::M2);
        assert_eq!(failure.code(), crate::error::Code::Missing);
        assert_eq!(failure.file(), Some(Path::new("/m")));
        assert_eq!(
            failure.reason(),
            "the load over the backend mlx (the routing entry of multilingual-e5-base for chip class m2, route member) failed, and no other backend is tried: the shader library /nowhere/mlx.metallib is missing"
        );
        let overridden = Route { reason: Reason::Override, ..route.clone() };
        assert!(
            routed_failure(&Error::gpu("x"), &overridden, ChipClass::M3)
                .reason()
                .contains("named by the load option backend")
        );
        let family = Route { reason: Reason::Family, member: None, ..route };
        assert!(
            routed_failure(&Error::gpu("x"), &family, ChipClass::M3)
                .reason()
                .contains("the family rule of chip class m3")
        );
    }

    #[test]
    fn a_directory_without_a_config_fails_to_load_naming_the_file() {
        let dir = scratch("empty");
        let device = Device::open().expect("a Metal device");
        let error = Model::load(&dir, device, &LoadOptions::default()).unwrap_err();
        assert_eq!(error.code(), crate::error::Code::Io);
        assert!(error.to_string().contains("config.json"), "{error}");
        std::fs::remove_dir_all(&dir).expect("the scratch directory is removed");
    }
}

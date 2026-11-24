//! The recipe of a quantised MLX file: per architecture and weights
//! configuration, what each published tensor becomes, and the fused pairs
//! whose nvfp4 global amaxes are shared (companion plan
//! `261116-1028-plan-asirl-quantisation-cache-and-caller-gguf-v1.md`, step
//! 25; layer plan `261115-1524-…`, `### The quantisation ruling and the
//! cache`). The recipe is asirl's in every case; the routines it names are
//! the own nvfp4 kernel and `mlx_quantize` (`super::cache_build`).
//!
//! # The schemes
//!
//! | Scheme | Written as | Computed by |
//! |---|---|---|
//! | [`Scheme::Nvfp4`] | `<stem>.weight` U32 `(rows, columns/8)`, `<stem>.global_scale` F32 scalar, `<stem>.scales` U8 `(rows, columns/16)` | the own Metal kernel under `ModelOpt`'s rule |
//! | [`Scheme::Mxfp8`] | `<stem>.weight` U32 `(rows, columns/4)`, `<stem>.scales` U8 `(rows, columns/32)` | `mlx_quantize`, mode `mxfp8`, group 32 |
//! | [`Scheme::Affine`] | `<stem>.weight` U32 `(rows, columns·bits/32)`, `<stem>.scales` and `<stem>.biases` BF16 `(rows, columns/group)` | `mlx_quantize`, mode `affine` |
//! | [`Scheme::Bf16`] | the tensor in BF16, with its [`Transform`] | the build, on the host |
//! | [`Scheme::Kept`] | the tensor as published | copied |
//!
//! `<stem>` is the published name without its `.weight`. The layout of the
//! quantised tensors is `mx.quantize`'s, the layout of the harness's rung
//! directories (`bench/mlx/gen.py`), plus the global scale of an nvfp4
//! tensor; the names are the published ones. A tensor of the vision tower or
//! of a head the runtime does not run is dropped by name ([`Recipe::dropped`]).
//! A published tensor the recipe names no scheme for stops the build with
//! its name, before a byte is written.
//!
//! # The values of the harness's rung
//!
//! The file holds the values the harness's rung holds, so that the rung is
//! the file's byte oracle and the MLX model code of the layer plan's step
//! 21 is the forward `mlx_lm` runs over the rung. The rung was built by
//! `mlx_lm`'s `load`, which applies the model's `sanitize`, and by a cast of
//! every floating-point parameter but `A_log` to bfloat16
//! (`bench/mlx/gen.py`, `quantise_with_global_scales`). Read on 2026-11-24
//! against `bench/vendor/mlx/qwen3.5-9b-nvfp4mo_mxfp8/`, that makes three
//! differences from the published bytes for `qwen3_5`, each a
//! [`Transform`] or a cast here:
//!
//! - the RMS norms that `mlx_lm`'s `qwen3_5.py` names (`input_layernorm`,
//!   `post_attention_layernorm`, the final `norm`, `q_norm`, `k_norm`) hold
//!   `1 + w`, computed in float32 from the bf16 weight and rounded to the
//!   nearest bf16 ([`Transform::OffsetByOne`]): the published model scales by
//!   `1 + w` inside its norm, and `mlx_lm` folds the one into the weight;
//! - the causal convolution's weight `(channels, 1, kernel)` is stored
//!   `(channels, kernel, 1)`, MLX's channels-last layout
//!   ([`Transform::ChannelsLast`]); the bytes are the same, since the moved
//!   axis has extent one;
//! - `linear_attn.norm.weight`, published in float32, is cast to bf16 with
//!   rounding to nearest even; `A_log` stays float32.
//!
//! For `mistral3` the published text tensors are bf16 and the rung holds
//! them as published.
//!
//! # The fused pairs
//!
//! Two nvfp4 tensors of one layer that a forward reads as one input share a
//! global amax ([`Recipe::amaxes`]; analysis `261115-1928-…`, finding 2):
//! for `qwen3_5`, `mlp.gate_proj` and `mlp.up_proj` take the larger amax of
//! the two before the block scales are searched
//! ([`PairRule::SharedBeforeSearch`]), and `linear_attn.in_proj_qkv` and
//! `linear_attn.in_proj_z` are searched at their own amax and exported at
//! the larger ([`PairRule::SharedAtExport`]). A member whose partner is no
//! nvfp4 tensor of the same layer stops the build naming both.
//!
//! # The configurations
//!
//! | `model_type` | Weights | Recipe |
//! |---|---|---|
//! | `qwen3_5` | `nvfp4mo_mxfp8` | the harness's `ollama-mixed` recipe (`gen.py`, `recipe_parameters`): `embed_tokens` and `lm_head` mxfp8; the four attention projections of a `full_attention` layer mxfp8; `mlp.gate_proj`, `up_proj`, `down_proj`, `linear_attn.in_proj_qkv`, `in_proj_z` and `out_proj` nvfp4; `linear_attn.in_proj_a`, `in_proj_b`, the convolution, `dt_bias` and the norms bf16 |
//! | `mistral3` | `q8_g64`, `q4_g64` | every linear layer of the text model, the token table among them, affine at 8 or 4 bits in groups of 64; the norms bf16 |
//!
//! The affine configurations are built only for `mistral3`, the one family
//! the layer plan's step 20 routes to the MLX path in an affine scheme
//! (`q8_g64` on the M3 class); any other pair is refused naming what the
//! family offers ([`offered`]).

use std::collections::{BTreeMap, BTreeSet};

use crate::config::{Architecture, LayerType, ModelConfig};
use crate::error::Error;
use crate::gpu::routines::nvfp4::{GROUP as NVFP4_GROUP, Nvfp4Amaxes};
use crate::weights::Weights;
use crate::weights::budget::BuildTerms;
use crate::weights::safetensors::{Dtype, TensorInfo};
use crate::weights::safetensors_write::TensorSpec;

/// The group of mxfp8: 32 elements per e8m0 scale.
pub const MXFP8_GROUP: usize = 32;
/// The bits of an mxfp8 code.
pub const MXFP8_BITS: usize = 8;
/// The bits of an nvfp4 code.
pub const NVFP4_BITS: usize = 4;

/// The weights configuration of `qwen3_5` over the MLX path.
pub const NVFP4MO_MXFP8: &str = "nvfp4mo_mxfp8";
/// The affine configurations of `mistral3` over the MLX path, with their
/// bits and group.
pub const AFFINE: [(&str, u32, u32); 2] = [("q8_g64", 8, 64), ("q4_g64", 4, 64)];

/// What a published tensor becomes (module header, `# The schemes`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scheme {
    /// nvfp4 with a global scale, through the own kernel.
    Nvfp4,
    /// mxfp8, through `mlx_quantize`.
    Mxfp8,
    /// Affine, through `mlx_quantize`.
    Affine {
        /// The bits of a code.
        bits: u32,
        /// The elements per scale and bias.
        group: u32,
    },
    /// BF16, from a bf16 or float32 tensor, with a transform.
    Bf16(Transform),
    /// As published.
    Kept,
}

/// The change a bf16 tensor takes on its way into the file (module header,
/// `# The values of the harness's rung`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transform {
    /// The values as they are; a float32 tensor rounded to bf16.
    None,
    /// `1 + w` in float32, rounded to the nearest bf16.
    OffsetByOne,
    /// `(channels, 1, kernel)` stored as `(channels, kernel, 1)`.
    ChannelsLast,
}

/// How a fused pair shares its global amax (module header, `# The fused
/// pairs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PairRule {
    /// Both members search and export at the larger amax.
    SharedBeforeSearch,
    /// Each member searches at its own amax and exports at the larger.
    SharedAtExport,
}

/// The fused pairs of `qwen3_5`, as the last two parts of a stem.
const QWEN3_5_PAIRS: [(&str, &str, PairRule); 2] = [
    ("mlp.gate_proj", "mlp.up_proj", PairRule::SharedBeforeSearch),
    ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", PairRule::SharedAtExport),
];

/// One published tensor of the recipe and what it becomes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// The published name.
    pub source: String,
    /// The published type.
    pub source_dtype: Dtype,
    /// The published shape.
    pub source_shape: Vec<usize>,
    /// What it becomes.
    pub scheme: Scheme,
}

impl Entry {
    /// The name without `.weight`, under which a quantised tensor's parts
    /// are written.
    #[must_use]
    pub fn stem(&self) -> &str {
        self.source.strip_suffix(".weight").unwrap_or(&self.source)
    }

    /// The rows and columns of a matrix entry.
    #[must_use]
    pub fn matrix(&self) -> (usize, usize) {
        match self.source_shape.as_slice() {
            [rows, columns] => (*rows, *columns),
            _ => (0, 0),
        }
    }

    /// The tensors the entry writes, in the order they are written: for a
    /// quantised tensor the codes, the global scale and the scales, then the
    /// biases (module header, `# The schemes`).
    #[must_use]
    pub fn outputs(&self) -> Vec<TensorSpec> {
        let (rows, columns) = self.matrix();
        let stem = self.stem();
        let part =
            |suffix: &str, dtype: Dtype, shape: Vec<usize>| TensorSpec::new(format!("{stem}.{suffix}"), dtype, shape);
        match self.scheme {
            Scheme::Nvfp4 => vec![
                part("weight", Dtype::U32, vec![rows, columns * NVFP4_BITS / 32]),
                part("global_scale", Dtype::F32, vec![]),
                part("scales", Dtype::U8, vec![rows, columns / NVFP4_GROUP as usize]),
            ],
            Scheme::Mxfp8 => vec![
                part("weight", Dtype::U32, vec![rows, columns * MXFP8_BITS / 32]),
                part("scales", Dtype::U8, vec![rows, columns / MXFP8_GROUP]),
            ],
            Scheme::Affine { bits, group } => vec![
                part("weight", Dtype::U32, vec![rows, columns * bits as usize / 32]),
                part("scales", Dtype::BF16, vec![rows, columns / group as usize]),
                part("biases", Dtype::BF16, vec![rows, columns / group as usize]),
            ],
            Scheme::Bf16(transform) => {
                vec![TensorSpec::new(
                    self.source.clone(),
                    Dtype::BF16,
                    transformed_shape(&self.source_shape, transform),
                )]
            }
            Scheme::Kept => vec![TensorSpec::new(self.source.clone(), self.source_dtype, self.source_shape.clone())],
        }
    }

    /// The bytes the entry writes.
    #[must_use]
    pub fn output_bytes(&self) -> u64 {
        self.outputs().iter().map(|spec| spec.byte_len().unwrap_or(0) as u64).sum()
    }

    /// The bytes of the published tensor.
    #[must_use]
    pub fn source_bytes(&self) -> u64 {
        (self.source_shape.iter().product::<usize>() * self.source_dtype.element_size()) as u64
    }
}

/// The shape a bf16 tensor is written in.
fn transformed_shape(shape: &[usize], transform: Transform) -> Vec<usize> {
    match (transform, shape) {
        (Transform::ChannelsLast, [channels, 1, kernel]) if *kernel != 1 => vec![*channels, *kernel, 1],
        _ => shape.to_vec(),
    }
}

/// The recipe of one model and weights configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Recipe {
    weights: String,
    entries: Vec<Entry>,
    dropped: Vec<String>,
    pairs: &'static [(&'static str, &'static str, PairRule)],
}

/// The weights configurations the MLX path builds for `model_type`.
#[must_use]
pub fn offered(model_type: &str) -> &'static [&'static str] {
    match model_type {
        "qwen3_5" => &[NVFP4MO_MXFP8],
        "mistral3" => &["q8_g64", "q4_g64"],
        _ => &[],
    }
}

impl Recipe {
    /// The recipe of the model `config` describes, whose published tensors
    /// `weights` holds, in the configuration `weights_name` (module header,
    /// `# The configurations`). Every published tensor is placed or dropped
    /// by name, and the fused pairs are checked, before anything is built.
    pub fn for_model(config: &ModelConfig, weights_name: &str, weights: &Weights) -> Result<Recipe, Error> {
        let tensors: Vec<&TensorInfo> = weights.names().filter_map(|name| weights.describe(name)).collect();
        Recipe::over(config, weights_name, &tensors)
    }

    /// [`Recipe::for_model`] over the descriptions of the published tensors.
    pub fn over(config: &ModelConfig, weights_name: &str, tensors: &[&TensorInfo]) -> Result<Recipe, Error> {
        let refuse = || {
            let offered = offered(&config.model_type);
            Error::unsupported(format!(
                "the MLX path builds no weights \"{weights_name}\" for model_type {}; it builds {}",
                config.model_type,
                if offered.is_empty() { "none for this family".to_string() } else { offered.join(", ") }
            ))
        };
        let (family, pairs) = match (&config.architecture, weights_name) {
            (Architecture::Qwen3_5(qwen), NVFP4MO_MXFP8) => (Family::Qwen3_5(&qwen.layer_types), &QWEN3_5_PAIRS[..]),
            (Architecture::Mistral3(_), name) => {
                let &(_, bits, group) = AFFINE.iter().find(|(known, _, _)| *known == name).ok_or_else(refuse)?;
                (Family::Mistral3(Scheme::Affine { bits, group }), &[][..])
            }
            _ => return Err(refuse()),
        };
        let mut entries = Vec::new();
        let mut dropped = Vec::new();
        for tensor in tensors {
            match family.scheme(&tensor.name)? {
                None => dropped.push(tensor.name.clone()),
                Some(scheme) => {
                    let entry = Entry {
                        source: tensor.name.clone(),
                        source_dtype: tensor.dtype,
                        source_shape: tensor.shape.clone(),
                        scheme,
                    };
                    check_entry(&entry)?;
                    entries.push(entry);
                }
            }
        }
        entries.sort_by(|a, b| a.source.cmp(&b.source));
        dropped.sort();
        let recipe = Recipe { weights: weights_name.to_owned(), entries, dropped, pairs };
        recipe.partners()?;
        Ok(recipe)
    }

    /// The weights configuration.
    #[must_use]
    pub fn weights(&self) -> &str {
        &self.weights
    }

    /// The published tensors the file holds, in the order they are written.
    #[must_use]
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// The published tensors the file leaves out, by name.
    #[must_use]
    pub fn dropped(&self) -> &[String] {
        &self.dropped
    }

    /// Every tensor of the file, in the order it is written.
    #[must_use]
    pub fn outputs(&self) -> Vec<TensorSpec> {
        self.entries.iter().flat_map(Entry::outputs).collect()
    }

    /// The nvfp4 entries.
    pub fn nvfp4(&self) -> impl Iterator<Item = &Entry> {
        self.entries.iter().filter(|entry| entry.scheme == Scheme::Nvfp4)
    }

    /// Per nvfp4 stem, the partner's stem and the rule of its pair, where
    /// it has one; a member whose partner is no nvfp4 tensor is refused
    /// naming both (module header, `# The fused pairs`).
    fn partners(&self) -> Result<BTreeMap<&str, (String, PairRule)>, Error> {
        let stems: BTreeSet<&str> = self.nvfp4().map(Entry::stem).collect();
        let mut partners = BTreeMap::new();
        for &stem in &stems {
            let Some((parent, tail)) = split_tail(stem) else { continue };
            let Some(&(first, second, rule)) =
                self.pairs.iter().find(|(first, second, _)| *first == tail || *second == tail)
            else {
                continue;
            };
            let partner = format!("{parent}.{}", if tail == first { second } else { first });
            if !stems.contains(partner.as_str()) {
                return Err(Error::format(format!(
                    "{stem}.weight is a member of a fused pair, and its partner {partner}.weight is no nvfp4 tensor of the model"
                )));
            }
            partners.insert(stem, (partner, rule));
        }
        Ok(partners)
    }

    /// The amaxes each nvfp4 tensor is searched and exported at, from the
    /// own amax of every nvfp4 tensor by stem (module header, `# The fused
    /// pairs`). A stem without its amax is an internal error.
    pub fn amaxes(&self, own: &BTreeMap<String, f32>) -> Result<BTreeMap<String, Nvfp4Amaxes>, Error> {
        let partners = self.partners()?;
        let amax = |stem: &str| {
            own.get(stem).copied().ok_or_else(|| Error::internal(format!("the build has no amax of {stem}.weight")))
        };
        let mut chosen = BTreeMap::new();
        for entry in self.nvfp4() {
            let stem = entry.stem();
            let mine = amax(stem)?;
            let amaxes = match partners.get(stem) {
                None => Nvfp4Amaxes::own(mine),
                Some((partner, rule)) => {
                    let shared = mine.max(amax(partner)?);
                    match rule {
                        PairRule::SharedBeforeSearch => Nvfp4Amaxes::own(shared),
                        PairRule::SharedAtExport => Nvfp4Amaxes { sweep: mine, export: shared },
                    }
                }
            };
            chosen.insert(stem.to_owned(), amaxes);
        }
        Ok(chosen)
    }

    /// What the build holds at once, for the budget's build term
    /// (`crate::weights::budget`, `# The build`), with `page` the bytes of a
    /// page and `vocab` the model's vocabulary.
    #[must_use]
    pub fn build_terms(&self, page: u64, vocab: u64) -> BuildTerms {
        let mut terms = BuildTerms { vocab, ..BuildTerms::default() };
        for entry in &self.entries {
            let (source, output) = (entry.source_bytes(), entry.output_bytes());
            match entry.scheme {
                // The wrapped range covers whole pages around the tensor.
                Scheme::Nvfp4 => {
                    terms.wrapped = terms.wrapped.max(source + 2 * page);
                    terms.nvfp4_output = terms.nvfp4_output.max(output);
                }
                Scheme::Mxfp8 | Scheme::Affine { .. } => {
                    terms.mlx_input = terms.mlx_input.max(source);
                    terms.mlx_output = terms.mlx_output.max(output);
                }
                Scheme::Bf16(_) | Scheme::Kept => terms.converted = terms.converted.max(output),
            }
        }
        terms
    }
}

/// The family a recipe classifies the published tensors of.
#[derive(Debug, Clone, Copy)]
enum Family<'a> {
    /// `qwen3_5` with its layer kinds.
    Qwen3_5(&'a [LayerType]),
    /// `mistral3` with the affine scheme of its configuration.
    Mistral3(Scheme),
}

impl Family<'_> {
    /// The scheme of a published tensor, `None` for a dropped one.
    fn scheme(self, name: &str) -> Result<Option<Scheme>, Error> {
        match self {
            Family::Qwen3_5(layer_types) => qwen3_5_scheme(name, layer_types),
            Family::Mistral3(affine) => mistral3_scheme(name, affine),
        }
    }
}

/// The parent and the last two parts of a stem: `a.b.mlp.gate_proj` is
/// `("a.b", "mlp.gate_proj")`.
fn split_tail(stem: &str) -> Option<(&str, &str)> {
    let (rest, _) = stem.rsplit_once('.')?;
    let (parent, _) = rest.rsplit_once('.')?;
    Some((parent, &stem[parent.len() + 1..]))
}

/// A layer's index and the rest of a name under `prefix` `layers.<i>.`.
fn layer_of<'a>(name: &'a str, prefix: &str) -> Option<(usize, &'a str)> {
    let rest = name.strip_prefix(prefix)?.strip_prefix("layers.")?;
    let (index, inner) = rest.split_once('.')?;
    Some((index.parse().ok()?, inner))
}

/// The scheme of a published `qwen3_5` tensor, `None` for a dropped one
/// (module header, `# The configurations`).
fn qwen3_5_scheme(name: &str, layer_types: &[LayerType]) -> Result<Option<Scheme>, Error> {
    const TEXT: &str = "model.language_model.";
    let unnamed =
        || Error::unsupported(format!("the qwen3_5 recipe {NVFP4MO_MXFP8} names no scheme for tensor \"{name}\""));
    // The vision tower and the multi-token-prediction head, which the runtime
    // does not run and `mlx_lm`'s `sanitize` drops.
    if name.starts_with("model.visual.") || name.starts_with("mtp.") {
        return Ok(None);
    }
    if name == "lm_head.weight" || name == format!("{TEXT}embed_tokens.weight") {
        return Ok(Some(Scheme::Mxfp8));
    }
    if name == format!("{TEXT}norm.weight") {
        return Ok(Some(Scheme::Bf16(Transform::OffsetByOne)));
    }
    let Some((layer, inner)) = layer_of(name, TEXT) else { return Err(unnamed()) };
    let Some(kind) = layer_types.get(layer) else {
        return Err(Error::format(format!(
            "tensor \"{name}\" belongs to layer {layer}, and the configuration has {} layers",
            layer_types.len()
        )));
    };
    let scheme = match inner {
        "input_layernorm.weight"
        | "post_attention_layernorm.weight"
        | "self_attn.q_norm.weight"
        | "self_attn.k_norm.weight" => Scheme::Bf16(Transform::OffsetByOne),
        "self_attn.q_proj.weight"
        | "self_attn.k_proj.weight"
        | "self_attn.v_proj.weight"
        | "self_attn.o_proj.weight"
            if *kind == LayerType::FullAttention =>
        {
            Scheme::Mxfp8
        }
        "mlp.gate_proj.weight"
        | "mlp.up_proj.weight"
        | "mlp.down_proj.weight"
        | "linear_attn.in_proj_qkv.weight"
        | "linear_attn.in_proj_z.weight"
        | "linear_attn.out_proj.weight" => Scheme::Nvfp4,
        "linear_attn.in_proj_a.weight"
        | "linear_attn.in_proj_b.weight"
        | "linear_attn.dt_bias"
        | "linear_attn.norm.weight" => Scheme::Bf16(Transform::None),
        "linear_attn.conv1d.weight" => Scheme::Bf16(Transform::ChannelsLast),
        "linear_attn.A_log" => Scheme::Kept,
        _ => return Err(unnamed()),
    };
    Ok(Some(scheme))
}

/// The scheme of a published `mistral3` tensor under an affine
/// configuration, `None` for a dropped one (module header, `# The
/// configurations`).
fn mistral3_scheme(name: &str, affine: Scheme) -> Result<Option<Scheme>, Error> {
    const TEXT: &str = "language_model.model.";
    let unnamed = || Error::unsupported(format!("the mistral3 affine recipe names no scheme for tensor \"{name}\""));
    if name.starts_with("vision_tower.") || name.starts_with("multi_modal_projector.") {
        return Ok(None);
    }
    if name == "language_model.lm_head.weight" || name == format!("{TEXT}embed_tokens.weight") {
        return Ok(Some(affine));
    }
    if name == format!("{TEXT}norm.weight") {
        return Ok(Some(Scheme::Bf16(Transform::None)));
    }
    let Some((_, inner)) = layer_of(name, TEXT) else { return Err(unnamed()) };
    let scheme = match inner {
        "input_layernorm.weight" | "post_attention_layernorm.weight" => Scheme::Bf16(Transform::None),
        "self_attn.q_proj.weight"
        | "self_attn.k_proj.weight"
        | "self_attn.v_proj.weight"
        | "self_attn.o_proj.weight"
        | "mlp.gate_proj.weight"
        | "mlp.up_proj.weight"
        | "mlp.down_proj.weight" => affine,
        _ => return Err(unnamed()),
    };
    Ok(Some(scheme))
}

/// Refuses an entry its scheme cannot take, naming the tensor: a quantised
/// tensor that is no bf16 matrix of whole groups, a bf16 tensor from a type
/// other than bf16 and float32, a convolution weight of another shape.
fn check_entry(entry: &Entry) -> Result<(), Error> {
    let name = &entry.source;
    let group = match entry.scheme {
        Scheme::Nvfp4 => NVFP4_GROUP as usize,
        Scheme::Mxfp8 => MXFP8_GROUP,
        Scheme::Affine { bits, group } => {
            if !(group as usize * bits as usize).is_multiple_of(32) {
                return Err(Error::internal(format!("an affine group of {group} at {bits} bits packs no whole words")));
            }
            group as usize
        }
        Scheme::Bf16(transform) => {
            if !matches!(entry.source_dtype, Dtype::BF16 | Dtype::F32) {
                return Err(Error::unsupported(format!(
                    "tensor \"{name}\" is {} and the recipe writes it as bf16 from bf16 or float32 alone",
                    entry.source_dtype
                )));
            }
            if transform == Transform::ChannelsLast && !matches!(entry.source_shape.as_slice(), [_, 1, _] | [_, _, 1]) {
                return Err(Error::format(format!(
                    "tensor \"{name}\" of shape {:?} is no convolution weight (channels, 1, kernel)",
                    entry.source_shape
                )));
            }
            return Ok(());
        }
        Scheme::Kept => return Ok(()),
    };
    let (rows, columns) = entry.matrix();
    if entry.source_dtype != Dtype::BF16 || rows == 0 || columns == 0 || !columns.is_multiple_of(group) {
        return Err(Error::unsupported(format!(
            "tensor \"{name}\" is {} of shape {:?}, and its scheme quantises bf16 matrices of whole groups of {group}",
            entry.source_dtype, entry.source_shape
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::Value;

    fn info(name: &str, dtype: Dtype, shape: &[usize]) -> TensorInfo {
        TensorInfo { name: name.to_owned(), dtype, shape: shape.to_vec(), begin: 0, end: 0 }
    }

    pub(crate) fn qwen_config() -> ModelConfig {
        let text = r#"{"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
            "tie_word_embeddings": false, "text_config": {"hidden_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32, "intermediate_size": 96,
            "vocab_size": 64, "max_position_embeddings": 256, "rms_norm_eps": 1e-06, "hidden_act": "silu",
            "attn_output_gate": true, "layer_types": ["linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16, "linear_num_key_heads": 2,
            "linear_num_value_heads": 2, "linear_value_head_dim": 16, "mlp_only_layers": [],
            "rope_parameters": {"mrope_interleaved": true, "mrope_section": [2, 1, 1], "rope_type": "default",
            "rope_theta": 10000000, "partial_rotary_factor": 0.25}}}"#;
        ModelConfig::from_value(&Value::parse(text.as_bytes()).expect("json")).expect("a qwen3_5 configuration")
    }

    fn qwen_tensors() -> Vec<TensorInfo> {
        let l = "model.language_model.layers";
        vec![
            info("lm_head.weight", Dtype::BF16, &[64, 64]),
            info("model.language_model.embed_tokens.weight", Dtype::BF16, &[64, 64]),
            info("model.language_model.norm.weight", Dtype::BF16, &[64]),
            info(&format!("{l}.0.linear_attn.in_proj_qkv.weight"), Dtype::BF16, &[96, 64]),
            info(&format!("{l}.0.linear_attn.in_proj_z.weight"), Dtype::BF16, &[32, 64]),
            info(&format!("{l}.0.linear_attn.A_log"), Dtype::F32, &[2]),
            info(&format!("{l}.0.linear_attn.norm.weight"), Dtype::F32, &[16]),
            info(&format!("{l}.0.linear_attn.conv1d.weight"), Dtype::BF16, &[96, 1, 4]),
            info(&format!("{l}.0.mlp.gate_proj.weight"), Dtype::BF16, &[96, 64]),
            info(&format!("{l}.0.mlp.up_proj.weight"), Dtype::BF16, &[96, 64]),
            info(&format!("{l}.1.self_attn.q_proj.weight"), Dtype::BF16, &[64, 64]),
            info("model.visual.blocks.0.attn.qkv.weight", Dtype::BF16, &[8, 8]),
            info("mtp.fc.weight", Dtype::BF16, &[8, 8]),
        ]
    }

    #[test]
    fn the_qwen3_5_recipe_places_every_tensor_and_drops_the_vision_tower_and_mtp() {
        let tensors = qwen_tensors();
        let refs: Vec<&TensorInfo> = tensors.iter().collect();
        let recipe = Recipe::over(&qwen_config(), NVFP4MO_MXFP8, &refs).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(recipe.dropped(), ["model.visual.blocks.0.attn.qkv.weight", "mtp.fc.weight"]);
        let scheme = |name: &str| recipe.entries().iter().find(|entry| entry.source == name).map(|entry| entry.scheme);
        assert_eq!(scheme("lm_head.weight"), Some(Scheme::Mxfp8));
        assert_eq!(scheme("model.language_model.norm.weight"), Some(Scheme::Bf16(Transform::OffsetByOne)));
        assert_eq!(scheme("model.language_model.layers.0.linear_attn.A_log"), Some(Scheme::Kept));
        assert_eq!(scheme("model.language_model.layers.1.self_attn.q_proj.weight"), Some(Scheme::Mxfp8));
        let outputs = recipe.outputs();
        let gate: Vec<_> = outputs.iter().filter(|spec| spec.name.contains("gate_proj")).collect();
        assert_eq!(gate[0].name, "model.language_model.layers.0.mlp.gate_proj.weight");
        assert_eq!((gate[0].dtype, gate[0].shape.clone()), (Dtype::U32, vec![96, 8]));
        assert_eq!((gate[1].dtype, gate[1].shape.clone()), (Dtype::F32, vec![]));
        assert_eq!((gate[2].dtype, gate[2].shape.clone()), (Dtype::U8, vec![96, 4]));
        let conv = outputs.iter().find(|spec| spec.name.ends_with("conv1d.weight")).expect("the convolution");
        assert_eq!((conv.dtype, conv.shape.clone()), (Dtype::BF16, vec![96, 4, 1]));
        let norm = outputs.iter().find(|spec| spec.name.ends_with("linear_attn.norm.weight")).expect("the norm");
        assert_eq!(norm.dtype, Dtype::BF16, "the float32 norm is cast");

        let own: BTreeMap<String, f32> =
            recipe.nvfp4().map(|entry| entry.stem().to_owned()).zip([1.0, 2.0, 3.0, 4.0]).collect();
        let amaxes = recipe.amaxes(&own).unwrap_or_else(|error| panic!("{error}"));
        let at = |tail: &str| amaxes[&format!("model.language_model.layers.0.{tail}")];
        // The stems sort as in_proj_qkv (1), in_proj_z (2), gate_proj (3), up_proj (4).
        assert_eq!(at("linear_attn.in_proj_qkv"), Nvfp4Amaxes { sweep: 1.0, export: 2.0 });
        assert_eq!(at("linear_attn.in_proj_z"), Nvfp4Amaxes { sweep: 2.0, export: 2.0 });
        assert_eq!(at("mlp.gate_proj"), Nvfp4Amaxes::own(4.0));
        assert_eq!(at("mlp.up_proj"), Nvfp4Amaxes::own(4.0));
    }

    #[test]
    fn a_tensor_the_recipe_does_not_name_and_a_member_without_its_partner_are_refused() {
        let mut tensors = qwen_tensors();
        tensors.push(info("model.language_model.layers.0.self_attn.q_proj.weight", Dtype::BF16, &[64, 64]));
        let refs: Vec<&TensorInfo> = tensors.iter().collect();
        let error = Recipe::over(&qwen_config(), NVFP4MO_MXFP8, &refs).unwrap_err();
        assert!(error.reason().contains("layers.0.self_attn.q_proj.weight"), "a linear layer's attention: {error}");

        let tensors: Vec<TensorInfo> =
            qwen_tensors().into_iter().filter(|tensor| !tensor.name.ends_with("mlp.up_proj.weight")).collect();
        let refs: Vec<&TensorInfo> = tensors.iter().collect();
        let error = Recipe::over(&qwen_config(), NVFP4MO_MXFP8, &refs).unwrap_err();
        assert!(
            error.reason().contains("layers.0.mlp.gate_proj.weight is a member of a fused pair")
                && error.reason().contains("layers.0.mlp.up_proj.weight is no nvfp4 tensor"),
            "{error}"
        );

        let refs: Vec<&TensorInfo> = Vec::new();
        let error = Recipe::over(&qwen_config(), "q8_g64", &refs).unwrap_err();
        assert!(error.reason().contains("builds nvfp4mo_mxfp8"), "{error}");
    }

    #[test]
    fn the_mistral3_recipe_is_affine_over_every_linear_layer() {
        let text = r#"{"architectures": ["Mistral3ForConditionalGeneration"], "model_type": "mistral3",
            "text_config": {"hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2,
            "num_key_value_heads": 1, "head_dim": 32, "intermediate_size": 128, "vocab_size": 64,
            "max_position_embeddings": 256, "rms_norm_eps": 1e-05, "hidden_act": "silu",
            "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0}}}"#;
        let config = ModelConfig::from_value(&Value::parse(text.as_bytes()).expect("json")).expect("mistral3");
        let tensors = [
            info("language_model.lm_head.weight", Dtype::BF16, &[64, 64]),
            info("language_model.model.layers.0.mlp.down_proj.weight", Dtype::BF16, &[64, 128]),
            info("language_model.model.layers.0.input_layernorm.weight", Dtype::BF16, &[64]),
            info("vision_tower.ln_pre.weight", Dtype::BF16, &[8]),
        ];
        let refs: Vec<&TensorInfo> = tensors.iter().collect();
        let recipe = Recipe::over(&config, "q8_g64", &refs).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(recipe.dropped(), ["vision_tower.ln_pre.weight"]);
        let outputs = recipe.outputs();
        let down: Vec<_> = outputs.iter().filter(|spec| spec.name.contains("down_proj")).collect();
        assert_eq!(
            down.iter()
                .map(|spec| (spec.name.rsplit('.').next().unwrap_or(""), spec.dtype, spec.shape.clone()))
                .collect::<Vec<_>>(),
            [
                ("weight", Dtype::U32, vec![64, 32]),
                ("scales", Dtype::BF16, vec![64, 2]),
                ("biases", Dtype::BF16, vec![64, 2])
            ]
        );
        let q4 = Recipe::over(&config, "q4_g64", &refs).unwrap_or_else(|error| panic!("{error}"));
        assert!(q4.outputs().iter().any(|spec| spec.name.ends_with("down_proj.weight") && spec.shape == [64, 16]));
        assert!(Recipe::over(&config, NVFP4MO_MXFP8, &refs).is_err());
    }
}

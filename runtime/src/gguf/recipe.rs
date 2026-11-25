//! asirl's per-tensor type choice of a quantised GGUF file (layer plan
//! `261115-1524-…`, step 22): the type `llama-quantize` gives every tensor of
//! a file of the types [`FileType`] names, reproduced as asirl's own code,
//! with no importance matrix. llama.cpp's whole-file quantiser
//! `llama_model_quantize`, where that choice lives, is neither declared nor
//! called (spec C5.11); the tensors are quantised one at a time by
//! `ggml_quantize_chunk` (`crate::gguf::mistral3`).
//!
//! # What is reproduced
//!
//! `llama_tensor_get_type` and `llama_tensor_get_type_impl` of
//! `src/llama-quant.cpp` at the pinned commit `cd959bae` (lines 494 to 829),
//! for the two file types the routing and the 16 GB evidence name for the
//! 14B, `MOSTLY_Q8_0` and `MOSTLY_Q5_K_M`, on an architecture with neither
//! experts nor Falcon's or a 70B model's exceptions, with no type override
//! of `llama-quantize`'s options:
//!
//! - **Which tensors are quantised** (`tensor_allows_quantization`): a
//!   tensor of two or more dimensions whose name ends in `weight` and does
//!   not contain `_norm.weight`; every other keeps its type (here the
//!   norms, written as F32).
//! - **The category** of a name (`tensor_get_category`): `output.weight`,
//!   `token_embd.weight`, then by the first of `attn_v.weight`,
//!   `attn_k.weight`, `attn_q.weight`, `attn_output.weight`, `ffn_up`,
//!   `ffn_gate`, `ffn_down` the name contains; every other is `Other`.
//! - **The type**: the file type's default (`Q8_0`, or `Q5_K` for
//!   `Q5_K_M`), then for `Q5_K_M` the output tensor as `Q6_K`, and an
//!   `attn_v` or `ffn_down` tensor as `Q6_K` where `use_more_bits(i, n)`
//!   holds, `i < n/8 || i >= 7n/8 || (i - n/8) % 3 == 2`, with `i` the
//!   tensor's position among the file's `attn_v` tensors
//!   (`i_attention_wv`) or the layer counter `i_ffn_down`, and `n` their
//!   count or the layer count. `Q8_0`'s output tensor stays `Q8_0`. Neither file type changes any other category here;
//!   the token embedding is not tied to the output in a file that has an
//!   `output.weight`.
//! - **The counters advance in `llama-quantize`'s order**, which is the
//!   model loader's (`weight_name_comparer`: the tensors outside a block
//!   first, then block by block, by name inside each), so
//!   [`types`] sorts the names that way before it counts.
//! - **The shape fallback** (`tensor_type_fallback`): a row that is not a
//!   whole number of the type's blocks is refused here instead of falling
//!   back to a type this module does not write; none of the 14B's rows is
//!   (5 120, 16 384 and 4 096 columns, each a multiple of 256).
//!
//! A type `ggml_quantize_requires_imatrix` names is refused by the
//! converter before it quantises (`crate::gguf::mistral3`), since asirl
//! passes no importance matrix. The test of `runtime/tests/gguf.rs` holds
//! every tensor's type to the file `llama-quantize` wrote for the harness's
//! rung of the same type.

use super::GgmlType;
use crate::error::Error;

/// The file types the recipe chooses tensor types for, by the harness's
/// rung names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileType {
    /// `LLAMA_FTYPE_MOSTLY_Q8_0`, the rung `q8_0`.
    Q8_0,
    /// `LLAMA_FTYPE_MOSTLY_Q5_K_M`, the rung `q5_k_m`.
    Q5KM,
}

impl FileType {
    /// Every file type the recipe knows, in the order of the routing's
    /// weights (`crate::model::Backend::weights_of`).
    pub const ALL: [FileType; 2] = [FileType::Q8_0, FileType::Q5KM];

    /// The weights name of the type, the harness's rung name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            FileType::Q8_0 => "q8_0",
            FileType::Q5KM => "q5_k_m",
        }
    }

    /// The type a weights name names.
    pub fn parse(weights: &str) -> Result<FileType, Error> {
        FileType::ALL.into_iter().find(|file_type| file_type.name() == weights).ok_or_else(|| {
            Error::unsupported(format!(
                "the quantised GGUF recipe has no file type \"{weights}\"; it writes {}",
                FileType::ALL.map(FileType::name).join(", ")
            ))
        })
    }

    /// `general.file_type`: the number of `enum llama_ftype` in `llama.h`.
    #[must_use]
    pub fn id(self) -> u32 {
        match self {
            FileType::Q8_0 => 7,
            FileType::Q5KM => 17,
        }
    }

    /// The type of a quantised tensor before the per-tensor choice
    /// (`llama_ftype_get_default_type`).
    #[must_use]
    pub fn default_type(self) -> GgmlType {
        match self {
            FileType::Q8_0 => GgmlType::Q8_0,
            FileType::Q5KM => GgmlType::Q5K,
        }
    }
}

/// The category of a tensor name (module header).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Category {
    Output,
    TokenEmbd,
    AttentionV,
    AttentionK,
    AttentionQ,
    AttentionOutput,
    FfnUp,
    FfnGate,
    FfnDown,
    Other,
}

fn category(name: &str) -> Category {
    if name == "output.weight" {
        return Category::Output;
    }
    if name == "token_embd.weight" {
        return Category::TokenEmbd;
    }
    for (needle, category) in [
        ("attn_v.weight", Category::AttentionV),
        ("attn_k.weight", Category::AttentionK),
        ("attn_q.weight", Category::AttentionQ),
        ("attn_output.weight", Category::AttentionOutput),
        ("ffn_up", Category::FfnUp),
        ("ffn_gate", Category::FfnGate),
        ("ffn_down", Category::FfnDown),
    ] {
        if name.contains(needle) {
            return category;
        }
    }
    Category::Other
}

/// `tensor_allows_quantization` for the names this recipe meets (module
/// header).
fn quantised(name: &str, dims: &[u64]) -> bool {
    dims.len() >= 2 && name.ends_with("weight") && !name.contains("_norm.weight")
}

/// `use_more_bits` of `llama-quant.cpp`.
fn use_more_bits(i: i64, n: i64) -> bool {
    i < n / 8 || i >= 7 * n / 8 || (i - n / 8) % 3 == 2
}

/// The block number of a name `blk.<n>.…`, `-1` outside a block, as the
/// model loader's `weight_name_comparer` reads it.
fn block_of(name: &str) -> i64 {
    name.strip_prefix("blk.")
        .and_then(|rest| rest.split('.').next())
        .and_then(|number| number.parse::<i64>().ok())
        .unwrap_or(-1)
}

/// One tensor the recipe chooses for: its GGUF name, its dimensions
/// innermost first, and the type it has unquantised.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Input<'a> {
    /// The GGUF name.
    pub name: &'a str,
    /// The dimensions, innermost first.
    pub dims: &'a [u64],
    /// The type the tensor keeps where it is not quantised.
    pub unquantised: GgmlType,
}

/// The type of every tensor of `tensors`, in their order, for a file of
/// `file_type` over `layers` blocks (module header). A row that is not a
/// whole number of its type's blocks is refused naming the tensor.
pub fn types(file_type: FileType, tensors: &[Input<'_>], layers: usize) -> Result<Vec<GgmlType>, Error> {
    let layers = i64::try_from(layers).map_err(|_| Error::format("the layer count exceeds 63 bits"))?;
    let attention_v = tensors.iter().filter(|tensor| category(tensor.name) == Category::AttentionV).count();
    let attention_v = i64::try_from(attention_v).map_err(|_| Error::format("too many tensors"))?;
    // The order llama-quantize visits the tensors in (module header).
    let mut order: Vec<usize> = (0..tensors.len()).collect();
    order.sort_by(|&a, &b| {
        let (a, b) = (&tensors[a], &tensors[b]);
        block_of(a.name).cmp(&block_of(b.name)).then_with(|| a.name.cmp(b.name))
    });
    let (mut i_attention_v, mut i_ffn_down) = (0i64, 0i64);
    let mut chosen = vec![GgmlType::F32; tensors.len()];
    for index in order {
        let tensor = &tensors[index];
        if !quantised(tensor.name, tensor.dims) {
            chosen[index] = tensor.unquantised;
            continue;
        }
        let mut ty = file_type.default_type();
        match category(tensor.name) {
            Category::Output => {
                if ty != GgmlType::Q8_0 {
                    ty = GgmlType::Q6K;
                }
            }
            Category::AttentionV => {
                if file_type == FileType::Q5KM && use_more_bits(i_attention_v, attention_v) {
                    ty = GgmlType::Q6K;
                }
                i_attention_v += 1;
            }
            Category::FfnDown => {
                if file_type == FileType::Q5KM && use_more_bits(i_ffn_down, layers) {
                    ty = GgmlType::Q6K;
                }
                i_ffn_down += 1;
            }
            Category::TokenEmbd
            | Category::AttentionK
            | Category::AttentionQ
            | Category::AttentionOutput
            | Category::FfnUp
            | Category::FfnGate
            | Category::Other => {}
        }
        let (per_block, _) = ty.block();
        let columns = tensor.dims.first().copied().unwrap_or(1);
        if !columns.is_multiple_of(per_block) {
            return Err(Error::unsupported(format!(
                "tensor \"{}\": a row of {columns} elements is no whole number of {} blocks of {per_block}, and the recipe writes none of llama-quantize's fallback types",
                tensor.name,
                ty.name()
            )));
        }
        chosen[index] = ty;
    }
    Ok(chosen)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 14B's tensor names and dimensions in the Python converter's
    /// order, as `bench/vendor/gguf/ministral-3-14b-bf16.gguf` lists them.
    fn ministral() -> Vec<(String, Vec<u64>, GgmlType)> {
        let mut tensors = vec![("token_embd.weight".to_owned(), vec![5120, 131_072], GgmlType::Bf16)];
        for layer in 0..40 {
            for (name, dims) in [
                ("attn_norm.weight", vec![5120]),
                ("ffn_down.weight", vec![16_384, 5120]),
                ("ffn_gate.weight", vec![5120, 16_384]),
                ("ffn_up.weight", vec![5120, 16_384]),
                ("ffn_norm.weight", vec![5120]),
                ("attn_k.weight", vec![5120, 1024]),
                ("attn_output.weight", vec![4096, 5120]),
                ("attn_q.weight", vec![5120, 4096]),
                ("attn_v.weight", vec![5120, 1024]),
            ] {
                let ty = if dims.len() == 1 { GgmlType::F32 } else { GgmlType::Bf16 };
                tensors.push((format!("blk.{layer}.{name}"), dims, ty));
            }
        }
        tensors.push(("output_norm.weight".to_owned(), vec![5120], GgmlType::F32));
        tensors.push(("output.weight".to_owned(), vec![5120, 131_072], GgmlType::Bf16));
        tensors
    }

    fn chosen(file_type: FileType) -> Vec<(String, GgmlType)> {
        let tensors = ministral();
        let inputs: Vec<Input<'_>> = tensors
            .iter()
            .map(|(name, dims, ty)| Input { name: name.as_str(), dims: dims.as_slice(), unquantised: *ty })
            .collect();
        let types = types(file_type, &inputs, 40).expect("a choice");
        tensors.into_iter().map(|(name, _, _)| name).zip(types).collect()
    }

    #[test]
    fn q8_0_quantises_every_matrix_as_q8_0_and_keeps_the_norms() {
        for (name, ty) in chosen(FileType::Q8_0) {
            let expected = if name.ends_with("_norm.weight") { GgmlType::F32 } else { GgmlType::Q8_0 };
            assert_eq!(ty, expected, "{name}");
        }
    }

    #[test]
    fn q5_k_m_gives_the_output_and_every_more_bits_layer_q6_k() {
        // The layers use_more_bits(i, 40) names: 0 to 4, 35 to 39, and 7,
        // 10, ..., 34 between them, 20 of 40, as llama-quantize's file has.
        let more: Vec<i64> = (0..40).filter(|&i| use_more_bits(i, 40)).collect();
        assert_eq!(more.len(), 20);
        assert_eq!(&more[..7], &[0, 1, 2, 3, 4, 7, 10]);
        for (name, ty) in chosen(FileType::Q5KM) {
            let layer = block_of(&name);
            let more_bits =
                (name.ends_with("attn_v.weight") || name.ends_with("ffn_down.weight")) && more.contains(&layer);
            let expected = if name.ends_with("_norm.weight") {
                GgmlType::F32
            } else if name == "output.weight" || more_bits {
                GgmlType::Q6K
            } else {
                GgmlType::Q5K
            };
            assert_eq!(ty, expected, "{name}");
        }
    }

    #[test]
    fn the_counters_follow_llama_quantizes_order_not_the_files() {
        // The same tensors in reverse: the choice per name is unchanged.
        let tensors = ministral();
        let reversed: Vec<Input<'_>> = tensors
            .iter()
            .rev()
            .map(|(name, dims, ty)| Input { name: name.as_str(), dims: dims.as_slice(), unquantised: *ty })
            .collect();
        let types = types(FileType::Q5KM, &reversed, 40).expect("a choice");
        let by_name: std::collections::HashMap<&str, GgmlType> =
            reversed.iter().map(|input| input.name).zip(types).collect();
        for (name, ty) in chosen(FileType::Q5KM) {
            assert_eq!(by_name[name.as_str()], ty, "{name}");
        }
    }

    #[test]
    fn a_row_off_the_block_size_and_an_unknown_file_type_are_refused() {
        let dims = [100u64, 4];
        let input = [Input { name: "blk.0.attn_q.weight", dims: &dims, unquantised: GgmlType::Bf16 }];
        let error = types(FileType::Q5KM, &input, 1).expect_err("100 columns");
        assert!(error.reason().contains("blk.0.attn_q.weight"), "{error}");
        assert_eq!(FileType::parse("q5_k_m").unwrap(), FileType::Q5KM);
        assert!(FileType::parse("q4_k_m").unwrap_err().reason().contains("q8_0, q5_k_m"));
    }
}

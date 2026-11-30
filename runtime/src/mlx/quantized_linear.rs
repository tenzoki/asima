//! The quantised layer of the MLX decoders (layer plan step 21): a linear
//! map whose weight the cached file holds as packed codes and scales, run
//! by `mlx_quantized_matmul` in the layer's mode, and the embedding table
//! in the same form, gathered by row and dequantised.
//!
//! # The modes
//!
//! The mode of a layer is read from the file, not from a table of names:
//!
//! - a layer with `<layer>.biases` is `affine`, in groups of
//!   [`AFFINE_GROUP`] (the `q8_g64` and `q4_g64` configurations of
//!   `crate::mlx::recipe`), its bit width the one the codes' width gives;
//! - a layer with `<layer>.global_scale` and no biases is `nvfp4`, groups
//!   of 16 at 4 bits;
//! - a layer with neither is `mxfp8`, groups of 32 at 8 bits.
//!
//! The input width each mode implies from the codes (`columns × 32 / bits`)
//! and from the scales (`scale columns × group`) must agree, so that a file
//! of another layout is refused at load and not misread.
//!
//! # The global scale
//!
//! An nvfp4 layer's codes and scales encode the weight divided by one
//! float32 scale per tensor, `<layer>.global_scale`; the product of the
//! codes is multiplied by it afterwards (discussion `261115-1705-…`, C11),
//! in float32. What type the scaled product leaves in is the layer's
//! [`Activations`], which its decoder sets once at load:
//!
//! - [`Activations::InputType`], the default and the shipped path: the
//!   float32 product is cast back to the input's type, so a decoder fed
//!   bfloat16 keeps its residual stream, norms, projections and attention in
//!   bfloat16. This is not what the harness's MLX configuration does.
//! - [`Activations::Float32`], set by `ASIRL_MLX_F32_ACTIVATIONS=1`: the
//!   float32 product is returned as it is, so MLX's promotion carries
//!   float32 through everything downstream of the first scaled product.
//!   This is what the harness's `ScaledQuantizedLinear` (`bench/mlx/gen.py`)
//!   computes: `super().__call__(x) * self.global_scale` with a float32
//!   scale and no cast back (analysis `261128-0530-…`, experiment E2).
//!
//! A layer without a global scale returns `mlx_quantized_matmul`'s product
//! in either mode.
//!
//! # The unquantised layers
//!
//! The few small maps the recipe keeps in bfloat16 (the 9B's `in_proj_a`
//! and `in_proj_b`) are [`Linear::Dense`], `x @ wᵀ` over the copied weight.

use std::ffi::CStr;

use crate::Error;
use crate::mlx::decoder::TensorFile;
use crate::mlx::recipe::{MXFP8_BITS, MXFP8_GROUP, NVFP4_BITS};
use crate::mlx::{self, Array, Dtype, Stream};

/// The group size of the affine configurations (`crate::mlx::recipe`,
/// `AFFINE`).
pub const AFFINE_GROUP: usize = 64;

/// The group size of the nvfp4 mode.
pub const NVFP4_GROUP: usize = 16;

/// The packed codes, scales and mode of one quantised matrix.
pub struct Quantized {
    weight: Array,
    scales: Array,
    biases: Option<Array>,
    mode: &'static CStr,
    group: u32,
    bits: u32,
    /// The matrix's rows and columns: outputs and inputs.
    rows: usize,
    columns: usize,
}

impl Quantized {
    /// Reads `<stem>.weight`, `.scales` and, where the file has them,
    /// `.biases` (module header, `# The modes`), and holds the matrix to
    /// `rows × columns` where given.
    fn read(file: &TensorFile, stem: &str, expect: Option<(usize, usize)>) -> Result<(Quantized, bool), Error> {
        let weight_name = format!("{stem}.weight");
        let scales_name = format!("{stem}.scales");
        let biases_name = format!("{stem}.biases");
        let has_global = file.contains(&format!("{stem}.global_scale"));
        let (code_shape, scale_shape) = (file.shape(&weight_name)?, file.shape(&scales_name)?);
        let ([rows, packed], [scale_rows, scale_columns]) = (code_shape.as_slice(), scale_shape.as_slice()) else {
            return Err(Error::format(format!(
                "{stem}: the codes {code_shape:?} and the scales {scale_shape:?} are no two matrices"
            )));
        };
        let (mode, group, bits): (&'static CStr, usize, usize) = if file.contains(&biases_name) {
            let columns = scale_columns * AFFINE_GROUP;
            if columns == 0 || (packed * 32) % columns != 0 {
                return Err(Error::format(format!(
                    "{stem}: affine codes of {packed} words do not fill {columns} inputs"
                )));
            }
            (c"affine", AFFINE_GROUP, packed * 32 / columns)
        } else if has_global {
            (c"nvfp4", NVFP4_GROUP, NVFP4_BITS)
        } else {
            (c"mxfp8", MXFP8_GROUP, MXFP8_BITS)
        };
        let columns = packed * 32 / bits;
        if rows != scale_rows || scale_columns * group != columns || !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) {
            return Err(Error::format(format!(
                "{stem}: the codes {code_shape:?} and the scales {scale_shape:?} are no {} matrix of {bits} bits in groups of {group}",
                mode.to_str().unwrap_or("?")
            )));
        }
        if let Some((want_rows, want_columns)) = expect
            && (want_rows, want_columns) != (*rows, columns)
        {
            return Err(Error::format(format!(
                "{stem}: the cached file holds a {rows} × {columns} matrix, and the configuration wants {want_rows} × {want_columns}"
            )));
        }
        let biases = if mode == c"affine" { Some(file.array(&biases_name, Some(&scale_shape))?) } else { None };
        let quantized = Quantized {
            weight: file.array(&weight_name, None)?,
            scales: file.array(&scales_name, None)?,
            biases,
            mode,
            group: group as u32,
            bits: bits as u32,
            rows: *rows,
            columns,
        };
        Ok((quantized, has_global))
    }
}

/// The type a globally scaled product leaves in (module header, `# The
/// global scale`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Activations {
    /// Cast back to the input's type: the shipped path.
    #[default]
    InputType,
    /// Kept float32, as the harness's MLX configuration computes it.
    Float32,
}

impl Activations {
    /// The environment variable that selects [`Activations::Float32`].
    pub const VARIABLE: &'static str = "ASIRL_MLX_F32_ACTIVATIONS";

    /// [`Activations::Float32`] where [`Activations::VARIABLE`] is `1`,
    /// [`Activations::InputType`] when it is unset or holds anything else.
    /// A load reads it once.
    #[must_use]
    pub fn from_env() -> Activations {
        if std::env::var_os(Self::VARIABLE).is_some_and(|word| word == "1") {
            Activations::Float32
        } else {
            Activations::InputType
        }
    }
}

/// A linear map without bias: `x @ wᵀ`.
pub enum Linear {
    /// Packed codes, with the global scale where the file carries one.
    Quantized {
        /// The matrix.
        matrix: Quantized,
        /// `<layer>.global_scale`, a float32 scalar.
        global_scale: Option<Array>,
        /// The type a scaled product leaves in.
        activations: Activations,
    },
    /// A bfloat16 weight `[out, in]` as the file holds it.
    Dense(Array),
}

impl Linear {
    /// The layer `stem` of `file`: quantised where the file holds
    /// `<stem>.scales`, else dense; held to `rows × columns` (outputs ×
    /// inputs).
    pub fn read(file: &TensorFile, stem: &str, rows: usize, columns: usize) -> Result<Linear, Error> {
        if !file.contains(&format!("{stem}.scales")) {
            return Ok(Linear::Dense(file.array(&format!("{stem}.weight"), Some(&[rows, columns]))?));
        }
        let (matrix, has_global) = Quantized::read(file, stem, Some((rows, columns)))?;
        let global_scale =
            if has_global { Some(file.array(&format!("{stem}.global_scale"), Some(&[]))?) } else { None };
        Ok(Linear::Quantized { matrix, global_scale, activations: Activations::default() })
    }

    /// The same map, its scaled product leaving in `activations`' type; a
    /// dense map is unchanged.
    #[must_use]
    pub fn with_activations(self, activations: Activations) -> Linear {
        match self {
            Linear::Quantized { matrix, global_scale, .. } => Linear::Quantized { matrix, global_scale, activations },
            dense @ Linear::Dense(_) => dense,
        }
    }

    /// `x @ wᵀ` over the last axis of `x`, in `x`'s type, or in float32
    /// after a global scale under [`Activations::Float32`].
    pub fn forward(&self, x: &Array, s: &Stream) -> Result<Array, Error> {
        match self {
            Linear::Dense(weight) => mlx::matmul(x, &mlx::transpose_axes(weight, &[1, 0], s)?, s),
            Linear::Quantized { matrix, global_scale, activations } => {
                let product = mlx::quantized_matmul(
                    x,
                    &matrix.weight,
                    &matrix.scales,
                    matrix.biases.as_ref(),
                    matrix.group,
                    matrix.bits,
                    matrix.mode,
                    s,
                )?;
                match global_scale {
                    None => Ok(product),
                    Some(scale) => {
                        // Float32, then back to the input's type unless the
                        // activations stay float32 (module header, `# The
                        // global scale`).
                        let dtype = x.dtype()?;
                        let scaled = mlx::multiply(&mlx::astype(&product, Dtype::Float32, s)?, scale, s)?;
                        if dtype == Dtype::Float32 || *activations == Activations::Float32 {
                            Ok(scaled)
                        } else {
                            mlx::astype(&scaled, dtype, s)
                        }
                    }
                }
            }
        }
    }
}

/// An embedding table held as packed codes: the rows of a call gathered
/// and dequantised into bfloat16.
pub struct QuantizedEmbedding {
    matrix: Quantized,
    global_scale: Option<Array>,
}

impl QuantizedEmbedding {
    /// The table `stem` of `file`, `vocab × width`.
    pub fn read(file: &TensorFile, stem: &str, vocab: usize, width: usize) -> Result<QuantizedEmbedding, Error> {
        let (matrix, has_global) = Quantized::read(file, stem, Some((vocab, width)))?;
        let global_scale =
            if has_global { Some(file.array(&format!("{stem}.global_scale"), Some(&[]))?) } else { None };
        Ok(QuantizedEmbedding { matrix, global_scale })
    }

    /// The rows of `ids` (`[1, n]` int32) as bfloat16 `[1, n, width]`.
    pub fn forward(&self, ids: &Array, s: &Stream) -> Result<Array, Error> {
        let matrix = &self.matrix;
        let flat = mlx::reshape(ids, &[ids.size()], s)?;
        let codes = mlx::take_axis(&matrix.weight, &flat, 0, s)?;
        let scales = mlx::take_axis(&matrix.scales, &flat, 0, s)?;
        let biases = match &matrix.biases {
            Some(biases) => Some(mlx::take_axis(biases, &flat, 0, s)?),
            None => None,
        };
        let mut rows = mlx::dequantize(
            &codes,
            &scales,
            biases.as_ref(),
            matrix.group,
            matrix.bits,
            matrix.mode,
            Dtype::Bfloat16,
            s,
        )?;
        if let Some(scale) = &self.global_scale {
            rows = mlx::astype(&mlx::multiply(&mlx::astype(&rows, Dtype::Float32, s)?, scale, s)?, Dtype::Bfloat16, s)?;
        }
        mlx::reshape(&rows, &[1, ids.size(), matrix.columns], s)
    }

    /// The rows of the table, the vocabulary.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.matrix.rows
    }
}

//! The `qlinear` routine: y = x · Wᵀ + b with an optional fused activation
//! on group-quantised weights, in a vector form for the decoding step
//! (M = 1, memory-bound, every weight read once) and a matrix form for the
//! prompt pass (M > 1, the tile scheme of `linear` with the weights
//! dequantised into the staged slice). `runtime/gpu/kernels/qlinear.metal`
//! states the weight layout and why it was chosen; [`WeightFormat`] and the
//! layout functions below are its host-side statement.
//!
//! A [`QLinear`] is one configuration, weight format, bias, activation and
//! [`Form`], bound to its pipeline. The vector form also takes dense fp32,
//! fp16 and bf16 weights in the row-major layout of `linear`, so that a
//! decoding step at every weight size runs one kernel; the matrix form takes
//! quantised weights only, because `linear` already serves dense ones.
//!
//! # Vector-form measurement
//!
//! `cargo test --offline --release --test kernel_qlinear -- --ignored --nocapture measure_vector`
//! times the vector form on random weights, N = K = 4 096 (one decoder
//! projection) and N = 248 320, K = 4 096 (the lm head of qwen3.5-9b),
//! for each instantiated rows-per-SIMD-group and every format, twenty
//! dispatches per pass, two warm-up passes, the fastest of five timed passes
//! by the GPU time the command buffer reports, as GB/s of weight bytes
//! (codes and parameters) read, the time of one product in brackets. Taken
//! on 2026-11-12 on the reference machine (Apple M2 Max, 38 GPU cores,
//! 400 GB/s nominal, macOS 27.2):
//!
//! | Shape | Format | `r1` | `r2` | `r4` |
//! |---|---|---|---|---|
//! | 4096 × 4096 | bf16 | 367 (0.091 ms) | 398 (0.084 ms) | 416 (0.081 ms) |
//! | 4096 × 4096 | q8 | 285 (0.063 ms) | 414 (0.043 ms) | 653 (0.027 ms) |
//! | 4096 × 4096 | q4 | 156 (0.061 ms) | 227 (0.042 ms) | 338 (0.028 ms) |
//! | 248320 × 4096 | bf16 | 378 (5.384 ms) | 374 (5.435 ms) | 374 (5.443 ms) |
//! | 248320 × 4096 | q8 | 363 (2.973 ms) | 386 (2.801 ms) | 383 (2.825 ms) |
//! | 248320 × 4096 | q4 | 252 (2.274 ms) | 362 (1.580 ms) | 386 (1.482 ms) |
//!
//! What the table says. With one row per SIMD-group the quantised forms
//! are bound by the loads of x, not by the weights (at 4 bits a lane needs
//! eight 16-byte loads of x for one of codes), and the 4-bit lm head reads
//! at 252 GB/s; four rows per SIMD-group ([`VectorRows::R4`], the default)
//! share each chunk of x between the rows and bring every format on the
//! lm-head shape to 374 to 386 GB/s, 94 to 97 % of the nominal bandwidth,
//! so that the 4-bit product takes 1.48 ms where the bf16 one takes 5.44.
//! The 4 096 × 4 096 figures above 400 GB/s are not memory reads: twenty
//! dispatches over the same 33.6 MB (bf16) or 9.4 MB (4 bits) are served
//! from the chip's cache, so those rows show the kernel's own ceiling, not
//! the memory's; the decoding bound of the kernel bench
//! (`tools/kernel-bench`, `PART=generation`) runs the whole model, whose
//! weights exceed any cache, and reports what a token achieves.

use super::super::{Constant, Error, Library, Pass, Pipeline};
use super::linear::{Activation, Tile, WeightDtype};
use super::{Operand, extent};

/// The values of a weight matrix as the kernel reads them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightFormat {
    /// Dense, one row-major N × K table of this type (the vector form only).
    Dense(WeightDtype),
    /// Group-quantised at 8 bits, 8.5 bits per weight with the parameters.
    Q8,
    /// Group-quantised at 4 bits, 4.5 bits per weight with the parameters.
    Q4,
}

impl WeightFormat {
    /// The quantised formats, for the tests.
    pub const QUANTISED: [WeightFormat; 2] = [WeightFormat::Q8, WeightFormat::Q4];

    /// The codes along K that share one scale and one offset.
    pub const GROUP: u32 = 64;

    /// The bytes of one group's parameters: an fp16 scale and an fp16 offset.
    pub const PARAMS_BYTES: usize = 4;

    /// The bits of one code; 0 for a dense format.
    #[must_use]
    pub fn bits(self) -> u32 {
        match self {
            WeightFormat::Dense(_) => 0,
            WeightFormat::Q8 => 8,
            WeightFormat::Q4 => 4,
        }
    }

    /// Whether the format carries codes and group parameters.
    #[must_use]
    pub fn is_quantised(self) -> bool {
        !matches!(self, WeightFormat::Dense(_))
    }

    /// The value of the kernel's `weight_format` constant.
    fn constant(self) -> u32 {
        match self {
            WeightFormat::Dense(dtype) => dtype.constant(),
            WeightFormat::Q8 | WeightFormat::Q4 => self.bits(),
        }
    }

    /// The groups of a row of `k` weights, the last one partial when `k` is
    /// no multiple of the group.
    #[must_use]
    pub fn groups(k: u32) -> u32 {
        k.div_ceil(Self::GROUP)
    }

    /// The bytes of one row of `k` weights: the codes of its whole groups,
    /// or the dense elements.
    #[must_use]
    pub fn row_bytes(self, k: u32) -> usize {
        match self {
            WeightFormat::Dense(dtype) => k as usize * dtype.size(),
            WeightFormat::Q8 | WeightFormat::Q4 => Self::groups(k) as usize * (Self::GROUP * self.bits() / 8) as usize,
        }
    }

    /// The bytes of the weights of an `n` × `k` map: the codes or the dense
    /// table.
    #[must_use]
    pub fn weight_bytes(self, n: u32, k: u32) -> usize {
        n as usize * self.row_bytes(k)
    }

    /// The bytes of the group parameters of an `n` × `k` map; 0 for a dense
    /// format.
    #[must_use]
    pub fn params_bytes(self, n: u32, k: u32) -> usize {
        if self.is_quantised() { n as usize * Self::groups(k) as usize * Self::PARAMS_BYTES } else { 0 }
    }

    /// The bytes a map of this format occupies in all.
    #[must_use]
    pub fn map_bytes(self, n: u32, k: u32) -> usize {
        self.weight_bytes(n, k) + self.params_bytes(n, k)
    }

    /// The name the records use.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            WeightFormat::Dense(WeightDtype::F32) => "fp32",
            WeightFormat::Dense(WeightDtype::F16) => "fp16",
            WeightFormat::Dense(WeightDtype::Bf16) => "bf16",
            WeightFormat::Q8 => "q8",
            WeightFormat::Q4 => "q4",
        }
    }
}

/// The rows of W one SIMD-group of the vector form takes at once, sharing
/// each chunk of x between them; a threadgroup holds
/// [`VectorRows::SIMDGROUPS`] SIMD-groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VectorRows(pub u32);

impl VectorRows {
    /// One row per SIMD-group.
    pub const R1: VectorRows = VectorRows(1);
    /// Two rows per SIMD-group.
    pub const R2: VectorRows = VectorRows(2);
    /// Four rows per SIMD-group.
    pub const R4: VectorRows = VectorRows(4);

    /// Every instantiated value.
    pub const ALL: [VectorRows; 3] = [VectorRows::R1, VectorRows::R2, VectorRows::R4];

    /// The value the measurement in the module header picked.
    pub const DEFAULT: VectorRows = VectorRows::R4;

    /// The SIMD-groups of one threadgroup (`VECTOR_SIMDGROUPS` of the kernel).
    pub const SIMDGROUPS: u32 = 4;

    /// The threads of one threadgroup.
    #[must_use]
    pub fn threads(self) -> u32 {
        32 * Self::SIMDGROUPS
    }

    /// The rows of W one threadgroup takes.
    #[must_use]
    pub fn rows_per_threadgroup(self) -> u32 {
        Self::SIMDGROUPS * self.0
    }

    /// The kernel function's host name.
    #[must_use]
    pub fn function_name(self) -> String {
        format!("qlinear_vector_r{}", self.0)
    }
}

/// Which kernel a pipeline runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    /// M = 1, one SIMD-group per row of W.
    Vector(VectorRows),
    /// Any M, the tile scheme of `linear`; quantised weights only.
    Matrix(Tile),
}

impl Form {
    /// The vector form at the measured rows per threadgroup.
    pub const VECTOR: Form = Form::Vector(VectorRows::DEFAULT);

    /// The matrix form on the tile [`Tile::for_shape`] picks for `m` × `n`.
    #[must_use]
    pub fn matrix_for(m: u32, n: u32) -> Form {
        Form::Matrix(Tile::for_shape(m, n))
    }

    fn function_name(self) -> String {
        match self {
            Form::Vector(rows) => rows.function_name(),
            Form::Matrix(tile) => format!("qlinear_{}", tile.suffix()),
        }
    }

    fn threads(self) -> u32 {
        match self {
            Form::Vector(rows) => rows.threads(),
            Form::Matrix(tile) => tile.threads(),
        }
    }
}

/// The tiles the matrix form instantiates: the two `Tile::for_shape` picks
/// between.
pub const MATRIX_TILES: [Tile; 2] = [Tile::T32X32, Tile::DEFAULT];

/// The rows, columns and row strides of one product: `x` is `m` rows of `k`
/// at stride `ldx`, `w` is `n` rows of `k` in the format's layout (rows back
/// to back, each of [`WeightFormat::row_bytes`]), `y` is `m` rows of `n` at
/// stride `ldy`. Strides are in elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QLinearShape {
    /// Rows of `x` and `y`; 1 for the vector form.
    pub m: u32,
    /// Rows of `w`, columns of `y`.
    pub n: u32,
    /// Columns of `x` and `w`.
    pub k: u32,
    /// Row stride of `x`.
    pub ldx: u32,
    /// Row stride of `y`.
    pub ldy: u32,
}

impl QLinearShape {
    /// The shape of operands that hold their rows back to back.
    #[must_use]
    pub fn packed(m: u32, n: u32, k: u32) -> Self {
        QLinearShape { m, n, k, ldx: k, ldy: n }
    }

    fn check(&self) -> Result<(), Error> {
        if self.m == 0 || self.n == 0 || self.k == 0 {
            return Err(Error::new(format!("an empty product: m {}, n {}, k {}", self.m, self.n, self.k)));
        }
        if self.ldx < self.k || self.ldy < self.n {
            return Err(Error::new(format!(
                "a stride below its row length: ldx {} for k {}, ldy {} for n {}",
                self.ldx, self.k, self.ldy, self.n
            )));
        }
        Ok(())
    }
}

/// The shape as the kernel reads it (`QLinearShape` of `qlinear.metal`).
#[repr(C)]
#[derive(Clone, Copy)]
struct ShapeArguments {
    m: u32,
    n: u32,
    k: u32,
    groups: u32,
    ldx: u32,
    ldy: u32,
    x_vector_loads: u32,
    w_vector_loads: u32,
}

/// The operands of one dispatch. `params` is given exactly for a quantised
/// format, `bias` exactly when the configuration has one.
#[derive(Debug, Clone, Copy)]
pub struct QLinearOperands<'a> {
    /// The input, `m` rows of `k`.
    pub x: Operand<'a>,
    /// The codes, or the dense table.
    pub w: Operand<'a>,
    /// The group parameters.
    pub params: Option<Operand<'a>>,
    /// The bias, `n` values.
    pub bias: Option<Operand<'a>>,
    /// The output, `m` rows of `n`.
    pub y: Operand<'a>,
}

/// One configuration of the routine with its pipeline.
#[derive(Debug, Clone, Copy)]
pub struct QLinear<'library> {
    pipeline: Pipeline<'library>,
    format: WeightFormat,
    has_bias: bool,
    activation: Activation,
    form: Form,
}

impl<'library> QLinear<'library> {
    /// The pipeline for `format` weights, with or without a bias, with
    /// `activation`, in `form`. Fails for the matrix form on a dense format
    /// (`linear` serves it) and on a tile or a row count the source does not
    /// instantiate, with the library's message naming the function.
    pub fn new(
        library: &'library Library,
        format: WeightFormat,
        has_bias: bool,
        activation: Activation,
        form: Form,
    ) -> Result<Self, Error> {
        if let (Form::Matrix(_), WeightFormat::Dense(dtype)) = (form, format) {
            return Err(Error::new(format!(
                "the matrix form of qlinear takes quantised weights; {dtype:?} weights are the linear routine's"
            )));
        }
        let constants =
            [Constant::U32(0, format.constant()), Constant::Bool(1, has_bias), Constant::U32(2, activation.constant())];
        let pipeline = library.pipeline(&form.function_name(), &constants)?;
        if pipeline.max_threads_per_threadgroup() < form.threads() {
            return Err(Error::new(format!(
                "{} needs {} threads per threadgroup, the pipeline allows {}",
                form.function_name(),
                form.threads(),
                pipeline.max_threads_per_threadgroup()
            )));
        }
        Ok(QLinear { pipeline, format, has_bias, activation, form })
    }

    /// The weight format the pipeline was made for.
    #[must_use]
    pub fn format(&self) -> WeightFormat {
        self.format
    }

    /// The form the pipeline was made for.
    #[must_use]
    pub fn form(&self) -> Form {
        self.form
    }

    /// The activation the pipeline was made for.
    #[must_use]
    pub fn activation(&self) -> Activation {
        self.activation
    }

    /// Whether the pipeline adds a bias.
    #[must_use]
    pub fn has_bias(&self) -> bool {
        self.has_bias
    }

    /// Encodes y = x · Wᵀ + b into `pass`. Each operand is checked against
    /// the shape, the format and its buffer's length before anything is
    /// encoded; the vector form refuses a shape with more than one row.
    pub fn encode(&self, pass: &mut Pass, shape: &QLinearShape, operands: &QLinearOperands<'_>) -> Result<(), Error> {
        shape.check()?;
        if matches!(self.form, Form::Vector(_)) && shape.m != 1 {
            return Err(Error::new(format!("the vector form takes one row of x, the shape has {}", shape.m)));
        }
        super::norm::given_exactly("bias", operands.bias.is_some(), self.has_bias)?;
        super::norm::given_exactly("params", operands.params.is_some(), self.format.is_quantised())?;
        operands.x.check_aligned("x", extent(shape.m, shape.k, shape.ldx), 4)?;
        operands.y.check_aligned("y", extent(shape.m, shape.n, shape.ldy), 4)?;
        let weight_bytes = self.format.weight_bytes(shape.n, shape.k);
        operands.w.check("w", weight_bytes, 1)?;
        if !operands.w.offset.is_multiple_of(16) {
            return Err(Error::new(format!(
                "operand w starts at offset {}, which is not a multiple of 16",
                operands.w.offset
            )));
        }
        if let WeightFormat::Dense(_) = self.format
            && u32::try_from(weight_bytes).is_err()
        {
            return Err(Error::new(format!(
                "a dense table of {weight_bytes} bytes exceeds the 4 GiB the vector form addresses"
            )));
        }
        if let Some(params) = operands.params {
            let words = shape.n as usize * WeightFormat::groups(shape.k) as usize;
            params.check_aligned("params", words, WeightFormat::PARAMS_BYTES)?;
        }
        if let Some(bias) = operands.bias {
            bias.check_aligned("bias", shape.n as usize, 4)?;
        }
        // The kernels read four elements of x and sixteen bytes of a dense W
        // at once only where every such read is aligned to 16 bytes.
        let x_vector_loads = shape.ldx.is_multiple_of(4) && operands.x.offset.is_multiple_of(16);
        let w_vector_loads = match self.format {
            WeightFormat::Dense(_) => self.format.row_bytes(shape.k).is_multiple_of(16),
            WeightFormat::Q8 | WeightFormat::Q4 => true,
        };
        let arguments = ShapeArguments {
            m: shape.m,
            n: shape.n,
            k: shape.k,
            groups: WeightFormat::groups(shape.k),
            ldx: shape.ldx,
            ldy: shape.ldy,
            x_vector_loads: u32::from(x_vector_loads),
            w_vector_loads: u32::from(w_vector_loads),
        };

        pass.set_pipeline(self.pipeline)?;
        pass.set_buffer(0, operands.x.buffer, operands.x.offset)?;
        pass.set_buffer(1, operands.w.buffer, operands.w.offset)?;
        if let Some(params) = operands.params {
            pass.set_buffer(2, params.buffer, params.offset)?;
        }
        if let Some(bias) = operands.bias {
            pass.set_buffer(3, bias.buffer, bias.offset)?;
        }
        pass.set_buffer(4, operands.y.buffer, operands.y.offset)?;
        pass.set_bytes(5, &arguments)?;
        match self.form {
            Form::Vector(rows) => {
                // A SIMD-group whose rows lie beyond n returns whole, so the
                // grid is whole threadgroups.
                let groups = shape.n.div_ceil(rows.rows_per_threadgroup());
                pass.dispatch_threads((groups * rows.threads(), 1, 1), (rows.threads(), 1, 1))
            }
            Form::Matrix(tile) => {
                let tiles_n = shape.n.div_ceil(tile.n);
                let tiles_m = shape.m.div_ceil(tile.m);
                let threads = tile.threads();
                pass.dispatch_threads((tiles_n * threads, tiles_m, 1), (threads, 1, 1))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_layout_counts_groups_rows_and_bytes() {
        assert_eq!(WeightFormat::groups(64), 1);
        assert_eq!(WeightFormat::groups(65), 2);
        assert_eq!(WeightFormat::groups(1), 1);
        assert_eq!(WeightFormat::Q4.row_bytes(64), 32);
        assert_eq!(WeightFormat::Q4.row_bytes(100), 64, "two groups of 32 bytes");
        assert_eq!(WeightFormat::Q8.row_bytes(100), 128);
        assert_eq!(WeightFormat::Dense(WeightDtype::Bf16).row_bytes(100), 200);
        assert_eq!(WeightFormat::Q4.params_bytes(3, 100), 3 * 2 * 4);
        assert_eq!(WeightFormat::Dense(WeightDtype::F32).params_bytes(3, 100), 0);
        assert_eq!(WeightFormat::Q8.map_bytes(4096, 4096), 4096 * 4096 + 4096 * 64 * 4);
        assert_eq!(WeightFormat::Q4.bits(), 4);
        assert_eq!(WeightFormat::Q4.constant(), 4);
        assert_eq!(WeightFormat::Dense(WeightDtype::Bf16).constant(), 2);
        assert_eq!(WeightFormat::Q8.name(), "q8");
    }

    #[test]
    fn forms_name_their_kernel_functions() {
        assert_eq!(Form::VECTOR.function_name(), "qlinear_vector_r4");
        assert_eq!(Form::Vector(VectorRows::R2).threads(), 128);
        assert_eq!(VectorRows::R2.rows_per_threadgroup(), 8);
        assert_eq!(Form::Matrix(Tile::DEFAULT).function_name(), "qlinear_64x64x32_4x2");
        assert_eq!(Form::matrix_for(1, 1), Form::Matrix(Tile::T32X32));
        assert!(MATRIX_TILES.contains(&Tile::for_shape(512, 4096)));
    }

    #[test]
    fn a_shape_checks_its_strides() {
        assert!(QLinearShape::packed(1, 1, 1).check().is_ok());
        assert!(QLinearShape::packed(0, 1, 1).check().is_err());
        assert!(QLinearShape { m: 2, n: 3, k: 4, ldx: 3, ldy: 3 }.check().is_err());
    }
}

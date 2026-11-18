//! The `linear` routine: y = x · Wᵀ + b with an optional fused activation,
//! on SIMD-group matrix functions (`runtime/gpu/kernels/linear.metal`, whose
//! header states the operand layout, the activation precision and the
//! availability of the functions on the M1's GPU family).
//!
//! A [`Linear`] is one configuration, weight type, bias, activation and tile,
//! bound to its pipeline; the library caches the pipeline, so making the same
//! configuration twice compiles nothing. [`Linear::encode`] checks the shape
//! against the operands and encodes one dispatch into a pass.
//!
//! # Tile measurement
//!
//! `cargo test --offline --release --test kernel_linear -- --ignored --nocapture measure_tiles`
//! times every instantiated tile on the shapes of the encoder models of
//! `bench/models.toml` (hidden sizes 384, 768 and 1024 with their feed-forward
//! sizes), fp32 weights, no bias, no activation, M = 512 rows (one request's
//! worth of packed tokens) and M = 128, twenty dispatches per pass, two
//! warm-up passes, the fastest of five timed passes by the GPU time the
//! command buffer reports. Taken on 2026-11-12 on the reference machine
//! (Apple M2 Max, 38 GPU cores, macOS 27.2); the figures are GFLOP/s, the
//! time of one product stands beside the best tile. A tile is named as its
//! kernel function is, `<TM>x<TN>x<TK>_<SIMD-group rows>x<cols>`.
//!
//! | M | K → N | `32x32x32_2x2` | `32x64x32_2x2` | `64x32x32_2x2` | `64x64x16_2x2` | `64x64x32_2x2` | `64x64x32_4x2` | best |
//! |---|---|---|---|---|---|---|---|---|
//! | 128 | 384 → 384 | 448 | 441 | 1081 | 731 | 704 | 996 | `64x32x32_2x2` (0.035 ms) |
//! | 128 | 384 → 1536 | 3704 | 3094 | 3270 | 2405 | 2165 | 3076 | `32x32x32_2x2` (0.041 ms) |
//! | 128 | 1536 → 384 | 1476 | 1131 | 1161 | 785 | 744 | 1063 | `32x32x32_2x2` (0.102 ms) |
//! | 128 | 768 → 768 | 2459 | 1809 | 1935 | 1484 | 1458 | 2072 | `32x32x32_2x2` (0.061 ms) |
//! | 128 | 768 → 3072 | 4201 | 3396 | 3462 | 4053 | 4085 | 4949 | `64x64x32_4x2` (0.122 ms) |
//! | 128 | 3072 → 768 | 2465 | 1776 | 1806 | 1291 | 1232 | 1938 | `32x32x32_2x2` (0.245 ms) |
//! | 128 | 1024 → 1024 | 3039 | 2432 | 2625 | 2039 | 1951 | 2748 | `32x32x32_2x2` (0.088 ms) |
//! | 128 | 1024 → 4096 | 4625 | 4044 | 4199 | 4802 | 5031 | 4463 | `64x64x32_2x2` (0.213 ms) |
//! | 128 | 4096 → 1024 | 3058 | 2442 | 2406 | 1723 | 1669 | 2602 | `32x32x32_2x2` (0.351 ms) |
//! | 512 | 384 → 384 | 3720 | 3093 | 3268 | 2395 | 2414 | 3073 | `32x32x32_2x2` (0.041 ms) |
//! | 512 | 384 → 1536 | 4790 | 4292 | 4416 | 4281 | 4381 | 5081 | `64x64x32_4x2` (0.119 ms) |
//! | 512 | 1536 → 384 | 3956 | 3301 | 3492 | 2561 | 2559 | 3276 | `32x32x32_2x2` (0.153 ms) |
//! | 512 | 768 → 768 | 4170 | 3576 | 3695 | 4154 | 4304 | 5046 | `64x64x32_4x2` (0.120 ms) |
//! | 512 | 768 → 3072 | 5140 | 4950 | 5150 | 5207 | 5471 | 5715 | `64x64x32_4x2` (0.423 ms) |
//! | 512 | 3072 → 768 | 4300 | 3375 | 3470 | 4321 | 4473 | 5281 | `64x64x32_4x2` (0.457 ms) |
//! | 512 | 1024 → 1024 | 4675 | 4087 | 4284 | 4901 | 5223 | 4657 | `64x64x32_2x2` (0.206 ms) |
//! | 512 | 1024 → 4096 | 5306 | 5135 | 5347 | 5301 | 5544 | 5788 | `64x64x32_4x2` (0.742 ms) |
//! | 512 | 4096 → 1024 | 4760 | 4155 | 4363 | 5021 | 5338 | 4533 | `64x64x32_2x2` (0.805 ms) |
//!
//! What the table says. A product that fills the GPU, 96 or more 64 × 64
//! tiles (M = 512 with N ≥ 768, M = 128 with N ≥ 3072), runs fastest on the
//! 64 × 64 tiles: `64x64x32_4x2` leads on six of those nine shapes and
//! `64x64x32_2x2` on three, the two within 12 % of each other. A product with
//! fewer tiles runs fastest on `32x32x32_2x2`, by up to 1.5 ×, because the
//! smaller tiles give the 38 cores enough threadgroups. A step of 16 along K
//! gains nothing over 32, and the 32 × 64 and 64 × 32 tiles lead nowhere but
//! on the smallest product. So [`Tile::for_shape`] picks `64x64x32_4x2`
//! ([`Tile::DEFAULT`]) from [`Tile::FILLING_TILES`] 64 × 64 tiles on and
//! `32x32x32_2x2` below; the threshold is the reference machine's and a
//! machine with fewer cores would cross it earlier. Every measured tile stays
//! instantiated so the measurement can be repeated on another machine. The
//! fragment loops of the kernel are unrolled in full: before that, the 4 × 4
//! accumulators of a 32 × 32 SIMD-group part spilled and the 64 × 64 tiles
//! ran at a fifth of the speed above.

use super::super::variants;
use super::super::{Constant, Error, Library, Pass, Pipeline};
use super::{Operand, Precision};

/// The type of the weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightDtype {
    /// IEEE 754 binary32.
    F32,
    /// IEEE 754 binary16.
    F16,
    /// bfloat16: the upper half of a binary32.
    Bf16,
}

impl WeightDtype {
    /// The size of one weight in bytes.
    #[must_use]
    pub fn size(self) -> usize {
        match self {
            WeightDtype::F32 => 4,
            WeightDtype::F16 | WeightDtype::Bf16 => 2,
        }
    }

    /// The value of the kernels' dtype function constant (`DTYPE_*` of
    /// `common.metal`); the embedding routine shares it.
    pub(crate) fn constant(self) -> u32 {
        match self {
            WeightDtype::F32 => 0,
            WeightDtype::F16 => 1,
            WeightDtype::Bf16 => 2,
        }
    }
}

/// The activation fused into the product's epilogue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    /// The plain product.
    None,
    /// GELU in its erf form, `0.5 x (1 + erf(x / √2))`; BERT and XLM-RoBERTa.
    Gelu,
    /// GELU in its tanh form, `0.5 x (1 + tanh(√(2/π) (x + 0.044715 x³)))`.
    GeluTanh,
    /// `max(x, 0)`.
    Relu,
    /// `x · sigmoid(x)`; the decoders' gate.
    Silu,
    /// `tanh(x)`; the dense stage of a sequence-classification head
    /// (`crate::model::heads`).
    Tanh,
}

impl Activation {
    /// Every activation, for the tests.
    pub const ALL: [Activation; 6] = [
        Activation::None,
        Activation::Gelu,
        Activation::GeluTanh,
        Activation::Relu,
        Activation::Silu,
        Activation::Tanh,
    ];

    /// The value of the kernels' activation function constant; the
    /// `gated_mlp` and `gated_activation` routines share it.
    pub(crate) fn constant(self) -> u32 {
        match self {
            Activation::None => 0,
            Activation::Gelu => 1,
            Activation::GeluTanh => 2,
            Activation::Relu => 3,
            Activation::Silu => 4,
            Activation::Tanh => 5,
        }
    }
}

/// The rows, columns and row strides of one product: `x` is `m` rows of `k`
/// at stride `ldx`, `w` is `n` rows of `k` at stride `ldw` (one row per
/// output, the layout of a `torch.nn.Linear` weight), `y` is `m` rows of `n` at stride `ldy`. Strides
/// are in elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearShape {
    /// Rows of `x` and `y`.
    pub m: u32,
    /// Rows of `w`, columns of `y`.
    pub n: u32,
    /// Columns of `x` and `w`.
    pub k: u32,
    /// Row stride of `x`.
    pub ldx: u32,
    /// Row stride of `w`.
    pub ldw: u32,
    /// Row stride of `y`.
    pub ldy: u32,
}

impl LinearShape {
    /// The shape of operands that hold their rows back to back.
    #[must_use]
    pub fn packed(m: u32, n: u32, k: u32) -> Self {
        LinearShape { m, n, k, ldx: k, ldw: k, ldy: n }
    }

    pub(crate) fn check(&self) -> Result<(), Error> {
        if self.m == 0 || self.n == 0 || self.k == 0 {
            return Err(Error::new(format!("an empty product: m {}, n {}, k {}", self.m, self.n, self.k)));
        }
        if self.ldx < self.k || self.ldw < self.k || self.ldy < self.n {
            return Err(Error::new(format!(
                "a stride below its row length: ldx {} for k {}, ldw {} for k {}, ldy {} for n {}",
                self.ldx, self.k, self.ldw, self.k, self.ldy, self.n
            )));
        }
        Ok(())
    }

    /// The elements an operand of `rows` rows of `columns` at `stride` spans.
    pub(crate) fn extent(rows: u32, columns: u32, stride: u32) -> usize {
        (rows as usize - 1) * stride as usize + columns as usize
    }
}

/// The shape as the kernel reads it (`LinearShape` of `linear.metal`).
#[repr(C)]
#[derive(Clone, Copy)]
struct ShapeArguments {
    m: u32,
    n: u32,
    k: u32,
    ldx: u32,
    ldw: u32,
    ldy: u32,
    vector_loads: u32,
}

/// A tile shape the kernel source instantiates: the rows and columns of `y`
/// one threadgroup computes, its step along `k`, and the SIMD-groups of the
/// threadgroup as rows times columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tile {
    /// Rows of `y` per threadgroup.
    pub m: u32,
    /// Columns of `y` per threadgroup.
    pub n: u32,
    /// The step along `k`.
    pub k: u32,
    /// SIMD-groups along the rows.
    pub simdgroup_rows: u32,
    /// SIMD-groups along the columns.
    pub simdgroup_cols: u32,
}

impl Tile {
    /// 32 × 32 of `y`, 128 threads, 16 × 16 per SIMD-group.
    pub const T32X32: Tile = Tile { m: 32, n: 32, k: 32, simdgroup_rows: 2, simdgroup_cols: 2 };
    /// 32 × 64 of `y`, 128 threads, 16 × 32 per SIMD-group.
    pub const T32X64: Tile = Tile { m: 32, n: 64, k: 32, simdgroup_rows: 2, simdgroup_cols: 2 };
    /// 64 × 32 of `y`, 128 threads, 32 × 16 per SIMD-group.
    pub const T64X32: Tile = Tile { m: 64, n: 32, k: 32, simdgroup_rows: 2, simdgroup_cols: 2 };
    /// 64 × 64 of `y` with a step of 16, 128 threads, 32 × 32 per SIMD-group.
    pub const T64X64K16: Tile = Tile { m: 64, n: 64, k: 16, simdgroup_rows: 2, simdgroup_cols: 2 };
    /// 64 × 64 of `y`, 128 threads, 32 × 32 per SIMD-group.
    pub const T64X64: Tile = Tile { m: 64, n: 64, k: 32, simdgroup_rows: 2, simdgroup_cols: 2 };
    /// 64 × 64 of `y`, 256 threads, 16 × 32 per SIMD-group.
    pub const T64X64S8: Tile = Tile { m: 64, n: 64, k: 32, simdgroup_rows: 4, simdgroup_cols: 2 };

    /// Every tile the kernel source instantiates.
    pub const ALL: [Tile; 6] =
        [Tile::T32X32, Tile::T32X64, Tile::T64X32, Tile::T64X64K16, Tile::T64X64, Tile::T64X64S8];

    /// The tile the measurement in the module header picked for a product
    /// that fills the GPU.
    pub const DEFAULT: Tile = Tile::T64X64S8;

    /// The number of 64 × 64 tiles from which [`Tile::for_shape`] picks
    /// [`Tile::DEFAULT`]; measured on the reference machine (module header).
    pub const FILLING_TILES: u32 = 96;

    /// The tile the measurement picks for a product of `m` rows and `n`
    /// columns: [`Tile::DEFAULT`] when the product has [`Tile::FILLING_TILES`]
    /// tiles of 64 × 64 or more, [`Tile::T32X32`] below.
    #[must_use]
    pub fn for_shape(m: u32, n: u32) -> Tile {
        let tiles = u64::from(m.div_ceil(64)) * u64::from(n.div_ceil(64));
        if tiles >= u64::from(Tile::FILLING_TILES) { Tile::DEFAULT } else { Tile::T32X32 }
    }

    /// The threads of one threadgroup.
    #[must_use]
    pub fn threads(&self) -> u32 {
        32 * self.simdgroup_rows * self.simdgroup_cols
    }

    /// The kernel function's host name for fp32 activations.
    #[must_use]
    pub fn function_name(&self) -> String {
        self.function_name_for(Precision::F32)
    }

    /// The kernel function's host name for `precision` activations: the
    /// fp32 name with [`Precision::suffix`].
    #[must_use]
    pub fn function_name_for(&self, precision: Precision) -> String {
        format!("linear_{}{}", self.suffix(), precision.suffix())
    }

    /// The tile's part of a kernel function's host name,
    /// `<TM>x<TN>x<TK>_<SGR>x<SGC>`; the `gated_mlp` routine names its
    /// tiles with the same suffix.
    #[must_use]
    pub fn suffix(&self) -> String {
        format!("{}x{}x{}_{}x{}", self.m, self.n, self.k, self.simdgroup_rows, self.simdgroup_cols)
    }
}

/// The two tiles a model's forward takes (`linear_small` and
/// `linear_large` of `linear.metal`), whose shapes are a kernel variant's
/// tunables (`gpu::variants`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileRole {
    /// Below the filling threshold; at the M2 defaults [`Tile::T32X32`].
    Small,
    /// From the filling threshold on; at the M2 defaults [`Tile::DEFAULT`].
    Large,
}

impl TileRole {
    /// The kernel function's host name for `precision` activations.
    fn function_name_for(self, precision: Precision) -> String {
        let base = match self {
            TileRole::Small => "linear_small",
            TileRole::Large => "linear_large",
        };
        format!("{base}{}", precision.suffix())
    }
}

impl Tile {
    /// The shape of `role`'s tile in `library`, from its tunables.
    pub fn for_role(library: &Library, role: TileRole) -> Result<Tile, Error> {
        let [m, n, k, simdgroup_rows, simdgroup_cols] = match role {
            TileRole::Small => [
                variants::LINEAR_SMALL_TM,
                variants::LINEAR_SMALL_TN,
                variants::LINEAR_SMALL_TK,
                variants::LINEAR_SMALL_SGR,
                variants::LINEAR_SMALL_SGC,
            ],
            TileRole::Large => [
                variants::LINEAR_LARGE_TM,
                variants::LINEAR_LARGE_TN,
                variants::LINEAR_LARGE_TK,
                variants::LINEAR_LARGE_SGR,
                variants::LINEAR_LARGE_SGC,
            ],
        }
        .map(|name| library.tunable(name));
        Ok(Tile { m: m?, n: n?, k: k?, simdgroup_rows: simdgroup_rows?, simdgroup_cols: simdgroup_cols? })
    }
}

/// The rule that picks a product's tile role in one library: the large tile
/// when the product has at least `tiles` large tiles, the small one below;
/// at the M2 defaults the rule of [`Tile::for_shape`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Filling {
    large: Tile,
    tiles: u32,
}

impl Filling {
    /// The rule of `library`, from its tunables.
    pub fn of(library: &Library) -> Result<Filling, Error> {
        Ok(Filling {
            large: Tile::for_role(library, TileRole::Large)?,
            tiles: library.tunable(variants::LINEAR_FILLING_TILES)?,
        })
    }

    /// The role a product of `m` rows and `n` columns takes.
    #[must_use]
    pub fn role(&self, m: u32, n: u32) -> TileRole {
        let tiles = u64::from(m.div_ceil(self.large.m)) * u64::from(n.div_ceil(self.large.n));
        if tiles >= u64::from(self.tiles) { TileRole::Large } else { TileRole::Small }
    }
}

/// One configuration of the routine with its pipeline.
#[derive(Debug, Clone, Copy)]
pub struct Linear<'library> {
    pipeline: Pipeline<'library>,
    tile: Tile,
    dtype: WeightDtype,
    has_bias: bool,
    activation: Activation,
    precision: Precision,
}

impl<'library> Linear<'library> {
    /// The pipeline for `dtype` weights, with or without a bias, with
    /// `activation`, on `tile`, over fp32 activations. Fails on a tile the
    /// source does not instantiate, with the library's message naming the
    /// function.
    pub fn new(
        library: &'library Library,
        dtype: WeightDtype,
        has_bias: bool,
        activation: Activation,
        tile: Tile,
    ) -> Result<Self, Error> {
        Self::with_precision(library, dtype, has_bias, activation, tile, Precision::F32)
    }

    /// [`Linear::new`] over activations of `precision`: `x` and `y` are
    /// read and written in that type, the product accumulates in fp32.
    pub fn with_precision(
        library: &'library Library,
        dtype: WeightDtype,
        has_bias: bool,
        activation: Activation,
        tile: Tile,
        precision: Precision,
    ) -> Result<Self, Error> {
        Self::named(library, dtype, has_bias, activation, tile, &tile.function_name_for(precision), precision)
    }

    /// [`Linear::with_precision`] on `role`'s tile of `library`, the
    /// tile a kernel variant shapes (`gpu::variants`).
    pub fn for_role(
        library: &'library Library,
        dtype: WeightDtype,
        has_bias: bool,
        activation: Activation,
        role: TileRole,
        precision: Precision,
    ) -> Result<Self, Error> {
        let tile = Tile::for_role(library, role)?;
        Self::named(library, dtype, has_bias, activation, tile, &role.function_name_for(precision), precision)
    }

    fn named(
        library: &'library Library,
        dtype: WeightDtype,
        has_bias: bool,
        activation: Activation,
        tile: Tile,
        name: &str,
        precision: Precision,
    ) -> Result<Self, Error> {
        let constants =
            [Constant::U32(0, dtype.constant()), Constant::Bool(1, has_bias), Constant::U32(2, activation.constant())];
        let pipeline = library.pipeline(name, &constants)?;
        if pipeline.max_threads_per_threadgroup() < tile.threads() {
            return Err(Error::new(format!(
                "the tile {name} needs {} threads per threadgroup, the pipeline allows {}",
                tile.threads(),
                pipeline.max_threads_per_threadgroup()
            )));
        }
        Ok(Linear { pipeline, tile, dtype, has_bias, activation, precision })
    }

    /// The activation type the pipeline was made for.
    #[must_use]
    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// The tile the pipeline was made for.
    #[must_use]
    pub fn tile(&self) -> Tile {
        self.tile
    }

    /// The weight type the pipeline was made for.
    #[must_use]
    pub fn dtype(&self) -> WeightDtype {
        self.dtype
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

    /// Encodes y = x · Wᵀ + b into `pass`. `bias` is given exactly when the
    /// configuration has one; each operand is checked against the shape and
    /// its buffer's length before anything is encoded.
    pub fn encode(
        &self,
        pass: &mut Pass,
        shape: &LinearShape,
        x: Operand<'_>,
        w: Operand<'_>,
        bias: Option<Operand<'_>>,
        y: Operand<'_>,
    ) -> Result<(), Error> {
        shape.check()?;
        if bias.is_some() != self.has_bias {
            return Err(Error::new(if self.has_bias {
                "the pipeline adds a bias and none was given"
            } else {
                "a bias was given to a pipeline made without one"
            }));
        }
        let element = self.precision.size();
        x.check("x", LinearShape::extent(shape.m, shape.k, shape.ldx), element)?;
        w.check("w", LinearShape::extent(shape.n, shape.k, shape.ldw), self.dtype.size())?;
        y.check("y", LinearShape::extent(shape.m, shape.n, shape.ldy), element)?;
        if let Some(bias) = bias {
            bias.check("bias", shape.n as usize, 4)?;
            if !bias.offset.is_multiple_of(4) {
                return Err(Error::new("the bias offset is not a multiple of 4 bytes"));
            }
        }
        if !x.offset.is_multiple_of(element)
            || !w.offset.is_multiple_of(self.dtype.size())
            || !y.offset.is_multiple_of(element)
        {
            return Err(Error::new("an operand offset is not a multiple of its element size"));
        }
        // The kernel reads four elements at once only where every such read is
        // aligned to 16 bytes.
        let vector_loads = shape.ldx.is_multiple_of(4)
            && shape.ldw.is_multiple_of(4)
            && x.offset.is_multiple_of(16)
            && w.offset.is_multiple_of(16);
        let arguments = ShapeArguments {
            m: shape.m,
            n: shape.n,
            k: shape.k,
            ldx: shape.ldx,
            ldw: shape.ldw,
            ldy: shape.ldy,
            vector_loads: u32::from(vector_loads),
        };

        pass.set_pipeline(self.pipeline)?;
        pass.set_buffer(0, x.buffer, x.offset)?;
        pass.set_buffer(1, w.buffer, w.offset)?;
        if let Some(bias) = bias {
            pass.set_buffer(2, bias.buffer, bias.offset)?;
        }
        pass.set_buffer(3, y.buffer, y.offset)?;
        pass.set_bytes(4, &arguments)?;
        let tiles_n = shape.n.div_ceil(self.tile.n);
        let tiles_m = shape.m.div_ceil(self.tile.m);
        let threads = self.tile.threads();
        // Every threadgroup is whole: the grid is the threadgroups times their size.
        pass.dispatch_threads((tiles_n * threads, tiles_m, 1), (threads, 1, 1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_name_their_kernel_functions() {
        assert_eq!(Tile::T64X64.function_name(), "linear_64x64x32_2x2");
        assert_eq!(Tile::T64X64S8.function_name(), "linear_64x64x32_4x2");
        assert_eq!(Tile::T32X32.function_name_for(Precision::F16), "linear_32x32x32_2x2_f16");
        assert_eq!(Tile::T64X64S8.threads(), 256);
        assert!(Tile::ALL.contains(&Tile::DEFAULT));
    }

    #[test]
    fn the_tile_for_a_shape_follows_the_measurement() {
        assert_eq!(Tile::for_shape(512, 384), Tile::T32X32, "48 tiles");
        assert_eq!(Tile::for_shape(128, 1536), Tile::T32X32, "48 tiles");
        assert_eq!(Tile::for_shape(512, 768), Tile::DEFAULT, "96 tiles");
        assert_eq!(Tile::for_shape(128, 3072), Tile::DEFAULT, "96 tiles");
        assert_eq!(Tile::for_shape(1, 1), Tile::T32X32);
        assert_eq!(Tile::for_shape(u32::MAX, u32::MAX), Tile::DEFAULT);
    }

    #[test]
    fn a_shape_checks_its_strides() {
        assert!(LinearShape::packed(1, 1, 1).check().is_ok());
        assert!(LinearShape::packed(0, 1, 1).check().is_err());
        assert!(LinearShape { m: 2, n: 3, k: 4, ldx: 3, ldw: 4, ldy: 3 }.check().is_err());
        assert_eq!(LinearShape::extent(3, 4, 10), 24);
    }
}

//! The `gated_mlp` routine: `y = act(x · Wgᵀ) · (x · Wuᵀ)`, the gate and up
//! products of a decoder's gated feed-forward block, the activation on the
//! gate and the element-wise product in one dispatch
//! (`runtime/gpu/kernels/mlp.metal`, whose header states the operand layout,
//! the tile scheme and why the down product stays a `linear` dispatch).
//!
//! A [`GatedMlp`] is one weight type, one activation and one [`Tile`] over
//! one activation type, bound to its pipeline. The own Qwen3 decoder path
//! of plan step 41 dispatched it between its post-attention norm and its
//! `down_proj` product until layer plan step 15 removed that path; no model
//! path dispatches it since, and `runtime/tests/kernel_decoder.rs` keeps it
//! tested.
//!
//! # The measurement that chose the fused form
//!
//! `cargo test --offline --release --test kernel_decoder -- --ignored --nocapture measure_gated_mlp`
//! times the block's two forms on random bf16 weights at the Qwen3
//! embedder's shape (k = 1 024, n = 3 072) over the rows of its packed
//! batches, each form in one command buffer, two warm-up passes and the
//! fastest of five timed passes by the GPU time the command buffer reports:
//! the fused kernel against two `linear` dispatches (the gate product with
//! the fused `SiLU`, the up product beside it in one `2n`-wide buffer) and
//! the in-place `gated_activation` over the pair. The figures stand in
//! [`GatedMlp::TILES`]'s doc comment, taken on the reference machine on
//! 2026-11-13, and [`GatedMlp::MEASURED`] is the tile they picked.

use super::super::{Constant, Error, Library, Pass, Pipeline};
use super::linear::{Activation, LinearShape, Tile, WeightDtype};
use super::{Operand, Precision};

/// The shape as the kernel reads it (`GatedMlpShape` of `mlp.metal`).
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

/// One configuration of the routine with its pipeline.
#[derive(Debug, Clone, Copy)]
pub struct GatedMlp<'library> {
    pipeline: Pipeline<'library>,
    tile: Tile,
    dtype: WeightDtype,
    activation: Activation,
    precision: Precision,
}

impl<'library> GatedMlp<'library> {
    /// The tiles the kernel source instantiates: the two [`Tile::for_shape`]
    /// picks for `linear` and each with a step of 16 along `k`. Measured on
    /// 2026-11-13 on the reference machine (Apple M2 Max, 38 GPU cores,
    /// macOS 27.2) at k = 1 024 and n = 3 072 (the Qwen3 embedder's block),
    /// bf16 weights, fp32 activations, the fused kernel on each tile against
    /// the two `linear` products on the tile `Tile::for_shape` picks and the
    /// in-place gate (module header); GPU time of one block, the ratio of
    /// the fused form to the separate one in brackets:
    ///
    /// | Rows | Separate | `32x32x32` | `32x32x16` | `64x64x32` | `64x64x16` |
    /// |---|---|---|---|---|---|
    /// | 16 | 0.167 ms | 0.400 (2.40) | 0.361 (2.17) | 0.963 (5.78) | 0.626 (3.76) |
    /// | 64 | 0.220 ms | 0.242 (1.10) | 0.161 (0.73) | 0.342 (1.56) | 0.210 (0.96) |
    /// | 128 | 0.332 ms | 0.385 (1.16) | 0.294 (0.88) | 0.498 (1.50) | 0.346 (1.04) |
    /// | 256 | 0.635 ms | 0.654 (1.03) | 0.511 (0.80) | 0.953 (1.50) | 0.591 (0.93) |
    /// | 512 | 1.161 ms | 1.227 (1.06) | 0.988 (0.85) | 1.711 (1.47) | 1.092 (0.94) |
    /// | 1 024 | 2.163 ms | 2.390 (1.10) | 1.946 (0.90) | 3.256 (1.51) | 2.039 (0.94) |
    /// | 2 048 | 4.268 ms | 4.775 (1.12) | 3.842 (0.90) | 6.495 (1.52) | 3.979 (0.93) |
    /// | 4 096 | 8.508 ms | 9.474 (1.11) | 7.617 (0.90) | 12.842 (1.51) | 7.851 (0.92) |
    ///
    /// What the table says. With a step of 32 the fused kernel stages
    /// (TM + 2 TN) × 32 floats, 24 KiB on the 64 × 64 tile against the
    /// 16 KiB of `linear`, and a core holds half as many threadgroups: the
    /// fused form on those tiles is slower than the three dispatches it
    /// replaces, by up to a half. With a step of 16 the staging falls under
    /// the 16 KiB of the finished tile and the fused form is faster from
    /// 64 rows on, the 32 × 32 × 16 tile at every size by 10 to 27 percent
    /// of the block. At 16 rows (a packed batch of sixteen one-token texts,
    /// the smallest the pipeline makes) every fused tile loses to the
    /// separate form, by 0.19 ms per block on the best one; the request
    /// sets' batches run to hundreds of rows, where the gain is 0.4 ms per
    /// block and more. [`GatedMlp::MEASURED`] is therefore the 32 × 32 × 16
    /// tile for every shape, the one the own Qwen3 path dispatched the
    /// fused form on until layer plan step 15.
    pub const TILES: [Tile; 4] = [Tile::T32X32, Self::T32X32K16, Tile::DEFAULT, Self::T64X64S8K16];

    /// 32 × 32 of `y` with a step of 16, 128 threads: the staging of x and
    /// both weights in 6 KiB.
    pub const T32X32K16: Tile = Tile { m: 32, n: 32, k: 16, simdgroup_rows: 2, simdgroup_cols: 2 };

    /// 64 × 64 of `y` with a step of 16, 256 threads: the staging in 12 KiB,
    /// under the 16 KiB of the finished tile, where the step of 32 needs
    /// 24 KiB and halves the threadgroups a core can hold.
    pub const T64X64S8K16: Tile = Tile { m: 64, n: 64, k: 16, simdgroup_rows: 4, simdgroup_cols: 2 };

    /// The tile the measurement of [`GatedMlp::TILES`] picked for every
    /// shape: what a model path dispatches.
    pub const MEASURED: Tile = Self::T32X32K16;

    /// The pipeline for `dtype` weights with `activation` on the gate, on
    /// `tile`, over fp32 activations. Fails on a tile the source does not
    /// instantiate, with the library's message naming the function.
    pub fn new(
        library: &'library Library,
        dtype: WeightDtype,
        activation: Activation,
        tile: Tile,
    ) -> Result<Self, Error> {
        Self::with_precision(library, dtype, activation, tile, Precision::F32)
    }

    /// [`GatedMlp::new`] over activations of `precision`: `x` and `y` are
    /// read and written in that type, the products accumulate in fp32.
    pub fn with_precision(
        library: &'library Library,
        dtype: WeightDtype,
        activation: Activation,
        tile: Tile,
        precision: Precision,
    ) -> Result<Self, Error> {
        let constants =
            [Constant::U32(0, dtype.constant()), Constant::Bool(1, false), Constant::U32(2, activation.constant())];
        let name = format!("gated_mlp_{}{}", tile.suffix(), precision.suffix());
        let pipeline = library.pipeline(&name, &constants)?;
        if pipeline.max_threads_per_threadgroup() < tile.threads() {
            return Err(Error::new(format!(
                "the tile {name} needs {} threads per threadgroup, the pipeline allows {}",
                tile.threads(),
                pipeline.max_threads_per_threadgroup()
            )));
        }
        Ok(GatedMlp { pipeline, tile, dtype, activation, precision })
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

    /// The activation the pipeline applies to the gate product.
    #[must_use]
    pub fn activation(&self) -> Activation {
        self.activation
    }

    /// Encodes `y = act(x · Wgᵀ) · (x · Wuᵀ)` into `pass`: `shape` is the
    /// shape of either product (`n` rows of `k` in both weights, at the one
    /// stride `ldw`), and each operand is checked against it and its
    /// buffer's length before anything is encoded.
    pub fn encode(
        &self,
        pass: &mut Pass,
        shape: &LinearShape,
        x: Operand<'_>,
        w_gate: Operand<'_>,
        w_up: Operand<'_>,
        y: Operand<'_>,
    ) -> Result<(), Error> {
        shape.check()?;
        let element = self.precision.size();
        let weight = self.dtype.size();
        x.check("x", LinearShape::extent(shape.m, shape.k, shape.ldx), element)?;
        w_gate.check("w_gate", LinearShape::extent(shape.n, shape.k, shape.ldw), weight)?;
        w_up.check("w_up", LinearShape::extent(shape.n, shape.k, shape.ldw), weight)?;
        y.check("y", LinearShape::extent(shape.m, shape.n, shape.ldy), element)?;
        if !x.offset.is_multiple_of(element)
            || !w_gate.offset.is_multiple_of(weight)
            || !w_up.offset.is_multiple_of(weight)
            || !y.offset.is_multiple_of(element)
        {
            return Err(Error::new("an operand offset is not a multiple of its element size"));
        }
        // The kernel reads four elements at once only where every such read
        // of x and of both weights is aligned to 16 bytes.
        let vector_loads = shape.ldx.is_multiple_of(4)
            && shape.ldw.is_multiple_of(4)
            && x.offset.is_multiple_of(16)
            && w_gate.offset.is_multiple_of(16)
            && w_up.offset.is_multiple_of(16);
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
        pass.set_buffer(1, w_gate.buffer, w_gate.offset)?;
        pass.set_buffer(2, w_up.buffer, w_up.offset)?;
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
    fn the_tiles_hold_the_measured_one_and_the_shape_rules_two() {
        assert!(GatedMlp::TILES.contains(&GatedMlp::MEASURED));
        assert!(GatedMlp::TILES.contains(&Tile::for_shape(1, 1)));
        assert!(GatedMlp::TILES.contains(&Tile::for_shape(u32::MAX, u32::MAX)));
        assert_eq!(format!("gated_mlp_{}", GatedMlp::MEASURED.suffix()), "gated_mlp_32x32x16_2x2");
        assert_eq!(GatedMlp::T64X64S8K16.threads(), 256);
    }
}

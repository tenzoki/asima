//! The `norm_residual` routine: y = Norm(x + residual), `LayerNorm` or RMS
//! norm in fp32 (`runtime/gpu/kernels/norm.metal`, whose header states the
//! operand layout and the one-SIMD-group-per-row geometry).
//!
//! A [`Norm`] is one kind, with or without a residual, with or without the
//! sum output, bound to its pipeline. The first use of a post-norm encoder
//! has no residual (the embedding's norm is [`super::embed`]; the first
//! block's output norm adds the block's input), so [`NormOptions::residual`]
//! is false for the no-residual case. [`NormOptions::write_sum`] writes
//! x + residual before the norm, for the pre-norm decoders whose residual
//! stream carries the sum.
//!
//! The kernel keeps a row in the registers of one SIMD-group, sized by the
//! instantiation: [`Norm::new`] binds the one of [`Norm::MAX_WIDTH`] for the
//! encoders, [`Norm::wide`] the one of [`Norm::WIDE_WIDTH`] for the
//! decoders' widths (step 24); a row wider than the pipeline's width is
//! refused.

use super::super::variants;
use super::super::{Constant, Error, Library, Pass, Pipeline};
use super::{Operand, Precision, extent};

/// The normalisation a pipeline applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormKind {
    /// `(x − mean) / √(var + eps) · gamma + beta`, the form of
    /// `torch.nn.LayerNorm`; BERT, XLM-RoBERTa, GTE.
    LayerNorm,
    /// `x / √(mean(x²) + eps) · gamma`; Qwen3 and Mistral.
    RmsNorm,
}

impl NormKind {
    /// Both kinds, for the tests.
    pub const ALL: [NormKind; 2] = [NormKind::LayerNorm, NormKind::RmsNorm];

    fn constant(self) -> u32 {
        match self {
            NormKind::LayerNorm => 0,
            NormKind::RmsNorm => 1,
        }
    }
}

/// What a pipeline is made for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NormOptions {
    /// The normalisation.
    pub kind: NormKind,
    /// Whether a residual is added before the norm.
    pub residual: bool,
    /// Whether the sum before the norm is written as well.
    pub write_sum: bool,
}

/// The rows, the width and the row strides of one dispatch, in elements.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormShape {
    /// The rows.
    pub rows: u32,
    /// The groups of `width` columns side by side in a row, each normalised
    /// on its own with the same gamma (the kernel header, "Groups"): the
    /// per-head norm of the Qwen3 decoder's queries and keys, 16 or 8
    /// heads of 128 inside a projection row. 1 for a plain norm, which
    /// [`NormShape::packed`] sets; a stride then covers `groups · width`.
    pub groups: u32,
    /// The columns of a row; at most the pipeline's width ([`Norm::MAX_WIDTH`]
    /// or [`Norm::WIDE_WIDTH`]).
    pub width: u32,
    /// Row stride of `x`.
    pub ldx: u32,
    /// Row stride of `residual`.
    pub ldr: u32,
    /// Row stride of `y`.
    pub ldy: u32,
    /// Row stride of `sum`.
    pub lds: u32,
    /// The epsilon of the norm.
    pub eps: f32,
}

impl NormShape {
    /// The shape of operands that hold their rows back to back.
    #[must_use]
    pub fn packed(rows: u32, width: u32, eps: f32) -> Self {
        NormShape { rows, groups: 1, width, ldx: width, ldr: width, ldy: width, lds: width, eps }
    }

    /// The shape of `groups` groups of `width` per row of the operands, the
    /// rows at the stride `ld` in every operand: the per-head norm over a
    /// projection whose row holds the heads side by side.
    #[must_use]
    pub fn grouped(rows: u32, groups: u32, width: u32, ld: u32, eps: f32) -> Self {
        NormShape { rows, groups, width, ldx: ld, ldr: ld, ldy: ld, lds: ld, eps }
    }

    /// The columns of a row the groups span.
    fn row_columns(&self) -> u32 {
        self.groups * self.width
    }

    fn check(&self, max_width: u32) -> Result<(), Error> {
        if self.rows == 0 || self.groups == 0 || self.width == 0 {
            return Err(Error::new(format!(
                "an empty norm: rows {}, groups {}, width {}",
                self.rows, self.groups, self.width
            )));
        }
        if self.width > max_width {
            return Err(Error::new(format!(
                "a width of {} exceeds the {max_width} the kernel holds in registers",
                self.width
            )));
        }
        let span = self.row_columns();
        if self.ldx < span || self.ldr < span || self.ldy < span || self.lds < span {
            return Err(Error::new(format!(
                "a stride below the {} columns of {} groups of width {}: ldx {}, ldr {}, ldy {}, lds {}",
                span, self.groups, self.width, self.ldx, self.ldr, self.ldy, self.lds
            )));
        }
        if self.eps.is_nan() || self.eps < 0.0 {
            return Err(Error::new(format!("eps {} is not a non-negative number", self.eps)));
        }
        Ok(())
    }
}

/// The shape as the kernel reads it (`NormShape` of `norm.metal`).
#[repr(C)]
#[derive(Clone, Copy)]
struct ShapeArguments {
    rows: u32,
    groups: u32,
    width: u32,
    ldx: u32,
    ldr: u32,
    ldy: u32,
    lds: u32,
    eps: f32,
}

/// The operands of one dispatch. `residual`, `beta` and `sum` are given
/// exactly when the configuration has them: a residual when
/// [`NormOptions::residual`], a beta for [`NormKind::LayerNorm`], a sum when
/// [`NormOptions::write_sum`]. `y` may be `x`.
#[derive(Debug, Clone, Copy)]
pub struct NormOperands<'a> {
    /// The input, `rows` rows.
    pub x: Operand<'a>,
    /// The residual, `rows` rows.
    pub residual: Option<Operand<'a>>,
    /// The scale, `width` values.
    pub gamma: Operand<'a>,
    /// The shift, `width` values.
    pub beta: Option<Operand<'a>>,
    /// The output, `rows` rows.
    pub y: Operand<'a>,
    /// The sum before the norm, `rows` rows.
    pub sum: Option<Operand<'a>>,
}

/// One configuration of the routine with its pipeline.
#[derive(Debug, Clone, Copy)]
pub struct Norm<'library> {
    pipeline: Pipeline<'library>,
    options: NormOptions,
    max_width: u32,
    precision: Precision,
    rows_per_group: u32,
}

impl<'library> Norm<'library> {
    /// The widest row the encoders' instantiation holds in the registers of
    /// one SIMD-group.
    pub const MAX_WIDTH: u32 = 1024;

    /// The widest row the decoders' instantiation holds in the registers of
    /// one threadgroup.
    pub const WIDE_WIDTH: u32 = 8192;

    /// The threads of one threadgroup: eight SIMD-groups, one row each for
    /// the encoders' instantiation, one row together for the wide one.
    pub const THREADS: u32 = 256;

    /// The pipeline for `options` on rows up to [`Norm::MAX_WIDTH`], over
    /// fp32 activations.
    pub fn new(library: &'library Library, options: NormOptions) -> Result<Self, Error> {
        Self::with_precision(library, options, Precision::F32)
    }

    /// [`Norm::new`] over activations of `precision`: `x`, `residual`, `y`
    /// and `sum` are read and written in that type, the reductions are fp32.
    pub fn with_precision(
        library: &'library Library,
        options: NormOptions,
        precision: Precision,
    ) -> Result<Self, Error> {
        Self::with_width(library, options, Self::MAX_WIDTH, "norm_residual_w", precision)
    }

    /// The pipeline for `options` on rows up to [`Norm::WIDE_WIDTH`], over
    /// fp32 activations.
    pub fn wide(library: &'library Library, options: NormOptions) -> Result<Self, Error> {
        Self::with_width(library, options, Self::WIDE_WIDTH, "norm_residual_wide_w", Precision::F32)
    }

    fn with_width(
        library: &'library Library,
        options: NormOptions,
        max_width: u32,
        prefix: &str,
        precision: Precision,
    ) -> Result<Self, Error> {
        let constants = [
            Constant::U32(0, options.kind.constant()),
            Constant::Bool(1, options.residual),
            Constant::Bool(2, options.write_sum),
        ];
        let rows_per_group = library.tunable(variants::NORM_ROWS_PER_GROUP)?;
        let pipeline = library.pipeline(&format!("{prefix}{max_width}{}", precision.suffix()), &constants)?;
        if pipeline.max_threads_per_threadgroup() < 32 * rows_per_group {
            return Err(Error::new(format!(
                "the norm needs {} threads per threadgroup, the pipeline allows {}",
                32 * rows_per_group,
                pipeline.max_threads_per_threadgroup()
            )));
        }
        Ok(Norm { pipeline, options, max_width, precision, rows_per_group })
    }

    /// The rows one threadgroup of the encoders' instantiation holds, from
    /// the library's tunables; the wide one takes [`Norm::THREADS`].
    #[must_use]
    pub fn rows_per_group(&self) -> u32 {
        self.rows_per_group
    }

    /// The activation type the pipeline was made for.
    #[must_use]
    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// Whether the pipeline is the wide instantiation, one threadgroup per row.
    fn is_wide(&self) -> bool {
        self.max_width == Self::WIDE_WIDTH
    }

    /// The options the pipeline was made for.
    #[must_use]
    pub fn options(&self) -> NormOptions {
        self.options
    }

    /// The widest row the pipeline takes.
    #[must_use]
    pub fn max_width(&self) -> u32 {
        self.max_width
    }

    /// Encodes the norm of `shape` into `pass`; each operand is checked
    /// against the shape and the configuration before anything is encoded.
    pub fn encode(&self, pass: &mut Pass, shape: &NormShape, operands: &NormOperands<'_>) -> Result<(), Error> {
        shape.check(self.max_width)?;
        let needs_beta = self.options.kind == NormKind::LayerNorm;
        given_exactly("residual", operands.residual.is_some(), self.options.residual)?;
        given_exactly("beta", operands.beta.is_some(), needs_beta)?;
        given_exactly("sum", operands.sum.is_some(), self.options.write_sum)?;
        let element = self.precision.size();
        let span = shape.row_columns();
        operands.x.check_aligned("x", extent(shape.rows, span, shape.ldx), element)?;
        operands.y.check_aligned("y", extent(shape.rows, span, shape.ldy), element)?;
        operands.gamma.check_aligned("gamma", shape.width as usize, 4)?;
        if let Some(residual) = operands.residual {
            residual.check_aligned("residual", extent(shape.rows, span, shape.ldr), element)?;
        }
        if let Some(beta) = operands.beta {
            beta.check_aligned("beta", shape.width as usize, 4)?;
        }
        if let Some(sum) = operands.sum {
            sum.check_aligned("sum", extent(shape.rows, span, shape.lds), element)?;
        }
        let arguments = ShapeArguments {
            rows: shape.rows,
            groups: shape.groups,
            width: shape.width,
            ldx: shape.ldx,
            ldr: shape.ldr,
            ldy: shape.ldy,
            lds: shape.lds,
            eps: shape.eps,
        };

        pass.set_pipeline(self.pipeline)?;
        pass.set_buffer(0, operands.x.buffer, operands.x.offset)?;
        if let Some(residual) = operands.residual {
            pass.set_buffer(1, residual.buffer, residual.offset)?;
        }
        pass.set_buffer(2, operands.gamma.buffer, operands.gamma.offset)?;
        if let Some(beta) = operands.beta {
            pass.set_buffer(3, beta.buffer, beta.offset)?;
        }
        pass.set_buffer(4, operands.y.buffer, operands.y.offset)?;
        if let Some(sum) = operands.sum {
            pass.set_buffer(5, sum.buffer, sum.offset)?;
        }
        pass.set_bytes(6, &arguments)?;
        let kernel_rows = shape.rows * shape.groups;
        if self.is_wide() {
            // One threadgroup per row, whole, because the kernel synchronises.
            return pass.dispatch_threads((kernel_rows * Self::THREADS, 1, 1), (Self::THREADS, 1, 1));
        }
        // One SIMD-group of 32 threads per row; the kernel has no barrier, so
        // a partial last threadgroup is fine.
        pass.dispatch_threads((kernel_rows * 32, 1, 1), (32 * self.rows_per_group, 1, 1))
    }
}

/// Checks that an optional operand is given exactly when the configuration
/// takes it.
pub(crate) fn given_exactly(name: &str, given: bool, needed: bool) -> Result<(), Error> {
    match (given, needed) {
        (true, false) => Err(Error::new(format!("a {name} was given to a pipeline made without one"))),
        (false, true) => Err(Error::new(format!("the pipeline takes a {name} and none was given"))),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shape_checks_its_width_and_strides() {
        assert!(NormShape::packed(1, 1, 1e-5).check(Norm::MAX_WIDTH).is_ok());
        assert!(NormShape::packed(4, 1024, 1e-5).check(Norm::MAX_WIDTH).is_ok());
        assert!(NormShape::packed(4, 1025, 1e-5).check(Norm::MAX_WIDTH).is_err(), "over the register width");
        assert!(NormShape::packed(4, 5120, 1e-5).check(Norm::WIDE_WIDTH).is_ok());
        assert!(NormShape::packed(4, 8193, 1e-5).check(Norm::WIDE_WIDTH).is_err());
        assert!(NormShape::packed(0, 4, 1e-5).check(Norm::MAX_WIDTH).is_err());
        assert!(NormShape { ldr: 3, ..NormShape::packed(4, 4, 1e-5) }.check(Norm::MAX_WIDTH).is_err());
        assert!(NormShape::packed(4, 4, f32::NAN).check(Norm::MAX_WIDTH).is_err());
        let heads = NormShape::grouped(10, 16, 128, 4096, 1e-6);
        assert_eq!(heads.row_columns(), 2048);
        assert!(heads.check(Norm::MAX_WIDTH).is_ok());
        assert!(NormShape { ldx: 2047, ..heads }.check(Norm::MAX_WIDTH).is_err(), "a stride below the groups");
        assert!(NormShape { groups: 0, ..heads }.check(Norm::MAX_WIDTH).is_err());
        assert!(given_exactly("beta", true, true).is_ok());
        assert!(given_exactly("beta", false, true).is_err());
        assert!(given_exactly("beta", true, false).is_err());
    }
}

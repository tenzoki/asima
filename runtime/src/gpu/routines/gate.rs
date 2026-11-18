//! The `gated_activation` routine: `y[r, j] = act(x[r, n + j]) · x[r, j]`,
//! the gate of a gated feed-forward block over the output of one product
//! that holds the up half and the gate half of every row side by side
//! (`runtime/gpu/kernels/gate.metal`, whose header states the layout and
//! the in-place rule).
//!
//! A [`Gate`] is one activation over one activation type, bound to its
//! pipeline. The GTE encoder of plan step 38 (`crate::model::encoder_gte`)
//! dispatches it between its `up_gate_proj` and `down_proj` products: the
//! publisher's `GteGatedMLP` splits the product's `2n` columns into `up`
//! and `gate`, applies the activation to `gate` and multiplies, which is
//! what this routine does in one pass over the rows. The decoders' fused
//! `gated_mlp` of step 41 is a separate routine of the plan's table.

use super::super::variants;
use super::super::{Constant, Error, Library, Pass, Pipeline};
use super::linear::Activation;
use super::{Operand, Precision, extent};

/// The rows, the gate width and the row strides of one dispatch, in
/// elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GateShape {
    /// The rows.
    pub rows: u32,
    /// The columns of `y`; `x` holds `2n` columns per row.
    pub n: u32,
    /// Row stride of `x`; at least `2n`.
    pub ldx: u32,
    /// Row stride of `y`; at least `n`.
    pub ldy: u32,
}

impl GateShape {
    /// The shape of an in-place gate over rows of `2n` columns: `y` is `x`,
    /// both at the stride `2n`.
    #[must_use]
    pub fn in_place(rows: u32, n: u32) -> Self {
        GateShape { rows, n, ldx: 2 * n, ldy: 2 * n }
    }

    fn check(&self) -> Result<(), Error> {
        if self.rows == 0 || self.n == 0 {
            return Err(Error::new(format!("an empty gate: rows {}, n {}", self.rows, self.n)));
        }
        if self.ldx < 2 * self.n {
            return Err(Error::new(format!("ldx {} is below the 2n = {} columns of x", self.ldx, 2 * self.n)));
        }
        if self.ldy < self.n {
            return Err(Error::new(format!("ldy {} is below the n = {} columns of y", self.ldy, self.n)));
        }
        Ok(())
    }
}

/// The shape as the kernel reads it (`GateShape` of `gate.metal`).
#[repr(C)]
#[derive(Clone, Copy)]
struct ShapeArguments {
    rows: u32,
    n: u32,
    ldx: u32,
    ldy: u32,
}

/// One configuration of the routine with its pipeline.
#[derive(Debug, Clone, Copy)]
pub struct Gate<'library> {
    pipeline: Pipeline<'library>,
    activation: Activation,
    precision: Precision,
    threads: u32,
}

impl<'library> Gate<'library> {
    /// The threads of one threadgroup at the M2 defaults; a kernel variant
    /// sets its own ([`Gate::threads`]).
    pub const THREADS: u32 = 256;

    /// The pipeline for `activation` over fp32 activations.
    pub fn new(library: &'library Library, activation: Activation) -> Result<Self, Error> {
        Self::with_precision(library, activation, Precision::F32)
    }

    /// [`Gate::new`] over activations of `precision`; the arithmetic is
    /// fp32 either way.
    pub fn with_precision(
        library: &'library Library,
        activation: Activation,
        precision: Precision,
    ) -> Result<Self, Error> {
        let constants = [Constant::U32(0, activation.constant())];
        let pipeline = library.pipeline(&format!("gated_activation{}", precision.suffix()), &constants)?;
        let threads = library.tunable(variants::GATE_THREADS)?;
        if pipeline.max_threads_per_threadgroup() < threads {
            return Err(Error::new(format!(
                "the gate needs {threads} threads per threadgroup, the pipeline allows {}",
                pipeline.max_threads_per_threadgroup()
            )));
        }
        Ok(Gate { pipeline, activation, precision, threads })
    }

    /// The threads of one threadgroup, from the library's tunables.
    #[must_use]
    pub fn threads(&self) -> u32 {
        self.threads
    }

    /// The activation type the pipeline was made for.
    #[must_use]
    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// The activation the pipeline applies to the gate half.
    #[must_use]
    pub fn activation(&self) -> Activation {
        self.activation
    }

    /// Encodes the gate of `shape` into `pass`; both operands are checked
    /// against the shape and their buffers before anything is encoded. `y`
    /// may be `x` (kernel header).
    pub fn encode(&self, pass: &mut Pass, shape: &GateShape, x: Operand<'_>, y: Operand<'_>) -> Result<(), Error> {
        shape.check()?;
        let element = self.precision.size();
        x.check_aligned("x", extent(shape.rows, 2 * shape.n, shape.ldx), element)?;
        y.check_aligned("y", extent(shape.rows, shape.n, shape.ldy), element)?;
        let arguments = ShapeArguments { rows: shape.rows, n: shape.n, ldx: shape.ldx, ldy: shape.ldy };
        pass.set_pipeline(self.pipeline)?;
        pass.set_buffer(0, x.buffer, x.offset)?;
        pass.set_buffer(1, y.buffer, y.offset)?;
        pass.set_bytes(2, &arguments)?;
        // One thread per element; the kernel has no barrier, so a partial
        // last threadgroup is fine.
        pass.dispatch_threads((shape.rows * shape.n, 1, 1), (self.threads, 1, 1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shape_checks_its_strides() {
        assert!(GateShape::in_place(4, 3072).check().is_ok());
        assert_eq!(GateShape::in_place(4, 3072), GateShape { rows: 4, n: 3072, ldx: 6144, ldy: 6144 });
        assert!(GateShape { rows: 4, n: 8, ldx: 16, ldy: 8 }.check().is_ok());
        assert!(GateShape { rows: 4, n: 8, ldx: 15, ldy: 8 }.check().is_err(), "x too narrow");
        assert!(GateShape { rows: 4, n: 8, ldx: 16, ldy: 7 }.check().is_err(), "y too narrow");
        assert!(GateShape { rows: 0, n: 8, ldx: 16, ldy: 8 }.check().is_err(), "no rows");
    }
}

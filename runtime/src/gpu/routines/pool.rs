//! The `pool_normalise` routine: one vector per sequence of a packed batch
//! by mean, first-token or last-token pooling, cut to a width and scaled to
//! unit length when asked, in fp32 (`runtime/gpu/kernels/pool.metal`, whose
//! header states the operand layout and the forms of the mean and the
//! normalisation).
//!
//! The pooling of each embedder is the `pooling` field of
//! `bench/models.toml`: `mean` for all-MiniLM-L6-v2 and multilingual-e5-base,
//! `cls` ([`Pooling::First`]) for bge-small-en-v1.5, bge-m3 and
//! snowflake-arctic-embed-m-v2.0, `last_token` for Qwen3-Embedding-0.6B;
//! every embedder of the set normalises (the `2_Normalize` module of its
//! `modules.json`, read on 2026-11-12).

use super::super::variants;
use super::super::{Constant, Error, Library, Pass, Pipeline};
use super::{Extent, Operand, Precision, extent};

/// The vector a sequence's rows are reduced to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pooling {
    /// The mean over the rows.
    Mean,
    /// The first row (the CLS token).
    First,
    /// The last row.
    Last,
}

impl Pooling {
    /// Every pooling, for the tests.
    pub const ALL: [Pooling; 3] = [Pooling::Mean, Pooling::First, Pooling::Last];

    fn constant(self) -> u32 {
        match self {
            Pooling::Mean => 0,
            Pooling::First => 1,
            Pooling::Last => 2,
        }
    }
}

/// What a pipeline is made for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolOptions {
    /// The pooling.
    pub pooling: Pooling,
    /// Whether the output is scaled to unit length.
    pub normalise: bool,
}

/// The shape of one dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolShape {
    /// The rows of the packed batch.
    pub tokens: u32,
    /// The sequences of the batch, the rows of `y`.
    pub sequences: u32,
    /// The columns of a row of `x`.
    pub width: u32,
    /// The columns kept, the first `out_width` of a row; at most `width` and
    /// at most [`Pool::MAX_WIDTH`].
    pub out_width: u32,
    /// Row stride of `x`.
    pub ldx: u32,
    /// Row stride of `y`.
    pub ldy: u32,
}

impl PoolShape {
    /// The shape of operands that hold their rows back to back, keeping the
    /// whole width.
    #[must_use]
    pub fn packed(tokens: u32, sequences: u32, width: u32) -> Self {
        PoolShape { tokens, sequences, width, out_width: width, ldx: width, ldy: width }
    }

    fn check(&self) -> Result<(), Error> {
        if self.tokens == 0 || self.sequences == 0 || self.width == 0 || self.out_width == 0 {
            return Err(Error::new(format!(
                "an empty pooling: tokens {}, sequences {}, width {}, out_width {}",
                self.tokens, self.sequences, self.width, self.out_width
            )));
        }
        if self.out_width > self.width || self.out_width > Pool::MAX_WIDTH {
            return Err(Error::new(format!(
                "out_width {} exceeds the width {} or the {} the kernel holds in registers",
                self.out_width,
                self.width,
                Pool::MAX_WIDTH
            )));
        }
        if self.ldx < self.width || self.ldy < self.out_width {
            return Err(Error::new(format!(
                "a stride below its row length: ldx {} for {}, ldy {} for {}",
                self.ldx, self.width, self.ldy, self.out_width
            )));
        }
        Ok(())
    }
}

/// The shape as the kernel reads it (`PoolShape` of `pool.metal`).
#[repr(C)]
#[derive(Clone, Copy)]
struct ShapeArguments {
    sequences: u32,
    width: u32,
    out_width: u32,
    ldx: u32,
    ldy: u32,
}

/// One configuration of the routine with its pipeline.
#[derive(Debug, Clone, Copy)]
pub struct Pool<'library> {
    pipeline: Pipeline<'library>,
    options: PoolOptions,
    precision: Precision,
    threads: u32,
}

impl<'library> Pool<'library> {
    /// The widest output the instantiated kernel holds in registers.
    pub const MAX_WIDTH: u32 = 1024;

    /// The threads of one threadgroup at the M2 defaults, one threadgroup
    /// per sequence; a kernel variant sets its own ([`Pool::threads`]).
    pub const THREADS: u32 = 256;

    /// The pipeline for `options`, reading fp32 activations.
    pub fn new(library: &'library Library, options: PoolOptions) -> Result<Self, Error> {
        Self::with_precision(library, options, Precision::F32)
    }

    /// [`Pool::new`] reading `x` in `precision`; `y` is fp32 in every case,
    /// because it is what the caller reads back.
    pub fn with_precision(
        library: &'library Library,
        options: PoolOptions,
        precision: Precision,
    ) -> Result<Self, Error> {
        let constants = [Constant::U32(0, options.pooling.constant()), Constant::Bool(1, options.normalise)];
        let name = format!("pool_normalise_w{}{}", Self::MAX_WIDTH, precision.suffix());
        let threads = library.tunable(variants::POOL_THREADS)?;
        let pipeline = library.pipeline(&name, &constants)?;
        if pipeline.max_threads_per_threadgroup() < threads {
            return Err(Error::new(format!(
                "the pooling needs {threads} threads per threadgroup, the pipeline allows {}",
                pipeline.max_threads_per_threadgroup()
            )));
        }
        Ok(Pool { pipeline, options, precision, threads })
    }

    /// The threads of one threadgroup, from the library's tunables.
    #[must_use]
    pub fn threads(&self) -> u32 {
        self.threads
    }

    /// The activation type of `x`.
    #[must_use]
    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// The options the pipeline was made for.
    #[must_use]
    pub fn options(&self) -> PoolOptions {
        self.options
    }

    /// Encodes the pooling of `shape` into `pass`: `x` holds `tokens` rows,
    /// `extents` the `sequences` entries, `y` takes `sequences` rows of
    /// `out_width`. Each operand is checked before anything is encoded.
    pub fn encode(
        &self,
        pass: &mut Pass,
        shape: &PoolShape,
        x: Operand<'_>,
        extents: Operand<'_>,
        y: Operand<'_>,
    ) -> Result<(), Error> {
        shape.check()?;
        x.check_aligned("x", extent(shape.tokens, shape.width, shape.ldx), self.precision.size())?;
        extents.check_aligned("extents", shape.sequences as usize, Extent::SIZE)?;
        y.check_aligned("y", extent(shape.sequences, shape.out_width, shape.ldy), 4)?;
        let arguments = ShapeArguments {
            sequences: shape.sequences,
            width: shape.width,
            out_width: shape.out_width,
            ldx: shape.ldx,
            ldy: shape.ldy,
        };

        pass.set_pipeline(self.pipeline)?;
        pass.set_buffer(0, x.buffer, x.offset)?;
        pass.set_buffer(1, extents.buffer, extents.offset)?;
        pass.set_buffer(2, y.buffer, y.offset)?;
        pass.set_bytes(3, &arguments)?;
        pass.dispatch_threads((shape.sequences * self.threads, 1, 1), (self.threads, 1, 1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shape_checks_its_cut_and_strides() {
        assert!(PoolShape::packed(5, 2, 768).check().is_ok());
        assert!(PoolShape { out_width: 256, ..PoolShape::packed(5, 2, 768) }.check().is_ok());
        assert!(PoolShape { out_width: 769, ..PoolShape::packed(5, 2, 768) }.check().is_err());
        assert!(PoolShape { ldy: 255, out_width: 256, ..PoolShape::packed(5, 2, 768) }.check().is_err());
        assert!(PoolShape::packed(5, 0, 768).check().is_err());
        assert!(PoolShape::packed(5, 2, 1025).check().is_err(), "over the register width");
    }
}

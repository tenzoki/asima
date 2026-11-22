//! The `nvfp4` quantiser of the cache build: a bf16 matrix to nvfp4 under
//! NVIDIA `ModelOpt`'s rule, on the own Metal path
//! (`runtime/gpu/kernels/nvfp4.metal`, whose header states the arithmetic,
//! and spec C5: "nvfp4 is computed by asirl's own Metal kernel on its own
//! Metal path, under the rule NVIDIA's `ModelOpt` applied to the reference
//! file").
//!
//! Two kernels. [`Nvfp4::amax`] reduces a tensor to max |w| in float32, the
//! global amax G. [`Nvfp4::quantize`] takes a matrix and two amaxes, the one
//! its block scales are searched against (`sweep`) and the one it is
//! exported with (`export`; the fused pairs of the recipe choose them, plan
//! step 25), and returns the packed codes, the e4m3 block scales and the
//! float32 global scale `G_export · float32(1/2688)`, in the layout
//! `mx.quantize` writes: codes as `rows × columns/8` uint32 of eight nibbles
//! with the first element lowest, scales as `rows × columns/16` bytes.
//!
//! The result is specified bit for bit: the CPU reference
//! [`crate::gpu::reference::nvfp4_quantize`] is the same function, operation
//! for operation, and `runtime/tests/kernel_nvfp4.rs` holds the kernel to it.
//! The library is compiled by [`compile`] with safe math and without
//! floating-point contraction. The kernel has one variant on every device: it
//! runs at a cache build, which is not timed, and its output is fixed bit for
//! bit, so it takes no tunable and is not in the variant table.
//!
//! The weight operand is any buffer, a page-aligned range of a mapped shard
//! wrapped without a copy among them; its offset names the tensor's first
//! byte inside the range.

use super::super::{Buffer, Device, Error, Library, NVFP4_SOURCE, Pass, Pipeline};
use super::Operand;

/// The elements of one nvfp4 block.
pub const GROUP: u32 = 16;

/// The divisor of the global scale, the largest e4m3 value times the largest
/// fp4 value (448 · 6), the convention of MLX's kernels.
pub const SCALE_RANGE: f64 = 448.0 * 6.0;

/// `float32(1 / 2688)`: the factor of the global scale, rounded once from the
/// exact quotient, as `gen.py` and the reference file compute it.
pub const GLOBAL_SCALE_FACTOR: f32 = (1.0 / SCALE_RANGE) as f32;

/// The global scale of a global amax, `amax · float32(1/2688)` in float32:
/// the factor the quantised product is multiplied by, and the scale of the
/// search and of the export.
#[must_use]
pub fn global_scale(amax: f32) -> f32 {
    amax * GLOBAL_SCALE_FACTOR
}

/// The shape of a matrix: `rows` rows of `columns` bf16 elements back to back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Nvfp4Shape {
    /// The rows.
    pub rows: u32,
    /// The columns; a whole number of blocks of [`GROUP`].
    pub columns: u32,
}

impl Nvfp4Shape {
    /// The elements of the matrix.
    #[must_use]
    pub fn elements(&self) -> usize {
        self.rows as usize * self.columns as usize
    }

    /// The blocks of a row.
    #[must_use]
    pub fn blocks_per_row(&self) -> u32 {
        self.columns / GROUP
    }

    /// The blocks of the matrix, one scale byte each.
    #[must_use]
    pub fn blocks(&self) -> usize {
        self.elements() / GROUP as usize
    }

    /// The uint32 words of the packed codes, two per block.
    #[must_use]
    pub fn code_words(&self) -> usize {
        self.blocks() * 2
    }

    fn check(self) -> Result<(), Error> {
        if self.rows == 0 || self.columns == 0 || !self.columns.is_multiple_of(GROUP) {
            return Err(Error::new(format!(
                "a matrix of {} × {} is no matrix of whole nvfp4 blocks of {GROUP}",
                self.rows, self.columns
            )));
        }
        Ok(())
    }
}

/// The two global amaxes of a quantisation: the block scales are searched
/// at `sweep`'s global scale and exported at `export`'s.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Nvfp4Amaxes {
    /// `G_sweep`.
    pub sweep: f32,
    /// `G_export`, whose global scale the tensor is written with.
    pub export: f32,
}

impl Nvfp4Amaxes {
    /// The amaxes of a tensor searched and exported at its own amax.
    #[must_use]
    pub fn own(amax: f32) -> Self {
        Nvfp4Amaxes { sweep: amax, export: amax }
    }

    /// Checks that both amaxes and their global scales are positive, finite
    /// and normal: an all-zero tensor has no global scale (`gen.py`'s
    /// `weight_amax` refuses it), and a NaN in a tensor reaches its amax.
    pub fn check(&self) -> Result<(), Error> {
        for (name, amax) in [("sweep", self.sweep), ("export", self.export)] {
            if !(amax.is_finite() && amax > 0.0 && global_scale(amax).is_normal()) {
                return Err(Error::new(format!(
                    "the {name} amax {amax:e} gives no positive normal global scale (an all-zero tensor, or one \
                     holding a NaN or an infinity)"
                )));
            }
        }
        Ok(())
    }
}

/// A quantised matrix in `mx.quantize`'s layout plus its global scale.
#[derive(Debug, Clone, PartialEq)]
pub struct Nvfp4Tensor {
    /// The fp4 codes, eight nibbles per word, the first element in the lowest;
    /// `rows × columns/8` words.
    pub codes: Vec<u32>,
    /// The e4m3 bit pattern of each block's scale, `rows × columns/16` bytes.
    pub scales: Vec<u8>,
    /// `G_export · float32(1/2688)`.
    pub global_scale: f32,
}

/// The arguments of `nvfp4_quantize` (`Nvfp4Arguments` of `nvfp4.metal`).
#[repr(C)]
#[derive(Clone, Copy)]
struct QuantizeArguments {
    rows: u32,
    blocks: u32,
    sweep_amax: f32,
    export_amax: f32,
    sweep_scale: f32,
    export_scale: f32,
}

/// Compiles the quantiser's library with safe math ([`Device::compile_safe`]).
pub fn compile(device: &Device) -> Result<Library, Error> {
    device.compile_safe(NVFP4_SOURCE)
}

/// The quantiser's two pipelines.
#[derive(Debug, Clone, Copy)]
pub struct Nvfp4<'library> {
    amax: Pipeline<'library>,
    quantize: Pipeline<'library>,
}

impl<'library> Nvfp4<'library> {
    /// The threads of a threadgroup of `nvfp4_quantize`, along a block row.
    pub const QUANTIZE_THREADS: u32 = 64;

    /// The threads of a threadgroup of `nvfp4_amax`.
    pub const AMAX_THREADS: u32 = 256;

    /// The most threadgroups of `nvfp4_amax`; each thread strides over the
    /// tensor, so a larger tensor takes more elements per thread.
    pub const AMAX_GROUPS: u32 = 1024;

    /// The pipelines of a library [`compile`] made.
    pub fn new(library: &'library Library) -> Result<Self, Error> {
        let amax = library.pipeline("nvfp4_amax", &[])?;
        let quantize = library.pipeline("nvfp4_quantize", &[])?;
        for (name, pipeline, threads) in
            [("nvfp4_amax", amax, Self::AMAX_THREADS), ("nvfp4_quantize", quantize, Self::QUANTIZE_THREADS)]
        {
            if pipeline.max_threads_per_threadgroup() < threads {
                return Err(Error::new(format!(
                    "{name} needs {threads} threads per threadgroup, the pipeline allows {}",
                    pipeline.max_threads_per_threadgroup()
                )));
            }
        }
        Ok(Nvfp4 { amax, quantize })
    }

    /// Encodes max |w| over `elements` bf16 values of `weight` into `pass`,
    /// as the float32 bits of the value, into `amax_bits` (4 bytes), which
    /// holds zero before the pass: the kernel raises it by atomic maxima.
    pub fn encode_amax(
        &self,
        pass: &mut Pass,
        weight: Operand<'_>,
        elements: u64,
        amax_bits: Operand<'_>,
    ) -> Result<(), Error> {
        if elements == 0 {
            return Err(Error::new("the amax of an empty tensor"));
        }
        let count = usize::try_from(elements).map_err(|_| Error::new("the tensor exceeds the address space"))?;
        weight.check_aligned("weight", count, 2)?;
        amax_bits.check_aligned("amax", 1, 4)?;
        let groups = elements.div_ceil(u64::from(Self::AMAX_THREADS)).min(u64::from(Self::AMAX_GROUPS)) as u32;
        pass.set_pipeline(self.amax)?;
        pass.set_buffer(0, weight.buffer, weight.offset)?;
        pass.set_buffer(1, amax_bits.buffer, amax_bits.offset)?;
        pass.set_bytes(2, &elements)?;
        pass.dispatch_threads((groups * Self::AMAX_THREADS, 1, 1), (Self::AMAX_THREADS, 1, 1))
    }

    /// Encodes the quantisation of the `shape` matrix in `weight` (bf16) at
    /// `amaxes` into `pass`, writing [`Nvfp4Shape::code_words`] words to
    /// `codes` and [`Nvfp4Shape::blocks`] bytes to `scales`.
    pub fn encode_quantize(
        &self,
        pass: &mut Pass,
        shape: &Nvfp4Shape,
        weight: Operand<'_>,
        amaxes: Nvfp4Amaxes,
        codes: Operand<'_>,
        scales: Operand<'_>,
    ) -> Result<(), Error> {
        shape.check()?;
        amaxes.check()?;
        weight.check_aligned("weight", shape.elements(), 2)?;
        codes.check_aligned("codes", shape.code_words(), 4)?;
        scales.check("scales", shape.blocks(), 1)?;
        let arguments = QuantizeArguments {
            rows: shape.rows,
            blocks: shape.blocks_per_row(),
            sweep_amax: amaxes.sweep,
            export_amax: amaxes.export,
            sweep_scale: global_scale(amaxes.sweep),
            export_scale: global_scale(amaxes.export),
        };
        let group = Self::QUANTIZE_THREADS.min(shape.blocks_per_row());
        pass.set_pipeline(self.quantize)?;
        pass.set_buffer(0, weight.buffer, weight.offset)?;
        pass.set_buffer(1, codes.buffer, codes.offset)?;
        pass.set_buffer(2, scales.buffer, scales.offset)?;
        pass.set_bytes(3, &arguments)?;
        pass.dispatch_threads((shape.blocks_per_row(), shape.rows, 1), (group, 1, 1))
    }

    /// max |w| over `elements` bf16 values of `weight` in float32, in a pass
    /// of its own; a NaN element is refused.
    pub fn amax(&self, device: &Device, weight: Operand<'_>, elements: u64) -> Result<f32, Error> {
        let bits = device.new_buffer(4)?;
        let mut pass = device.begin_pass()?;
        self.encode_amax(&mut pass, weight, elements, Operand::whole(&bits))?;
        pass.commit()?.wait()?;
        let amax = f32::from_bits(u32::from_ne_bytes(read_bytes::<4>(&bits)));
        if amax.is_nan() {
            return Err(Error::new("the tensor holds a NaN"));
        }
        Ok(amax)
    }

    /// The quantisation of the `shape` matrix in `weight` at `amaxes`, in a
    /// pass of its own, and the seconds the GPU spent on it.
    pub fn quantize(
        &self,
        device: &Device,
        shape: &Nvfp4Shape,
        weight: Operand<'_>,
        amaxes: Nvfp4Amaxes,
    ) -> Result<(Nvfp4Tensor, f64), Error> {
        shape.check()?;
        let codes = device.new_buffer(shape.code_words() * 4)?;
        let scales = device.new_buffer(shape.blocks())?;
        let mut pass = device.begin_pass()?;
        self.encode_quantize(&mut pass, shape, weight, amaxes, Operand::whole(&codes), Operand::whole(&scales))?;
        let seconds = pass.commit()?.wait()?;
        // SAFETY: the pass that wrote both buffers has completed.
        let (code_bytes, scales) = unsafe { (codes.bytes(), scales.bytes().to_vec()) };
        let codes =
            code_bytes.chunks_exact(4).map(|word| u32::from_ne_bytes([word[0], word[1], word[2], word[3]])).collect();
        Ok((Nvfp4Tensor { codes, scales, global_scale: global_scale(amaxes.export) }, seconds))
    }
}

/// The first `N` bytes of a buffer no pass is writing.
fn read_bytes<const N: usize>(buffer: &Buffer) -> [u8; N] {
    let mut out = [0u8; N];
    // SAFETY: the caller's pass has completed, and the buffer holds N bytes.
    out.copy_from_slice(unsafe { &buffer.bytes()[..N] });
    out
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "the global scale is exact and compared exactly")]
mod tests {
    use super::*;

    #[test]
    fn a_shape_holds_whole_blocks() {
        let shape = Nvfp4Shape { rows: 3, columns: 64 };
        assert!(shape.check().is_ok());
        assert_eq!((shape.blocks_per_row(), shape.blocks(), shape.code_words()), (4, 12, 24));
        assert!(Nvfp4Shape { rows: 3, columns: 40 }.check().is_err(), "a partial block");
        assert!(Nvfp4Shape { rows: 0, columns: 16 }.check().is_err(), "no row");
    }

    #[test]
    fn the_global_scale_is_the_amax_times_the_rounded_factor() {
        assert_eq!(GLOBAL_SCALE_FACTOR.to_bits(), ((1.0f64 / 2688.0) as f32).to_bits());
        assert_eq!(global_scale(2688.0), 2688.0 * GLOBAL_SCALE_FACTOR);
        assert!(Nvfp4Amaxes::own(0.5).check().is_ok());
        assert!(Nvfp4Amaxes::own(0.0).check().is_err(), "an all-zero tensor");
        assert!(Nvfp4Amaxes { sweep: 1.0, export: f32::NAN }.check().is_err());
        assert!(Nvfp4Amaxes::own(f32::INFINITY).check().is_err());
        assert!(Nvfp4Amaxes::own(1e-36).check().is_err(), "a global scale below the normal range");
    }
}

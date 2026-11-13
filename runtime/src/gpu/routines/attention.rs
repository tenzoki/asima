//! The `attention_packed` routine: multi-head self-attention over a packed
//! batch, every query attending to the keys of its own sequence
//! (`runtime/gpu/kernels/attention.metal`, whose header states the operand
//! layout, the grid and the two forms).
//!
//! An [`Attention`] is one head dimension and one [`Form`], bound to its
//! pipeline. [`Attention::encode`] checks the shape against the operands and
//! encodes one dispatch. The two forms produce the same result within the
//! tolerance of `runtime/tests/kernel_encoder.rs`; they differ in memory and
//! in speed, and the benchmark of step 23 decides which serves which length:
//!
//! - [`Form::Streaming`] never stores the score matrix. Its memory is the
//!   kernel's threadgroup memory, so a sequence of 8 192 tokens (bge-m3) or
//!   32 768 (Qwen3-Embedding) costs no more than the operands themselves.
//! - [`Form::Tiled`] writes the scores of every (head, query block) into a
//!   scratch buffer of [`Attention::scratch_bytes`], about
//!   heads × tokens × `max_length` × 4 bytes, and takes the softmax over the
//!   stored rows in one pass; it is meant for short sequences.
//!
//! # A first timing
//!
//! `cargo test --offline --release --test kernel_encoder -- --ignored --nocapture measure_attention`
//! times one dispatch of each form, one sequence, heads of 64, two warm-up
//! passes, the fastest of five timed passes by the GPU time the command
//! buffer reports. Taken on 2026-11-12 on the reference machine (Apple M2
//! Max, 38 GPU cores, macOS 27.2); step 23 measures properly, over the
//! request sets' lengths, and decides.
//!
//! | Tokens | Heads | Streaming | Tiled | Tiled scratch |
//! |---|---|---|---|---|
//! | 512 | 12 | 1.35 ms (595 GFLOP/s) | 1.17 ms (687 GFLOP/s) | 12 MiB |
//! | 8 192 | 16 | 151 ms (1 823 GFLOP/s) | not run: 4 GiB of scratch | 4 096 MiB |
//! | 8 192 | 2 | 17.9 ms (1 923 GFLOP/s) | 45.3 ms (758 GFLOP/s) | 512 MiB |
//!
//! At 512 tokens the tiled form leads by 13 %; at 8 192 the streaming form
//! is 2.5 times faster and needs no scratch. The single long sequence of the
//! 8 192 case keeps only 256 query blocks × 16 heads of threadgroups busy,
//! and a real request packs several sequences, so the figures are a bound
//! on one shape and not the comparison.
//!
//! # The rule of step 23
//!
//! `make kernel-bench PART=encoders` (`tools/kernel-bench`, result
//! `bench/results/kernel-bounds/encoders.json`) timed both forms on packed
//! batches of 16 sequences of one length (8 or fewer above 512 tokens) at
//! every encoder's head layout, lengths 32 to 8 192, on 2026-11-12 on the
//! same machine. **The streaming form was faster at every length and every
//! head layout**: by 1.2 to 1.3 × at 32 to 256 tokens and by 1.7 to 2.2 ×
//! from 512 on; the tiled form's lead of the table above held for one
//! sequence alone and does not survive a packed batch, where its scratch
//! traffic grows with the sequences. The rule from step 26 on is therefore
//! [`Form::MEASURED`], the streaming form for every length; the tiled form
//! stays instantiated so the sweep can be repeated on another machine.
//!
//! # The three options of the plan's routine table
//!
//! The plan's routine table names rotary positions, the causal mask and
//! grouped keys. Grouped keys are part of the operand layout and are in
//! from the start: [`AttentionShape::kv_heads`] names the key and value
//! heads, and head `h` reads head `h / (heads / kv_heads)`. Rotary
//! positions arrived with step 38 as [`AttentionOptions::rotary`] (function
//! constants 2 and 3 of the kernel, the kernel header states the form): the
//! queries and keys are rotated as they are staged, by their position
//! inside their sequence counted from 0 and the base the option names, so
//! the operands stay the plain projections. The causal mask arrived with
//! step 41 as [`AttentionOptions::causal`] (function constant 1): a query
//! attends to the keys at its own position and before it, the key loop of
//! a query block stops at the block's last row, and the shape is untouched.
//! A caller that writes `AttentionOptions { form, ..AttentionOptions::default() }`
//! gets neither option. The per-head norm the Qwen3 decoder applies to its
//! queries and keys before the rotation is not an option here: it is a
//! `norm_residual` dispatch over the head groups of the projection
//! (`super::norm`, [`NormShape::groups`](super::norm::NormShape::groups)),
//! which `crate::model::decoder_qwen3` states and measures.
//!
//! # Split keys for long sequences
//!
//! A threadgroup of the streaming form loops over every key of its
//! sequence, and at 32 768 keys that loop runs about 20 ms, which the
//! system does not tolerate (the kernel header, "Split keys": it ends the
//! command buffer with `kIOGPUCommandBufferCallbackErrorImpactingInteractivity`,
//! met on 2026-11-13 in the closeness run of Qwen3-Embedding-0.6B with one
//! command buffer per dispatch). [`AttentionShape::key_chunk`] splits the
//! keys over threadgroups: each takes one chunk and writes a partial
//! (its unnormalised output, row maximum and row sum) into the scratch
//! operand, and a second dispatch, the merge kernel, combines the partials
//! of every query block. A pipeline of the streaming form carries both
//! kernels and [`Attention::encode`] dispatches the pair when the shape
//! has a chunk; [`Attention::scratch_bytes`] is the partials' size then.
//! The tiled form does not split. The Qwen3 path uses it for a batch whose
//! longest sequence is over `OnePass::SPLIT_LENGTH` tokens, with chunks of
//! [`AttentionShape::LONG_KEY_CHUNK`] keys, dispatched per head.

use super::super::{Constant, Error, Library, Pass, Pipeline};
use super::{Extent, Operand, Precision, extent};

/// Which of the two forms of the kernel a pipeline runs (module header).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Form {
    /// Online softmax over key blocks; never stores the score matrix.
    #[default]
    Streaming,
    /// Materialises the scores in a scratch buffer; needs
    /// [`Attention::scratch_bytes`].
    Tiled,
}

impl Form {
    /// Both forms, for the tests and the benchmark.
    pub const ALL: [Form; 2] = [Form::Streaming, Form::Tiled];

    /// The form the benchmark of step 23 picked for every sequence length of
    /// the encoders (module header, `# The rule of step 23`): what a model
    /// path dispatches from step 26 on.
    pub const MEASURED: Form = Form::Streaming;
}

/// What a pipeline is made for beside its head dimension. Later options
/// (module header) are added here with a default of "off"; construct the
/// value with `..AttentionOptions::default()` so their arrival changes
/// nothing for you.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AttentionOptions {
    /// The form of the kernel.
    pub form: Form,
    /// The base of the rotary position frequencies, when the queries and
    /// keys are rotated by their positions (`rope_theta` of a model's
    /// `config.json`; the kernel header states the form); `None` leaves
    /// them as they are.
    pub rotary: Option<f32>,
    /// Whether a query attends to the keys at its own position and before
    /// it alone, the mask of a decoder (the kernel header states it); off,
    /// every query sees every key of its sequence.
    pub causal: bool,
}

/// The shape of one dispatch: the packed batch, the heads and the row
/// strides, in elements. Head `h` of `q` and `o` lies in columns
/// `h · head_dim ..`, head `h` of `k` and `v` reads head
/// `h / (heads / kv_heads)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionShape {
    /// The rows of the packed batch.
    pub tokens: u32,
    /// The sequences of the batch, the entries of the extent table.
    pub sequences: u32,
    /// The length of the longest sequence; sets the grid and the scratch.
    pub max_length: u32,
    /// The query and output heads.
    pub heads: u32,
    /// The key and value heads; divides `heads`.
    pub kv_heads: u32,
    /// The dimension of one head.
    pub head_dim: u32,
    /// Row stride of `q`.
    pub ldq: u32,
    /// Row stride of `k`.
    pub ldk: u32,
    /// Row stride of `v`.
    pub ldv: u32,
    /// Row stride of `o`.
    pub ldo: u32,
    /// The keys one threadgroup of the streaming form takes (module
    /// header, `# Split keys for long sequences`); 0 leaves every
    /// threadgroup the whole sequence. Not taken by the tiled form.
    pub key_chunk: u32,
}

impl AttentionShape {
    /// The query block of the kernel: the rows one threadgroup computes.
    pub const QUERY_BLOCK: u32 = 32;

    /// The keys per threadgroup a model path splits a long sequence into:
    /// the key loop of a chunk runs about 2.5 ms at the head dimension
    /// 128 (a 32 768-key loop ran about 20 ms, measured on 2026-11-13
    /// through `measure_long_sequence` of `runtime/tests/kernel_decoder.rs`).
    pub const LONG_KEY_CHUNK: u32 = 4096;

    /// The shape of operands that hold their heads back to back and their
    /// rows back to back, with as many key heads as query heads.
    #[must_use]
    pub fn packed(tokens: u32, sequences: u32, max_length: u32, heads: u32, head_dim: u32) -> Self {
        let width = heads * head_dim;
        AttentionShape {
            tokens,
            sequences,
            max_length,
            heads,
            kv_heads: heads,
            head_dim,
            ldq: width,
            ldk: width,
            ldv: width,
            ldo: width,
            key_chunk: 0,
        }
    }

    /// The chunks of the longest sequence: 1 without a chunk.
    #[must_use]
    pub fn chunks(&self) -> u32 {
        if self.key_chunk == 0 { 1 } else { self.max_length.div_ceil(self.key_chunk) }
    }

    /// The floats of one partial of the split form: a query block's rows
    /// of the head dimension, then their maxima, then their sums.
    fn partial_floats(&self) -> usize {
        Self::QUERY_BLOCK as usize * (self.head_dim as usize + 2)
    }

    /// The key block of the kernel for this head dimension (attention.metal).
    #[must_use]
    pub fn key_block(&self) -> u32 {
        if self.head_dim >= 128 { 16 } else { 32 }
    }

    /// The query blocks of the longest sequence, the grid's x extent.
    #[must_use]
    pub fn query_blocks(&self) -> u32 {
        self.max_length.div_ceil(Self::QUERY_BLOCK)
    }

    /// The row stride of a score block in the tiled form's scratch.
    #[must_use]
    pub fn scratch_stride(&self) -> u32 {
        self.max_length.div_ceil(self.key_block()) * self.key_block()
    }

    fn check(&self) -> Result<(), Error> {
        if self.tokens == 0 || self.sequences == 0 || self.max_length == 0 || self.heads == 0 || self.kv_heads == 0 {
            return Err(Error::new(format!(
                "an empty batch: tokens {}, sequences {}, max_length {}, heads {}, kv_heads {}",
                self.tokens, self.sequences, self.max_length, self.heads, self.kv_heads
            )));
        }
        if self.max_length > self.tokens {
            return Err(Error::new(format!("max_length {} exceeds the {} tokens", self.max_length, self.tokens)));
        }
        if !self.heads.is_multiple_of(self.kv_heads) {
            return Err(Error::new(format!("{} heads are not a multiple of {} key heads", self.heads, self.kv_heads)));
        }
        let q_width = self.heads * self.head_dim;
        let kv_width = self.kv_heads * self.head_dim;
        if self.ldq < q_width || self.ldo < q_width || self.ldk < kv_width || self.ldv < kv_width {
            return Err(Error::new(format!(
                "a stride below its row length: ldq {} and ldo {} for {q_width}, ldk {} and ldv {} for {kv_width}",
                self.ldq, self.ldo, self.ldk, self.ldv
            )));
        }
        Ok(())
    }
}

/// The shape as the kernel reads it (`AttentionShape` of `attention.metal`).
#[repr(C)]
#[derive(Clone, Copy)]
struct ShapeArguments {
    tokens: u32,
    sequences: u32,
    heads: u32,
    kv_heads: u32,
    ldq: u32,
    ldk: u32,
    ldv: u32,
    ldo: u32,
    q_blocks: u32,
    scratch_stride: u32,
    key_chunk: u32,
    chunks: u32,
    scale: f32,
}

/// The operands of one dispatch. `scratch` is given exactly for the tiled
/// form and for a shape with a key chunk, with at least
/// [`Attention::scratch_bytes`].
#[derive(Debug, Clone, Copy)]
pub struct AttentionOperands<'a> {
    /// The queries, `tokens` rows.
    pub q: Operand<'a>,
    /// The keys, `tokens` rows.
    pub k: Operand<'a>,
    /// The values, `tokens` rows.
    pub v: Operand<'a>,
    /// The output, `tokens` rows.
    pub o: Operand<'a>,
    /// The extent table, `sequences` entries.
    pub extents: Operand<'a>,
    /// The scratch of the tiled form, or the partials of the split form.
    pub scratch: Option<Operand<'a>>,
}

/// One configuration of the routine with its pipelines: the kernel, and
/// for the streaming form the split kernel and the merge beside it.
#[derive(Debug, Clone, Copy)]
pub struct Attention<'library> {
    pipeline: Pipeline<'library>,
    split: Option<(Pipeline<'library>, Pipeline<'library>)>,
    head_dim: u32,
    options: AttentionOptions,
    precision: Precision,
}

impl<'library> Attention<'library> {
    /// The head dimensions the kernel source instantiates.
    pub const HEAD_DIMS: [u32; 3] = [32, 64, 128];

    /// The threads of one threadgroup: four SIMD-groups of eight query rows.
    pub const THREADS: u32 = 128;

    /// The pipeline for `head_dim` and `options` over fp32 activations.
    /// Fails on a head dimension the source does not instantiate, with the
    /// library's message naming the function.
    pub fn new(library: &'library Library, head_dim: u32, options: AttentionOptions) -> Result<Self, Error> {
        Self::with_precision(library, head_dim, options, Precision::F32)
    }

    /// [`Attention::new`] over activations of `precision`: q, k, v and o
    /// are read and written in that type, the scores and the softmax are
    /// fp32.
    pub fn with_precision(
        library: &'library Library,
        head_dim: u32,
        options: AttentionOptions,
        precision: Precision,
    ) -> Result<Self, Error> {
        if let Some(base) = options.rotary
            && !(base.is_finite() && base > 0.0)
        {
            return Err(Error::new(format!("a rotary base of {base}; it is a positive number")));
        }
        // The base is set whether or not the rotation is on, so that the
        // kernel's reference to it is always valued.
        let constants = |split: bool| {
            [
                Constant::Bool(0, options.form == Form::Tiled),
                Constant::Bool(1, options.causal),
                Constant::Bool(2, options.rotary.is_some()),
                Constant::F32(3, options.rotary.unwrap_or(0.0)),
                Constant::Bool(4, split),
            ]
        };
        let kernel = format!("attention_packed_d{head_dim}{}", precision.suffix());
        let pipeline = library.pipeline(&kernel, &constants(false))?;
        if pipeline.max_threads_per_threadgroup() < Self::THREADS {
            return Err(Error::new(format!(
                "the attention kernel needs {} threads per threadgroup, the pipeline allows {}",
                Self::THREADS,
                pipeline.max_threads_per_threadgroup()
            )));
        }
        let split = match options.form {
            Form::Streaming => Some((
                library.pipeline(&kernel, &constants(true))?,
                library.pipeline(&format!("attention_merge_d{head_dim}{}", precision.suffix()), &constants(true))?,
            )),
            Form::Tiled => None,
        };
        Ok(Attention { pipeline, split, head_dim, options, precision })
    }

    /// The activation type the pipeline was made for.
    #[must_use]
    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// The head dimension the pipeline was made for.
    #[must_use]
    pub fn head_dim(&self) -> u32 {
        self.head_dim
    }

    /// The options the pipeline was made for.
    #[must_use]
    pub fn options(&self) -> AttentionOptions {
        self.options
    }

    /// The bytes of scratch a dispatch of `shape` needs: zero for the
    /// streaming form without a key chunk, the partials of every (head,
    /// sequence, query block, chunk) with one ([`Attention::split_scratch_bytes`]),
    /// one score block per (head, sequence, query block) for the tiled form.
    #[must_use]
    pub fn scratch_bytes(&self, shape: &AttentionShape) -> usize {
        match self.options.form {
            Form::Streaming => Self::split_scratch_bytes(shape),
            Form::Tiled => {
                let blocks = shape.heads as usize * shape.sequences as usize * shape.query_blocks() as usize;
                blocks * AttentionShape::QUERY_BLOCK as usize * shape.scratch_stride() as usize * 4
            }
        }
    }

    /// The bytes of partials the split streaming form writes for `shape`:
    /// zero without a key chunk.
    #[must_use]
    pub fn split_scratch_bytes(shape: &AttentionShape) -> usize {
        if shape.key_chunk == 0 {
            return 0;
        }
        let blocks =
            shape.heads as usize * shape.sequences as usize * shape.query_blocks() as usize * shape.chunks() as usize;
        blocks * shape.partial_floats() * 4
    }

    /// Encodes the attention of `shape` into `pass`. Each operand is checked
    /// against the shape and its buffer before anything is encoded; the
    /// extent table itself is read by the GPU and is the caller's to keep
    /// true ([`Extent::check_table`] checks one on the CPU).
    pub fn encode(
        &self,
        pass: &mut Pass,
        shape: &AttentionShape,
        operands: &AttentionOperands<'_>,
    ) -> Result<(), Error> {
        shape.check()?;
        if shape.head_dim != self.head_dim {
            return Err(Error::new(format!(
                "the shape has a head dimension of {}, the pipeline was made for {}",
                shape.head_dim, self.head_dim
            )));
        }
        let q_width = shape.heads * shape.head_dim;
        let kv_width = shape.kv_heads * shape.head_dim;
        let element = self.precision.size();
        operands.q.check_aligned("q", extent(shape.tokens, q_width, shape.ldq), element)?;
        operands.k.check_aligned("k", extent(shape.tokens, kv_width, shape.ldk), element)?;
        operands.v.check_aligned("v", extent(shape.tokens, kv_width, shape.ldv), element)?;
        operands.o.check_aligned("o", extent(shape.tokens, q_width, shape.ldo), element)?;
        operands.extents.check_aligned("extents", shape.sequences as usize, Extent::SIZE)?;
        if shape.key_chunk > 0 && self.options.form == Form::Tiled {
            return Err(Error::new("a key chunk was given to the tiled form, which does not split"));
        }
        let scratch_bytes = self.scratch_bytes(shape);
        match (scratch_bytes > 0, operands.scratch) {
            (false, None) => {}
            (false, Some(_)) => {
                return Err(Error::new("a scratch was given to a dispatch that takes none"));
            }
            (true, None) => {
                return Err(Error::new(format!(
                    "the dispatch needs a scratch of {scratch_bytes} bytes and none was given"
                )));
            }
            (true, Some(scratch)) => {
                scratch.check_aligned("scratch", scratch_bytes / 4, 4)?;
                if !scratch.offset.is_multiple_of(16) {
                    return Err(Error::new("the scratch offset is not a multiple of 16 bytes"));
                }
            }
        }
        let arguments = ShapeArguments {
            tokens: shape.tokens,
            sequences: shape.sequences,
            heads: shape.heads,
            kv_heads: shape.kv_heads,
            ldq: shape.ldq,
            ldk: shape.ldk,
            ldv: shape.ldv,
            ldo: shape.ldo,
            q_blocks: shape.query_blocks(),
            scratch_stride: shape.scratch_stride(),
            key_chunk: shape.key_chunk,
            chunks: shape.chunks(),
            scale: 1.0 / (shape.head_dim as f32).sqrt(),
        };

        let split = match (shape.key_chunk > 0, self.split) {
            (false, _) => None,
            (true, Some(pair)) => Some(pair),
            (true, None) => return Err(Error::new("a key chunk was given to a pipeline without the split pair")),
        };
        pass.set_pipeline(split.map_or(self.pipeline, |(kernel, _)| kernel))?;
        pass.set_buffer(0, operands.q.buffer, operands.q.offset)?;
        pass.set_buffer(1, operands.k.buffer, operands.k.offset)?;
        pass.set_buffer(2, operands.v.buffer, operands.v.offset)?;
        pass.set_buffer(3, operands.o.buffer, operands.o.offset)?;
        pass.set_buffer(4, operands.extents.buffer, operands.extents.offset)?;
        pass.set_bytes(5, &arguments)?;
        if let Some(scratch) = operands.scratch {
            pass.set_buffer(6, scratch.buffer, scratch.offset)?;
        }
        // Every threadgroup is whole, because the kernel synchronises; the
        // split form's grid holds the chunks beside the heads.
        pass.dispatch_threads(
            (shape.query_blocks() * Self::THREADS, shape.sequences, shape.heads * shape.chunks()),
            (Self::THREADS, 1, 1),
        )?;
        if let (Some((_, merge)), Some(scratch)) = (split, operands.scratch) {
            // The merge over the partials, one threadgroup per query block;
            // the scratch was checked above.
            pass.set_pipeline(merge)?;
            pass.set_buffer(3, operands.o.buffer, operands.o.offset)?;
            pass.set_buffer(4, operands.extents.buffer, operands.extents.offset)?;
            pass.set_bytes(5, &arguments)?;
            pass.set_buffer(6, scratch.buffer, scratch.offset)?;
            pass.dispatch_threads(
                (shape.query_blocks() * Self::THREADS, shape.sequences, shape.heads),
                (Self::THREADS, 1, 1),
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shape_derives_its_blocks_and_checks_itself() {
        let shape = AttentionShape::packed(100, 3, 70, 12, 64);
        assert_eq!(shape.query_blocks(), 3);
        assert_eq!(shape.key_block(), 32);
        assert_eq!(shape.scratch_stride(), 96);
        assert!(shape.check().is_ok());
        let qwen = AttentionShape { kv_heads: 8, ..AttentionShape::packed(10, 1, 10, 16, 128) };
        assert_eq!(qwen.key_block(), 16);
        assert_eq!(qwen.scratch_stride(), 16);
        assert!(qwen.check().is_ok(), "a key stride wider than the key row is allowed");
        assert!(AttentionShape { ldk: 1024, ldv: 1024, ..qwen }.check().is_ok());
        assert!(AttentionShape { ldk: 1000, ..qwen }.check().is_err(), "a key stride below the key row");
        assert!(AttentionShape { kv_heads: 5, ..shape }.check().is_err(), "heads not a multiple of kv_heads");
        assert!(AttentionShape { max_length: 101, ..shape }.check().is_err(), "a sequence longer than the batch");
        assert!(AttentionShape { ldo: 700, ..shape }.check().is_err(), "a short stride");
        assert!(AttentionShape::packed(0, 1, 1, 1, 64).check().is_err());
        assert_eq!(shape.chunks(), 1);
        let split = AttentionShape { key_chunk: 32, ..shape };
        assert_eq!(split.chunks(), 3, "70 keys in chunks of 32");
        assert_eq!(Attention::split_scratch_bytes(&shape), 0);
        assert_eq!(Attention::split_scratch_bytes(&split), 12 * 3 * 3 * 3 * 32 * 66 * 4);
    }

    #[test]
    fn the_options_default_to_the_streaming_form_without_a_rotation_or_a_mask() {
        let options = AttentionOptions { form: Form::MEASURED, ..AttentionOptions::default() };
        assert_eq!(options, AttentionOptions { form: Form::Streaming, rotary: None, causal: false });
    }
}

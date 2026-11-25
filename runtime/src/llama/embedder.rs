//! Qwen3-Embedding-0.6B over llama.cpp: the cached f16 GGUF loaded through
//! `libllama` with every layer on the GPU, fed asirl's own token ids, one
//! pooled vector per sequence back (layer plan `261115-1524-…`, step 11).
//!
//! # The seam
//!
//! The pipeline hands the path what it hands the MLX path
//! (`crate::pipeline::embed`, `pooled_rows_llama`): per packed batch the ids
//! of its sequences back to back and the extent table. The path sets, per
//! token, the sequence id (the sequence's slot in the batch) and the position
//! (from 0 in every sequence), marks every token for output, decodes the
//! batch as one multi-sequence batch, reads the pooled vector of each
//! sequence with `llama_get_embeddings_seq` under the pooling `LAST` the
//! model's sentence-transformers files prescribe (for a GGUF file a caller
//! brings, the pooling its header names: `crate::model`, `# A GGUF file a
//! caller brings`), keeps the first `dimension`
//! values and scales them to unit length in Rust where a `Normalize` module
//! follows the pooling (the comparison runner `bench/llamacpp/runner.cpp`,
//! read and not linked, normalises the same way, accumulating in double).
//! Before each batch the context's memory is cleared, its metadata only: a
//! cleared cell is masked out and overwritten before it is read.
//!
//! # The context
//!
//! `n_ctx = n_batch = R`, the rows of the largest batch the pipeline packs,
//! `R = max(T, L)` with `T` the token bound
//! ([`crate::pipeline::BATCH_TOKENS`]) and `L` the load's maximum length,
//! the model's token limit (`crate::weights::budget`, `# The llama.cpp
//! path`); `n_seq_max` the sequences of a batch at most
//! ([`crate::pipeline::BATCH_SEQUENCES`]); one unified key-value buffer
//! (`kv_unified`); flash attention as the library decides, the key-value
//! types and the thread count as it defaults them, as the comparison runner
//! leaves them. The model is loaded with `n_gpu_layers` 999 and the file
//! mapped (`LLAMA_LOAD_MODE_MMAP`), which the Metal backend wraps as a buffer
//! without a copy, so the mapped GGUF is the path's file term.
//!
//! # `n_ubatch`, by measurement
//!
//! The physical batch the library computes at once, [`UBATCH`], was chosen on
//! 2026-11-18 on the M2 Max (`apple-m2-max-64gb`) by a screening of the two
//! values the plan names, `R` (32 768 on this model) and 2 048: the median
//! wall time of five timed passes over the frozen request set of
//! Qwen3-Embedding-0.6B (40 requests, 1 456 texts, 180 683 tokens), one
//! warm-up pass before, through `runtime/tests/closeness.rs`
//! (`the_wall_time_over_the_frozen_request_set`, with the switch of that time
//! selecting llama.cpp, retired by layer plan step 14 for the route, and
//! `ASIRL_LLAMACPP_UBATCH` set), one value after the other in one
//! process each:
//!
//! | `n_ubatch` | Timed passes (s) | Median (s) | Compute buffers reported |
//! |---|---|---|---|
//! | 32 768 (`R`) | 24.906, 25.224, 25.244, 25.292, 25.733 | 25.244 | 8 337 MiB (GPU 5 773, CPU 2 564) |
//! | **2 048** | 24.081, 24.432, 24.777, 24.822, 24.827 | **24.777** | 2 690 MiB (GPU 2 527, CPU 163) |
//!
//! 2 048 is the faster and is taken; it also holds 5.5 GiB less in compute
//! buffers. The interim record of the comparison runner names llama.cpp at
//! 23.927 s over the same set (1.04 times the taken median). Both values
//! passed the closeness check of C7 the same day (cosine minimum
//! 0.999998661 at 32 768).
//!
//! # Threads
//!
//! A llama.cpp context is not thread-safe, so every call into it runs under
//! the path's own lock, one batch after another; tokenisation runs outside
//! it. `runtime/tests/llama_threads.rs` holds sixteen threads to the bytes of
//! one.

use std::ffi::CString;
use std::path::Path;
use std::sync::Mutex;

use super::ffi;
use super::{BufferSizes, Capture, error, init};
use crate::error::{Code, Error};
use crate::gpu::routines::Extent;
use crate::gpu::routines::pool::Pooling;
use crate::model::encoder_bert::{BertShape, PathOptions};
use crate::pipeline::BATCH_SEQUENCES;

/// The physical batch of the context, or [`Ubatch::Rows`] for `R` (module
/// header, `# n_ubatch, by measurement`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ubatch {
    /// The rows of the context, `R`: the whole logical batch at once.
    Rows,
    /// A fixed number of rows, at most `R`.
    Fixed(u32),
}

/// The value taken by the screening of the module header: 2 048 rows.
pub const UBATCH: Ubatch = Ubatch::Fixed(2048);

impl Ubatch {
    /// The environment variable that replaces [`UBATCH`] for one load, read
    /// in `crate::model::Model::load`: `rows` or a number of rows. It exists
    /// for the screening the value was chosen by; a caller leaves it unset.
    pub const VARIABLE: &str = "ASIRL_LLAMACPP_UBATCH";

    /// The value `word` names: `rows`, or a positive number in decimal
    /// digits.
    pub fn parse(word: &str) -> Result<Ubatch, Error> {
        if word == "rows" {
            return Ok(Ubatch::Rows);
        }
        match word.parse::<u32>() {
            Ok(rows) if rows > 0 && word.bytes().all(|byte| byte.is_ascii_digit()) => Ok(Ubatch::Fixed(rows)),
            _ => Err(Error::argument(format!(
                "{} is \"{word}\"; it takes rows or a positive number of rows, and unset applies the measured value",
                Self::VARIABLE
            ))),
        }
    }

    /// The rows of the physical batch in a context of `rows` rows.
    #[must_use]
    pub fn rows(self, rows: u32) -> u32 {
        match self {
            Ubatch::Rows => rows,
            Ubatch::Fixed(fixed) => fixed.min(rows),
        }
    }
}

/// What the context is created with (module header, `# The context`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextSettings {
    /// `n_ctx` and `n_batch`: `R`.
    pub rows: u32,
    /// `n_ubatch`.
    pub ubatch: u32,
    /// `n_seq_max`.
    pub sequences: u32,
}

impl ContextSettings {
    /// The settings for a load whose maximum length is `max_length` tokens,
    /// with the physical batch `ubatch`.
    pub fn for_length(max_length: usize, ubatch: Ubatch) -> Result<ContextSettings, Error> {
        let rows = u32::try_from(crate::pipeline::BATCH_TOKENS.max(max_length))
            .map_err(|_| Error::argument(format!("a maximum length of {max_length} tokens exceeds 32 bits")))?;
        Ok(ContextSettings { rows, ubatch: ubatch.rows(rows), sequences: BATCH_SEQUENCES as u32 })
    }
}

/// The library's handles of one model, released in reverse order.
struct Handles {
    model: *mut ffi::llama_model,
    context: *mut ffi::llama_context,
    batch: Option<ffi::llama_batch>,
}

// SAFETY: the handles are used under the path's lock alone (module header,
// `# Threads`), and llama.cpp ties neither a model nor a context to the
// thread that made it.
unsafe impl Send for Handles {}

impl Drop for Handles {
    fn drop(&mut self) {
        // SAFETY: each handle was made by the matching call and is released
        // once, the batch first, then the context, then the model.
        unsafe {
            if let Some(batch) = self.batch.take() {
                ffi::llama_batch_free(batch);
            }
            if !self.context.is_null() {
                ffi::llama_free(self.context);
            }
            if !self.model.is_null() {
                ffi::llama_model_free(self.model);
            }
        }
    }
}

/// The Qwen3 embedder over llama.cpp (module header).
pub struct EmbedderLlama {
    handles: Mutex<Handles>,
    shape: BertShape,
    options: PathOptions,
    settings: ContextSettings,
    buffers: BufferSizes,
    normalise: bool,
}

impl std::fmt::Debug for EmbedderLlama {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EmbedderLlama")
            .field("shape", &self.shape)
            .field("settings", &self.settings)
            .field("buffers", &self.buffers)
            .field("normalise", &self.normalise)
            .finish_non_exhaustive()
    }
}

impl EmbedderLlama {
    /// Loads the GGUF at `path` for a model of `shape` into a context of
    /// `settings` (module header, `# The context`), pooled by `pooling`;
    /// `normalise` where a `Normalize` module follows the pooling.
    pub fn load(
        path: &Path,
        shape: BertShape,
        settings: ContextSettings,
        pooling: Pooling,
        normalise: bool,
    ) -> Result<EmbedderLlama, Error> {
        init();
        let text = path.to_str().ok_or_else(|| Error::argument("the GGUF file's path is not UTF-8").in_file(path))?;
        let c_path =
            CString::new(text).map_err(|_| Error::argument("the GGUF file's path holds a NUL").in_file(path))?;
        let pooling_type = match pooling {
            Pooling::Mean => ffi::LLAMA_POOLING_TYPE_MEAN,
            Pooling::First => ffi::LLAMA_POOLING_TYPE_CLS,
            Pooling::Last => ffi::LLAMA_POOLING_TYPE_LAST,
        };
        let capture = Capture::start();
        let mut handles = Handles { model: std::ptr::null_mut(), context: std::ptr::null_mut(), batch: None };
        // SAFETY: the default parameters are plain values; the path is
        // NUL-terminated and outlives the call.
        unsafe {
            let mut model_params = ffi::llama_model_default_params();
            model_params.n_gpu_layers = 999;
            model_params.load_mode = ffi::LLAMA_LOAD_MODE_MMAP;
            handles.model = ffi::llama_model_load_from_file(c_path.as_ptr(), model_params);
        }
        if handles.model.is_null() {
            return Err(
                error(Code::Format, "llama_model_load_from_file", "it loaded no model from the file").in_file(path)
            );
        }
        // SAFETY: a live model.
        let width = unsafe { ffi::llama_model_n_embd_out(handles.model) };
        if u32::try_from(width).ok() != Some(shape.width) {
            return Err(error(
                Code::Format,
                "llama_model_n_embd_out",
                &format!("the file yields {width} dimensions, and the model's hidden_size is {}", shape.width),
            )
            .in_file(path));
        }
        // SAFETY: the default parameters are plain values; the model is live.
        unsafe {
            let mut params = ffi::llama_context_default_params();
            params.n_ctx = settings.rows;
            params.n_batch = settings.rows;
            params.n_ubatch = settings.ubatch;
            params.n_seq_max = settings.sequences;
            params.embeddings = true;
            params.kv_unified = true;
            params.pooling_type = pooling_type;
            params.flash_attn_type = ffi::LLAMA_FLASH_ATTN_TYPE_AUTO;
            handles.context = ffi::llama_init_from_model(handles.model, params);
        }
        if handles.context.is_null() {
            return Err(error(
                Code::Gpu,
                "llama_init_from_model",
                &format!(
                    "it made no context of n_ctx {} n_ubatch {} n_seq_max {}",
                    settings.rows, settings.ubatch, settings.sequences
                ),
            ));
        }
        // SAFETY: a live context.
        let (n_ctx, n_ubatch) = unsafe { (ffi::llama_n_ctx(handles.context), ffi::llama_n_ubatch(handles.context)) };
        if (n_ctx, n_ubatch) != (settings.rows, settings.ubatch) {
            return Err(error(
                Code::Internal,
                "llama_init_from_model",
                &format!(
                    "the context took n_ctx {n_ctx} and n_ubatch {n_ubatch} where the load asked for {} and {}",
                    settings.rows, settings.ubatch
                ),
            ));
        }
        let rows = i32::try_from(settings.rows).map_err(|_| Error::internal("the context's rows exceed 32 bits"))?;
        // SAFETY: a plain allocation of `rows` tokens with one sequence id each.
        let batch = unsafe { ffi::llama_batch_init(rows, 0, 1) };
        if batch.token.is_null() || batch.pos.is_null() || batch.seq_id.is_null() || batch.logits.is_null() {
            return Err(error(Code::Memory, "llama_batch_init", &format!("it allocated no batch of {rows} tokens")));
        }
        handles.batch = Some(batch);
        let buffers = BufferSizes::parse(&capture.text());
        drop(capture);
        Ok(EmbedderLlama {
            handles: Mutex::new(handles),
            shape,
            options: PathOptions::STEP_30,
            settings,
            buffers,
            normalise,
        })
    }

    /// The dimensions of the model.
    #[must_use]
    pub fn shape(&self) -> &BertShape {
        &self.shape
    }

    /// The own path's options; the llama.cpp path has none of its own (its
    /// graph is the library's), so this is [`PathOptions::STEP_30`] for the
    /// enum's uniform answer and decides nothing.
    #[must_use]
    pub fn options(&self) -> &PathOptions {
        &self.options
    }

    /// What the context was created with.
    #[must_use]
    pub fn settings(&self) -> ContextSettings {
        self.settings
    }

    /// The buffers the library reported for the model and the context.
    #[must_use]
    pub fn buffers(&self) -> BufferSizes {
        self.buffers
    }

    /// The pooled rows of one packed batch (module header, `# The seam`):
    /// `ids` the batch's tokens back to back, `extents` one per sequence,
    /// `dimension` values per row back, scaled to unit length where the model
    /// normalises.
    pub fn encode_batch(&self, ids: &[u32], extents: &[Extent], dimension: usize) -> Result<Vec<f32>, Error> {
        let width = self.shape.width as usize;
        if dimension == 0 || dimension > width {
            return Err(Error::argument(format!("a cut to {dimension} dimensions; the model's vectors have {width}")));
        }
        if ids.is_empty() || ids.len() > self.settings.rows as usize {
            return Err(Error::argument(format!(
                "a batch of {} tokens; the llama.cpp context takes 1 to {}",
                ids.len(),
                self.settings.rows
            )));
        }
        if extents.is_empty() || extents.len() > self.settings.sequences as usize {
            return Err(Error::internal(format!(
                "a batch of {} sequences; the context takes 1 to {}",
                extents.len(),
                self.settings.sequences
            )));
        }
        if let Some(&id) = ids.iter().find(|&&id| id >= self.shape.vocab) {
            return Err(Error::argument(format!(
                "the token id {id} lies outside the vocabulary of {}",
                self.shape.vocab
            )));
        }
        let mut covered = 0usize;
        for extent in extents {
            if extent.length == 0 || extent.start as usize != covered {
                return Err(Error::internal("the extents do not cover the batch back to back"));
            }
            covered += extent.length as usize;
        }
        if covered != ids.len() {
            return Err(Error::internal(format!("the extents cover {covered} of {} tokens", ids.len())));
        }

        // Every figure written as an `int32_t` below is bounded by a check
        // above: a position and a count by the context's rows, which
        // `llama_batch_init` took as an `int32_t`, a slot by `n_seq_max`, an
        // id by the vocabulary, itself below `i32::MAX` in a GGUF file.
        let to_i32 = |value: usize| i32::try_from(value).map_err(|_| Error::internal("a batch figure above i32::MAX"));
        let handles = self.handles.lock().map_err(|_| Error::gpu("llama.cpp: the path's lock is poisoned"))?;
        let batch = handles.batch.ok_or_else(|| Error::internal("the batch is released"))?;
        let mut rows = Vec::with_capacity(extents.len() * dimension);
        // SAFETY: the context and the batch are live and held under the
        // lock; the batch was allocated for `settings.rows` tokens with one
        // sequence id each, and at most `ids.len()` of them are written.
        unsafe {
            let memory = ffi::llama_get_memory(handles.context);
            if !memory.is_null() {
                ffi::llama_memory_clear(memory, false);
            }
            let mut written = 0usize;
            for (slot, extent) in extents.iter().enumerate() {
                for position in 0..extent.length as usize {
                    let index = written;
                    *batch.token.add(index) = to_i32(ids[index] as usize)?;
                    *batch.pos.add(index) = to_i32(position)?;
                    *batch.n_seq_id.add(index) = 1;
                    *(*batch.seq_id.add(index)) = to_i32(slot)?;
                    *batch.logits.add(index) = 1;
                    written += 1;
                }
            }
            let mut call = batch;
            call.n_tokens = to_i32(written)?;
            let status = ffi::llama_decode(handles.context, call);
            if status != 0 {
                return Err(error(
                    Code::Gpu,
                    "llama_decode",
                    &format!("it returned {status} for a batch of {written} tokens in {} sequences", extents.len()),
                ));
            }
            for slot in 0..extents.len() {
                let pooled = ffi::llama_get_embeddings_seq(handles.context, to_i32(slot)?);
                if pooled.is_null() {
                    return Err(error(
                        Code::Gpu,
                        "llama_get_embeddings_seq",
                        &format!("it returned nothing for sequence {slot}"),
                    ));
                }
                let row = std::slice::from_raw_parts(pooled, dimension);
                let start = rows.len();
                rows.extend_from_slice(row);
                if self.normalise {
                    unit_length(&mut rows[start..]);
                }
            }
        }
        Ok(rows)
    }
}

/// Scales `row` to unit length, the sum of squares accumulated in double;
/// a zero row stays as it is.
fn unit_length(row: &mut [f32]) {
    let sum: f64 = row.iter().map(|&value| f64::from(value) * f64::from(value)).sum();
    if sum == 0.0 {
        return;
    }
    let inverse = 1.0 / sum.sqrt();
    for value in row {
        *value = (f64::from(*value) * inverse) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ubatch_variable_takes_rows_or_a_count() {
        assert_eq!(Ubatch::parse("rows").unwrap(), Ubatch::Rows);
        assert_eq!(Ubatch::parse("2048").unwrap(), Ubatch::Fixed(2048));
        for word in ["", "0", "-1", "2k", "Rows"] {
            let error = Ubatch::parse(word).unwrap_err();
            assert_eq!(error.code(), Code::Argument, "{word}");
            assert!(error.reason().contains(Ubatch::VARIABLE), "{error}");
        }
        assert_eq!(Ubatch::Fixed(2048).rows(32_768), 2048);
        assert_eq!(Ubatch::Fixed(65_536).rows(32_768), 32_768);
        assert_eq!(Ubatch::Rows.rows(8192), 8192);
    }

    #[test]
    fn the_context_holds_the_largest_batch_the_pipeline_packs() {
        let settings = ContextSettings::for_length(32_768, Ubatch::Fixed(2048)).unwrap();
        assert_eq!(settings, ContextSettings { rows: 32_768, ubatch: 2048, sequences: 16 });
        let short = ContextSettings::for_length(512, Ubatch::Rows).unwrap();
        assert_eq!(short, ContextSettings { rows: 8192, ubatch: 8192, sequences: 16 });
    }

    #[test]
    #[allow(clippy::float_cmp, reason = "the f32 roundings of 3/5 and 4/5 are the literals compared")]
    fn a_row_is_scaled_to_unit_length() {
        let mut row = [3.0f32, 4.0];
        unit_length(&mut row);
        assert_eq!(row, [0.6, 0.8]);
        let mut zero = [0.0f32; 3];
        unit_length(&mut zero);
        assert_eq!(zero, [0.0; 3]);
    }
}

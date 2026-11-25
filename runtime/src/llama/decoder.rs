//! A generative model over llama.cpp (layer plan `261115-1524-…`, step 22):
//! the cached quantised GGUF (`crate::gguf::mistral3`) loaded through
//! `libllama` with every layer on the GPU, fed asirl's own token ids, the
//! scores of the head back. The path answers the two calls of the MLX
//! decoder (`crate::mlx::decoder`, `# The two calls`) through
//! [`crate::model::Decoder`].
//!
//! # The two calls
//!
//! - [`DecoderLlama::prompt`] clears the context's memory and runs `ids`
//!   from position 0 as the one sequence 0, in chunks of [`SCORE_CHUNK`]
//!   tokens with the scores requested at every position, and returns the
//!   most likely next token at every position, read with
//!   `llama_get_logits_ith`: the argmax over the whole vocabulary, the lowest
//!   id on an exact tie. This is the scoring of the comparison runner
//!   (`bench/llamacpp/runner.cpp`, `scores`, read and not linked), whose
//!   run of the same configuration is bar (a) of the next-token check.
//! - [`DecoderLlama::step`] appends one token after what the state holds and
//!   returns its float32 scores over the vocabulary.
//!
//! # The context
//!
//! The comparison runner's generative context, as its closeness record of
//! the configuration states it: `n_ctx` the load's context
//! (`crate::mlx::decoder::GENERATE_CONTEXT`, 16 384, unless the model was
//! trained for fewer), `n_batch = n_ubatch =` [`BATCH`], one sequence,
//! flash attention as the library decides, the key-value types and the
//! thread count as it defaults them. The model is loaded with
//! `n_gpu_layers` 999 and the file mapped (`LLAMA_LOAD_MODE_MMAP`). The
//! load holds the vocabulary the file yields to `config.json`'s.
//!
//! # Threads
//!
//! A llama.cpp context is not thread-safe, so every call runs under the
//! path's own lock.

use std::ffi::CString;
use std::path::Path;
use std::sync::Mutex;

use super::ffi;
use super::{BufferSizes, Capture, error, init};
use crate::error::{Code, Error};
use crate::model::encoder_bert::{BertShape, PathOptions};

/// `n_batch` and `n_ubatch` of the context: the comparison runner's
/// `--batch` for the generative models.
pub const BATCH: u32 = 2048;

/// The tokens per `llama_decode` call while a prompt is scored at every
/// position: the comparison runner's `--score-batch`.
pub const SCORE_CHUNK: usize = 512;

/// The library's handles of one model, released in reverse order.
struct Handles {
    model: *mut ffi::llama_model,
    context: *mut ffi::llama_context,
    batch: Option<ffi::llama_batch>,
    /// The positions the memory holds.
    length: usize,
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

/// A generative model over llama.cpp (module header).
pub struct DecoderLlama {
    handles: Mutex<Handles>,
    shape: BertShape,
    options: PathOptions,
    context: usize,
    buffers: BufferSizes,
}

impl std::fmt::Debug for DecoderLlama {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecoderLlama")
            .field("shape", &self.shape)
            .field("context", &self.context)
            .field("buffers", &self.buffers)
            .finish_non_exhaustive()
    }
}

impl DecoderLlama {
    /// Loads the GGUF at `path` for a model of `shape` into a context of
    /// `context` positions (module header, `# The context`).
    pub fn load(path: &Path, shape: BertShape, context: usize) -> Result<DecoderLlama, Error> {
        init();
        let text = path.to_str().ok_or_else(|| Error::argument("the cached file's path is not UTF-8").in_file(path))?;
        let c_path =
            CString::new(text).map_err(|_| Error::argument("the cached file's path holds a NUL").in_file(path))?;
        let n_ctx = u32::try_from(context).map_err(|_| Error::argument("a context of more than 2^32 positions"))?;
        let capture = Capture::start();
        let mut handles =
            Handles { model: std::ptr::null_mut(), context: std::ptr::null_mut(), batch: None, length: 0 };
        // SAFETY: the default parameters are plain values; the path is
        // NUL-terminated and outlives the call.
        unsafe {
            let mut model_params = ffi::llama_model_default_params();
            model_params.n_gpu_layers = 999;
            model_params.load_mode = ffi::LLAMA_LOAD_MODE_MMAP;
            handles.model = ffi::llama_model_load_from_file(c_path.as_ptr(), model_params);
        }
        if handles.model.is_null() {
            return Err(error(Code::Format, "llama_model_load_from_file", "it loaded no model from the cached file")
                .in_file(path));
        }
        // SAFETY: a live model; its vocabulary lives as long as it.
        let vocab = unsafe { ffi::llama_vocab_n_tokens(ffi::llama_model_get_vocab(handles.model)) };
        if u32::try_from(vocab).ok() != Some(shape.vocab) {
            return Err(error(
                Code::Format,
                "llama_vocab_n_tokens",
                &format!("the file yields {vocab} tokens, and config.json's vocab_size is {}", shape.vocab),
            )
            .in_file(path));
        }
        let ubatch = BATCH.min(n_ctx);
        // SAFETY: the default parameters are plain values; the model is live.
        unsafe {
            let mut params = ffi::llama_context_default_params();
            params.n_ctx = n_ctx;
            params.n_batch = ubatch;
            params.n_ubatch = ubatch;
            params.n_seq_max = 1;
            params.embeddings = false;
            params.flash_attn_type = ffi::LLAMA_FLASH_ATTN_TYPE_AUTO;
            handles.context = ffi::llama_init_from_model(handles.model, params);
        }
        if handles.context.is_null() {
            return Err(error(
                Code::Gpu,
                "llama_init_from_model",
                &format!("it made no context of n_ctx {n_ctx} n_ubatch {ubatch}"),
            ));
        }
        // SAFETY: a live context.
        let (got_ctx, got_ubatch) =
            unsafe { (ffi::llama_n_ctx(handles.context), ffi::llama_n_ubatch(handles.context)) };
        if (got_ctx, got_ubatch) != (n_ctx, ubatch) {
            return Err(error(
                Code::Internal,
                "llama_init_from_model",
                &format!(
                    "the context took n_ctx {got_ctx} and n_ubatch {got_ubatch} where the load asked for {n_ctx} and {ubatch}"
                ),
            ));
        }
        let rows = i32::try_from(ubatch).map_err(|_| Error::internal("the batch's rows exceed 32 bits"))?;
        // SAFETY: a plain allocation of `rows` tokens with one sequence id each.
        let batch = unsafe { ffi::llama_batch_init(rows, 0, 1) };
        if batch.token.is_null() || batch.pos.is_null() || batch.seq_id.is_null() || batch.logits.is_null() {
            return Err(error(Code::Memory, "llama_batch_init", &format!("it allocated no batch of {rows} tokens")));
        }
        handles.batch = Some(batch);
        let buffers = BufferSizes::parse(&capture.text());
        drop(capture);
        Ok(DecoderLlama { handles: Mutex::new(handles), shape, options: PathOptions::STEP_30, context, buffers })
    }

    /// The model's dimensions.
    #[must_use]
    pub fn shape(&self) -> &BertShape {
        &self.shape
    }

    /// The own path's options; the decoder has none of its own.
    #[must_use]
    pub fn options(&self) -> &PathOptions {
        &self.options
    }

    /// The buffers the library reported for the model and the context.
    #[must_use]
    pub fn buffers(&self) -> BufferSizes {
        self.buffers
    }

    /// The positions a call may reach, prompt and steps together.
    #[must_use]
    pub fn context(&self) -> usize {
        self.context
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, Handles>, Error> {
        self.handles.lock().map_err(|_| Error::gpu("llama.cpp: the path's lock is poisoned"))
    }

    fn admit(&self, from: usize, ids: &[u32]) -> Result<(), Error> {
        if from + ids.len() > self.context {
            return Err(Error::argument(format!(
                "the call reaches position {}, past the {} positions the load of this mistral3 model is sized for",
                from + ids.len(),
                self.context
            )));
        }
        if let Some(&id) = ids.iter().find(|&&id| id >= self.shape.vocab) {
            return Err(Error::argument(format!(
                "the token id {id} lies outside the vocabulary of {}",
                self.shape.vocab
            )));
        }
        Ok(())
    }

    /// Decodes `ids` at the positions from `handles.length`, as sequence 0,
    /// the scores requested at every position where `every` and at the last
    /// one otherwise. `ids` is at most [`BATCH`] long and admitted.
    fn feed(handles: &mut Handles, ids: &[u32], every: bool) -> Result<(), Error> {
        let batch = handles.batch.ok_or_else(|| Error::internal("the batch is released"))?;
        let to_i32 = |value: usize| i32::try_from(value).map_err(|_| Error::internal("a batch figure above i32::MAX"));
        // SAFETY: the context and the batch are live and held under the
        // lock; the batch was allocated for `BATCH` tokens with one sequence
        // id each, and `ids` holds at most that many.
        unsafe {
            for (index, &id) in ids.iter().enumerate() {
                *batch.token.add(index) = to_i32(id as usize)?;
                *batch.pos.add(index) = to_i32(handles.length + index)?;
                *batch.n_seq_id.add(index) = 1;
                *(*batch.seq_id.add(index)) = 0;
                *batch.logits.add(index) = i8::from(every || index + 1 == ids.len());
            }
            let mut call = batch;
            call.n_tokens = to_i32(ids.len())?;
            let status = ffi::llama_decode(handles.context, call);
            if status != 0 {
                return Err(error(
                    Code::Gpu,
                    "llama_decode",
                    &format!("it returned {status} for a batch of {} tokens at position {}", ids.len(), handles.length),
                ));
            }
        }
        handles.length += ids.len();
        Ok(())
    }

    /// The scores of output row `row` of the last decode.
    fn scores(&self, handles: &Handles, row: usize) -> Result<&[f32], Error> {
        let index = i32::try_from(row).map_err(|_| Error::internal("an output row above i32::MAX"))?;
        // SAFETY: a live context; the row was requested by the last decode,
        // and the library holds `vocab` scores per row until the next one.
        unsafe {
            let logits = ffi::llama_get_logits_ith(handles.context, index);
            if logits.is_null() {
                return Err(error(Code::Gpu, "llama_get_logits_ith", &format!("it returned nothing for row {row}")));
            }
            Ok(std::slice::from_raw_parts(logits, self.shape.vocab as usize))
        }
    }

    /// The most likely next token at every position of `ids`, run from
    /// position 0 (module header, `# The two calls`).
    pub fn prompt(&self, ids: &[u32]) -> Result<Vec<u32>, Error> {
        if ids.is_empty() {
            return Err(Error::argument("a prompt of no tokens"));
        }
        self.admit(0, ids)?;
        let mut handles = self.lock()?;
        // SAFETY: a live context under the lock.
        unsafe {
            let memory = ffi::llama_get_memory(handles.context);
            if !memory.is_null() {
                ffi::llama_memory_clear(memory, true);
            }
        }
        handles.length = 0;
        let mut picked = Vec::with_capacity(ids.len());
        for chunk in ids.chunks(SCORE_CHUNK) {
            Self::feed(&mut handles, chunk, true)?;
            for row in 0..chunk.len() {
                picked.push(most_likely(self.scores(&handles, row)?));
            }
        }
        Ok(picked)
    }

    /// The float32 scores of the token after `id`, appended at the end of
    /// what the state holds (module header, `# The two calls`).
    pub fn step(&self, id: u32) -> Result<Vec<f32>, Error> {
        let mut handles = self.lock()?;
        self.admit(handles.length, &[id])?;
        Self::feed(&mut handles, &[id], false)?;
        Ok(self.scores(&handles, 0)?.to_vec())
    }

    /// Empties the state: the next call starts at position 0.
    pub fn reset(&self) -> Result<(), Error> {
        let mut handles = self.lock()?;
        // SAFETY: a live context under the lock.
        unsafe {
            let memory = ffi::llama_get_memory(handles.context);
            if !memory.is_null() {
                ffi::llama_memory_clear(memory, true);
            }
        }
        handles.length = 0;
        Ok(())
    }
}

/// The argmax over `scores`, the lowest id on an exact tie (module header).
fn most_likely(scores: &[f32]) -> u32 {
    let mut best = 0usize;
    for (id, &score) in scores.iter().enumerate().skip(1) {
        if score > scores[best] {
            best = id;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::most_likely;

    #[test]
    fn the_most_likely_token_is_the_lowest_id_on_an_exact_tie() {
        assert_eq!(most_likely(&[0.5, 2.0, 2.0, 1.0]), 1);
        assert_eq!(most_likely(&[3.0, 3.0]), 0);
        assert_eq!(most_likely(&[f32::NAN, 1.0]), 0);
    }
}

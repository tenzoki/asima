//! `asima_embed` and the accessors of `asima_result`, over
//! [`crate::pipeline::embed`].
//!
//! The result keeps the vectors back to back in one allocation, `count ×
//! dimension` floats, so that `asima_result_vector` is an offset and a Go
//! caller copies each row without a second allocation on this side.

use std::ffi::c_char;
use std::ptr;

use crate::error::Error;
use crate::pipeline::{EmbedOptions, EmbedResult};

use super::{asima_error, asima_model, fail, guarded, model_ref, succeed, text_argument};

/// `asima_embed_options` of the header.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct asima_embed_options {
    /// The prefix put in front of every text; NULL or "" for none.
    pub prefix: *const c_char,
    /// The cut of every vector; 0 for the whole vector.
    pub dimensions: usize,
    /// The token limit; 0 for the model's own.
    pub token_limit: usize,
}

impl Default for asima_embed_options {
    fn default() -> Self {
        asima_embed_options { prefix: ptr::null(), dimensions: 0, token_limit: 0 }
    }
}

impl asima_embed_options {
    /// # Safety
    ///
    /// `prefix` is NULL or a NUL-terminated string that outlives the call.
    unsafe fn to_options(self) -> Result<EmbedOptions, Error> {
        let prefix = if self.prefix.is_null() {
            None
        } else {
            // SAFETY: the caller's contract above.
            let text = unsafe { text_argument(self.prefix, "options.prefix") }?;
            (!text.is_empty()).then(|| text.to_owned())
        };
        Ok(EmbedOptions {
            prefix,
            dimensions: (self.dimensions > 0).then_some(self.dimensions),
            token_limit: (self.token_limit > 0).then_some(self.token_limit),
        })
    }
}

/// The embeddings of one call behind `asima_result *`.
pub struct asima_result {
    dimension: usize,
    /// `count × dimension`, row `i` at `i * dimension`.
    vectors: Vec<f32>,
    shortened: Vec<bool>,
    tokens: Vec<usize>,
}

impl asima_result {
    fn new(result: EmbedResult) -> asima_result {
        let dimension = result.dimension;
        let mut vectors = Vec::with_capacity(result.embeddings.len() * dimension);
        let mut shortened = Vec::with_capacity(result.embeddings.len());
        let mut tokens = Vec::with_capacity(result.embeddings.len());
        for embedding in result.embeddings {
            debug_assert_eq!(embedding.vector.len(), dimension);
            vectors.extend_from_slice(&embedding.vector);
            shortened.push(embedding.shortened);
            tokens.push(embedding.tokens);
        }
        asima_result { dimension, vectors, shortened, tokens }
    }

    /// The number of embeddings.
    #[must_use]
    pub fn count(&self) -> usize {
        self.tokens.len()
    }

    /// The length of every vector.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// The vector of text `index`, when there is one.
    #[must_use]
    pub fn vector(&self, index: usize) -> Option<&[f32]> {
        (index < self.count()).then(|| &self.vectors[index * self.dimension..(index + 1) * self.dimension])
    }
}

/// The result behind a handle, or an argument error for NULL.
///
/// # Safety
///
/// `result` is NULL or a live handle.
unsafe fn result_ref<'a>(result: *const asima_result) -> Result<&'a asima_result, Error> {
    if result.is_null() {
        return Err(Error::argument("result is NULL"));
    }
    // SAFETY: the caller's contract above.
    Ok(unsafe { &*result })
}

/// Embeds `count` texts (header: `asima_embed`).
///
/// # Safety
///
/// `model` is a live handle; `texts` points to `count` NUL-terminated
/// strings, or `count` is 0; `options` is NULL or points to an
/// `asima_embed_options` whose `prefix` is NULL or a NUL-terminated string;
/// `out` is a valid pointer to write; `error` is NULL or one.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asima_embed(
    model: *mut asima_model,
    texts: *const *const c_char,
    count: usize,
    options: *const asima_embed_options,
    out: *mut *mut asima_result,
    error: *mut *mut asima_error,
) -> i32 {
    let embedded = guarded(|| {
        if out.is_null() {
            return Err(Error::argument("out is NULL"));
        }
        // SAFETY: the caller's contract above.
        let model = unsafe { model_ref(model) }?;
        if texts.is_null() && count > 0 {
            return Err(Error::argument(format!("texts is NULL for a count of {count}")));
        }
        let mut borrowed: Vec<&str> = Vec::with_capacity(count);
        for index in 0..count {
            // SAFETY: the caller's contract above: `count` pointers lie at `texts`.
            let text = unsafe { *texts.add(index) };
            // SAFETY: the caller's contract above.
            borrowed.push(unsafe { text_argument(text, &format!("texts[{index}]")) }?);
        }
        // SAFETY: the caller's contract above.
        let options = if options.is_null() { asima_embed_options::default() } else { unsafe { *options } };
        // SAFETY: the caller's contract above.
        let options = unsafe { options.to_options() }?;
        Ok(asima_result::new(model.embed(&borrowed, &options)?))
    });
    match embedded {
        // SAFETY: `out` was checked above; `error` by the caller's contract.
        Ok(result) => unsafe { succeed(out, error, result) },
        // SAFETY: the caller's contract above.
        Err(failure) => unsafe { fail(error, &failure) },
    }
}

/// The number of embeddings (header: `asima_result_count`); 0 for NULL.
///
/// # Safety
///
/// `result` is NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asima_result_count(result: *const asima_result) -> usize {
    // SAFETY: the caller's contract above.
    guarded(|| unsafe { result_ref(result) }.map(asima_result::count)).unwrap_or(0)
}

/// The length of every vector (header: `asima_result_dimension`); 0 for
/// NULL.
///
/// # Safety
///
/// `result` is NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asima_result_dimension(result: *const asima_result) -> usize {
    // SAFETY: the caller's contract above.
    guarded(|| unsafe { result_ref(result) }.map(asima_result::dimension)).unwrap_or(0)
}

/// The vector of text `index` (header: `asima_result_vector`); NULL for
/// NULL or an index out of range.
///
/// # Safety
///
/// `result` is NULL or a live handle; the pointer returned is valid until
/// the result is released.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asima_result_vector(result: *const asima_result, index: usize) -> *const f32 {
    // SAFETY: the caller's contract above.
    guarded(|| Ok(unsafe { result_ref(result) }?.vector(index).map_or(ptr::null(), <[f32]>::as_ptr)))
        .unwrap_or(ptr::null())
}

/// Whether text `index` was shortened (header: `asima_result_shortened`):
/// 1 or 0; 0 for NULL or an index out of range.
///
/// # Safety
///
/// `result` is NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asima_result_shortened(result: *const asima_result, index: usize) -> i32 {
    // SAFETY: the caller's contract above.
    guarded(|| Ok(unsafe { result_ref(result) }?.shortened.get(index).is_some_and(|&flag| flag))).map_or(0, i32::from)
}

/// The tokens text `index` was embedded from (header:
/// `asima_result_tokens`); 0 for NULL or an index out of range.
///
/// # Safety
///
/// `result` is NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asima_result_tokens(result: *const asima_result, index: usize) -> usize {
    // SAFETY: the caller's contract above.
    guarded(|| Ok(unsafe { result_ref(result) }?.tokens.get(index).copied().unwrap_or(0))).unwrap_or(0)
}

/// Releases a result (header: `asima_result_release`).
///
/// # Safety
///
/// `result` is NULL or a pointer `asima_embed` handed out, released once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asima_result_release(result: *mut asima_result) {
    if !result.is_null() {
        // SAFETY: the caller's contract above.
        drop(unsafe { Box::from_raw(result) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::Embedding;
    use std::ffi::CString;

    #[test]
    fn the_result_lays_the_vectors_back_to_back_and_answers_out_of_range_with_nothing() {
        let result = asima_result::new(EmbedResult {
            dimension: 2,
            embeddings: vec![
                Embedding { vector: vec![1.0, 2.0], shortened: false, tokens: 3 },
                Embedding { vector: vec![3.0, 4.0], shortened: true, tokens: 8 },
            ],
        });
        assert_eq!(result.count(), 2);
        assert_eq!(result.vector(1), Some(&[3.0f32, 4.0][..]));
        assert_eq!(result.vector(2), None);
        let handle = Box::into_raw(Box::new(result));
        // SAFETY: a live handle, released below.
        unsafe {
            assert_eq!(asima_result_count(handle), 2);
            assert_eq!(asima_result_dimension(handle), 2);
            assert_eq!((*asima_result_vector(handle, 1)).to_bits(), 3.0f32.to_bits());
            assert!(asima_result_vector(handle, 2).is_null());
            assert_eq!(asima_result_shortened(handle, 1), 1);
            assert_eq!(asima_result_shortened(handle, 0), 0);
            assert_eq!(asima_result_shortened(handle, 9), 0);
            assert_eq!(asima_result_tokens(handle, 1), 8);
            assert_eq!(asima_result_tokens(handle, 9), 0);
            asima_result_release(handle);
            assert_eq!(asima_result_count(ptr::null()), 0);
            assert!(asima_result_vector(ptr::null(), 0).is_null());
        }
    }

    #[test]
    fn the_options_map_zero_and_null_to_the_defaults() {
        // SAFETY: a NULL prefix.
        let options = unsafe { asima_embed_options::default().to_options() }.unwrap();
        assert_eq!(options, EmbedOptions::default());
        let prefix = CString::new("query: ").expect("a C string");
        let raw = asima_embed_options { prefix: prefix.as_ptr(), dimensions: 128, token_limit: 64 };
        // SAFETY: a live C string.
        let options = unsafe { raw.to_options() }.unwrap();
        assert_eq!(
            options,
            EmbedOptions { prefix: Some("query: ".to_owned()), dimensions: Some(128), token_limit: Some(64) }
        );
        let empty = CString::new("").expect("a C string");
        let raw = asima_embed_options { prefix: empty.as_ptr(), dimensions: 0, token_limit: 0 };
        // SAFETY: a live C string.
        assert_eq!(unsafe { raw.to_options() }.unwrap().prefix, None);
    }

    #[test]
    fn a_null_model_is_an_argument_error_and_no_crash() {
        let mut out: *mut asima_result = ptr::null_mut();
        let mut error: *mut asima_error = ptr::null_mut();
        // SAFETY: a NULL model with valid out and error pointers.
        let status = unsafe { asima_embed(ptr::null_mut(), ptr::null(), 0, ptr::null(), &raw mut out, &raw mut error) };
        assert_eq!(status, crate::error::Code::Argument.number());
        assert!(out.is_null());
        // SAFETY: the error the call handed out.
        unsafe {
            assert_eq!((*error).message(), "model is NULL");
            super::super::asima_error_free(error);
        }
    }
}

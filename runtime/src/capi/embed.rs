//! `asirl_embed` and its options, over [`crate::pipeline::embed`]; the
//! result it hands out is `asirl_result` of [`super::result`].

use std::ffi::c_char;
use std::ptr;

use crate::error::Error;
use crate::pipeline::EmbedOptions;

use super::result::asirl_result;
use super::{asirl_error, asirl_model, fail, guarded, model_ref, succeed, text_argument, texts_argument};

/// `asirl_embed_options` of the header.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct asirl_embed_options {
    /// The prefix put in front of every text; NULL or "" for none.
    pub prefix: *const c_char,
    /// The cut of every vector; 0 for the whole vector.
    pub dimensions: usize,
    /// The token limit; 0 for the model's own.
    pub token_limit: usize,
    /// 1 to fail on a text over the limit; 0 to shorten it with the flag.
    pub refuse_over_limit: i32,
}

impl Default for asirl_embed_options {
    fn default() -> Self {
        asirl_embed_options { prefix: ptr::null(), dimensions: 0, token_limit: 0, refuse_over_limit: 0 }
    }
}

impl asirl_embed_options {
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
            refuse_over_limit: self.refuse_over_limit != 0,
        })
    }
}

/// Embeds `count` texts (header: `asirl_embed`).
///
/// # Safety
///
/// `model` is a live handle; `texts` points to `count` NUL-terminated
/// strings, or `count` is 0; `options` is NULL or points to an
/// `asirl_embed_options` whose `prefix` is NULL or a NUL-terminated string;
/// `out` is a valid pointer to write; `error` is NULL or one.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_embed(
    model: *mut asirl_model,
    texts: *const *const c_char,
    count: usize,
    options: *const asirl_embed_options,
    out: *mut *mut asirl_result,
    error: *mut *mut asirl_error,
) -> i32 {
    let embedded = guarded(|| {
        if out.is_null() {
            return Err(Error::argument("out is NULL"));
        }
        // SAFETY: the caller's contract above.
        let model = unsafe { model_ref(model) }?;
        // SAFETY: the caller's contract above.
        let borrowed = unsafe { texts_argument(texts, count, "texts") }?;
        // SAFETY: the caller's contract above.
        let options = if options.is_null() { asirl_embed_options::default() } else { unsafe { *options } };
        // SAFETY: the caller's contract above.
        let options = unsafe { options.to_options() }?;
        Ok(asirl_result::embed(model.embed(&borrowed, &options)?))
    });
    match embedded {
        // SAFETY: `out` was checked above; `error` by the caller's contract.
        Ok(result) => unsafe { succeed(out, error, result) },
        // SAFETY: the caller's contract above.
        Err(failure) => unsafe { fail(error, &failure) },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    #[test]
    fn the_options_map_zero_and_null_to_the_defaults() {
        // SAFETY: a NULL prefix.
        let options = unsafe { asirl_embed_options::default().to_options() }.unwrap();
        assert_eq!(options, EmbedOptions::default());
        let prefix = CString::new("query: ").expect("a C string");
        let raw =
            asirl_embed_options { prefix: prefix.as_ptr(), dimensions: 128, token_limit: 64, refuse_over_limit: 1 };
        // SAFETY: a live C string.
        let options = unsafe { raw.to_options() }.unwrap();
        assert_eq!(
            options,
            EmbedOptions {
                prefix: Some("query: ".to_owned()),
                dimensions: Some(128),
                token_limit: Some(64),
                refuse_over_limit: true,
            }
        );
        let empty = CString::new("").expect("a C string");
        let raw = asirl_embed_options { prefix: empty.as_ptr(), ..asirl_embed_options::default() };
        // SAFETY: a live C string.
        assert_eq!(unsafe { raw.to_options() }.unwrap().prefix, None);
    }

    #[test]
    fn a_null_model_is_an_argument_error_and_no_crash() {
        let mut out: *mut asirl_result = ptr::null_mut();
        let mut error: *mut asirl_error = ptr::null_mut();
        // SAFETY: a NULL model with valid out and error pointers.
        let status = unsafe { asirl_embed(ptr::null_mut(), ptr::null(), 0, ptr::null(), &raw mut out, &raw mut error) };
        assert_eq!(status, crate::error::Code::Argument.number());
        assert!(out.is_null());
        // SAFETY: the error the call handed out.
        unsafe {
            assert_eq!((*error).message(), "model is NULL");
            super::super::asirl_error_free(error);
        }
    }
}

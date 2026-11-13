//! `asima_label_tokens` and `asima_label_pairs` with their options (plan
//! steps 37 and 42), over [`crate::pipeline::label_tokens`] and
//! [`crate::pipeline::label_pairs`]; the result they hand out is
//! `asima_result` of [`super::result`].

use std::ffi::c_char;

use crate::error::Error;
use crate::pipeline::LabelOptions;

use super::result::asima_result;
use super::{asima_error, asima_model, fail, guarded, model_ref, succeed, text_argument, texts_argument};

/// `asima_label_options` of the header.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct asima_label_options {
    /// The window of a token-label call and the limit of a pair, special
    /// tokens included; 0 for the model's own.
    pub token_limit: usize,
    /// Token labels: the stride between windows over a long text; 0 to
    /// shorten such a text instead.
    pub stride: usize,
    /// Token labels in windows: 1 when the last window holds the rest of
    /// the text; 0 when it is pulled back to hold a full body.
    pub last_window_remainder: i32,
    /// Token labels: 1 when the ids and labels leave out the template's
    /// special tokens; 0 when they carry them.
    pub drop_special_positions: i32,
    /// Token labels of a head with one score: the probability above which
    /// the label is 1; 0 for 0.5.
    pub threshold: f32,
    /// 1 to fail on a text or pair over the limit; 0 to shorten it with
    /// the flag.
    pub refuse_over_limit: i32,
}

impl Default for asima_label_options {
    fn default() -> Self {
        asima_label_options {
            token_limit: 0,
            stride: 0,
            last_window_remainder: 0,
            drop_special_positions: 0,
            threshold: 0.0,
            refuse_over_limit: 0,
        }
    }
}

impl asima_label_options {
    fn to_options(self) -> Result<LabelOptions, Error> {
        if !(0.0..=1.0).contains(&self.threshold) || self.threshold.is_nan() {
            return Err(Error::argument(format!("a threshold of {}; it lies in 0 to 1", self.threshold)));
        }
        Ok(LabelOptions {
            token_limit: (self.token_limit > 0).then_some(self.token_limit),
            stride: (self.stride > 0).then_some(self.stride),
            last_window_remainder: self.last_window_remainder != 0,
            drop_special_positions: self.drop_special_positions != 0,
            threshold: (self.threshold > 0.0).then_some(self.threshold),
            refuse_over_limit: self.refuse_over_limit != 0,
        })
    }
}

/// `asima_pair` of the header: a premise and a hypothesis.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct asima_pair {
    /// The first text.
    pub first: *const c_char,
    /// The second text.
    pub second: *const c_char,
}

/// Labels every token of `count` texts (header: `asima_label_tokens`).
///
/// # Safety
///
/// `model` is a live handle; `texts` points to `count` NUL-terminated
/// strings, or `count` is 0; `options` is NULL or points to an
/// `asima_label_options`; `out` is a valid pointer to write; `error` is NULL
/// or one.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asima_label_tokens(
    model: *mut asima_model,
    texts: *const *const c_char,
    count: usize,
    options: *const asima_label_options,
    out: *mut *mut asima_result,
    error: *mut *mut asima_error,
) -> i32 {
    let labelled = guarded(|| {
        if out.is_null() {
            return Err(Error::argument("out is NULL"));
        }
        // SAFETY: the caller's contract above.
        let model = unsafe { model_ref(model) }?;
        // SAFETY: the caller's contract above.
        let borrowed = unsafe { texts_argument(texts, count, "texts") }?;
        // SAFETY: the caller's contract above.
        let options = if options.is_null() { asima_label_options::default() } else { unsafe { *options } };
        Ok(asima_result::token_labels(model.label_tokens(&borrowed, &options.to_options()?)?))
    });
    match labelled {
        // SAFETY: `out` was checked above; `error` by the caller's contract.
        Ok(result) => unsafe { succeed(out, error, result) },
        // SAFETY: the caller's contract above.
        Err(failure) => unsafe { fail(error, &failure) },
    }
}

/// Labels `count` pairs (header: `asima_label_pairs`).
///
/// # Safety
///
/// `model` is a live handle; `pairs` points to `count` pairs of
/// NUL-terminated strings, or `count` is 0; `options` is NULL or points to
/// an `asima_label_options`; `out` is a valid pointer to write; `error` is
/// NULL or one.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asima_label_pairs(
    model: *mut asima_model,
    pairs: *const asima_pair,
    count: usize,
    options: *const asima_label_options,
    out: *mut *mut asima_result,
    error: *mut *mut asima_error,
) -> i32 {
    let labelled = guarded(|| {
        if out.is_null() {
            return Err(Error::argument("out is NULL"));
        }
        // SAFETY: the caller's contract above.
        let model = unsafe { model_ref(model) }?;
        if pairs.is_null() && count > 0 {
            return Err(Error::argument(format!("pairs is NULL for a count of {count}")));
        }
        let mut borrowed: Vec<(&str, &str)> = Vec::with_capacity(count);
        for index in 0..count {
            // SAFETY: the caller's contract above: `count` pairs lie at `pairs`.
            let pair = unsafe { *pairs.add(index) };
            // SAFETY: the caller's contract above.
            let first = unsafe { text_argument(pair.first, &format!("pairs[{index}].first")) }?;
            // SAFETY: the caller's contract above.
            let second = unsafe { text_argument(pair.second, &format!("pairs[{index}].second")) }?;
            borrowed.push((first, second));
        }
        // SAFETY: the caller's contract above.
        let options = if options.is_null() { asima_label_options::default() } else { unsafe { *options } };
        Ok(asima_result::pair_labels(model.label_pairs(&borrowed, &options.to_options()?)?))
    });
    match labelled {
        // SAFETY: `out` was checked above; `error` by the caller's contract.
        Ok(result) => unsafe { succeed(out, error, result) },
        // SAFETY: the caller's contract above.
        Err(failure) => unsafe { fail(error, &failure) },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    #[test]
    fn the_options_map_zero_to_the_defaults_and_refuse_a_threshold_outside_the_unit_interval() {
        assert_eq!(asima_label_options::default().to_options().unwrap(), LabelOptions::default());
        let raw = asima_label_options {
            token_limit: 512,
            stride: 256,
            last_window_remainder: 0,
            drop_special_positions: 1,
            threshold: 0.25,
            refuse_over_limit: 1,
        };
        assert_eq!(
            raw.to_options().unwrap(),
            LabelOptions {
                token_limit: Some(512),
                stride: Some(256),
                last_window_remainder: false,
                drop_special_positions: true,
                threshold: Some(0.25),
                refuse_over_limit: true,
            }
        );
        let error = asima_label_options { threshold: 1.5, ..asima_label_options::default() }.to_options().unwrap_err();
        assert_eq!(error.code(), crate::error::Code::Argument);
    }

    #[test]
    fn a_null_model_is_an_argument_error_through_both_calls() {
        let mut out: *mut asima_result = ptr::null_mut();
        let mut error: *mut asima_error = ptr::null_mut();
        // SAFETY: a NULL model with valid out and error pointers.
        let status =
            unsafe { asima_label_tokens(ptr::null_mut(), ptr::null(), 0, ptr::null(), &raw mut out, &raw mut error) };
        assert_eq!(status, crate::error::Code::Argument.number());
        assert!(out.is_null());
        // SAFETY: the error the call handed out.
        unsafe {
            assert_eq!((*error).message(), "model is NULL");
            super::super::asima_error_free(error);
        }
        // SAFETY: as above.
        let status =
            unsafe { asima_label_pairs(ptr::null_mut(), ptr::null(), 0, ptr::null(), &raw mut out, ptr::null_mut()) };
        assert_eq!(status, crate::error::Code::Argument.number());
    }
}

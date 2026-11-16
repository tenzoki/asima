//! `asirl_result` and its accessors: the one result handle of the three
//! encoder calls, over the result types of [`crate::pipeline`].
//!
//! A result is of the kind of the call that made it, and every accessor
//! answers for the kinds it applies to and with "nothing" (0 or NULL) for
//! the others, so a caller reads a result the way it made it and never
//! frees what an accessor hands out:
//!
//! | Accessor | `asirl_embed` | `asirl_label_tokens` | `asirl_label_pairs` |
//! |---|---|---|---|
//! | `count` | texts | texts | pairs |
//! | `dimension` | the vector's length | 0 | 0 |
//! | `label_count`, `label_name` | 0, NULL | the head's labels | the head's labels |
//! | `vector(i)` | the vector | NULL | NULL |
//! | `tokens(i)` | the text's tokens | the text's ids | the pair's tokens |
//! | `ids(i)` | NULL | `tokens(i)` ids | NULL |
//! | `labels(i)` | NULL | `tokens(i)` labels | one label |
//! | `scores(i)` | NULL | `tokens(i)` probabilities | `label_count` probabilities |
//! | `shortened(i)` | the flag | the flag | the flag |
//!
//! The values of one kind lie back to back in one allocation each, so an
//! accessor is an offset and a Go caller copies each row without a second
//! allocation on this side.

use std::ffi::{CString, c_char};
use std::ptr;

use crate::error::Error;
use crate::pipeline::{EmbedResult, LabelPairsResult, LabelTokensResult};

use super::guarded;

/// The result of one encoder call behind `asirl_result *`.
pub struct asirl_result {
    kind: Kind,
    /// The head's label names as C strings; empty for an embedding.
    names: Vec<CString>,
    /// `embed`: the vectors, `count × dimension`; `label_tokens`: the
    /// probabilities, one per id; `label_pairs`: the probabilities, `count ×
    /// label_count`.
    values: Vec<f32>,
    /// `label_tokens`: the ids of every text back to back.
    ids: Vec<u32>,
    /// `label_tokens`: one label per id; `label_pairs`: one label per pair.
    labels: Vec<u32>,
    /// Per entry: where its ids, labels and values start, and how many
    /// ids it has (`label_tokens`); for the other kinds the row width is
    /// fixed and the starts are multiples of it.
    starts: Vec<usize>,
    lengths: Vec<usize>,
    shortened: Vec<bool>,
    tokens: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Embed { dimension: usize },
    TokenLabels,
    PairLabels { classes: usize },
}

impl asirl_result {
    pub(super) fn embed(result: EmbedResult) -> asirl_result {
        let dimension = result.dimension;
        let count = result.embeddings.len();
        let mut values = Vec::with_capacity(count * dimension);
        let mut shortened = Vec::with_capacity(count);
        let mut tokens = Vec::with_capacity(count);
        for embedding in result.embeddings {
            debug_assert_eq!(embedding.vector.len(), dimension);
            values.extend_from_slice(&embedding.vector);
            shortened.push(embedding.shortened);
            tokens.push(embedding.tokens);
        }
        asirl_result {
            kind: Kind::Embed { dimension },
            names: Vec::new(),
            values,
            ids: Vec::new(),
            labels: Vec::new(),
            starts: (0..count).map(|index| index * dimension).collect(),
            lengths: vec![dimension; count],
            shortened,
            tokens,
        }
    }

    pub(super) fn token_labels(result: LabelTokensResult) -> asirl_result {
        let count = result.texts.len();
        let mut values = Vec::new();
        let mut ids = Vec::new();
        let mut labels = Vec::new();
        let mut starts = Vec::with_capacity(count);
        let mut lengths = Vec::with_capacity(count);
        let mut shortened = Vec::with_capacity(count);
        let mut tokens = Vec::with_capacity(count);
        for text in result.texts {
            debug_assert!(text.ids.len() == text.labels.len() && text.ids.len() == text.scores.len());
            starts.push(ids.len());
            lengths.push(text.ids.len());
            tokens.push(text.ids.len());
            ids.extend_from_slice(&text.ids);
            labels.extend_from_slice(&text.labels);
            values.extend_from_slice(&text.scores);
            shortened.push(text.shortened);
        }
        asirl_result {
            kind: Kind::TokenLabels,
            names: c_names(&result.names),
            values,
            ids,
            labels,
            starts,
            lengths,
            shortened,
            tokens,
        }
    }

    pub(super) fn pair_labels(result: LabelPairsResult) -> asirl_result {
        let classes = result.names.len();
        let count = result.pairs.len();
        let mut values = Vec::with_capacity(count * classes);
        let mut labels = Vec::with_capacity(count);
        let mut shortened = Vec::with_capacity(count);
        let mut tokens = Vec::with_capacity(count);
        for pair in result.pairs {
            debug_assert_eq!(pair.probabilities.len(), classes);
            values.extend_from_slice(&pair.probabilities);
            labels.push(pair.label);
            shortened.push(pair.shortened);
            tokens.push(pair.tokens);
        }
        asirl_result {
            kind: Kind::PairLabels { classes },
            names: c_names(&result.names),
            values,
            ids: Vec::new(),
            labels,
            starts: (0..count).map(|index| index * classes).collect(),
            lengths: vec![classes; count],
            shortened,
            tokens,
        }
    }

    /// The number of entries: texts, or pairs.
    #[must_use]
    pub fn count(&self) -> usize {
        self.tokens.len()
    }

    /// The length of every vector; 0 for a label result.
    #[must_use]
    pub fn dimension(&self) -> usize {
        match self.kind {
            Kind::Embed { dimension } => dimension,
            Kind::TokenLabels | Kind::PairLabels { .. } => 0,
        }
    }

    /// The number of label names; 0 for an embedding.
    #[must_use]
    pub fn label_count(&self) -> usize {
        self.names.len()
    }

    /// The name of label `label`, when there is one.
    #[must_use]
    pub fn label_name(&self, label: usize) -> Option<&CString> {
        self.names.get(label)
    }

    /// The vector of text `index`, when the result is an embedding and the
    /// index is in range.
    #[must_use]
    pub fn vector(&self, index: usize) -> Option<&[f32]> {
        matches!(self.kind, Kind::Embed { .. }).then(|| self.row(&self.values, index)).flatten()
    }

    /// The token ids of text `index`, when the result is of token labels
    /// and the index is in range.
    #[must_use]
    pub fn ids(&self, index: usize) -> Option<&[u32]> {
        (self.kind == Kind::TokenLabels).then(|| self.row(&self.ids, index)).flatten()
    }

    /// The labels of entry `index`: one per id of a text, the one label of
    /// a pair; `None` for an embedding or an index out of range.
    #[must_use]
    pub fn labels(&self, index: usize) -> Option<&[u32]> {
        match self.kind {
            Kind::Embed { .. } => None,
            Kind::TokenLabels => self.row(&self.labels, index),
            Kind::PairLabels { .. } => self.labels.get(index..index + 1),
        }
    }

    /// The probabilities of entry `index`: one per id of a text, one per
    /// class of a pair; `None` for an embedding or an index out of range.
    #[must_use]
    pub fn scores(&self, index: usize) -> Option<&[f32]> {
        (!matches!(self.kind, Kind::Embed { .. })).then(|| self.row(&self.values, index)).flatten()
    }

    /// Whether entry `index` was shortened; false out of range.
    #[must_use]
    pub fn shortened(&self, index: usize) -> bool {
        self.shortened.get(index).is_some_and(|&flag| flag)
    }

    /// The tokens of entry `index` (module header); 0 out of range.
    #[must_use]
    pub fn tokens(&self, index: usize) -> usize {
        self.tokens.get(index).copied().unwrap_or(0)
    }

    fn row<'a, T>(&self, values: &'a [T], index: usize) -> Option<&'a [T]> {
        let start = *self.starts.get(index)?;
        let length = *self.lengths.get(index)?;
        values.get(start..start + length)
    }
}

fn c_names(names: &[String]) -> Vec<CString> {
    names.iter().map(|name| CString::new(name.replace('\0', "\u{FFFD}")).expect("no NUL remains")).collect()
}

/// The result behind a handle, or an argument error for NULL.
///
/// # Safety
///
/// `result` is NULL or a live handle.
unsafe fn result_ref<'a>(result: *const asirl_result) -> Result<&'a asirl_result, Error> {
    if result.is_null() {
        return Err(Error::argument("result is NULL"));
    }
    // SAFETY: the caller's contract above.
    Ok(unsafe { &*result })
}

/// The number of entries (header: `asirl_result_count`); 0 for NULL.
///
/// # Safety
///
/// `result` is NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_result_count(result: *const asirl_result) -> usize {
    // SAFETY: the caller's contract above.
    guarded(|| unsafe { result_ref(result) }.map(asirl_result::count)).unwrap_or(0)
}

/// The length of every vector (header: `asirl_result_dimension`); 0 for
/// NULL or a label result.
///
/// # Safety
///
/// `result` is NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_result_dimension(result: *const asirl_result) -> usize {
    // SAFETY: the caller's contract above.
    guarded(|| unsafe { result_ref(result) }.map(asirl_result::dimension)).unwrap_or(0)
}

/// The number of label names (header: `asirl_result_label_count`); 0 for
/// NULL or an embedding.
///
/// # Safety
///
/// `result` is NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_result_label_count(result: *const asirl_result) -> usize {
    // SAFETY: the caller's contract above.
    guarded(|| unsafe { result_ref(result) }.map(asirl_result::label_count)).unwrap_or(0)
}

/// The name of label `label` (header: `asirl_result_label_name`); NULL for
/// NULL, an embedding or a label out of range.
///
/// # Safety
///
/// `result` is NULL or a live handle; the pointer returned is valid until
/// the result is released.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_result_label_name(result: *const asirl_result, label: usize) -> *const c_char {
    // SAFETY: the caller's contract above.
    guarded(|| Ok(unsafe { result_ref(result) }?.label_name(label).map_or(ptr::null(), |name| name.as_ptr())))
        .unwrap_or(ptr::null())
}

/// The vector of text `index` (header: `asirl_result_vector`); NULL for
/// NULL, a label result or an index out of range.
///
/// # Safety
///
/// `result` is NULL or a live handle; the pointer returned is valid until
/// the result is released.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_result_vector(result: *const asirl_result, index: usize) -> *const f32 {
    // SAFETY: the caller's contract above.
    guarded(|| Ok(unsafe { result_ref(result) }?.vector(index).map_or(ptr::null(), <[f32]>::as_ptr)))
        .unwrap_or(ptr::null())
}

/// The token ids of text `index` (header: `asirl_result_ids`); NULL for
/// NULL, a result other than token labels or an index out of range.
///
/// # Safety
///
/// `result` is NULL or a live handle; the pointer returned is valid until
/// the result is released.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_result_ids(result: *const asirl_result, index: usize) -> *const u32 {
    // SAFETY: the caller's contract above.
    guarded(|| Ok(unsafe { result_ref(result) }?.ids(index).map_or(ptr::null(), <[u32]>::as_ptr)))
        .unwrap_or(ptr::null())
}

/// The labels of entry `index` (header: `asirl_result_labels`); NULL for
/// NULL, an embedding or an index out of range.
///
/// # Safety
///
/// `result` is NULL or a live handle; the pointer returned is valid until
/// the result is released.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_result_labels(result: *const asirl_result, index: usize) -> *const u32 {
    // SAFETY: the caller's contract above.
    guarded(|| Ok(unsafe { result_ref(result) }?.labels(index).map_or(ptr::null(), <[u32]>::as_ptr)))
        .unwrap_or(ptr::null())
}

/// The probabilities of entry `index` (header: `asirl_result_scores`); NULL
/// for NULL, an embedding or an index out of range.
///
/// # Safety
///
/// `result` is NULL or a live handle; the pointer returned is valid until
/// the result is released.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_result_scores(result: *const asirl_result, index: usize) -> *const f32 {
    // SAFETY: the caller's contract above.
    guarded(|| Ok(unsafe { result_ref(result) }?.scores(index).map_or(ptr::null(), <[f32]>::as_ptr)))
        .unwrap_or(ptr::null())
}

/// Whether entry `index` was shortened (header: `asirl_result_shortened`):
/// 1 or 0; 0 for NULL or an index out of range.
///
/// # Safety
///
/// `result` is NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_result_shortened(result: *const asirl_result, index: usize) -> i32 {
    // SAFETY: the caller's contract above.
    guarded(|| Ok(unsafe { result_ref(result) }?.shortened(index))).map_or(0, i32::from)
}

/// The tokens of entry `index` (header: `asirl_result_tokens`); 0 for NULL
/// or an index out of range.
///
/// # Safety
///
/// `result` is NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_result_tokens(result: *const asirl_result, index: usize) -> usize {
    // SAFETY: the caller's contract above.
    guarded(|| Ok(unsafe { result_ref(result) }?.tokens(index))).unwrap_or(0)
}

/// Releases a result (header: `asirl_result_release`).
///
/// # Safety
///
/// `result` is NULL or a pointer an encoder call handed out, released once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_result_release(result: *mut asirl_result) {
    if !result.is_null() {
        // SAFETY: the caller's contract above.
        drop(unsafe { Box::from_raw(result) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::{Embedding, LabelledPair, LabelledText};
    use std::ffi::CStr;

    #[test]
    fn an_embedding_result_lays_the_vectors_back_to_back_and_answers_out_of_range_with_nothing() {
        let result = asirl_result::embed(EmbedResult {
            dimension: 2,
            embeddings: vec![
                Embedding { vector: vec![1.0, 2.0], shortened: false, tokens: 3 },
                Embedding { vector: vec![3.0, 4.0], shortened: true, tokens: 8 },
            ],
        });
        assert_eq!(result.count(), 2);
        assert_eq!(result.vector(1), Some(&[3.0f32, 4.0][..]));
        assert_eq!(result.vector(2), None);
        assert_eq!(result.ids(0), None);
        assert_eq!(result.labels(0), None);
        assert_eq!(result.scores(0), None);
        let handle = Box::into_raw(Box::new(result));
        // SAFETY: a live handle, released below.
        unsafe {
            assert_eq!(asirl_result_count(handle), 2);
            assert_eq!(asirl_result_dimension(handle), 2);
            assert_eq!(asirl_result_label_count(handle), 0);
            assert!(asirl_result_label_name(handle, 0).is_null());
            assert_eq!((*asirl_result_vector(handle, 1)).to_bits(), 3.0f32.to_bits());
            assert!(asirl_result_vector(handle, 2).is_null());
            assert!(asirl_result_ids(handle, 0).is_null());
            assert!(asirl_result_labels(handle, 0).is_null());
            assert!(asirl_result_scores(handle, 0).is_null());
            assert_eq!(asirl_result_shortened(handle, 1), 1);
            assert_eq!(asirl_result_shortened(handle, 0), 0);
            assert_eq!(asirl_result_shortened(handle, 9), 0);
            assert_eq!(asirl_result_tokens(handle, 1), 8);
            assert_eq!(asirl_result_tokens(handle, 9), 0);
            asirl_result_release(handle);
            assert_eq!(asirl_result_count(ptr::null()), 0);
            assert!(asirl_result_vector(ptr::null(), 0).is_null());
            asirl_result_release(ptr::null_mut());
        }
    }

    #[test]
    fn a_token_label_result_keeps_every_texts_ids_labels_and_scores() {
        let result = asirl_result::token_labels(LabelTokensResult {
            names: vec!["O".into(), "B-X".into()],
            texts: vec![
                LabelledText {
                    ids: vec![0, 5, 2],
                    labels: vec![0, 1, 0],
                    scores: vec![0.9, 0.8, 0.7],
                    shortened: false,
                    windows: 1,
                },
                LabelledText {
                    ids: vec![0, 7, 8, 2],
                    labels: vec![0, 0, 1, 0],
                    scores: vec![0.6, 0.5, 0.4, 0.3],
                    shortened: true,
                    windows: 1,
                },
            ],
        });
        assert_eq!(result.count(), 2);
        assert_eq!(result.dimension(), 0);
        assert_eq!(result.label_count(), 2);
        assert_eq!(result.ids(1), Some(&[0u32, 7, 8, 2][..]));
        assert_eq!(result.labels(1), Some(&[0u32, 0, 1, 0][..]));
        assert_eq!(result.scores(0), Some(&[0.9f32, 0.8, 0.7][..]));
        assert_eq!(result.vector(0), None);
        assert_eq!(result.tokens(1), 4);
        assert!(result.shortened(1) && !result.shortened(0));
        let handle = Box::into_raw(Box::new(result));
        // SAFETY: a live handle, released below.
        unsafe {
            assert_eq!(CStr::from_ptr(asirl_result_label_name(handle, 1)).to_bytes(), b"B-X");
            assert!(asirl_result_label_name(handle, 2).is_null());
            assert_eq!(*asirl_result_ids(handle, 1).add(1), 7);
            assert_eq!(*asirl_result_labels(handle, 1).add(2), 1);
            assert_eq!((*asirl_result_scores(handle, 1)).to_bits(), 0.6f32.to_bits());
            assert!(asirl_result_ids(handle, 2).is_null());
            assert_eq!(asirl_result_tokens(handle, 0), 3);
            asirl_result_release(handle);
        }
    }

    #[test]
    fn a_pair_label_result_keeps_the_label_and_the_class_probabilities() {
        let result = asirl_result::pair_labels(LabelPairsResult {
            names: vec!["entailment".into(), "not_entailment".into()],
            pairs: vec![
                LabelledPair { label: 1, probabilities: vec![0.3, 0.7], shortened: false, tokens: 41 },
                LabelledPair { label: 0, probabilities: vec![0.9, 0.1], shortened: false, tokens: 12 },
            ],
        });
        assert_eq!(result.count(), 2);
        assert_eq!(result.label_count(), 2);
        assert_eq!(result.labels(0), Some(&[1u32][..]));
        assert_eq!(result.labels(1), Some(&[0u32][..]));
        assert_eq!(result.labels(2), None);
        assert_eq!(result.scores(1), Some(&[0.9f32, 0.1][..]));
        assert_eq!(result.ids(0), None);
        assert_eq!(result.tokens(0), 41);
        let handle = Box::into_raw(Box::new(result));
        // SAFETY: a live handle, released below.
        unsafe {
            assert_eq!(*asirl_result_labels(handle, 0), 1);
            assert_eq!((*asirl_result_scores(handle, 0).add(1)).to_bits(), 0.7f32.to_bits());
            assert_eq!(CStr::from_ptr(asirl_result_label_name(handle, 0)).to_bytes(), b"entailment");
            asirl_result_release(handle);
        }
    }
}

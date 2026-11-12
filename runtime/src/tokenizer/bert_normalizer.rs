//! The BERT normaliser of the reference (`tokenizers/src/normalizers/bert.rs`
//! of `tokenizers==0.23.3`), in its order of operations and with its four
//! options read from the file:
//!
//! 1. `clean_text`: drop U+0000, U+FFFD and every control character
//!    ([`bert_is_control`]), then replace every white-space character
//!    ([`bert_is_whitespace`]) by a plain space.
//! 2. `handle_chinese_chars`: put a space before and after every character
//!    of the CJK ideograph blocks ([`is_chinese_char`]), so that the
//!    pre-tokeniser makes a word of each.
//! 3. `strip_accents`: NFD ([`nfd`]), then drop every nonspacing mark
//!    ([`is_mark_nonspacing`]). The file may leave the option `null`; it
//!    then follows `lowercase`, as the reference's `unwrap_or` reads it.
//! 4. `lowercase`: `char::to_lowercase` of the standard library, which the
//!    reference uses too and which may give more than one character.
//!
//! The character predicates come from [`crate::unicode`], at the Unicode
//! versions the reference's components carry; the module header there says
//! which and why.

use crate::unicode::{bert_is_control, bert_is_whitespace, is_chinese_char, is_mark_nonspacing, nfd};

/// The normaliser with its options as the file states them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
// The four options are the reference's four fields, read from the file by name.
#[allow(clippy::struct_excessive_bools)]
pub struct BertNormalizer {
    /// Drop control characters and unify white space.
    pub clean_text: bool,
    /// Space out the CJK ideographs.
    pub handle_chinese_chars: bool,
    /// Strip accents; `None` follows `lowercase`.
    pub strip_accents: Option<bool>,
    /// Lowercase the text.
    pub lowercase: bool,
}

impl BertNormalizer {
    /// Whether accents are stripped: the option, or `lowercase` where the
    /// file leaves it `null`.
    #[must_use]
    pub fn strips_accents(&self) -> bool {
        self.strip_accents.unwrap_or(self.lowercase)
    }

    /// The normalised text.
    #[must_use]
    pub fn normalize(&self, text: &str) -> String {
        let mut current = text.to_owned();
        if self.clean_text {
            current = clean_text(&current);
        }
        if self.handle_chinese_chars {
            current = space_chinese_chars(&current);
        }
        if self.strips_accents() {
            current = strip_accents(&current);
        }
        if self.lowercase {
            current = current.chars().flat_map(char::to_lowercase).collect();
        }
        current
    }
}

fn clean_text(text: &str) -> String {
    text.chars()
        .filter(|&c| !(c == '\0' || c == '\u{FFFD}' || bert_is_control(c)))
        .map(|c| if bert_is_whitespace(c) { ' ' } else { c })
        .collect()
}

fn space_chinese_chars(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if is_chinese_char(c) {
            out.push(' ');
            out.push(c);
            out.push(' ');
        } else {
            out.push(c);
        }
    }
    out
}

fn strip_accents(text: &str) -> String {
    let mut decomposed = Vec::with_capacity(text.len());
    nfd(text, &mut decomposed);
    decomposed.into_iter().filter(|&c| !is_mark_nonspacing(c)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEFAULT: BertNormalizer =
        BertNormalizer { clean_text: true, handle_chinese_chars: true, strip_accents: None, lowercase: true };

    #[test]
    fn clean_text_drops_controls_and_unifies_white_space() {
        let normalizer = BertNormalizer { lowercase: false, ..DEFAULT };
        assert_eq!(normalizer.normalize("a\tb\nc\rd\u{A0}e\u{2028}f"), "a b c d e f");
        assert_eq!(normalizer.normalize("a\0b\u{FFFD}c\u{85}d\u{AD}e\u{200B}f\u{E001}g"), "abcdefg");
        // U+0378 is unassigned in Unicode 8.0.0 and survives, as it does in the reference.
        assert_eq!(normalizer.normalize("a\u{378}b"), "a\u{378}b");
        let keep = BertNormalizer { clean_text: false, ..normalizer };
        assert_eq!(keep.normalize("a\tb\0c"), "a\tb\0c");
    }

    #[test]
    fn chinese_characters_are_spaced_out() {
        assert_eq!(DEFAULT.normalize("野口里佳 Noguchi"), " 野  口  里  佳  noguchi");
        // Hiragana and Hangul are not CJK ideographs; the syllable is left in
        // the jamo the strip-accents step's NFD gives, as the reference leaves it.
        assert_eq!(DEFAULT.normalize("あ한"), "あ\u{1112}\u{1161}\u{11AB}");
        let no_accents_step = BertNormalizer { strip_accents: Some(false), ..DEFAULT };
        assert_eq!(no_accents_step.normalize("あ한"), "あ한");
        let keep = BertNormalizer { handle_chinese_chars: false, ..DEFAULT };
        assert_eq!(keep.normalize("野口"), "野口");
    }

    #[test]
    fn strip_accents_follows_lowercase_when_the_file_says_nothing() {
        assert_eq!(DEFAULT.normalize("École Café"), "ecole cafe");
        let no_lowercase = BertNormalizer { lowercase: false, ..DEFAULT };
        assert_eq!(no_lowercase.normalize("École"), "École");
        let strip_only = BertNormalizer { lowercase: false, strip_accents: Some(true), ..DEFAULT };
        assert_eq!(strip_only.normalize("École"), "Ecole");
        let keep = BertNormalizer { strip_accents: Some(false), ..DEFAULT };
        assert_eq!(keep.normalize("École"), "école");
        assert!(DEFAULT.strips_accents());
        assert!(!no_lowercase.strips_accents());
        assert!(strip_only.strips_accents());
    }

    #[test]
    fn lowercase_is_the_standard_librarys_and_may_expand() {
        let lowercase_only = BertNormalizer { strip_accents: Some(false), ..DEFAULT };
        assert_eq!(lowercase_only.normalize("İ"), "i\u{307}");
        // With accents stripped first, the dot above goes before the lowercase step.
        assert_eq!(DEFAULT.normalize("İ"), "i");
        assert_eq!(DEFAULT.normalize("ΣΑΣ"), "σασ");
    }

    #[test]
    fn the_order_is_clean_chinese_accents_lowercase() {
        // A combining mark after a CJK ideograph: the ideograph is spaced
        // first, then the mark is removed.
        assert_eq!(DEFAULT.normalize("中\u{301}X"), " 中 x");
        assert_eq!(DEFAULT.normalize(""), "");
        assert_eq!(DEFAULT.normalize("   "), "   ");
    }
}

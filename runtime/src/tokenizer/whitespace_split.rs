//! The `WhitespaceSplit` pre-tokeniser of the reference
//! (`tokenizers/src/pre_tokenizers/whitespace.rs` of `tokenizers==0.23.3`):
//! the text is split on white space (`char::is_whitespace` of the standard
//! library, the `White_Space` property, [`is_whitespace`] here) and the
//! white space is removed, the reference's `Removed` behaviour. The words
//! are byte ranges of the text, in order, never empty. Punctuation stays
//! with its word, which is what sets the stage apart from the reference's
//! `Whitespace` (not implemented) and from the BERT pre-tokeniser.

use crate::unicode::is_whitespace;

/// Appends the words of `text` to `out` as byte ranges `(start, end)`.
pub fn split(text: &str, out: &mut Vec<(usize, usize)>) {
    let mut word_start: Option<usize> = None;
    for (offset, c) in text.char_indices() {
        if is_whitespace(c) {
            if let Some(start) = word_start.take() {
                out.push((start, offset));
            }
        } else if word_start.is_none() {
            word_start = Some(offset);
        }
    }
    if let Some(start) = word_start {
        out.push((start, text.len()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(text: &str) -> Vec<(&str, (usize, usize))> {
        let mut ranges = Vec::new();
        split(text, &mut ranges);
        ranges.into_iter().map(|(start, end)| (&text[start..end], (start, end))).collect()
    }

    #[test]
    fn the_references_cases() {
        assert_eq!(words("Hey man!"), vec![("Hey", (0, 3)), ("man!", (4, 8))]);
        assert_eq!(words("Hey, man, Good?"), vec![("Hey,", (0, 4)), ("man,", (5, 9)), ("Good?", (10, 15))]);
        assert!(words("\n").is_empty());
    }

    #[test]
    fn every_white_space_character_splits_and_is_removed() {
        assert!(words("").is_empty());
        assert!(words(" \t\n\u{3000}\u{A0}").is_empty());
        assert_eq!(words("  a  "), vec![("a", (2, 3))]);
        assert_eq!(words("a\u{A0}b\u{2003}c"), vec![("a", (0, 1)), ("b", (3, 4)), ("c", (7, 8))]);
        // A zero-width space is not white space to the property.
        assert_eq!(words("a\u{200B}b"), vec![("a\u{200B}b", (0, 5))]);
        assert_eq!(words("中文 字"), vec![("中文", (0, 6)), ("字", (7, 10))]);
    }
}

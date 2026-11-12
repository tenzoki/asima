//! The BERT pre-tokeniser of the reference
//! (`tokenizers/src/pre_tokenizers/bert.rs` of `tokenizers==0.23.3`): the
//! text is split on white space (`char::is_whitespace` of the standard
//! library, the `White_Space` property; the separators are removed), then
//! every punctuation character ([`bert_is_punctuation`]) becomes a word of
//! its own, the reference's `Isolated` behaviour. The two passes are one
//! pass here, because a white-space character ends a word and is dropped
//! and a punctuation character ends a word and is kept, so the result is
//! the same list of words. The words are byte ranges of the text, in order,
//! never empty.

use crate::unicode::{bert_is_punctuation, is_whitespace};

/// Appends the words of `text` to `out` as byte ranges `(start, end)`.
pub fn split(text: &str, out: &mut Vec<(usize, usize)>) {
    let mut word_start: Option<usize> = None;
    for (offset, c) in text.char_indices() {
        if is_whitespace(c) {
            if let Some(start) = word_start.take() {
                out.push((start, offset));
            }
        } else if bert_is_punctuation(c) {
            if let Some(start) = word_start.take() {
                out.push((start, offset));
            }
            out.push((offset, offset + c.len_utf8()));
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
    fn the_references_basic_case() {
        assert_eq!(
            words("Hey friend!     How are you?!?"),
            vec![
                ("Hey", (0, 3)),
                ("friend", (4, 10)),
                ("!", (10, 11)),
                ("How", (16, 19)),
                ("are", (20, 23)),
                ("you", (24, 27)),
                ("?", (27, 28)),
                ("!", (28, 29)),
                ("?", (29, 30)),
            ]
        );
    }

    #[test]
    fn the_references_chinese_case() {
        assert_eq!(
            words(" 野  口  里  佳  Noguchi Rika"),
            vec![
                ("野", (1, 4)),
                ("口", (6, 9)),
                ("里", (11, 14)),
                ("佳", (16, 19)),
                ("Noguchi", (21, 28)),
                ("Rika", (29, 33))
            ]
        );
    }

    #[test]
    fn empty_and_white_space_give_no_word() {
        assert!(words("").is_empty());
        assert!(words(" \t\n\u{3000}").is_empty());
        assert_eq!(words("a"), vec![("a", (0, 1))]);
        assert_eq!(words("  a  "), vec![("a", (2, 3))]);
    }

    #[test]
    fn punctuation_is_ascii_or_the_p_categories() {
        assert_eq!(
            words("a$b^c+d"),
            vec![
                ("a", (0, 1)),
                ("$", (1, 2)),
                ("b", (2, 3)),
                ("^", (3, 4)),
                ("c", (4, 5)),
                ("+", (5, 6)),
                ("d", (6, 7))
            ]
        );
        assert_eq!(words("¡hola!"), vec![("¡", (0, 2)), ("hola", (2, 6)), ("!", (6, 7))]);
        // U+00A2 is a currency symbol, not punctuation; U+2E4F is punctuation only after Unicode 8.0.0.
        assert_eq!(words("a¢b\u{2E4F}c"), vec![("a¢b\u{2E4F}c", (0, 8))]);
        assert_eq!(words("x—y"), vec![("x", (0, 1)), ("—", (1, 4)), ("y", (4, 5))]);
    }
}

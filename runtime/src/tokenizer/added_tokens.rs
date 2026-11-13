//! The added tokens of the file, matched in the text before the model sees
//! it, as the reference's `AddedVocabulary::extract_and_normalize`
//! (`tokenizers/src/tokenizer/added_vocabulary.rs` of `tokenizers==0.23.3`)
//! does it:
//!
//! 1. The tokens with `normalized: false` (the special tokens `[CLS]`,
//!    `[SEP]`, `[PAD]`, `[UNK]`, `[MASK]` of the `WordPiece` files) are
//!    matched in the raw text, leftmost and, at one position, longest, never
//!    overlapping. Each match becomes one token; the text between matches
//!    goes on.
//! 2. Each piece of text between those matches is normalised, and the tokens
//!    with `normalized: true` are matched in it by their own normalised
//!    content, the same way.
//!
//! The matching set of the reference is an Aho-Corasick automaton with
//! leftmost-longest semantics; this module scans the text position by
//! position and takes the longest token that starts there, which gives the
//! same matches. A token's `lstrip` draws the white space before the match
//! into it, `rstrip` the white space after it; the reference's `\s` is the
//! `White_Space` property, [`is_whitespace`] here. A token with `single_word`
//! is refused at load: the reference tests the neighbours with the regex
//! class `\w`, which no table of [`crate::unicode`] carries, and no file of
//! the model set sets the flag.

use std::cmp;
use std::collections::{HashMap, HashSet};

use super::{AddedToken, Normalizer};
use crate::error::Error;
use crate::unicode::is_whitespace;

/// One added token as the matcher holds it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Entry {
    /// The content to match: the file's, or its normalised form for a token
    /// matched after normalisation.
    content: String,
    id: u32,
    lstrip: bool,
    rstrip: bool,
}

/// The tokens of one pass, bucketed by the first byte of their content and
/// longest first within a bucket.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Matcher {
    entries: Vec<Entry>,
    by_first_byte: Vec<Vec<usize>>,
}

impl Matcher {
    fn new(mut entries: Vec<Entry>) -> Matcher {
        entries.sort_by(|a, b| b.content.len().cmp(&a.content.len()).then_with(|| a.content.cmp(&b.content)));
        let mut by_first_byte = vec![Vec::new(); 256];
        for (index, entry) in entries.iter().enumerate() {
            by_first_byte[usize::from(entry.content.as_bytes()[0])].push(index);
        }
        Matcher { entries, by_first_byte }
    }

    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The longest entry whose content stands at byte `at` of `text`.
    fn longest_at(&self, text: &str, at: usize) -> Option<&Entry> {
        let rest = &text.as_bytes()[at..];
        self.by_first_byte[usize::from(rest[0])]
            .iter()
            .map(|&index| &self.entries[index])
            .find(|entry| rest.starts_with(entry.content.as_bytes()))
    }

    /// The matches in `text` as `(start, end, id)`, in order, as the
    /// reference's `find_matches` finds them.
    fn find_matches(&self, text: &str, out: &mut Vec<(usize, usize, u32)>) {
        let mut covered = 0;
        let mut at = 0;
        while at < text.len() {
            let Some(entry) = self.longest_at(text, at) else {
                at += text[at..].chars().next().map_or(1, char::len_utf8);
                continue;
            };
            let mut start = at;
            let mut end = at + entry.content.len();
            at = end;
            if entry.lstrip {
                start = cmp::max(white_space_run_before(text, start), covered);
            }
            if entry.rstrip {
                end += white_space_run_after(text, end);
            }
            out.push((start, end, entry.id));
            covered = end;
        }
    }
}

/// Where the run of white space that ends at `end` begins.
fn white_space_run_before(text: &str, end: usize) -> usize {
    text[..end].char_indices().rev().take_while(|&(_, c)| is_whitespace(c)).last().map_or(end, |(offset, _)| offset)
}

/// The length in bytes of the run of white space that begins at `start`.
fn white_space_run_after(text: &str, start: usize) -> usize {
    text[start..].chars().take_while(|&c| is_whitespace(c)).map(char::len_utf8).sum()
}

/// A piece of a text after the added tokens are taken out: a token's id, or
/// a stretch of text, already normalised, for the pre-tokeniser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Segment {
    /// An added token found in the text.
    Token(u32),
    /// Normalised text between added tokens; never empty.
    Text(String),
}

/// The added tokens of a file, ready to match.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AddedVocabulary {
    raw: Matcher,
    normalized: Matcher,
    /// Every token's id by its content as the file states it.
    by_content: HashMap<String, u32>,
    /// Every token's string for decoding by its id: the content, or for a
    /// token matched after normalisation its normalised content, as the
    /// reference's `simple_id_to_token` returns it.
    by_id: HashMap<u32, String>,
    /// The contents of the tokens marked `special`, which decoding may skip.
    special: HashSet<String>,
}

impl AddedVocabulary {
    /// The matcher over the file's added tokens; `normalizer` is the file's,
    /// which gives a `normalized: true` token the content it is matched by.
    pub fn new(tokens: &[AddedToken], normalizer: Option<&Normalizer>) -> Result<AddedVocabulary, Error> {
        let mut raw = Vec::new();
        let mut after_normalisation = Vec::new();
        let mut by_content = HashMap::new();
        let mut by_id = HashMap::new();
        let mut special = HashSet::new();
        for token in tokens {
            // The reference ignores an added token without content.
            if token.content.is_empty() {
                continue;
            }
            if token.single_word {
                return Err(Error::unsupported(format!(
                    "added token `{}` has `single_word`, which the runtime does not match",
                    token.content
                )));
            }
            if by_content.insert(token.content.clone(), token.id).is_some() {
                return Err(Error::format(format!("added token `{}` appears twice", token.content)));
            }
            if token.special {
                special.insert(token.content.clone());
            }
            let entry = |content: String| Entry { content, id: token.id, lstrip: token.lstrip, rstrip: token.rstrip };
            let decoded = if token.normalized {
                let content = normalizer.map_or_else(|| token.content.clone(), |n| n.normalize(&token.content));
                if !content.is_empty() {
                    after_normalisation.push(entry(content.clone()));
                }
                content
            } else {
                raw.push(entry(token.content.clone()));
                token.content.clone()
            };
            if let Some(other) = by_id.insert(token.id, decoded) {
                return Err(Error::format(format!(
                    "added tokens `{other}` and `{}` share the id {}",
                    token.content, token.id
                )));
            }
        }
        Ok(AddedVocabulary {
            raw: Matcher::new(raw),
            normalized: Matcher::new(after_normalisation),
            by_content,
            by_id,
            special,
        })
    }

    /// The string an id decodes to, for an id of an added token.
    #[must_use]
    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.by_id.get(&id).map(String::as_str)
    }

    /// Whether `content` is a special token's content.
    #[must_use]
    pub fn is_special(&self, content: &str) -> bool {
        self.special.contains(content)
    }

    /// Whether any token is matched.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.raw.is_empty() && self.normalized.is_empty()
    }

    /// The id of an added token by its content as the file states it.
    #[must_use]
    pub fn token_to_id(&self, content: &str) -> Option<u32> {
        self.by_content.get(content).copied()
    }

    /// Cuts `text` into segments: the added tokens found in it, and the text
    /// between them normalised by `normalizer`.
    pub fn extract(&self, text: &str, normalizer: Option<&Normalizer>, out: &mut Vec<Segment>) {
        let mut matches = Vec::new();
        self.raw.find_matches(text, &mut matches);
        let mut covered = 0;
        for &(start, end, id) in &matches {
            if covered < start {
                self.extract_normalized(&text[covered..start], normalizer, out);
            }
            out.push(Segment::Token(id));
            covered = end;
        }
        if covered < text.len() {
            self.extract_normalized(&text[covered..], normalizer, out);
        }
    }

    fn extract_normalized(&self, text: &str, normalizer: Option<&Normalizer>, out: &mut Vec<Segment>) {
        let normalised_text = normalizer.map_or_else(|| text.to_owned(), |n| n.normalize(text));
        let mut matches = Vec::new();
        self.normalized.find_matches(&normalised_text, &mut matches);
        let mut covered = 0;
        for &(start, end, id) in &matches {
            if covered < start {
                out.push(Segment::Text(normalised_text[covered..start].to_owned()));
            }
            out.push(Segment::Token(id));
            covered = end;
        }
        if covered < normalised_text.len() {
            out.push(Segment::Text(normalised_text[covered..].to_owned()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::bert_normalizer::BertNormalizer;

    fn token(id: u32, content: &str) -> AddedToken {
        AddedToken {
            id,
            content: content.to_owned(),
            single_word: false,
            lstrip: false,
            rstrip: false,
            normalized: false,
            special: true,
        }
    }

    fn bert() -> Normalizer {
        Normalizer::Bert(BertNormalizer {
            clean_text: true,
            handle_chinese_chars: true,
            strip_accents: None,
            lowercase: true,
        })
    }

    fn segments(vocabulary: &AddedVocabulary, text: &str) -> Vec<Segment> {
        let mut out = Vec::new();
        vocabulary.extract(text, Some(&bert()), &mut out);
        out
    }

    fn text(s: &str) -> Segment {
        Segment::Text(s.to_owned())
    }

    #[test]
    fn special_tokens_are_matched_in_the_raw_text_before_normalisation() {
        let vocabulary =
            AddedVocabulary::new(&[token(101, "[CLS]"), token(102, "[SEP]"), token(100, "[UNK]")], Some(&bert()))
                .expect("built");
        assert_eq!(
            segments(&vocabulary, "Hello [SEP] World"),
            vec![text("hello "), Segment::Token(102), text(" world")]
        );
        assert_eq!(segments(&vocabulary, "[CLS]x[SEP]"), vec![Segment::Token(101), text("x"), Segment::Token(102)]);
        // The match is case-sensitive: the lowercase form is text.
        assert_eq!(segments(&vocabulary, "a [sep] b"), vec![text("a [sep] b")]);
        assert_eq!(segments(&vocabulary, ""), Vec::<Segment>::new());
        assert_eq!(segments(&vocabulary, "[SEP][SEP]"), vec![Segment::Token(102), Segment::Token(102)]);
        assert!(!vocabulary.is_empty());
        assert_eq!(vocabulary.token_to_id("[SEP]"), Some(102));
        assert_eq!(vocabulary.token_to_id("[sep]"), None);
        assert!(AddedVocabulary::new(&[], None).expect("built").is_empty());
    }

    #[test]
    fn the_longest_token_at_a_position_wins() {
        let vocabulary =
            AddedVocabulary::new(&[token(1, "<s>"), token(2, "<s>>"), token(3, "s")], None).expect("built");
        let mut out = Vec::new();
        vocabulary.extract("a<s>>s<s>", None, &mut out);
        assert_eq!(out, vec![text("a"), Segment::Token(2), Segment::Token(3), Segment::Token(1)]);
    }

    #[test]
    fn lstrip_and_rstrip_draw_the_white_space_into_the_token() {
        let mut mask = token(250_001, "<mask>");
        mask.lstrip = true;
        let vocabulary = AddedVocabulary::new(&[mask.clone(), token(2, "</s>")], Some(&bert())).expect("built");
        assert_eq!(
            segments(&vocabulary, "Hello \u{A0}<mask> x"),
            vec![text("hello"), Segment::Token(250_001), text(" x")]
        );
        // The white space a previous match covers is not drawn in twice.
        assert_eq!(segments(&vocabulary, "</s> <mask>"), vec![Segment::Token(2), Segment::Token(250_001)]);
        let mut both = mask;
        both.rstrip = true;
        let vocabulary = AddedVocabulary::new(&[both], None).expect("built");
        let mut out = Vec::new();
        vocabulary.extract("a <mask>  b", None, &mut out);
        assert_eq!(out, vec![text("a"), Segment::Token(250_001), text("b")]);
    }

    #[test]
    fn a_normalised_token_is_matched_after_normalisation_by_its_normalised_content() {
        let mut day = token(7, "[DAY]");
        day.normalized = true;
        let vocabulary = AddedVocabulary::new(&[day, token(8, "[NIGHT]")], Some(&bert())).expect("built");
        assert_eq!(
            segments(&vocabulary, "a [DAY] b [day] c"),
            vec![text("a "), Segment::Token(7), text(" b "), Segment::Token(7), text(" c")]
        );
        // The raw token is cut out first, so the normalised pass never sees it.
        assert_eq!(segments(&vocabulary, "[NIGHT][DAY]"), vec![Segment::Token(8), Segment::Token(7)]);
    }

    #[test]
    fn single_word_and_duplicates_are_refused_and_empty_content_is_ignored() {
        let mut single = token(1, "x");
        single.single_word = true;
        let error = AddedVocabulary::new(&[single], None).unwrap_err();
        assert_eq!(error.code(), crate::error::Code::Unsupported);
        assert!(error.reason().contains("single_word"));
        let error = AddedVocabulary::new(&[token(1, "x"), token(2, "x")], None).unwrap_err();
        assert_eq!(error.code(), crate::error::Code::Format);
        assert!(error.reason().contains("twice"));
        let error = AddedVocabulary::new(&[token(1, "x"), token(1, "y")], None).unwrap_err();
        assert!(error.reason().contains("share the id 1"));
        assert!(AddedVocabulary::new(&[token(1, "")], None).expect("built").is_empty());
    }

    #[test]
    fn ids_decode_to_the_content_and_special_tokens_are_known() {
        let mut plain = token(7, "<think>");
        plain.special = false;
        let mut day = token(8, "[DAY]");
        day.normalized = true;
        let vocabulary = AddedVocabulary::new(&[token(2, "</s>"), plain, day], Some(&bert())).expect("built");
        assert_eq!(vocabulary.id_to_token(2), Some("</s>"));
        assert_eq!(vocabulary.id_to_token(7), Some("<think>"));
        // A token matched after normalisation decodes to its normalised content.
        assert_eq!(vocabulary.id_to_token(8), Some("[day]"));
        assert_eq!(vocabulary.id_to_token(9), None);
        assert!(vocabulary.is_special("</s>"));
        assert!(vocabulary.is_special("[DAY]"));
        assert!(!vocabulary.is_special("<think>"));
        assert!(!vocabulary.is_special("x"));
    }
}

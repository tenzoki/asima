//! The `WordPiece` model of the reference (`tokenizers/src/models/wordpiece/`
//! of `tokenizers==0.23.3`): greedy longest-match-first over the vocabulary.
//! A word is cut from the front: the longest prefix that is in the
//! vocabulary becomes a token, and every later piece is looked up with the
//! continuing-subword prefix (`##`) in front. A word with more characters
//! than `max_input_chars_per_word`, and a word with a piece no lookup
//! matches, is the unknown token as a whole. The probes shorten by one
//! character (not one byte) at a time, as the reference's do.

use std::collections::HashMap;

use crate::error::Error;

/// The model: the vocabulary and the three options of the file.
#[derive(Debug, Clone)]
pub struct WordPiece {
    vocab: HashMap<String, u32>,
    by_id: HashMap<u32, String>,
    unk_token: String,
    unk_id: u32,
    continuing_subword_prefix: String,
    max_input_chars_per_word: usize,
}

impl WordPiece {
    /// The model over `vocab`. The unknown token must be in the vocabulary:
    /// the reference reports its absence at the first word it cannot
    /// tokenize, this reader at load, so that a defective file is named
    /// before any text is read.
    // The runtime takes no third-party hasher; the map is the standard one.
    #[allow(clippy::implicit_hasher)]
    pub fn new(
        vocab: HashMap<String, u32>,
        unk_token: String,
        continuing_subword_prefix: String,
        max_input_chars_per_word: usize,
    ) -> Result<WordPiece, Error> {
        let Some(&unk_id) = vocab.get(&unk_token) else {
            return Err(Error::missing(format!("the vocabulary lacks the unknown token `{unk_token}`")));
        };
        // Two entries with one id: the reference keeps one of them for decoding, unspecified which.
        let by_id = vocab.iter().map(|(token, &id)| (id, token.clone())).collect();
        Ok(WordPiece { vocab, by_id, unk_token, unk_id, continuing_subword_prefix, max_input_chars_per_word })
    }

    /// The number of entries of the vocabulary.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// The id of a vocabulary entry.
    #[must_use]
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    /// The vocabulary entry of an id.
    #[must_use]
    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.by_id.get(&id).map(String::as_str)
    }

    /// The unknown token as the file names it.
    #[must_use]
    pub fn unk_token(&self) -> &str {
        &self.unk_token
    }

    /// The id of the unknown token.
    #[must_use]
    pub fn unk_id(&self) -> u32 {
        self.unk_id
    }

    /// The prefix of a continuing subword.
    #[must_use]
    pub fn continuing_subword_prefix(&self) -> &str {
        &self.continuing_subword_prefix
    }

    /// The length in characters above which a word is the unknown token.
    #[must_use]
    pub fn max_input_chars_per_word(&self) -> usize {
        self.max_input_chars_per_word
    }

    /// Appends the ids of `word` to `ids`. An empty word gives no id.
    pub fn tokenize(&self, word: &str, ids: &mut Vec<u32>) {
        if word.chars().count() > self.max_input_chars_per_word {
            ids.push(self.unk_id);
            return;
        }
        let first = ids.len();
        let mut probe = String::new();
        let mut start = 0;
        while start < word.len() {
            let mut end = word.len();
            let mut found = None;
            while start < end {
                let piece = &word[start..end];
                let id = if start == 0 {
                    self.vocab.get(piece)
                } else {
                    probe.clear();
                    probe.push_str(&self.continuing_subword_prefix);
                    probe.push_str(piece);
                    self.vocab.get(probe.as_str())
                };
                if let Some(&id) = id {
                    found = Some(id);
                    break;
                }
                end -= piece.chars().last().map_or(1, char::len_utf8);
            }
            let Some(id) = found else {
                ids.truncate(first);
                ids.push(self.unk_id);
                return;
            };
            ids.push(id);
            start = end;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model_with(max_input_chars_per_word: usize) -> WordPiece {
        let entries = ["[UNK]", "un", "##aff", "##able", "hello", "##s", "a", "##a", "é", "##ß"];
        let vocab = entries.iter().enumerate().map(|(id, token)| ((*token).to_owned(), id as u32)).collect();
        WordPiece::new(vocab, "[UNK]".to_owned(), "##".to_owned(), max_input_chars_per_word).expect("a model")
    }

    fn model() -> WordPiece {
        model_with(100)
    }

    fn ids_with(model: &WordPiece, word: &str) -> Vec<u32> {
        let mut out = vec![99];
        model.tokenize(word, &mut out);
        out
    }

    fn ids(word: &str) -> Vec<u32> {
        ids_with(&model(), word)
    }

    #[test]
    fn longest_match_first_with_the_prefix() {
        assert_eq!(ids("unaffable"), vec![99, 1, 2, 3]);
        assert_eq!(ids("hellos"), vec![99, 4, 5]);
        assert_eq!(ids("hello"), vec![99, 4]);
        assert_eq!(ids("aaa"), vec![99, 6, 7, 7]);
        assert_eq!(ids(""), vec![99]);
    }

    #[test]
    fn a_word_no_piece_matches_is_unknown_as_a_whole() {
        assert_eq!(ids("unaffablex"), vec![99, 0]);
        assert_eq!(ids("xyz"), vec![99, 0]);
        // At the start of a word no prefix is added, so the entry `##s` matches the word `##s`, as in the reference.
        assert_eq!(ids("##s"), vec![99, 5]);
    }

    #[test]
    fn the_character_limit_counts_characters() {
        let model = model_with(6);
        assert_eq!(ids_with(&model, "aaaaaa"), vec![99, 6, 7, 7, 7, 7, 7]);
        assert_eq!(ids_with(&model, "aaaaaaa"), vec![99, 0]);
        // Six characters, more than six bytes.
        assert_eq!(ids_with(&model, "éßßßßß"), vec![99, 8, 9, 9, 9, 9, 9]);
        assert_eq!(model.max_input_chars_per_word(), 6);
    }

    #[test]
    fn the_probes_shorten_by_a_character() {
        assert_eq!(ids("éa"), vec![99, 8, 7]);
        assert_eq!(ids("aé"), vec![99, 0]);
    }

    #[test]
    fn the_unknown_token_must_be_in_the_vocabulary() {
        let vocab = [("a".to_owned(), 0)].into_iter().collect();
        let error = WordPiece::new(vocab, "[UNK]".to_owned(), "##".to_owned(), 100).unwrap_err();
        assert_eq!(error.code(), crate::error::Code::Missing);
        assert!(error.reason().contains("[UNK]"));
        let model = model();
        assert_eq!(model.unk_token(), "[UNK]");
        assert_eq!(model.unk_id(), 0);
        assert_eq!(model.continuing_subword_prefix(), "##");
        assert_eq!(model.max_input_chars_per_word(), 100);
        assert_eq!(model.vocab_size(), 10);
        assert_eq!(model.token_to_id("##s"), Some(5));
        assert_eq!(model.token_to_id("s"), None);
        assert_eq!(model.id_to_token(5), Some("##s"));
        assert_eq!(model.id_to_token(10), None);
    }
}

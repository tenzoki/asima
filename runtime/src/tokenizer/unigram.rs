//! The `Unigram` model of the reference (`tokenizers/src/models/unigram/` of
//! `tokenizers==0.23.3`, the `encode_optimized` path that every call
//! without sampling takes): the segmentation of a pre-tokenised piece whose
//! pieces' scores sum highest, found by Viterbi over the byte positions of
//! the piece, exactly as the reference finds it.
//!
//! **The lattice.** Position by position, at every character start, every
//! vocabulary entry that is a prefix of the remaining text is a candidate
//! ending at `start + len`; its path score is the best score reaching
//! `start` plus the entry's score, and it replaces the best path to its end
//! position only when strictly greater. The reference inserts candidates
//! in order of increasing start position, so a tie goes to the path found
//! first, which is the one whose last piece starts earlier; this module
//! keeps that order and that comparison. A character no entry covers on
//! its own (no candidate of exactly its length) gets a node of its own with
//! the unknown token's id and the score `min_score - 10.0`, the reference's
//! `K_UNK_PENALTY` below the lowest score of the vocabulary; longer entries
//! starting at that character still take part. Every character start is
//! reached by construction, so the backtrace from the end always closes.
//!
//! **The unknown pieces.** The reference's `fuse_unk` is on and nothing in
//! a file turns it off: on the backtrace, consecutive pieces with the
//! unknown id become one piece. Each piece is then turned into ids as the
//! reference's `tokenize` does: looked up as a whole (a fused piece might
//! be an entry; the reference asks, so this module asks); failing that,
//! with `byte_fallback` set in the file and every byte of the piece present
//! as an entry `<0xNN>` (two uppercase hexadecimal digits), one id per
//! byte; failing that, the unknown id once for the whole fused piece. With
//! `byte_fallback` false, the default when the file lacks the member, the
//! fused piece is the unknown id once.
//!
//! **The prefix search** runs over the vocabulary ids sorted by the bytes of
//! their entries ([`PrefixIndex`]). The entries that share the first `d`
//! bytes of the text form one contiguous range of that order; the range is
//! narrowed by one byte at a time with two binary searches, and the entry
//! that is exactly the prefix, if it exists, is the first of the narrowed
//! range, since a prefix sorts before everything it prefixes. The search
//! stops when the range is empty. Cost per start position: `O(k · log V)`
//! byte comparisons, with `V` the vocabulary size and `k` one more than the
//! length of the longest entry that is a prefix of the text there (at most
//! the longest entry of the vocabulary, 48 bytes in the XLM-R vocabulary);
//! the index is one `u32` per entry. The reference walks a trie of hash
//! maps for the same result.

use crate::error::Error;

/// The reference's `K_UNK_PENALTY`: how far below the lowest score of the
/// vocabulary the unknown token's score lies.
const UNK_PENALTY: f64 = 10.0;

/// The vocabulary ids sorted by the bytes of their entries; a duplicated
/// entry keeps its last id, as the reference's map does.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PrefixIndex {
    order: Vec<u32>,
}

impl PrefixIndex {
    fn new(tokens: &[String]) -> PrefixIndex {
        let mut order: Vec<u32> = (0..tokens.len()).map(|id| id as u32).collect();
        // Stable: equal entries keep ascending ids, and `dedup_by` below keeps
        // the last of each run.
        order.sort_by(|&a, &b| tokens[a as usize].as_bytes().cmp(tokens[b as usize].as_bytes()));
        order.dedup_by(|later, earlier| {
            if tokens[*later as usize] == tokens[*earlier as usize] {
                *earlier = *later;
                true
            } else {
                false
            }
        });
        PrefixIndex { order }
    }

    /// The id of the entry equal to `token`.
    fn find(&self, tokens: &[String], token: &str) -> Option<u32> {
        self.order
            .binary_search_by(|&id| tokens[id as usize].as_bytes().cmp(token.as_bytes()))
            .ok()
            .map(|position| self.order[position])
    }

    /// Calls `found(length, id)` for every entry that is a prefix of `text`,
    /// shortest first.
    fn common_prefixes(&self, tokens: &[String], text: &[u8], mut found: impl FnMut(usize, u32)) {
        let bytes = |id: u32| tokens[id as usize].as_bytes();
        let (mut lo, mut hi) = (0, self.order.len());
        for (depth, &byte) in text.iter().enumerate() {
            // Every entry in `lo..hi` shares the first `depth` bytes of `text`;
            // those of exactly that length come first, then the rest by their
            // next byte.
            lo += self.order[lo..hi].partition_point(|&id| bytes(id).get(depth).is_none_or(|&b| b < byte));
            hi = lo + self.order[lo..hi].partition_point(|&id| bytes(id)[depth] == byte);
            if lo == hi {
                return;
            }
            let first = self.order[lo];
            if bytes(first).len() == depth + 1 {
                found(depth + 1, first);
            }
        }
    }
}

/// The best path ending at a byte position of the piece.
#[derive(Debug, Clone, Copy)]
struct BestPath {
    score: f64,
    /// Where the last piece of the path starts; [`UNREACHED`] until reached.
    start: usize,
    id: u32,
}

/// The `start` of a position no path has reached yet.
const UNREACHED: usize = usize::MAX;

/// The model: the entries with their scores, the unknown token, the byte
/// fallback.
#[derive(Debug, Clone, PartialEq)]
pub struct Unigram {
    tokens: Vec<String>,
    scores: Vec<f64>,
    index: PrefixIndex,
    unk_id: u32,
    min_score: f64,
    /// With the byte fallback on: the id of `<0xNN>` for each byte value.
    byte_ids: Option<Vec<Option<u32>>>,
}

impl Unigram {
    /// The model over `vocab`, the file's `[token, score]` pairs in order,
    /// with `unk_id` an index into it. An empty vocabulary and an `unk_id`
    /// outside it are refused, as the reference refuses them.
    pub fn new(vocab: Vec<(String, f64)>, unk_id: u32, byte_fallback: bool) -> Result<Unigram, Error> {
        if vocab.is_empty() {
            return Err(Error::missing("the vocabulary is empty"));
        }
        if unk_id as usize >= vocab.len() {
            return Err(Error::format(format!(
                "`unk_id` {unk_id} is outside the vocabulary of {} entries",
                vocab.len()
            )));
        }
        let (tokens, scores): (Vec<String>, Vec<f64>) = vocab.into_iter().unzip();
        let min_score = scores.iter().copied().fold(f64::INFINITY, f64::min);
        let index = PrefixIndex::new(&tokens);
        let byte_ids =
            byte_fallback.then(|| (0..=u8::MAX).map(|byte| index.find(&tokens, &format!("<0x{byte:02X}>"))).collect());
        Ok(Unigram { tokens, scores, index, unk_id, min_score, byte_ids })
    }

    /// The number of entries of the vocabulary.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// The id of a vocabulary entry.
    #[must_use]
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.index.find(&self.tokens, token)
    }

    /// The vocabulary entry of an id.
    #[must_use]
    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    /// The id of the unknown token.
    #[must_use]
    pub fn unk_id(&self) -> u32 {
        self.unk_id
    }

    /// Whether an unknown piece becomes byte tokens.
    #[must_use]
    pub fn byte_fallback(&self) -> bool {
        self.byte_ids.is_some()
    }

    /// The lowest score of the vocabulary; the unknown token scores ten
    /// below it.
    #[must_use]
    pub fn min_score(&self) -> f64 {
        self.min_score
    }

    /// Appends the ids of `piece` to `ids`. An empty piece gives no id.
    pub fn tokenize(&self, piece: &str, ids: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        let bytes = piece.as_bytes();
        let unk_score = self.min_score - UNK_PENALTY;
        let mut best = vec![BestPath { score: 0.0, start: UNREACHED, id: 0 }; bytes.len() + 1];
        let mut start = 0;
        while start < bytes.len() {
            let score_here = best[start].score;
            let char_len = piece[start..].chars().next().map_or(1, char::len_utf8);
            let mut has_single = false;
            self.index.common_prefixes(&self.tokens, &bytes[start..], |len, id| {
                let candidate = score_here + self.scores[id as usize];
                let target = &mut best[start + len];
                if target.start == UNREACHED || candidate > target.score {
                    *target = BestPath { score: candidate, start, id };
                }
                has_single |= len == char_len;
            });
            if !has_single {
                let candidate = score_here + unk_score;
                let target = &mut best[start + char_len];
                if target.start == UNREACHED || candidate > target.score {
                    *target = BestPath { score: candidate, start, id: self.unk_id };
                }
            }
            start += char_len;
        }
        // The backtrace, from the end; the pieces come out in reverse order.
        // Every character start is reached (the module header), so each step
        // lands on a position with a path.
        let mut pieces: Vec<(usize, usize, u32)> = Vec::new();
        let mut end = bytes.len();
        while end > 0 {
            let node = best[end];
            debug_assert_ne!(node.start, UNREACHED, "position {end} of {piece:?} has no path");
            pieces.push((node.start, end, node.id));
            end = node.start;
        }
        pieces.reverse();
        let mut index = 0;
        while index < pieces.len() {
            let (start, mut end, id) = pieces[index];
            index += 1;
            if id != self.unk_id {
                ids.push(id);
                continue;
            }
            while index < pieces.len() && pieces[index].2 == self.unk_id {
                end = pieces[index].1;
                index += 1;
            }
            self.unknown(&piece[start..end], ids);
        }
    }

    /// The ids of a piece the lattice marked unknown, as the reference's
    /// `tokenize` resolves it (the module header).
    fn unknown(&self, piece: &str, ids: &mut Vec<u32>) {
        if let Some(id) = self.token_to_id(piece) {
            ids.push(id);
            return;
        }
        if let Some(byte_ids) = &self.byte_ids {
            let bytes: Option<Vec<u32>> = piece.bytes().map(|byte| byte_ids[usize::from(byte)]).collect();
            if let Some(bytes) = bytes {
                ids.extend(bytes);
                return;
            }
        }
        ids.push(self.unk_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Code;

    fn model(entries: &[(&str, f64)], unk_id: u32, byte_fallback: bool) -> Unigram {
        let vocab = entries.iter().map(|&(token, score)| (token.to_owned(), score)).collect();
        Unigram::new(vocab, unk_id, byte_fallback).expect("a model")
    }

    fn ids(model: &Unigram, piece: &str) -> Vec<u32> {
        let mut out = Vec::new();
        model.tokenize(piece, &mut out);
        out
    }

    /// The reference's `test_encode2` vocabulary.
    fn reference_model() -> Unigram {
        model(
            &[
                ("<unk>", 0.0),
                ("ab", 0.0),
                ("cd", -0.1),
                ("abc", -0.2),
                ("a", -0.3),
                ("b", -0.4),
                ("c", -0.5),
                ("ABC", -0.5),
                ("abcdabcd", 20.0),
                ("q", 20.5),
                ("r", 20.5),
                ("qr", -0.5),
            ],
            0,
            false,
        )
    }

    #[test]
    fn the_references_segmentations() {
        let model = reference_model();
        assert_eq!(ids(&model, "abc"), [3]);
        assert_eq!(ids(&model, "abcd"), [1, 2]);
        assert_eq!(ids(&model, "abcc"), [3, 6]);
        assert_eq!(ids(&model, "xabcabaabcdd"), [0, 3, 1, 4, 1, 2, 0]);
        assert_eq!(ids(&model, "ABC"), [7]);
        assert_eq!(ids(&model, "abABCcd"), [1, 7, 2]);
        assert_eq!(ids(&model, "ababcdabcdcd"), [1, 8, 2]);
        assert_eq!(ids(&model, "abqrcd"), [1, 9, 10, 2]);
        assert_eq!(ids(&model, ""), []);
        assert_eq!(model.vocab_size(), 12);
        assert_eq!(model.unk_id(), 0);
        assert!(!model.byte_fallback());
        assert_eq!(model.token_to_id("abcdabcd"), Some(8));
        assert_eq!(model.token_to_id("abcdabc"), None);
        assert_eq!(model.token_to_id(""), None);
        assert_eq!(model.id_to_token(8), Some("abcdabcd"));
        assert_eq!(model.id_to_token(12), None);
        assert!((model.min_score() - (-0.5)).abs() < f64::EPSILON);
    }

    #[test]
    fn a_piece_with_several_segmentations_takes_the_highest_sum() {
        // The reference's `test_encode` and the doc test of `Unigram::encode`.
        let model = model(
            &[
                ("<unk>", 0.0),
                ("a", 0.0),
                ("b", 0.0),
                ("c", 0.0),
                ("d", 0.0),
                ("cd", 1.0),
                ("ab", 2.0),
                ("abc", 5.0),
                ("abcd", 10.0),
            ],
            0,
            false,
        );
        assert_eq!(ids(&model, "abcd"), [8]);
        assert_eq!(ids(&model, "abcdacdxx"), [8, 1, 5, 0]);
        // "ab" + "cd" (3.0) against "abc" + "d" (5.0) against "abcd" (10.0).
        assert_eq!(ids(&model, "abcdab"), [8, 6]);
    }

    #[test]
    fn a_tie_goes_to_the_path_found_first() {
        // "ab" + "c" and "a" + "bc" both score -1.0; the reference keeps the
        // first candidate that reaches position 3, the one whose last piece
        // starts earlier: "a" + "bc".
        let model =
            model(&[("<unk>", 0.0), ("a", -0.5), ("b", -0.5), ("c", -0.5), ("ab", -0.5), ("bc", -0.5)], 0, false);
        assert_eq!(ids(&model, "abc"), [1, 5]);
    }

    #[test]
    fn unknown_characters_are_fused_into_one_unknown_id() {
        let reference = reference_model();
        assert_eq!(ids(&reference, "AB"), [0]);
        assert_eq!(ids(&reference, "xyz東京"), [0]);
        assert_eq!(ids(&reference, "x"), [0]);
        assert_eq!(ids(&reference, "axb"), [4, 0, 5]);
        assert_eq!(ids(&reference, "xxabxx"), [0, 1, 0]);
        // The unknown token's own entry at a lower score than a known piece: the
        // known piece wins, since the unknown node scores ten below the minimum.
        let penalised = model(&[("<unk>", 0.0), ("a", -20.0), ("b", -20.0)], 0, false);
        assert_eq!(ids(&penalised, "ab"), [1, 2]);
        assert!((penalised.min_score() - (-20.0)).abs() < f64::EPSILON);
    }

    #[test]
    fn a_longer_entry_over_an_uncovered_character_still_takes_part() {
        // `x` alone is unknown, `xy` is an entry: the lattice holds both the
        // unknown node for `x` and the entry `xy`, and `xy` wins.
        let model = model(&[("<unk>", 0.0), ("xy", -1.0), ("y", -1.0)], 0, false);
        assert_eq!(ids(&model, "xy"), [1]);
        assert_eq!(ids(&model, "xz"), [0]);
        assert_eq!(ids(&model, "xyx"), [1, 0]);
    }

    #[test]
    fn byte_fallback_on_and_off() {
        // The reference's `test_unigram_bytefallback`.
        let entries = [("<unk>", 0.0), ("<0xC3>", -0.01), ("<0xA9>", -0.03)];
        let on = model(&entries, 0, true);
        assert!(on.byte_fallback());
        assert_eq!(ids(&on, "é"), [1, 2]);
        // A byte without an entry: the whole fused piece is the unknown id.
        assert_eq!(ids(&on, "?é"), [0]);
        let off = model(&entries, 0, false);
        assert_eq!(ids(&off, "é"), [0]);
        assert_eq!(ids(&off, "?é"), [0]);
        // With every byte present, several unknown characters give one id per byte.
        let all_bytes: Vec<(String, f64)> = std::iter::once(("<unk>".to_owned(), 0.0))
            .chain((0..=u8::MAX).map(|byte| (format!("<0x{byte:02X}>"), -1.0)))
            .collect();
        let full = Unigram::new(all_bytes, 0, true).expect("a model");
        assert_eq!(ids(&full, "aé"), [1 + 0x61, 1 + 0xC3, 1 + 0xA9]);
    }

    #[test]
    fn a_fused_unknown_piece_that_is_an_entry_takes_its_id() {
        // Neither `<` nor `u` ... is an entry of its own, but `<unk>` is, and
        // the lattice's node for it carries the unknown id, so the backtrace
        // fuses it with the neighbouring unknown `x` and looks the result up.
        let model = model(&[("<unk>", 0.0), ("a", -1.0)], 0, false);
        assert_eq!(ids(&model, "<unk>"), [0]);
        assert_eq!(ids(&model, "a<unk>a"), [1, 0, 1]);
    }

    #[test]
    fn a_duplicated_entry_keeps_its_last_id() {
        let model = model(&[("<unk>", 0.0), ("a", -1.0), ("a", -2.0)], 0, false);
        assert_eq!(model.token_to_id("a"), Some(2));
        assert_eq!(ids(&model, "a"), [2]);
    }

    #[test]
    fn the_prefix_search_finds_every_prefix_shortest_first() {
        let tokens: Vec<String> =
            ["b", "ab", "a", "abc", "abcd", "ac", "abd"].iter().map(|t| (*t).to_owned()).collect();
        let index = PrefixIndex::new(&tokens);
        let mut found = Vec::new();
        index.common_prefixes(&tokens, b"abcde", |len, id| found.push((len, id)));
        assert_eq!(found, [(1, 2), (2, 1), (3, 3), (4, 4)]);
        found.clear();
        index.common_prefixes(&tokens, b"zzz", |len, id| found.push((len, id)));
        assert!(found.is_empty());
        found.clear();
        index.common_prefixes(&tokens, b"", |len, id| found.push((len, id)));
        assert!(found.is_empty());
        assert_eq!(index.find(&tokens, "abd"), Some(6));
        assert_eq!(index.find(&tokens, "abz"), None);
    }

    #[test]
    fn an_empty_vocabulary_and_an_unknown_id_outside_it_are_refused() {
        let error = Unigram::new(Vec::new(), 0, false).unwrap_err();
        assert_eq!(error.code(), Code::Missing);
        let error = Unigram::new(vec![("a".to_owned(), 0.0)], 1, false).unwrap_err();
        assert_eq!(error.code(), Code::Format);
        assert!(error.reason().contains("`unk_id` 1"), "{error}");
        assert_eq!(reference_model(), reference_model());
    }
}

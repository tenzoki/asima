//! The `BPE` model of the reference (`tokenizers/src/models/bpe/model.rs`
//! and `word.rs` of `tokenizers==0.23.3`): a word is cut into its
//! characters, each looked up in the vocabulary, and adjacent pairs are
//! merged in the order of the file's merge list, lowest rank first.
//!
//! **The merge ranks.** The file's `merges` is a list of pairs; the pair at
//! index `i` has rank `i`, and merging it yields the vocabulary entry whose
//! string is the two strings joined (the continuing-subword prefix stripped
//! from the second). A pair or its joined form that the vocabulary lacks is
//! a load error, as it is in the reference's builder.
//!
//! **The merge loop** is the reference's `Word::merge_all` with dropout
//! off: the symbols of the word are a doubly linked list, every adjacent
//! pair that is a merge enters a priority queue keyed by rank and then by
//! position, and the queue is drained: an entry whose pair no longer stands
//! (one side merged away, or the left symbol now followed by something
//! else) is skipped, otherwise the two symbols become one with the merge's
//! id and the pairs it forms with its neighbours enter the queue. The
//! outcome is the lowest-ranked pair present merged first, ties by the
//! leftmost position, which the queue reaches without rescanning the word.
//!
//! **The options.** `unk_token` is the entry an unknown character becomes,
//! with `fuse_unk` joining a run of unknown characters into one; with no
//! unknown token the reference drops the character, and so does this
//! module. `byte_fallback` turns an unknown character into the entries
//! `<0xNN>` of its bytes when the vocabulary holds all of them.
//! `continuing_subword_prefix` is put before every character but the first
//! and `end_of_word_suffix` after the last, before the lookup; the files of
//! the model set carry the empty string for both, which the reference
//! treats as a prefix of no characters, and this module reads as none.
//! `ignore_merges` looks the whole word up first and takes its entry when
//! there is one. `dropout` must be off: a model whose output is random is
//! not compared with anything. The reference's cache of merged words
//! changes no result and is not kept.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use crate::error::Error;

/// The options of the file's `model` object beside the vocabulary and the
/// merges.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BpeOptions {
    /// The entry an unknown character becomes; none drops the character.
    pub unk_token: Option<String>,
    /// Put before every character but the first before the lookup.
    pub continuing_subword_prefix: Option<String>,
    /// Put after the last character before the lookup.
    pub end_of_word_suffix: Option<String>,
    /// Join a run of unknown characters into one unknown token.
    pub fuse_unk: bool,
    /// An unknown character becomes the entries of its bytes.
    pub byte_fallback: bool,
    /// Look the whole word up before merging.
    pub ignore_merges: bool,
}

/// The model.
#[derive(Debug, Clone)]
pub struct Bpe {
    vocab: HashMap<String, u32>,
    by_id: HashMap<u32, String>,
    /// Each merge by its pair of ids: the rank and the id of the joined entry.
    merges: HashMap<(u32, u32), (u32, u32)>,
    unk_id: Option<u32>,
    options: BpeOptions,
    /// With the byte fallback on: the id of `<0xNN>` for each byte value.
    byte_ids: Option<Vec<Option<u32>>>,
}

/// One symbol of a word while it is merged: the reference's `Symbol`.
#[derive(Debug, Clone, Copy)]
struct Symbol {
    id: u32,
    /// The index of the symbol before it, or none.
    prev: Option<usize>,
    /// The index of the symbol after it, or none.
    next: Option<usize>,
    /// Its length in bytes of the word; zero once merged away.
    len: usize,
}

impl Bpe {
    /// The model over `vocab` and `merges`, the file's pairs in order. The
    /// unknown token, every merge's two strings and every merge's joined
    /// string must be in the vocabulary.
    // The runtime takes no third-party hasher; the map is the standard one.
    #[allow(clippy::implicit_hasher)]
    pub fn new(vocab: HashMap<String, u32>, merges: &[(String, String)], options: BpeOptions) -> Result<Bpe, Error> {
        let mut options = options;
        // The reference reads `""` as a prefix of no characters: the same lookups, so the same model.
        options.continuing_subword_prefix = options.continuing_subword_prefix.filter(|prefix| !prefix.is_empty());
        options.end_of_word_suffix = options.end_of_word_suffix.filter(|suffix| !suffix.is_empty());
        let unk_id = match &options.unk_token {
            Some(unk_token) => Some(
                vocab
                    .get(unk_token)
                    .copied()
                    .ok_or_else(|| Error::missing(format!("the vocabulary lacks the unknown token `{unk_token}`")))?,
            ),
            None => None,
        };
        let prefix_len = options.continuing_subword_prefix.as_ref().map_or(0, String::len);
        let mut merge_map = HashMap::with_capacity(merges.len());
        let mut joined = String::new();
        for (rank, (a, b)) in merges.iter().enumerate() {
            let a_id =
                *vocab.get(a).ok_or_else(|| Error::format(format!("merge {rank}: the vocabulary lacks `{a}`")))?;
            let b_id =
                *vocab.get(b).ok_or_else(|| Error::format(format!("merge {rank}: the vocabulary lacks `{b}`")))?;
            joined.clear();
            joined.push_str(a);
            joined.push_str(b.get(prefix_len..).unwrap_or(""));
            let new_id = *vocab.get(&joined).ok_or_else(|| {
                Error::format(format!(
                    "merge {rank}: the vocabulary lacks the joined entry `{joined}` of `{a}` and `{b}`"
                ))
            })?;
            let rank = u32::try_from(rank)
                .map_err(|_| Error::format(format!("merge {rank}: the rank does not fit 32 bits")))?;
            merge_map.insert((a_id, b_id), (rank, new_id));
        }
        let mut by_id = HashMap::with_capacity(vocab.len());
        for (token, &id) in &vocab {
            if let Some(other) = by_id.insert(id, token.clone()) {
                return Err(Error::format(format!("the vocabulary entries `{other}` and `{token}` share the id {id}")));
            }
        }
        let byte_ids = options
            .byte_fallback
            .then(|| (0..=u8::MAX).map(|byte| vocab.get(&format!("<0x{byte:02X}>")).copied()).collect());
        Ok(Bpe { vocab, by_id, merges: merge_map, unk_id, options, byte_ids })
    }

    /// The number of entries of the vocabulary.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// The number of merges.
    #[must_use]
    pub fn merges_len(&self) -> usize {
        self.merges.len()
    }

    /// The merges in rank order, the file's order, as the two strings of
    /// each pair: what a GGUF file's `tokenizer.ggml.merges` lists
    /// (`crate::gguf::qwen3`).
    #[must_use]
    pub fn merges(&self) -> Vec<(&str, &str)> {
        let mut ranked: Vec<(u32, u32, u32)> = self.merges.iter().map(|(&(a, b), &(rank, _))| (rank, a, b)).collect();
        ranked.sort_unstable();
        ranked
            .into_iter()
            .map(|(_, a, b)| {
                // Both ids came from the vocabulary when the merge was read, so both have entries.
                let entry = |id| self.by_id.get(&id).map_or("", String::as_str);
                (entry(a), entry(b))
            })
            .collect()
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

    /// The options as the model holds them: an empty prefix or suffix is none.
    #[must_use]
    pub fn options(&self) -> &BpeOptions {
        &self.options
    }

    /// Appends the ids of `word` to `ids`. An empty word gives no id.
    pub fn tokenize(&self, word: &str, ids: &mut Vec<u32>) {
        if word.is_empty() {
            return;
        }
        if self.options.ignore_merges
            && let Some(&id) = self.vocab.get(word)
        {
            ids.push(id);
            return;
        }
        let mut symbols = Vec::with_capacity(word.len());
        self.split_into_symbols(word, &mut symbols);
        self.merge_all(&mut symbols);
        ids.extend(symbols.iter().filter(|symbol| symbol.len > 0).map(|symbol| symbol.id));
    }

    /// The first half of the reference's `merge_word`: one symbol per
    /// character of `word` that the vocabulary knows, the unknown ones as
    /// byte entries or as the unknown token, fused or not.
    fn split_into_symbols(&self, word: &str, symbols: &mut Vec<Symbol>) {
        let mut pending_unk: Option<(u32, usize)> = None;
        let mut lookup = String::new();
        let mut chars = word.char_indices().peekable();
        while let Some((start, c)) = chars.next() {
            let end = chars.peek().map_or(word.len(), |&(next, _)| next);
            let byte_len = end - start;
            lookup.clear();
            if start > 0
                && let Some(prefix) = &self.options.continuing_subword_prefix
            {
                lookup.push_str(prefix);
            }
            lookup.push(c);
            if end == word.len()
                && let Some(suffix) = &self.options.end_of_word_suffix
            {
                lookup.push_str(suffix);
            }
            if let Some(&id) = self.vocab.get(lookup.as_str()) {
                if let Some((unk_id, unk_len)) = pending_unk.take() {
                    push(symbols, unk_id, unk_len);
                }
                push(symbols, id, byte_len);
                continue;
            }
            if let Some(byte_ids) = &self.byte_ids {
                let entries: Option<Vec<u32>> = lookup.bytes().map(|byte| byte_ids[usize::from(byte)]).collect();
                if let Some(entries) = entries {
                    // The reference adds the byte entries at once and leaves a
                    // pending unknown token for the next flush.
                    for id in entries {
                        push(symbols, id, 1);
                    }
                    continue;
                }
            }
            let Some(unk_id) = self.unk_id else { continue };
            pending_unk = Some(match pending_unk {
                Some((unk_id, unk_len)) if self.options.fuse_unk => (unk_id, unk_len + byte_len),
                Some((previous_id, previous_len)) => {
                    push(symbols, previous_id, previous_len);
                    (unk_id, byte_len)
                }
                None => (unk_id, byte_len),
            });
        }
        if let Some((unk_id, unk_len)) = pending_unk {
            push(symbols, unk_id, unk_len);
        }
    }

    /// The reference's `Word::merge_all` without dropout (the module header).
    fn merge_all(&self, symbols: &mut [Symbol]) {
        let mut queue = BinaryHeap::with_capacity(symbols.len());
        for pos in 0..symbols.len().saturating_sub(1) {
            self.queue_pair(symbols, &mut queue, pos, pos + 1);
        }
        while let Some(Reverse((_, pos, new_id))) = queue.pop() {
            if symbols[pos].len == 0 {
                continue;
            }
            let Some(right_pos) = symbols[pos].next else { continue };
            let right = symbols[right_pos];
            // An expired entry: the pair at this position is no longer the one queued.
            if self.merges.get(&(symbols[pos].id, right.id)).is_none_or(|&(_, id)| id != new_id) {
                continue;
            }
            symbols[pos].id = new_id;
            symbols[pos].len += right.len;
            symbols[pos].next = right.next;
            symbols[right_pos].len = 0;
            if let Some(after) = right.next {
                symbols[after].prev = Some(pos);
            }
            if let Some(before) = symbols[pos].prev {
                self.queue_pair(symbols, &mut queue, before, pos);
            }
            if let Some(after) = symbols[pos].next {
                self.queue_pair(symbols, &mut queue, pos, after);
            }
        }
    }

    /// Queues the pair of the symbols at `left` and `right` when it is a
    /// merge: by rank, then by position, with the id the merge yields.
    fn queue_pair(
        &self,
        symbols: &[Symbol],
        queue: &mut BinaryHeap<Reverse<(u32, usize, u32)>>,
        left: usize,
        right: usize,
    ) {
        if let Some(&(rank, new_id)) = self.merges.get(&(symbols[left].id, symbols[right].id)) {
            queue.push(Reverse((rank, left, new_id)));
        }
    }
}

/// Appends a symbol, linked to the one before it.
fn push(symbols: &mut Vec<Symbol>, id: u32, len: usize) {
    let index = symbols.len();
    if let Some(last) = symbols.last_mut() {
        last.next = Some(index);
    }
    symbols.push(Symbol { id, prev: index.checked_sub(1), next: None, len });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Code;

    fn vocab(entries: &[&str]) -> HashMap<String, u32> {
        entries.iter().enumerate().map(|(id, token)| ((*token).to_owned(), id as u32)).collect()
    }

    fn merges(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs.iter().map(|(a, b)| ((*a).to_owned(), (*b).to_owned())).collect()
    }

    /// The reference's own test model (`models/bpe/model.rs`, `test_tokenize_with_and_without_dropout`).
    fn reference_model(options: BpeOptions) -> Bpe {
        let vocab = vocab(&[
            "u",
            "n",
            "r",
            "e",
            "l",
            "a",
            "t",
            "d",
            "re",
            "at",
            "ed",
            "un",
            "ated",
            "rel",
            "related",
            "unrelated",
        ]);
        let merges = merges(&[
            ("r", "e"),
            ("a", "t"),
            ("e", "d"),
            ("u", "n"),
            ("at", "ed"),
            ("re", "l"),
            ("rel", "ated"),
            ("un", "related"),
        ]);
        Bpe::new(vocab, &merges, options).expect("a model")
    }

    fn ids(model: &Bpe, word: &str) -> Vec<u32> {
        let mut out = Vec::new();
        model.tokenize(word, &mut out);
        out
    }

    #[test]
    fn the_references_merge_sequence() {
        let model = reference_model(BpeOptions::default());
        assert_eq!(ids(&model, "unrelated"), [15]);
        assert_eq!(ids(&model, "related"), [14]);
        assert_eq!(ids(&model, "ated"), [12]);
        assert_eq!(ids(&model, "dated"), [7, 12]);
        assert_eq!(ids(&model, "ed"), [10]);
        assert_eq!(ids(&model, ""), []);
        assert_eq!(model.vocab_size(), 16);
        assert_eq!(model.merges_len(), 8);
        assert_eq!(model.token_to_id("rel"), Some(13));
        assert_eq!(model.id_to_token(13), Some("rel"));
        assert_eq!(model.id_to_token(99), None);
    }

    #[test]
    fn the_lowest_rank_merges_first_and_ties_go_left() {
        // "ab" (rank 1) before "bc" (rank 0)? No: the rank decides, so "bc" merges first and "a" stays.
        let model = Bpe::new(
            vocab(&["a", "b", "c", "bc", "ab", "abc"]),
            &merges(&[("b", "c"), ("a", "b"), ("a", "bc")]),
            BpeOptions::default(),
        )
        .expect("a model");
        assert_eq!(ids(&model, "abc"), [5]);
        let model = Bpe::new(
            vocab(&["a", "b", "c", "bc", "ab", "abc"]),
            &merges(&[("b", "c"), ("a", "b")]),
            BpeOptions::default(),
        )
        .expect("a model");
        assert_eq!(ids(&model, "abc"), [0, 3]);
        // Equal ranks: the same pair at two positions merges left to right, so "aaa" is "aa" + "a".
        let model =
            Bpe::new(vocab(&["a", "aa", "aaa"]), &merges(&[("a", "a")]), BpeOptions::default()).expect("a model");
        assert_eq!(ids(&model, "aaa"), [1, 0]);
        assert_eq!(ids(&model, "aaaa"), [1, 1]);
        // A merge that becomes possible only after another one.
        let model =
            Bpe::new(vocab(&["a", "b", "c", "ab", "abc"]), &merges(&[("a", "b"), ("ab", "c")]), BpeOptions::default())
                .expect("a model");
        assert_eq!(ids(&model, "abc"), [4]);
        assert_eq!(ids(&model, "abcabc"), [4, 4]);
        assert_eq!(ids(&model, "cab"), [2, 3]);
    }

    #[test]
    fn unknown_characters_are_dropped_fused_or_split_into_bytes() {
        let model = Bpe::new(vocab(&["a", "b", "ab"]), &merges(&[("a", "b")]), BpeOptions::default()).expect("a model");
        // No unknown token: the character vanishes, as in the reference, and its neighbours merge.
        assert_eq!(ids(&model, "axb"), [2]);
        assert_eq!(ids(&model, "bxa"), [1, 0]);
        assert_eq!(ids(&model, "xyz"), []);
        let unk = BpeOptions { unk_token: Some("<unk>".to_owned()), ..BpeOptions::default() };
        let model = Bpe::new(vocab(&["<unk>", "a", "b", "ab"]), &merges(&[("a", "b")]), unk.clone()).expect("a model");
        assert_eq!(ids(&model, "axyb"), [1, 0, 0, 2]);
        assert_eq!(ids(&model, "ab"), [3]);
        let fused = BpeOptions { fuse_unk: true, ..unk };
        let model = Bpe::new(vocab(&["<unk>", "a", "b", "ab"]), &merges(&[("a", "b")]), fused).expect("a model");
        assert_eq!(ids(&model, "axyb"), [1, 0, 2]);
        assert_eq!(ids(&model, "xy"), [0]);
        let bytes = BpeOptions { byte_fallback: true, ..BpeOptions::default() };
        let model = Bpe::new(vocab(&["a", "<0xC3>", "<0xA9>"]), &[], bytes).expect("a model");
        assert_eq!(ids(&model, "a\u{E9}"), [0, 1, 2]);
        // A byte the vocabulary lacks: no fallback, and no unknown token, so the character vanishes.
        assert_eq!(ids(&model, "a\u{E8}"), [0]);
        let error =
            Bpe::new(vocab(&["a"]), &[], BpeOptions { unk_token: Some("<unk>".to_owned()), ..BpeOptions::default() })
                .unwrap_err();
        assert_eq!(error.code(), Code::Missing);
        assert!(error.reason().contains("<unk>"));
    }

    #[test]
    fn the_prefix_and_suffix_are_put_on_before_the_lookup() {
        let options = BpeOptions {
            continuing_subword_prefix: Some("##".to_owned()),
            end_of_word_suffix: Some("</w>".to_owned()),
            ..BpeOptions::default()
        };
        // The joined entry of a merge carries no prefix: "a" and "##b" join to "ab".
        let model = Bpe::new(
            vocab(&["a", "##b", "##c</w>", "ab", "abc</w>", "##b</w>"]),
            &merges(&[("a", "##b"), ("ab", "##c</w>")]),
            options,
        )
        .expect("a model");
        assert_eq!(ids(&model, "abc"), [4]);
        assert_eq!(ids(&model, "ab"), [0, 5]);
        assert_eq!(ids(&model, "a"), []);
        // The empty prefix and suffix of the model set's files are none.
        let empty = BpeOptions {
            continuing_subword_prefix: Some(String::new()),
            end_of_word_suffix: Some(String::new()),
            ..BpeOptions::default()
        };
        let model = Bpe::new(vocab(&["a", "b", "ab"]), &merges(&[("a", "b")]), empty).expect("a model");
        assert_eq!(model.options().continuing_subword_prefix, None);
        assert_eq!(model.options().end_of_word_suffix, None);
        assert_eq!(ids(&model, "ab"), [2]);
    }

    #[test]
    fn ignore_merges_takes_the_whole_word_first() {
        let options = BpeOptions { ignore_merges: true, ..BpeOptions::default() };
        // Without merges, "ab" is only reachable as a whole.
        let model = Bpe::new(vocab(&["a", "b", "ab"]), &[], options.clone()).expect("a model");
        assert_eq!(ids(&model, "ab"), [2]);
        assert_eq!(ids(&model, "ba"), [1, 0]);
        let model = Bpe::new(vocab(&["a", "b", "ab"]), &[], BpeOptions::default()).expect("a model");
        assert_eq!(ids(&model, "ab"), [0, 1]);
        assert!(reference_model(options).options().ignore_merges);
    }

    #[test]
    fn a_merge_outside_the_vocabulary_is_refused() {
        let error = Bpe::new(vocab(&["a", "b"]), &merges(&[("a", "b")]), BpeOptions::default()).unwrap_err();
        assert_eq!(error.code(), Code::Format);
        assert!(error.reason().contains("joined entry `ab`"), "{error}");
        let error = Bpe::new(vocab(&["a", "ab"]), &merges(&[("a", "b")]), BpeOptions::default()).unwrap_err();
        assert!(error.reason().contains("lacks `b`"), "{error}");
        let mut shared = vocab(&["a", "b"]);
        shared.insert("c".to_owned(), 1);
        let error = Bpe::new(shared, &[], BpeOptions::default()).unwrap_err();
        assert!(error.reason().contains("share the id 1"), "{error}");
    }

    #[test]
    fn multi_byte_characters_are_one_symbol_each() {
        let model = Bpe::new(
            vocab(&["\u{4E2D}", "\u{6587}", "\u{4E2D}\u{6587}", "a"]),
            &merges(&[("\u{4E2D}", "\u{6587}")]),
            BpeOptions::default(),
        )
        .expect("a model");
        assert_eq!(ids(&model, "\u{4E2D}\u{6587}"), [2]);
        assert_eq!(ids(&model, "a\u{4E2D}a\u{6587}"), [3, 0, 3, 1]);
    }
}

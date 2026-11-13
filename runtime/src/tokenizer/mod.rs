//! The tokenizers: a `tokenizer.json` read into a pipeline of typed stages,
//! and the text put through them exactly as the reference library does it.
//!
//! **The reference** is `tokenizers==0.23.3` (`bench/harness/requirements.lock`),
//! the library the publishers' implementations use and the one the
//! reference records of plan step 10 were written with. Each stage module
//! names the reference source it reproduces and where it keeps the
//! reference's order of operations; `make tok-check MODEL=<name>` compares
//! the ids with the record for every text of the check set
//! (`runtime/tests/tok_exact.rs`).
//!
//! **The pipeline** of [`Tokenizer::encode`], in the reference's order
//! (`TokenizerImpl::encode_single_sequence` and `post_process` of
//! `tokenizers/src/tokenizer/mod.rs`):
//!
//! 1. The added tokens are cut out of the raw text, and the text between
//!    them is normalised ([`added_tokens`], [`bert_normalizer`]).
//! 2. Each stretch of normalised text is split into words
//!    ([`bert_pretokenizer`]); without a pre-tokeniser the stretch is one
//!    word.
//! 3. The model turns each word into ids ([`wordpiece`]).
//! 4. With a limit given, the ids are shortened to the limit less the
//!    special tokens the template adds, and the flag records it.
//! 5. The post-processor adds the special tokens and sets the type ids
//!    ([`postprocess`]); without one, the ids stand as they are with type
//!    id 0, or 0 and 1 for a pair.
//!
//! **The stages** are the enums below, one variant per stage type the model
//! set uses; [`file`] reads them and refuses what it does not know. The
//! normalisers of the XLM-R family are read since step 33: the precompiled
//! character map ([`precompiled`]), alone or first in a `Sequence` with the
//! replace stage ([`replace`]). The plan's later steps add variants:
//! Unigram with Metaspace and the whitespace split (step 34), NFC (step
//! 39), byte-level BPE (steps 40 and 46). Decoding is not implemented: an
//! encoder returns no text.

pub mod added_tokens;
pub mod bert_normalizer;
pub mod bert_pretokenizer;
pub mod file;
pub mod postprocess;
pub mod precompiled;
pub mod replace;
pub mod wordpiece;

use std::path::Path;

pub use file::TokenizerFile;

use crate::error::Error;
use added_tokens::{AddedVocabulary, Segment};
use bert_normalizer::BertNormalizer;
use postprocess::TemplateProcessing;
use precompiled::Precompiled;
use replace::Replace;
use wordpiece::WordPiece;

/// The normaliser stage.
#[derive(Debug, Clone, PartialEq)]
pub enum Normalizer {
    /// `BertNormalizer`.
    Bert(BertNormalizer),
    /// `Precompiled`, `SentencePiece`'s character map.
    Precompiled(Precompiled),
    /// `Replace`.
    Replace(Replace),
    /// `Sequence`: its normalisers applied in order, each to the output of
    /// the one before.
    Sequence(Vec<Normalizer>),
}

impl Normalizer {
    /// The normalised text.
    #[must_use]
    pub fn normalize(&self, text: &str) -> String {
        match self {
            Normalizer::Bert(normalizer) => normalizer.normalize(text),
            Normalizer::Precompiled(normalizer) => normalizer.normalize(text),
            Normalizer::Replace(normalizer) => normalizer.normalize(text),
            Normalizer::Sequence(normalizers) => {
                normalizers.iter().fold(text.to_owned(), |current, normalizer| normalizer.normalize(&current))
            }
        }
    }
}

/// The pre-tokeniser stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTokenizer {
    /// `BertPreTokenizer`.
    Bert,
}

impl PreTokenizer {
    /// Appends the words of `text` to `out` as byte ranges.
    pub fn split(&self, text: &str, out: &mut Vec<(usize, usize)>) {
        match self {
            PreTokenizer::Bert => bert_pretokenizer::split(text, out),
        }
    }
}

/// The model stage.
#[derive(Debug, Clone)]
pub enum Model {
    /// `WordPiece`.
    WordPiece(WordPiece),
}

impl Model {
    /// Appends the ids of one word to `ids`.
    pub fn tokenize(&self, word: &str, ids: &mut Vec<u32>) {
        match self {
            Model::WordPiece(model) => model.tokenize(word, ids),
        }
    }

    /// The id of a vocabulary entry.
    #[must_use]
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        match self {
            Model::WordPiece(model) => model.token_to_id(token),
        }
    }

    /// The number of entries of the vocabulary.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        match self {
            Model::WordPiece(model) => model.vocab_size(),
        }
    }
}

/// The post-processor stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PostProcessor {
    /// `TemplateProcessing`.
    Template(TemplateProcessing),
}

impl PostProcessor {
    /// The number of ids the stage adds to a single text or to a pair.
    #[must_use]
    pub fn added_tokens(&self, pair: bool) -> usize {
        match self {
            PostProcessor::Template(template) => template.added_tokens(pair),
        }
    }
}

/// The decoder stage, read and kept; nothing decodes in version 1's encoder
/// path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decoder {
    /// `WordPiece`.
    WordPiece {
        /// The continuing-subword prefix the decoder removes.
        prefix: String,
        /// Whether the decoder cleans up spaces before punctuation.
        cleanup: bool,
    },
}

/// One entry of the file's `added_tokens`.
#[derive(Debug, Clone, PartialEq, Eq)]
// The five flags are the reference's five fields, read from the file by name.
#[allow(clippy::struct_excessive_bools)]
pub struct AddedToken {
    /// The id written for a match.
    pub id: u32,
    /// The content as the file states it.
    pub content: String,
    /// Match only as a whole word; refused at load (`added_tokens`).
    pub single_word: bool,
    /// Draw the white space before a match into it.
    pub lstrip: bool,
    /// Draw the white space after a match into it.
    pub rstrip: bool,
    /// Match after normalisation, by the normalised content.
    pub normalized: bool,
    /// A special token, skipped when decoding.
    pub special: bool,
}

/// A side of a sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    /// The start.
    Left,
    /// The end.
    Right,
}

/// Which sequence gives when a pair is shortened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TruncationStrategy {
    /// The longer one first.
    LongestFirst,
    /// Only the first.
    OnlyFirst,
    /// Only the second.
    OnlySecond,
}

/// The file's `truncation` member, read and kept; the limit the runtime
/// shortens to is the caller's ([`Tokenizer::encode`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Truncation {
    /// Which end gives.
    pub direction: Direction,
    /// The length, special tokens included.
    pub max_length: usize,
    /// Which sequence gives.
    pub strategy: TruncationStrategy,
    /// The overlap of the overflowing pieces, which the runtime does not keep.
    pub stride: usize,
}

/// How far a padded batch is padded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaddingStrategy {
    /// To the longest sequence of the batch.
    BatchLongest,
    /// To a fixed length.
    Fixed(usize),
}

/// The file's `padding` member, read and kept; a packed batch pads nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Padding {
    /// How far.
    pub strategy: PaddingStrategy,
    /// At which end.
    pub direction: Direction,
    /// Round the length up to a multiple.
    pub pad_to_multiple_of: Option<usize>,
    /// The id of the padding token.
    pub pad_id: u32,
    /// Its type id.
    pub pad_type_id: u32,
    /// Its string.
    pub pad_token: String,
}

/// What a text, or a pair, encodes to.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Encoding {
    /// The token ids, special tokens included.
    pub ids: Vec<u32>,
    /// One type id per token.
    pub type_ids: Vec<u32>,
    /// Whether ids were removed to meet the limit.
    pub shortened: bool,
}

impl Encoding {
    /// The number of ids.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Whether there is no id.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

/// A tokenizer: the stages of one file, ready to encode.
#[derive(Debug, Clone)]
// The fields carry the file's member names, `pre_tokenizer` among them.
#[allow(clippy::struct_field_names)]
pub struct Tokenizer {
    added: AddedVocabulary,
    normalizer: Option<Normalizer>,
    pre_tokenizer: Option<PreTokenizer>,
    model: Model,
    post_processor: Option<PostProcessor>,
    decoder: Option<Decoder>,
    truncation: Option<Truncation>,
    padding: Option<Padding>,
}

impl Tokenizer {
    /// Reads the `tokenizer.json` at `path`; the error names the file.
    pub fn load(path: &Path) -> Result<Tokenizer, Error> {
        Tokenizer::from_file(TokenizerFile::read(path)?).map_err(|error| error.in_file(path))
    }

    /// Reads a `tokenizer.json` held in memory.
    pub fn parse(bytes: &[u8]) -> Result<Tokenizer, Error> {
        Tokenizer::from_file(TokenizerFile::parse(bytes)?)
    }

    /// The tokenizer of a file already read.
    pub fn from_file(file: TokenizerFile) -> Result<Tokenizer, Error> {
        let added = AddedVocabulary::new(&file.added_tokens, file.normalizer.as_ref())?;
        Ok(Tokenizer {
            added,
            normalizer: file.normalizer,
            pre_tokenizer: file.pre_tokenizer,
            model: file.model,
            post_processor: file.post_processor,
            decoder: file.decoder,
            truncation: file.truncation,
            padding: file.padding,
        })
    }

    /// The model stage.
    #[must_use]
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// The normaliser stage, if the file has one.
    #[must_use]
    pub fn normalizer(&self) -> Option<&Normalizer> {
        self.normalizer.as_ref()
    }

    /// The pre-tokeniser stage, if the file has one.
    #[must_use]
    pub fn pre_tokenizer(&self) -> Option<&PreTokenizer> {
        self.pre_tokenizer.as_ref()
    }

    /// The post-processor stage, if the file has one.
    #[must_use]
    pub fn post_processor(&self) -> Option<&PostProcessor> {
        self.post_processor.as_ref()
    }

    /// The decoder stage, if the file has one.
    #[must_use]
    pub fn decoder(&self) -> Option<&Decoder> {
        self.decoder.as_ref()
    }

    /// The file's truncation settings, if it has them.
    #[must_use]
    pub fn truncation(&self) -> Option<&Truncation> {
        self.truncation.as_ref()
    }

    /// The file's padding settings, if it has them.
    #[must_use]
    pub fn padding(&self) -> Option<&Padding> {
        self.padding.as_ref()
    }

    /// The id of a token: an added token first, then the vocabulary.
    #[must_use]
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.added.token_to_id(token).or_else(|| self.model.token_to_id(token))
    }

    /// The whole text through the normaliser and nothing else: what the
    /// reference's `normalize_str` gives and the reference record of step
    /// 10 holds as `normalized`. The pipeline normalises between the added
    /// tokens instead ([`added_tokens`]).
    #[must_use]
    pub fn normalize(&self, text: &str) -> String {
        self.normalizer.as_ref().map_or_else(|| text.to_owned(), |normalizer| normalizer.normalize(text))
    }

    /// Encodes one text. With `limit`, the result holds at most `limit` ids,
    /// special tokens included, and `shortened` says whether ids were
    /// removed for that.
    #[must_use]
    pub fn encode(&self, text: &str, limit: Option<usize>) -> Encoding {
        let mut first = Vec::new();
        self.encode_sequence(text, &mut first);
        self.finish(first, None, limit)
    }

    /// Encodes a pair of texts through the pair template, with the limit as
    /// in [`encode`](Tokenizer::encode).
    #[must_use]
    pub fn encode_pair(&self, first: &str, second: &str, limit: Option<usize>) -> Encoding {
        let mut first_ids = Vec::new();
        self.encode_sequence(first, &mut first_ids);
        let mut second_ids = Vec::new();
        self.encode_sequence(second, &mut second_ids);
        self.finish(first_ids, Some(second_ids), limit)
    }

    /// The ids of one text without special tokens: steps 1 to 3 of the
    /// pipeline.
    fn encode_sequence(&self, text: &str, ids: &mut Vec<u32>) {
        let mut segments = Vec::new();
        self.added.extract(text, self.normalizer.as_ref(), &mut segments);
        let mut words = Vec::new();
        for segment in &segments {
            match segment {
                Segment::Token(id) => ids.push(*id),
                Segment::Text(text) => {
                    words.clear();
                    match &self.pre_tokenizer {
                        Some(pre_tokenizer) => pre_tokenizer.split(text, &mut words),
                        None => words.push((0, text.len())),
                    }
                    for &(start, end) in &words {
                        self.model.tokenize(&text[start..end], ids);
                    }
                }
            }
        }
    }

    /// Steps 4 and 5 of the pipeline.
    fn finish(&self, mut first: Vec<u32>, mut second: Option<Vec<u32>>, limit: Option<usize>) -> Encoding {
        let added = self.post_processor.as_ref().map_or(0, |processor| processor.added_tokens(second.is_some()));
        let shortened = match limit {
            Some(limit) => postprocess::shorten_longest_first(&mut first, second.as_mut(), limit.saturating_sub(added)),
            None => false,
        };
        let capacity = first.len() + second.as_ref().map_or(0, Vec::len) + added;
        let mut encoding =
            Encoding { ids: Vec::with_capacity(capacity), type_ids: Vec::with_capacity(capacity), shortened };
        match &self.post_processor {
            Some(PostProcessor::Template(template)) => template.apply(&first, second.as_deref(), &mut encoding),
            None => {
                encoding.type_ids.extend(std::iter::repeat_n(0, first.len()));
                encoding.ids.extend(first);
                if let Some(second) = second {
                    encoding.type_ids.extend(std::iter::repeat_n(1, second.len()));
                    encoding.ids.extend(second);
                }
            }
        }
        encoding
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Code;

    /// A `WordPiece` file in the shape of the model set's, with a small
    /// vocabulary.
    fn file(extra_added_tokens: &str, max_input_chars_per_word: usize, post_processor: &str) -> String {
        let vocab = [
            "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "##s", "un", "##aff", "##able", "!", "中",
            "e", "##cole", "a", "##a", "<mask>",
        ];
        let vocab: Vec<String> = vocab.iter().enumerate().map(|(id, token)| format!("\"{token}\": {id}")).collect();
        format!(
            r###"{{
  "version": "1.0",
  "truncation": {{"max_length": 128, "strategy": "LongestFirst", "stride": 0}},
  "padding": {{"strategy": {{"Fixed": 128}}, "direction": "Right", "pad_to_multiple_of": null, "pad_id": 0, "pad_type_id": 0, "pad_token": "[PAD]"}},
  "added_tokens": [
    {{"id": 0, "special": true, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}},
    {{"id": 1, "special": true, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}},
    {{"id": 2, "special": true, "content": "[CLS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}},
    {{"id": 3, "special": true, "content": "[SEP]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}},
    {{"id": 4, "special": true, "content": "[MASK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}}{extra_added_tokens}
  ],
  "normalizer": {{"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": null, "lowercase": true}},
  "pre_tokenizer": {{"type": "BertPreTokenizer"}},
  "post_processor": {post_processor},
  "decoder": {{"type": "WordPiece", "prefix": "##", "cleanup": true}},
  "model": {{"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##", "max_input_chars_per_word": {max_input_chars_per_word}, "vocab": {{{}}}}}
}}"###,
            vocab.join(", ")
        )
    }

    const BERT_POST_PROCESSOR: &str = r#"{"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "[SEP]", "type_id": 0}}], "pair": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "[SEP]", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}, {"SpecialToken": {"id": "[SEP]", "type_id": 1}}], "special_tokens": {"[CLS]": {"id": "[CLS]", "ids": [2], "tokens": ["[CLS]"]}, "[SEP]": {"id": "[SEP]", "ids": [3], "tokens": ["[SEP]"]}}}"#;

    fn tokenizer() -> Tokenizer {
        Tokenizer::parse(file("", 100, BERT_POST_PROCESSOR).as_bytes()).unwrap_or_else(|error| panic!("{error}"))
    }

    fn ids(text: &str) -> Vec<u32> {
        tokenizer().encode(text, None).ids
    }

    #[test]
    fn the_stages_of_the_file_are_read() {
        let tokenizer = tokenizer();
        assert!(matches!(tokenizer.normalizer(), Some(Normalizer::Bert(_))));
        assert_eq!(tokenizer.pre_tokenizer(), Some(&PreTokenizer::Bert));
        assert_eq!(tokenizer.model().vocab_size(), 18);
        assert!(matches!(tokenizer.post_processor(), Some(PostProcessor::Template(_))));
        assert_eq!(tokenizer.decoder(), Some(&Decoder::WordPiece { prefix: "##".to_owned(), cleanup: true }));
        assert_eq!(
            tokenizer.truncation(),
            Some(&Truncation {
                direction: Direction::Right,
                max_length: 128,
                strategy: TruncationStrategy::LongestFirst,
                stride: 0
            })
        );
        assert_eq!(
            tokenizer.padding(),
            Some(&Padding {
                strategy: PaddingStrategy::Fixed(128),
                direction: Direction::Right,
                pad_to_multiple_of: None,
                pad_id: 0,
                pad_type_id: 0,
                pad_token: "[PAD]".to_owned()
            })
        );
        assert_eq!(tokenizer.token_to_id("[CLS]"), Some(2));
        assert_eq!(tokenizer.token_to_id("##s"), Some(7));
        assert_eq!(tokenizer.token_to_id("nope"), None);
    }

    #[test]
    fn empty_and_white_space_texts_give_the_special_tokens_alone() {
        let encoding = tokenizer().encode("", None);
        assert_eq!(encoding.ids, [2, 3]);
        assert_eq!(encoding.type_ids, [0, 0]);
        assert!(!encoding.shortened);
        assert_eq!(encoding.len(), 2);
        assert!(!encoding.is_empty());
        assert_eq!(ids(" \t\n\u{3000} "), [2, 3]);
        assert_eq!(ids("\0\u{FFFD}\u{AD}"), [2, 3]);
    }

    #[test]
    fn words_are_lowercased_split_and_cut_into_pieces() {
        assert_eq!(ids("Hello World!"), [2, 5, 6, 11, 3]);
        assert_eq!(ids("hellos"), [2, 5, 7, 3]);
        assert_eq!(ids("unaffable"), [2, 8, 9, 10, 3]);
        assert_eq!(ids("xyz"), [2, 1, 3]);
        assert_eq!(ids("hello!world"), [2, 5, 11, 6, 3]);
    }

    #[test]
    fn a_word_over_the_character_limit_is_unknown() {
        let tokenizer = Tokenizer::parse(file("", 4, BERT_POST_PROCESSOR).as_bytes()).expect("parsed");
        assert_eq!(tokenizer.encode("aaaa", None).ids, [2, 15, 16, 16, 16, 3]);
        assert_eq!(tokenizer.encode("aaaaa", None).ids, [2, 1, 3]);
    }

    #[test]
    fn chinese_characters_are_words_of_their_own() {
        assert_eq!(ids("中文"), [2, 12, 1, 3]);
        assert_eq!(ids("hello中"), [2, 5, 12, 3]);
        assert_eq!(tokenizer().normalize("hello中"), "hello 中 ");
    }

    #[test]
    fn accents_are_stripped_before_the_lookup() {
        assert_eq!(ids("École"), [2, 13, 14, 3]);
        assert_eq!(tokenizer().normalize("École"), "ecole");
    }

    #[test]
    fn a_special_token_inside_the_text_is_one_id() {
        assert_eq!(ids("hello [SEP] world"), [2, 5, 3, 6, 3]);
        assert_eq!(ids("[CLS]hello[SEP]"), [2, 2, 5, 3, 3]);
        // The lowercase form is ordinary text: punctuation, an unknown word, punctuation.
        assert_eq!(ids("hello [sep] world"), [2, 5, 1, 1, 1, 6, 3]);
        assert_eq!(ids("[MASK]"), [2, 4, 3]);
    }

    #[test]
    fn a_text_over_the_limit_is_shortened_with_the_flag() {
        let tokenizer = tokenizer();
        let full = tokenizer.encode("hello world hello world", Some(6));
        assert_eq!(full.ids, [2, 5, 6, 5, 6, 3]);
        assert!(!full.shortened);
        let short = tokenizer.encode("hello world hello world", Some(4));
        assert_eq!(short.ids, [2, 5, 6, 3]);
        assert_eq!(short.type_ids, [0, 0, 0, 0]);
        assert!(short.shortened);
        let specials_only = tokenizer.encode("hello", Some(2));
        assert_eq!(specials_only.ids, [2, 3]);
        assert!(specials_only.shortened);
        let below_the_specials = tokenizer.encode("hello", Some(1));
        assert_eq!(below_the_specials.ids, [2, 3]);
        assert!(below_the_specials.shortened);
        assert!(!tokenizer.encode("hello", Some(1_000)).shortened);
    }

    #[test]
    fn a_pair_goes_through_the_pair_template() {
        let tokenizer = tokenizer();
        let pair = tokenizer.encode_pair("hello", "world", None);
        assert_eq!(pair.ids, [2, 5, 3, 6, 3]);
        assert_eq!(pair.type_ids, [0, 0, 0, 1, 1]);
        assert!(!pair.shortened);
        // Three ids are added; the limit 6 leaves three for the texts, the longer one gives.
        let short = tokenizer.encode_pair("hello world hello", "world", Some(6));
        assert_eq!(short.ids, [2, 5, 6, 3, 6, 3]);
        assert_eq!(short.type_ids, [0, 0, 0, 0, 1, 1]);
        assert!(short.shortened);
    }

    #[test]
    fn without_a_post_processor_the_ids_stand_as_they_are() {
        let tokenizer = Tokenizer::parse(file("", 100, "null").as_bytes()).expect("parsed");
        assert_eq!(tokenizer.post_processor(), None);
        let single = tokenizer.encode("hello world", Some(1));
        assert_eq!(single.ids, [5]);
        assert_eq!(single.type_ids, [0]);
        assert!(single.shortened);
        let pair = tokenizer.encode_pair("hello", "world", None);
        assert_eq!(pair.ids, [5, 6]);
        assert_eq!(pair.type_ids, [0, 1]);
    }

    #[test]
    fn an_added_token_with_lstrip_takes_the_space_before_it() {
        let extra = r#", {"id": 17, "special": true, "content": "<mask>", "single_word": false, "lstrip": true, "rstrip": false, "normalized": false}"#;
        let tokenizer = Tokenizer::parse(file(extra, 100, BERT_POST_PROCESSOR).as_bytes()).expect("parsed");
        assert_eq!(tokenizer.encode("hello <mask> world", None).ids, [2, 5, 17, 6, 3]);
        assert_eq!(tokenizer.token_to_id("<mask>"), Some(17));
    }

    #[test]
    fn a_single_word_token_is_refused_at_load() {
        let extra = r#", {"id": 17, "special": true, "content": "<mask>", "single_word": true, "lstrip": false, "rstrip": false, "normalized": false}"#;
        let error = Tokenizer::parse(file(extra, 100, BERT_POST_PROCESSOR).as_bytes()).unwrap_err();
        assert_eq!(error.code(), Code::Unsupported);
        assert!(error.reason().contains("<mask>"));
    }

    #[test]
    fn load_names_the_file() {
        let error = Tokenizer::load(Path::new("/nonexistent/tokenizer.json")).unwrap_err();
        assert_eq!(error.code(), Code::Io);
        assert_eq!(error.file(), Some(Path::new("/nonexistent/tokenizer.json")));
    }
}

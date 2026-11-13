//! The reader of `tokenizer.json` into typed stages: the normaliser, the
//! pre-tokeniser, the model, the post-processor and the decoder as the
//! enums of [`super`], beside the added tokens and the truncation and
//! padding settings. The file is read through the event stream of
//! [`crate::json`]: the vocabulary, the one large member, goes straight
//! into the model's map and never becomes a tree; every other member is
//! small and is read as one.
//!
//! **What is refused, and with which code.** A stage of a type the runtime
//! does not implement, and an option inside a known stage that the runtime
//! does not read, are [`Code::Unsupported`](crate::error::Code::Unsupported)
//! naming the stage and the option; the caller adds the file. That is the
//! plan's rule (`### Text handling without third-party code`) that a stage
//! the code does not know is a load error, so that a file is never
//! half-read. The reference library, by contrast, ignores an option it does
//! not know, so a file it loads may still be refused here, and the refusal
//! names what to add. A member of the wrong shape is
//! [`Code::Format`](crate::error::Code::Format), a member a stage needs and
//! the file lacks is [`Code::Missing`](crate::error::Code::Missing). The
//! `version` must be `1.0`, the one version the reference reads.
//!
//! **The model without a `type`.** The `tokenizer.json` of
//! `FacebookAI/xlm-roberta-base`, which sat-3l-sm uses (plan step 34), was
//! written by an older version of the reference library and its `model`
//! object carries no `type`. The reader therefore collects the model's
//! members first and names the model afterwards: a `type` member decides
//! when present, and without one the keys decide: `unk_id` and `vocab`
//! alone are a Unigram model, and every other key set is a format error
//! naming the keys. The vocabulary is read by its shape, an object of ids
//! or an array of scores, before the model is named.
//!
//! **Where a later step adds a stage.** Each stage kind has one reader
//! function with a `match` over the type's name; a new type is a new arm
//! that reads its options through [`Members`] and a new variant of the
//! stage's enum in [`super`]. A `Sequence` of normalisers (step 33), of
//! pre-tokenisers (step 34) and of post-processors (step 40) are arms that
//! call their reader on each element. Nothing else moves.
//!
//! **The byte-level BPE family** (step 40). The `Split` pre-tokeniser's
//! pattern is matched against the scanners of [`super::split_patterns`] by
//! its exact string, and a pattern none reproduces is refused naming it; a
//! `String` pattern, `invert`, and the three merging behaviours are refused
//! the same way. `ByteLevel` is read by one function for its three roles,
//! and `use_regex: true` is refused for the pre-tokeniser alone, where it
//! would split. A `Sequence` post-processor may hold one template at most.
//! The `BPE` model's `merges` are as large as its vocabulary and are
//! streamed like it, in either spelling the reference reads: a pair
//! `["a", "b"]`, or the older `"a b"` with exactly one space; `dropout`
//! must be `null` or zero.
//!
//! **The two spellings of `Metaspace`.** The pre-tokeniser and the decoder
//! share one reader, [`read_metaspace`], which applies the reference's
//! rules for the older spelling (`add_prefix_space`, `str_rep`) beside the
//! current one (`prepend_scheme`, `split`); [`super::metaspace`] states
//! them.
//!
//! **One stage alone.** [`TokenizerFile::read_normalizer_stage`] reads the
//! file's `normalizer` member and passes over everything else, so that a
//! stage can be checked against the reference records before the model
//! and the pre-tokeniser of its file are readable (`normalizer_exact`).

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use super::bert_normalizer::BertNormalizer;
use super::bpe::{Bpe, BpeOptions};
use super::byte_level::ByteLevel;
use super::metaspace::{Metaspace, PrependScheme};
use super::postprocess::{Piece, SequenceId, SpecialToken, TemplateProcessing};
use super::precompiled::Precompiled;
use super::replace::{Pattern, Replace};
use super::split_patterns::{Scanner, Split, SplitBehavior};
use super::unigram::Unigram;
use super::wordpiece::WordPiece;
use super::{
    AddedToken, Decoder, Direction, Model, Normalizer, Padding, PaddingStrategy, PostProcessor, PreTokenizer,
    Truncation, TruncationStrategy,
};
use crate::error::Error;
use crate::json::{Event, Parser, Value};

/// The one serialisation version the reference reads.
const VERSION: &str = "1.0";

/// A `tokenizer.json`, read.
#[derive(Debug, Clone)]
pub struct TokenizerFile {
    /// The file's `version`.
    pub version: String,
    /// The file's `truncation`, when not `null`.
    pub truncation: Option<Truncation>,
    /// The file's `padding`, when not `null`.
    pub padding: Option<Padding>,
    /// The file's `added_tokens`, in file order.
    pub added_tokens: Vec<AddedToken>,
    /// The normaliser, when not `null`.
    pub normalizer: Option<Normalizer>,
    /// The pre-tokeniser, when not `null`.
    pub pre_tokenizer: Option<PreTokenizer>,
    /// The model.
    pub model: Model,
    /// The post-processor, when not `null`.
    pub post_processor: Option<PostProcessor>,
    /// The decoder, when not `null`.
    pub decoder: Option<Decoder>,
}

impl TokenizerFile {
    /// Reads the file at `path`; the error names the file.
    pub fn read(path: &Path) -> Result<TokenizerFile, Error> {
        let bytes = fs::read(path).map_err(|error| Error::io(error.to_string()).in_file(path))?;
        TokenizerFile::parse(&bytes).map_err(|error| error.in_file(path))
    }

    /// Reads a file held in memory.
    pub fn parse(bytes: &[u8]) -> Result<TokenizerFile, Error> {
        let mut parser = Parser::new(bytes);
        parser.begin_object()?;
        let mut version = None;
        let mut truncation = None;
        let mut padding = None;
        let mut added_tokens = None;
        let mut normalizer = None;
        let mut pre_tokenizer = None;
        let mut post_processor = None;
        let mut decoder = None;
        let mut model = None;
        while let Some(key) = parser.next_key()? {
            match &*key {
                "version" => set(&mut version, &key, parser.read_string()?.into_owned())?,
                "truncation" => set(&mut truncation, &key, read_truncation(&parser.read_value()?)?)?,
                "padding" => set(&mut padding, &key, read_padding(&parser.read_value()?)?)?,
                "added_tokens" => set(&mut added_tokens, &key, read_added_tokens(&mut parser)?)?,
                "normalizer" => set(&mut normalizer, &key, read_normalizer(&parser.read_value()?)?)?,
                "pre_tokenizer" => set(&mut pre_tokenizer, &key, read_pre_tokenizer(&parser.read_value()?)?)?,
                "post_processor" => set(&mut post_processor, &key, read_post_processor(&parser.read_value()?)?)?,
                "decoder" => set(&mut decoder, &key, read_decoder(&parser.read_value()?)?)?,
                "model" => set(&mut model, &key, read_model(&mut parser)?)?,
                other => return Err(Error::format(format!("unknown member `{other}` of the tokenizer file"))),
            }
        }
        parser.finish()?;
        let version = version.ok_or_else(|| Error::missing("the tokenizer file lacks `version`"))?;
        if version != VERSION {
            return Err(Error::unsupported(format!("tokenizer file version `{version}` is not supported")));
        }
        Ok(TokenizerFile {
            version,
            truncation: truncation.flatten(),
            padding: padding.flatten(),
            added_tokens: added_tokens.unwrap_or_default(),
            normalizer: normalizer.flatten(),
            pre_tokenizer: pre_tokenizer.flatten(),
            model: model.ok_or_else(|| Error::missing("the tokenizer file lacks `model`"))?,
            post_processor: post_processor.flatten(),
            decoder: decoder.flatten(),
        })
    }

    /// The normaliser of the file at `path` and nothing else: the other
    /// members are passed over unread, the model's vocabulary among them,
    /// so a file whose model or pre-tokeniser the runtime does not read
    /// yet still yields its normaliser. `None` for a `null` or absent
    /// member. The error names the file.
    pub fn read_normalizer_stage(path: &Path) -> Result<Option<Normalizer>, Error> {
        let bytes = fs::read(path).map_err(|error| Error::io(error.to_string()).in_file(path))?;
        TokenizerFile::parse_normalizer_stage(&bytes).map_err(|error| error.in_file(path))
    }

    /// [`read_normalizer_stage`](TokenizerFile::read_normalizer_stage) over
    /// a file held in memory.
    pub fn parse_normalizer_stage(bytes: &[u8]) -> Result<Option<Normalizer>, Error> {
        let mut parser = Parser::new(bytes);
        parser.begin_object()?;
        let mut normalizer = None;
        while let Some(key) = parser.next_key()? {
            if &*key == "normalizer" {
                set(&mut normalizer, &key, read_normalizer(&parser.read_value()?)?)?;
            } else {
                parser.skip_value()?;
            }
        }
        parser.finish()?;
        Ok(normalizer.flatten())
    }
}

/// Stores a member once; the same key again is a format error.
fn set<T>(slot: &mut Option<T>, key: &str, value: T) -> Result<(), Error> {
    if slot.is_some() {
        return Err(Error::format(format!("duplicate member `{key}`")));
    }
    *slot = Some(value);
    Ok(())
}

// ----- the members of a stage ----------------------------------------------

/// The members of one stage's object, each taken once by name; what is
/// left at the end is an option the runtime does not read.
struct Members<'a> {
    stage: String,
    entries: &'a [(String, Value)],
    used: Vec<bool>,
}

impl<'a> Members<'a> {
    /// The members of `value`, which must be an object.
    fn new(stage: String, value: &'a Value) -> Result<Members<'a>, Error> {
        let Some(members) = value.as_object() else {
            return Err(Error::format(format!("{stage} must be an object, found {}", value.kind())));
        };
        Ok(Members { stage, entries: members, used: vec![false; members.len()] })
    }

    /// The member `key`, if present, taken.
    fn take(&mut self, key: &str) -> Option<&'a Value> {
        let index = self.entries.iter().position(|(name, _)| name == key)?;
        self.used[index] = true;
        Some(&self.entries[index].1)
    }

    /// The member `key`, which must be present.
    fn required(&mut self, key: &str) -> Result<&'a Value, Error> {
        self.take(key).ok_or_else(|| Error::missing(format!("{} lacks `{key}`", self.stage)))
    }

    fn wrong_kind(&self, key: &str, wanted: &str, value: &Value) -> Error {
        Error::format(format!("{}: `{key}` must be {wanted}, found {}", self.stage, value.kind()))
    }

    fn string(&mut self, key: &str) -> Result<String, Error> {
        let value = self.required(key)?;
        value.as_str().map(str::to_owned).ok_or_else(|| self.wrong_kind(key, "a string", value))
    }

    fn bool(&mut self, key: &str) -> Result<bool, Error> {
        let value = self.required(key)?;
        value.as_bool().ok_or_else(|| self.wrong_kind(key, "a boolean", value))
    }

    /// A boolean that may be `null` or absent.
    fn optional_bool(&mut self, key: &str) -> Result<Option<bool>, Error> {
        match self.take(key) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => value.as_bool().map(Some).ok_or_else(|| self.wrong_kind(key, "a boolean or null", value)),
        }
    }

    fn usize(&mut self, key: &str) -> Result<usize, Error> {
        let value = self.required(key)?;
        value
            .as_u64()
            .and_then(|number| usize::try_from(number).ok())
            .ok_or_else(|| self.wrong_kind(key, "a non-negative integer", value))
    }

    /// A non-negative integer that may be `null` or absent.
    fn optional_usize(&mut self, key: &str) -> Result<Option<usize>, Error> {
        match self.take(key) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => value
                .as_u64()
                .and_then(|number| usize::try_from(number).ok())
                .map(Some)
                .ok_or_else(|| self.wrong_kind(key, "a non-negative integer or null", value)),
        }
    }

    fn u32(&mut self, key: &str) -> Result<u32, Error> {
        let value = self.required(key)?;
        value
            .as_u64()
            .and_then(|number| u32::try_from(number).ok())
            .ok_or_else(|| self.wrong_kind(key, "a 32-bit unsigned integer", value))
    }

    /// A string that may be absent, with its default.
    fn string_or(&mut self, key: &str, default: &str) -> Result<String, Error> {
        match self.take(key) {
            None => Ok(default.to_owned()),
            Some(value) => value.as_str().map(str::to_owned).ok_or_else(|| self.wrong_kind(key, "a string", value)),
        }
    }

    /// A string that may be absent.
    fn optional_string(&mut self, key: &str) -> Result<Option<String>, Error> {
        match self.take(key) {
            None => Ok(None),
            Some(value) => {
                value.as_str().map(|text| Some(text.to_owned())).ok_or_else(|| self.wrong_kind(key, "a string", value))
            }
        }
    }

    /// A string that may be `null` or absent.
    fn nullable_string(&mut self, key: &str) -> Result<Option<String>, Error> {
        match self.take(key) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => value
                .as_str()
                .map(|text| Some(text.to_owned()))
                .ok_or_else(|| self.wrong_kind(key, "a string or null", value)),
        }
    }

    /// Every member taken, or the first one not taken as an unsupported
    /// option.
    fn finish(self) -> Result<(), Error> {
        match self.entries.iter().zip(&self.used).find(|(_, used)| !**used) {
            None => Ok(()),
            Some(((name, _), _)) => {
                Err(Error::unsupported(format!("{}: the option `{name}` is not supported", self.stage)))
            }
        }
    }
}

/// A stage object's `type` and its other members, named by the stage and
/// the type in messages, as in "normalizer `BertNormalizer`".
fn stage<'a>(name: &str, value: &'a Value) -> Result<(String, Members<'a>), Error> {
    let mut members = Members::new(format!("the {name}"), value)?;
    let kind = members.string("type")?;
    members.stage = format!("{name} `{kind}`");
    Ok((kind, members))
}

fn unsupported_stage(name: &str, kind: &str) -> Error {
    Error::unsupported(format!("{name} type `{kind}` is not supported"))
}

fn direction(members: &mut Members<'_>, key: &str) -> Result<Direction, Error> {
    match members.string_or(key, "Right")?.as_str() {
        "Right" => Ok(Direction::Right),
        "Left" => Ok(Direction::Left),
        other => Err(Error::format(format!("{}: `{key}` must be `Right` or `Left`, found `{other}`", members.stage))),
    }
}

// ----- the stages ------------------------------------------------------------

fn read_truncation(value: &Value) -> Result<Option<Truncation>, Error> {
    if value.is_null() {
        return Ok(None);
    }
    let mut members = Members::new("the truncation".to_owned(), value)?;
    let strategy = match members.string("strategy")?.as_str() {
        "LongestFirst" => TruncationStrategy::LongestFirst,
        "OnlyFirst" => TruncationStrategy::OnlyFirst,
        "OnlySecond" => TruncationStrategy::OnlySecond,
        other => return Err(Error::format(format!("the truncation: unknown strategy `{other}`"))),
    };
    let truncation = Truncation {
        direction: direction(&mut members, "direction")?,
        max_length: members.usize("max_length")?,
        strategy,
        stride: members.usize("stride")?,
    };
    members.finish()?;
    Ok(Some(truncation))
}

fn read_padding(value: &Value) -> Result<Option<Padding>, Error> {
    if value.is_null() {
        return Ok(None);
    }
    let mut members = Members::new("the padding".to_owned(), value)?;
    let strategy = match members.required("strategy")? {
        Value::String(name) if name == "BatchLongest" => PaddingStrategy::BatchLongest,
        Value::Object(fixed) if fixed.len() == 1 && fixed[0].0 == "Fixed" => match fixed[0].1.as_u64() {
            Some(length) => PaddingStrategy::Fixed(usize::try_from(length).map_err(|_| {
                Error::format(format!("the padding: the fixed length {length} does not fit the machine"))
            })?),
            None => return Err(Error::format("the padding: `Fixed` must carry a non-negative integer")),
        },
        other => {
            return Err(Error::format(format!(
                "the padding: `strategy` must be `BatchLongest` or an object `Fixed`, found {}",
                other.kind()
            )));
        }
    };
    let padding = Padding {
        strategy,
        direction: direction(&mut members, "direction")?,
        pad_to_multiple_of: members.optional_usize("pad_to_multiple_of")?,
        pad_id: members.u32("pad_id")?,
        pad_type_id: members.u32("pad_type_id")?,
        pad_token: members.string("pad_token")?,
    };
    members.finish()?;
    Ok(Some(padding))
}

fn read_added_tokens(parser: &mut Parser<'_>) -> Result<Vec<AddedToken>, Error> {
    parser.begin_array()?;
    let mut tokens = Vec::new();
    while parser.array_continues()? {
        let value = parser.read_value()?;
        let mut members = Members::new(format!("added token {}", tokens.len()), &value)?;
        let token = AddedToken {
            id: members.u32("id")?,
            content: members.string("content")?,
            single_word: members.bool("single_word")?,
            lstrip: members.bool("lstrip")?,
            rstrip: members.bool("rstrip")?,
            normalized: members.bool("normalized")?,
            special: members.bool("special")?,
        };
        members.finish()?;
        tokens.push(token);
    }
    Ok(tokens)
}

fn read_normalizer(value: &Value) -> Result<Option<Normalizer>, Error> {
    if value.is_null() {
        return Ok(None);
    }
    let (kind, mut members) = stage("normalizer", value)?;
    match kind.as_str() {
        "BertNormalizer" => {
            let normalizer = BertNormalizer {
                clean_text: members.bool("clean_text")?,
                handle_chinese_chars: members.bool("handle_chinese_chars")?,
                strip_accents: members.optional_bool("strip_accents")?,
                lowercase: members.bool("lowercase")?,
            };
            members.finish()?;
            Ok(Some(Normalizer::Bert(normalizer)))
        }
        "NFC" => {
            members.finish()?;
            Ok(Some(Normalizer::Nfc))
        }
        "Precompiled" => {
            let charsmap = members.string("precompiled_charsmap")?;
            members.finish()?;
            let precompiled = Precompiled::from_base64(&charsmap)
                .map_err(|error| Error::new(error.code(), format!("normalizer `Precompiled`: {}", error.reason())))?;
            Ok(Some(Normalizer::Precompiled(precompiled)))
        }
        "Replace" => {
            let pattern = members.required("pattern")?;
            let content = members.string("content")?;
            let pattern = match pattern.as_object() {
                Some([(kind, text)]) => match (kind.as_str(), text.as_str()) {
                    ("String", Some(text)) => Pattern::String(text),
                    ("Regex", Some(text)) => Pattern::Regex(text),
                    (_, None) => {
                        return Err(Error::format(format!(
                            "normalizer `Replace`: the pattern `{kind}` must carry a string, found {}",
                            text.kind()
                        )));
                    }
                    (other, Some(_)) => {
                        return Err(Error::format(format!(
                            "normalizer `Replace`: the pattern is `String` or `Regex`, found `{other}`"
                        )));
                    }
                },
                _ => {
                    return Err(Error::format(format!(
                        "normalizer `Replace`: `pattern` must be an object with one member, found {}",
                        pattern.kind()
                    )));
                }
            };
            members.finish()?;
            Ok(Some(Normalizer::Replace(Replace::new(pattern, &content)?)))
        }
        "Sequence" => {
            let elements = members.required("normalizers")?;
            let Some(elements) = elements.as_array() else {
                return Err(Error::format(format!(
                    "normalizer `Sequence`: `normalizers` must be an array, found {}",
                    elements.kind()
                )));
            };
            members.finish()?;
            let normalizers = elements
                .iter()
                .enumerate()
                .map(|(index, element)| {
                    read_normalizer(element)?
                        .ok_or_else(|| Error::format(format!("normalizer `Sequence`: element {index} is null")))
                })
                .collect::<Result<Vec<Normalizer>, Error>>()?;
            Ok(Some(Normalizer::Sequence(normalizers)))
        }
        other => Err(unsupported_stage("normalizer", other)),
    }
}

fn read_pre_tokenizer(value: &Value) -> Result<Option<PreTokenizer>, Error> {
    if value.is_null() {
        return Ok(None);
    }
    let (kind, mut members) = stage("pre-tokenizer", value)?;
    match kind.as_str() {
        "BertPreTokenizer" => {
            members.finish()?;
            Ok(Some(PreTokenizer::Bert))
        }
        "WhitespaceSplit" => {
            members.finish()?;
            Ok(Some(PreTokenizer::WhitespaceSplit))
        }
        "Metaspace" => Ok(Some(PreTokenizer::Metaspace(read_metaspace(members)?))),
        "Split" => Ok(Some(PreTokenizer::Split(read_split(members)?))),
        "ByteLevel" => {
            let byte_level = read_byte_level(members)?;
            if byte_level.use_regex {
                return Err(Error::unsupported(
                    "pre-tokenizer `ByteLevel`: `use_regex` is true, and the GPT-2 pattern it splits with has no scanner",
                ));
            }
            Ok(Some(PreTokenizer::ByteLevel(byte_level)))
        }
        "Sequence" => {
            let elements = members.required("pretokenizers")?;
            let Some(elements) = elements.as_array() else {
                return Err(Error::format(format!(
                    "pre-tokenizer `Sequence`: `pretokenizers` must be an array, found {}",
                    elements.kind()
                )));
            };
            members.finish()?;
            let pre_tokenizers = elements
                .iter()
                .enumerate()
                .map(|(index, element)| {
                    read_pre_tokenizer(element)?
                        .ok_or_else(|| Error::format(format!("pre-tokenizer `Sequence`: element {index} is null")))
                })
                .collect::<Result<Vec<PreTokenizer>, Error>>()?;
            Ok(Some(PreTokenizer::Sequence(pre_tokenizers)))
        }
        other => Err(unsupported_stage("pre-tokenizer", other)),
    }
}

/// The members of a `Metaspace` stage, pre-tokeniser or decoder, in either
/// spelling (the module header).
fn read_metaspace(mut members: Members<'_>) -> Result<Metaspace, Error> {
    let stage = members.stage.clone();
    let replacement = members.string("replacement")?;
    let mut characters = replacement.chars();
    let (Some(replacement), None) = (characters.next(), characters.next()) else {
        return Err(Error::format(format!("{stage}: `replacement` must be one character, found {replacement:?}")));
    };
    let add_prefix_space = members.optional_bool("add_prefix_space")?;
    let mut prepend_scheme = match members.string_or("prepend_scheme", "always")?.as_str() {
        "always" => PrependScheme::Always,
        "first" => PrependScheme::First,
        "never" => PrependScheme::Never,
        other => {
            return Err(Error::format(format!(
                "{stage}: `prepend_scheme` is `always`, `first` or `never`, found `{other}`"
            )));
        }
    };
    if add_prefix_space == Some(false) {
        if prepend_scheme != PrependScheme::Never {
            return Err(Error::format(format!("{stage}: `add_prefix_space` does not match declared `prepend_scheme`")));
        }
        prepend_scheme = PrependScheme::Never;
    }
    let split = members.optional_bool("split")?.unwrap_or(true);
    // The reference reads `str_rep` and discards it: the replacement decides.
    members.optional_string("str_rep")?;
    members.finish()?;
    Ok(Metaspace { replacement, prepend_scheme, split })
}

/// The members of a `Split` stage: the pattern, which one scanner must
/// reproduce exactly, the behaviour and `invert`.
fn read_split(mut members: Members<'_>) -> Result<Split, Error> {
    let stage = members.stage.clone();
    let pattern = members.required("pattern")?;
    let scanner = match pattern.as_object() {
        Some([(kind, text)]) => match (kind.as_str(), text.as_str()) {
            ("Regex", Some(text)) => Scanner::for_pattern(text)
                .ok_or_else(|| Error::unsupported(format!("{stage}: no scanner reproduces the pattern {text:?}")))?,
            ("String", Some(text)) => {
                return Err(Error::unsupported(format!("{stage}: the string pattern {text:?} has no scanner")));
            }
            (_, None) => {
                return Err(Error::format(format!(
                    "{stage}: the pattern `{kind}` must carry a string, found {}",
                    text.kind()
                )));
            }
            (other, Some(_)) => {
                return Err(Error::format(format!("{stage}: the pattern is `String` or `Regex`, found `{other}`")));
            }
        },
        _ => {
            return Err(Error::format(format!(
                "{stage}: `pattern` must be an object with one member, found {}",
                pattern.kind()
            )));
        }
    };
    let behavior = match members.string("behavior")?.as_str() {
        "Isolated" => SplitBehavior::Isolated,
        "Removed" => SplitBehavior::Removed,
        other @ ("MergedWithPrevious" | "MergedWithNext" | "Contiguous") => {
            return Err(Error::unsupported(format!("{stage}: the behavior `{other}` is not supported")));
        }
        other => return Err(Error::format(format!("{stage}: unknown behavior `{other}`"))),
    };
    if members.bool("invert")? {
        return Err(Error::unsupported(format!("{stage}: `invert` is not supported")));
    }
    members.finish()?;
    Ok(Split { scanner, behavior })
}

/// The members of a `ByteLevel` stage in any of its three roles.
/// `use_regex` absent is `true`, the reference's default.
fn read_byte_level(mut members: Members<'_>) -> Result<ByteLevel, Error> {
    let byte_level = ByteLevel {
        add_prefix_space: members.bool("add_prefix_space")?,
        trim_offsets: members.bool("trim_offsets")?,
        use_regex: members.optional_bool("use_regex")?.unwrap_or(true),
    };
    members.finish()?;
    Ok(byte_level)
}

fn read_post_processor(value: &Value) -> Result<Option<PostProcessor>, Error> {
    let processor = read_post_processor_stage(value)?;
    if let Some(processor) = &processor {
        let templates = processor.templates().len();
        if templates > 1 {
            return Err(Error::unsupported(format!(
                "post-processor `Sequence`: {templates} templates, and the runtime applies one"
            )));
        }
    }
    Ok(processor)
}

fn read_post_processor_stage(value: &Value) -> Result<Option<PostProcessor>, Error> {
    if value.is_null() {
        return Ok(None);
    }
    let (kind, mut members) = stage("post-processor", value)?;
    match kind.as_str() {
        "ByteLevel" => Ok(Some(PostProcessor::ByteLevel(read_byte_level(members)?))),
        "Sequence" => {
            let elements = members.required("processors")?;
            let Some(elements) = elements.as_array() else {
                return Err(Error::format(format!(
                    "post-processor `Sequence`: `processors` must be an array, found {}",
                    elements.kind()
                )));
            };
            members.finish()?;
            let processors = elements
                .iter()
                .enumerate()
                .map(|(index, element)| {
                    read_post_processor_stage(element)?
                        .ok_or_else(|| Error::format(format!("post-processor `Sequence`: element {index} is null")))
                })
                .collect::<Result<Vec<PostProcessor>, Error>>()?;
            Ok(Some(PostProcessor::Sequence(processors)))
        }
        "TemplateProcessing" => {
            // The reference's defaults: `$A` for a text, `$A $B:1` for a pair.
            let single = match members.take("single") {
                None | Some(Value::Null) => vec![Piece::Sequence { id: SequenceId::A, type_id: 0 }],
                Some(pieces) => read_pieces("single", pieces)?,
            };
            let pair = match members.take("pair") {
                None | Some(Value::Null) => vec![
                    Piece::Sequence { id: SequenceId::A, type_id: 0 },
                    Piece::Sequence { id: SequenceId::B, type_id: 1 },
                ],
                Some(pieces) => read_pieces("pair", pieces)?,
            };
            let special_tokens = match members.take("special_tokens") {
                None | Some(Value::Null) => Vec::new(),
                Some(tokens) => read_special_tokens(tokens)?,
            };
            members.finish()?;
            let template = TemplateProcessing::new(&single, &pair, &special_tokens).map_err(|error| {
                Error::new(error.code(), format!("post-processor `TemplateProcessing`: {}", error.reason()))
            })?;
            Ok(Some(PostProcessor::Template(template)))
        }
        other => Err(unsupported_stage("post-processor", other)),
    }
}

/// The pieces of one template: each `{"Sequence": {"id": "A", "type_id": 0}}`
/// or `{"SpecialToken": {"id": "[CLS]", "type_id": 0}}`.
fn read_pieces(template: &str, value: &Value) -> Result<Vec<Piece>, Error> {
    let stage = format!("post-processor `TemplateProcessing`, template `{template}`");
    let Some(items) = value.as_array() else {
        return Err(Error::format(format!("{stage}: must be an array, found {}", value.kind())));
    };
    items
        .iter()
        .map(|item| {
            let Some([(kind, inner)]) = item.as_object() else {
                return Err(Error::format(format!(
                    "{stage}: a piece is an object with one member, found {}",
                    item.kind()
                )));
            };
            let mut members = Members::new(format!("{stage}, piece `{kind}`"), inner)?;
            let piece = match kind.as_str() {
                "Sequence" => {
                    let id = match members.string("id")?.as_str() {
                        "A" => SequenceId::A,
                        "B" => SequenceId::B,
                        other => {
                            return Err(Error::format(format!("{stage}: a sequence is `A` or `B`, found `{other}`")));
                        }
                    };
                    Piece::Sequence { id, type_id: members.u32("type_id")? }
                }
                "SpecialToken" => Piece::SpecialToken { id: members.string("id")?, type_id: members.u32("type_id")? },
                other => return Err(Error::format(format!("{stage}: unknown piece `{other}`"))),
            };
            members.finish()?;
            Ok(piece)
        })
        .collect()
}

/// The file's `special_tokens` map: name to `{id, ids, tokens}`.
fn read_special_tokens(value: &Value) -> Result<Vec<SpecialToken>, Error> {
    let stage = "post-processor `TemplateProcessing`, `special_tokens`";
    let Some(entries) = value.as_object() else {
        return Err(Error::format(format!("{stage}: must be an object, found {}", value.kind())));
    };
    entries
        .iter()
        .map(|(name, entry)| {
            let mut members = Members::new(format!("{stage}, entry `{name}`"), entry)?;
            members.string("id")?;
            let ids = members.required("ids")?;
            let ids: Vec<u32> = ids
                .as_array()
                .and_then(|ids| ids.iter().map(|id| id.as_u64().and_then(|id| u32::try_from(id).ok())).collect())
                .ok_or_else(|| Error::format(format!("{stage}, entry `{name}`: `ids` must be an array of ids")))?;
            let tokens = members.required("tokens")?;
            let tokens: Vec<String> = tokens
                .as_array()
                .and_then(|tokens| tokens.iter().map(|token| token.as_str().map(str::to_owned)).collect())
                .ok_or_else(|| {
                    Error::format(format!("{stage}, entry `{name}`: `tokens` must be an array of strings"))
                })?;
            members.finish()?;
            Ok(SpecialToken { id: name.clone(), ids, tokens })
        })
        .collect()
}

fn read_decoder(value: &Value) -> Result<Option<Decoder>, Error> {
    if value.is_null() {
        return Ok(None);
    }
    let (kind, mut members) = stage("decoder", value)?;
    match kind.as_str() {
        "WordPiece" => {
            let decoder = Decoder::WordPiece { prefix: members.string("prefix")?, cleanup: members.bool("cleanup")? };
            members.finish()?;
            Ok(Some(decoder))
        }
        "Metaspace" => Ok(Some(Decoder::Metaspace(read_metaspace(members)?))),
        "ByteLevel" => Ok(Some(Decoder::ByteLevel(read_byte_level(members)?))),
        other => Err(unsupported_stage("decoder", other)),
    }
}

// ----- the model -------------------------------------------------------------

/// The vocabulary by the shape the file gives it.
enum Vocab {
    /// An object of token and id: `WordPiece` and BPE.
    Ids(HashMap<String, u32>),
    /// An array of `[token, score]` pairs: Unigram.
    Scores(Vec<(String, f64)>),
}

impl Vocab {
    fn shape(&self) -> String {
        match self {
            Vocab::Ids(ids) => format!("an object of {} token-id members", ids.len()),
            Vocab::Scores(scores) => format!("an array of {} token-score pairs", scores.len()),
        }
    }
}

/// Reads the vocabulary that stands next, by its shape, without a tree.
fn read_vocab(parser: &mut Parser<'_>) -> Result<Vocab, Error> {
    match parser.next_event()? {
        Some(Event::BeginObject) => {
            let mut vocab = HashMap::new();
            while let Some(token) = parser.next_key()? {
                let number = parser.read_number()?;
                let Some(id) = number.as_u64().and_then(|id| u32::try_from(id).ok()) else {
                    return Err(Error::format(format!(
                        "vocab entry `{token}` has the id {number}, not a 32-bit unsigned integer"
                    )));
                };
                if vocab.insert(token.to_string(), id).is_some() {
                    return Err(Error::format(format!("vocab entry `{token}` appears twice")));
                }
            }
            Ok(Vocab::Ids(vocab))
        }
        Some(Event::BeginArray) => {
            let mut vocab = Vec::new();
            while parser.array_continues()? {
                parser.begin_array()?;
                let token = parser.read_string()?.to_string();
                let not_a_pair = || Error::format(format!("vocab entry `{token}` is not a pair of token and score"));
                if !parser.array_continues()? {
                    return Err(not_a_pair());
                }
                let score = parser.read_number()?.as_f64();
                if parser.array_continues()? {
                    return Err(not_a_pair());
                }
                vocab.push((token, score));
            }
            Ok(Vocab::Scores(vocab))
        }
        Some(Event::Null) => Err(Error::format("the model's `vocab` is null")),
        Some(Event::Bool(_) | Event::Number(_) | Event::String(_)) => {
            Err(Error::format("the model's `vocab` must be an object or an array, found a scalar"))
        }
        Some(Event::Key(_) | Event::EndObject | Event::EndArray) | None => {
            Err(Error::format("the model's `vocab` is missing its value"))
        }
    }
}

/// The type of a model object without a `type`, named by its keys: `unk_id`
/// and `vocab` alone are a Unigram model (the module header says why).
fn model_without_type(options: &[(String, Value)], has_vocab: bool) -> Result<String, Error> {
    let mut keys: Vec<&str> = options.iter().map(|(key, _)| key.as_str()).collect();
    if has_vocab {
        keys.push("vocab");
    }
    keys.sort_unstable();
    if keys == ["unk_id", "vocab"] {
        Ok("Unigram".to_owned())
    } else {
        Err(Error::format(format!("the model has no `type`, and its keys ({}) name no model", keys.join(", "))))
    }
}

/// Reads the merges that stand next, in either spelling (the module
/// header), without a tree.
fn read_merges(parser: &mut Parser<'_>) -> Result<Vec<(String, String)>, Error> {
    parser.begin_array()?;
    let mut merges = Vec::new();
    while parser.array_continues()? {
        let rank = merges.len();
        match parser.next_event()? {
            Some(Event::String(line)) => {
                let mut parts = line.split(' ');
                match (parts.next(), parts.next(), parts.next()) {
                    (Some(a), Some(b), None) => merges.push((a.to_owned(), b.to_owned())),
                    _ => {
                        return Err(Error::format(format!(
                            "merge {rank} is {line:?}, not two strings separated by one space"
                        )));
                    }
                }
            }
            Some(Event::BeginArray) => {
                let not_a_pair = || Error::format(format!("merge {rank} is not a pair of strings"));
                if !parser.array_continues()? {
                    return Err(not_a_pair());
                }
                let a = parser.read_string()?.into_owned();
                if !parser.array_continues()? {
                    return Err(not_a_pair());
                }
                let b = parser.read_string()?.into_owned();
                if parser.array_continues()? {
                    return Err(not_a_pair());
                }
                merges.push((a, b));
            }
            Some(Event::Null | Event::Bool(_) | Event::Number(_) | Event::BeginObject) => {
                return Err(Error::format(format!("merge {rank} must be a string or a pair of strings")));
            }
            Some(Event::Key(_) | Event::EndObject | Event::EndArray) | None => {
                return Err(Error::format(format!("merge {rank} is missing its value")));
            }
        }
    }
    Ok(merges)
}

/// The `BPE` model from its options, its vocabulary and its merges, the
/// last two already streamed.
fn read_bpe(options: &Value, vocab: Option<Vocab>, merges: Option<Vec<(String, String)>>) -> Result<Model, Error> {
    let mut members = Members::new("model `BPE`".to_owned(), options)?;
    match members.take("dropout") {
        None | Some(Value::Null) => {}
        Some(value) => match value.as_f64() {
            Some(0.0) => {}
            Some(dropout) => {
                return Err(Error::unsupported(format!(
                    "model `BPE`: `dropout` {dropout} is not supported; a model with dropout is random"
                )));
            }
            None => return Err(members.wrong_kind("dropout", "a number or null", value)),
        },
    }
    let bpe_options = BpeOptions {
        unk_token: members.nullable_string("unk_token")?,
        continuing_subword_prefix: members.nullable_string("continuing_subword_prefix")?,
        end_of_word_suffix: members.nullable_string("end_of_word_suffix")?,
        fuse_unk: members.optional_bool("fuse_unk")?.unwrap_or(false),
        byte_fallback: members.optional_bool("byte_fallback")?.unwrap_or(false),
        ignore_merges: members.optional_bool("ignore_merges")?.unwrap_or(false),
    };
    // The merges were streamed by `read_model`; the placeholder is accounted for here.
    members.take("merges");
    members.finish()?;
    let vocab = match vocab {
        Some(Vocab::Ids(vocab)) => vocab,
        Some(other) => {
            return Err(Error::format(format!(
                "model `BPE`: `vocab` must be an object of token and id, found {}",
                other.shape()
            )));
        }
        None => return Err(Error::missing("model `BPE` lacks `vocab`")),
    };
    let merges = merges.ok_or_else(|| Error::missing("model `BPE` lacks `merges`"))?;
    let model = Bpe::new(vocab, &merges, bpe_options)
        .map_err(|error| Error::new(error.code(), format!("model `BPE`: {}", error.reason())))?;
    Ok(Model::Bpe(model))
}

/// Reads the `model` object that stands next. The vocabulary and the
/// merges are streamed, the other members are collected, and the model is
/// named afterwards (the module header says why).
fn read_model(parser: &mut Parser<'_>) -> Result<Model, Error> {
    parser.begin_object()?;
    let mut kind: Option<String> = None;
    let mut vocab: Option<Vocab> = None;
    let mut merges: Option<Vec<(String, String)>> = None;
    let mut options: Vec<(String, Value)> = Vec::new();
    while let Some(key) = parser.next_key()? {
        match &*key {
            "type" => set(&mut kind, "model.type", parser.read_string()?.into_owned())?,
            "vocab" => set(&mut vocab, "model.vocab", read_vocab(parser)?)?,
            // The merges are read here and taken by the BPE arm below; for any
            // other model the member stands as an option the model does not read.
            "merges" => {
                set(&mut merges, "model.merges", read_merges(parser)?)?;
                options.push((key.into_owned(), Value::Null));
            }
            _ => options.push((key.into_owned(), parser.read_value()?)),
        }
    }
    let kind = if let Some(kind) = kind { kind } else { model_without_type(&options, vocab.is_some())? };
    let options = Value::Object(options);
    match kind.as_str() {
        "BPE" => read_bpe(&options, vocab, merges),
        "WordPiece" => {
            let mut members = Members::new("model `WordPiece`".to_owned(), &options)?;
            let unk_token = members.string("unk_token")?;
            let prefix = members.string("continuing_subword_prefix")?;
            let max_input_chars_per_word = members.usize("max_input_chars_per_word")?;
            members.finish()?;
            let vocab = match vocab {
                Some(Vocab::Ids(vocab)) => vocab,
                Some(other) => {
                    return Err(Error::format(format!(
                        "model `WordPiece`: `vocab` must be an object of token and id, found {}",
                        other.shape()
                    )));
                }
                None => return Err(Error::missing("model `WordPiece` lacks `vocab`")),
            };
            let model = WordPiece::new(vocab, unk_token, prefix, max_input_chars_per_word)
                .map_err(|error| Error::new(error.code(), format!("model `WordPiece`: {}", error.reason())))?;
            Ok(Model::WordPiece(model))
        }
        "Unigram" => {
            let mut members = Members::new("model `Unigram`".to_owned(), &options)?;
            // The reference takes a null `unk_id` and fails at the first unknown
            // character; a model without an unknown token is refused here instead.
            let unk_id = members.required("unk_id")?;
            let unk_id = match unk_id {
                Value::Null => {
                    return Err(Error::unsupported(
                        "model `Unigram`: `unk_id` is null, and a model without an unknown token is not supported",
                    ));
                }
                value => value
                    .as_u64()
                    .and_then(|number| u32::try_from(number).ok())
                    .ok_or_else(|| members.wrong_kind("unk_id", "a 32-bit unsigned integer or null", value))?,
            };
            let byte_fallback = members.optional_bool("byte_fallback")?.unwrap_or(false);
            members.finish()?;
            let vocab = match vocab {
                Some(Vocab::Scores(vocab)) => vocab,
                Some(other) => {
                    return Err(Error::format(format!(
                        "model `Unigram`: `vocab` must be an array of token and score, found {}",
                        other.shape()
                    )));
                }
                None => return Err(Error::missing("model `Unigram` lacks `vocab`")),
            };
            let model = Unigram::new(vocab, unk_id, byte_fallback)
                .map_err(|error| Error::new(error.code(), format!("model `Unigram`: {}", error.reason())))?;
            Ok(Model::Unigram(model))
        }
        other => Err(unsupported_stage("model", other)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Code;

    const VOCAB: &str = r###"{"[UNK]": 0, "a": 1, "##b": 2}"###;
    const WORDPIECE: &str =
        r###""unk_token": "[UNK]", "continuing_subword_prefix": "##", "max_input_chars_per_word": 100"###;

    fn file(model: &str, stages: &str) -> String {
        format!(r#"{{"version": "1.0", {stages} "model": {model}}}"#)
    }

    fn refuse(text: &str) -> Error {
        match TokenizerFile::parse(text.as_bytes()) {
            Ok(_) => panic!("accepted: {text}"),
            Err(error) => error,
        }
    }

    #[test]
    fn a_minimal_file_reads() {
        let text = file(&format!(r#"{{"type": "WordPiece", {WORDPIECE}, "vocab": {VOCAB}}}"#), "");
        let file = TokenizerFile::parse(text.as_bytes()).expect("parsed");
        assert_eq!(file.version, "1.0");
        assert!(file.truncation.is_none());
        assert!(file.padding.is_none());
        assert!(file.added_tokens.is_empty());
        assert!(file.normalizer.is_none());
        assert!(file.pre_tokenizer.is_none());
        assert!(file.post_processor.is_none());
        assert!(file.decoder.is_none());
        let Model::WordPiece(model) = &file.model else { panic!("a WordPiece model") };
        assert_eq!(model.vocab_size(), 3);
        assert_eq!(model.token_to_id("##b"), Some(2));
    }

    #[test]
    fn the_vocabulary_may_come_before_the_type() {
        let text = file(&format!(r#"{{"vocab": {VOCAB}, {WORDPIECE}, "type": "WordPiece"}}"#), "");
        let file = TokenizerFile::parse(text.as_bytes()).expect("parsed");
        let Model::WordPiece(model) = &file.model else { panic!("a WordPiece model") };
        assert_eq!(model.vocab_size(), 3);
    }

    #[test]
    fn a_model_without_a_type_is_named_by_its_keys() {
        // The older serialisation: `unk_id` and `vocab` alone are Unigram.
        let read =
            TokenizerFile::parse(file(r#"{"unk_id": 0, "vocab": [["<unk>", 0.0], ["a", -1.5]]}"#, "").as_bytes())
                .expect("parsed");
        let Model::Unigram(model) = &read.model else { panic!("a Unigram model") };
        assert_eq!(model.vocab_size(), 2);
        assert_eq!(model.unk_id(), 0);
        assert!(!model.byte_fallback());
        let error = refuse(&file(r#"{"unk_id": 0, "vocab": [["<unk>", 0.0]], "byte_fallback": false}"#, ""));
        assert_eq!(error.code(), Code::Format);
        assert!(error.reason().contains("byte_fallback, unk_id, vocab"), "{error}");
        let error = refuse(&file(r#"{"vocab": [["<unk>", 0.0], ["a"]]}"#, ""));
        assert!(error.reason().contains("pair of token and score"), "{error}");
    }

    #[test]
    fn the_unigram_model_is_read_and_checked() {
        let vocab = r#"[["<unk>", 0.0], ["▁a", -1.0], ["<0x41>", -2.0]]"#;
        let read = TokenizerFile::parse(
            file(&format!(r#"{{"type": "Unigram", "unk_id": 0, "vocab": {vocab}, "byte_fallback": true}}"#), "")
                .as_bytes(),
        )
        .expect("parsed");
        let Model::Unigram(model) = &read.model else { panic!("a Unigram model") };
        assert!(model.byte_fallback());
        assert_eq!(model.token_to_id("▁a"), Some(1));
        let mut ids = Vec::new();
        model.tokenize("A", &mut ids);
        assert_eq!(ids, [2]);

        let error = refuse(&file(&format!(r#"{{"type": "Unigram", "unk_id": null, "vocab": {vocab}}}"#), ""));
        assert_eq!(error.code(), Code::Unsupported);
        assert!(error.reason().contains("`unk_id` is null"), "{error}");
        let error = refuse(&file(&format!(r#"{{"type": "Unigram", "unk_id": 7, "vocab": {vocab}}}"#), ""));
        assert_eq!(error.code(), Code::Format);
        assert!(error.reason().contains("model `Unigram`: `unk_id` 7"), "{error}");
        let error = refuse(&file(&format!(r#"{{"type": "Unigram", "unk_id": -1, "vocab": {vocab}}}"#), ""));
        assert!(error.reason().contains("32-bit unsigned integer or null"), "{error}");
        let error = refuse(&file(&format!(r#"{{"type": "Unigram", "vocab": {vocab}}}"#), ""));
        assert_eq!(error.code(), Code::Missing);
        assert_eq!(error.reason(), "model `Unigram` lacks `unk_id`");
        let error = refuse(&file(r#"{"type": "Unigram", "unk_id": 0}"#, ""));
        assert_eq!(error.reason(), "model `Unigram` lacks `vocab`");
        let error = refuse(&file(r#"{"type": "Unigram", "unk_id": 0, "vocab": []}"#, ""));
        assert_eq!(error.code(), Code::Missing);
        assert!(error.reason().contains("vocabulary is empty"), "{error}");
        let error = refuse(&file(&format!(r#"{{"type": "Unigram", "unk_id": 0, "vocab": {VOCAB}}}"#), ""));
        assert!(error.reason().contains("object of 3 token-id members"), "{error}");
        let error =
            refuse(&file(&format!(r#"{{"type": "Unigram", "unk_id": 0, "vocab": {vocab}, "fuse_unk": true}}"#), ""));
        assert_eq!(error.code(), Code::Unsupported);
        assert_eq!(error.reason(), "model `Unigram`: the option `fuse_unk` is not supported");
    }

    const BPE_VOCAB: &str = r#"{"a": 0, "b": 1, "ab": 2, "<unk>": 3, "Ġ": 4}"#;
    const BPE_OPTIONS: &str = r#""dropout": null, "unk_token": null, "continuing_subword_prefix": "", "end_of_word_suffix": "", "fuse_unk": false, "byte_fallback": false, "ignore_merges": false"#;

    #[test]
    fn the_bpe_model_is_read_in_both_merge_spellings() {
        let pairs = format!(r#"{{"type": "BPE", {BPE_OPTIONS}, "vocab": {BPE_VOCAB}, "merges": [["a", "b"]]}}"#);
        let read = TokenizerFile::parse(file(&pairs, "").as_bytes()).expect("parsed");
        let Model::Bpe(model) = &read.model else { panic!("a BPE model") };
        assert_eq!(model.vocab_size(), 5);
        assert_eq!(model.merges_len(), 1);
        assert_eq!(model.options().unk_token, None);
        assert_eq!(model.options().continuing_subword_prefix, None);
        assert!(!model.options().ignore_merges);
        let mut ids = Vec::new();
        model.tokenize("ab", &mut ids);
        assert_eq!(ids, [2]);
        // The older spelling, as qwen3.5-9b's file carries it, and the members before the vocabulary.
        let lines = format!(r#"{{"merges": ["a b"], "vocab": {BPE_VOCAB}, {BPE_OPTIONS}, "type": "BPE"}}"#);
        let read = TokenizerFile::parse(file(&lines, "").as_bytes()).expect("parsed");
        let Model::Bpe(model) = &read.model else { panic!("a BPE model") };
        assert_eq!(model.merges_len(), 1);
        // The options as the reference reads them when they are absent, and set.
        let set = format!(
            r#"{{"type": "BPE", "dropout": 0.0, "unk_token": "<unk>", "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": true, "byte_fallback": true, "ignore_merges": true, "vocab": {BPE_VOCAB}, "merges": []}}"#
        );
        let read = TokenizerFile::parse(file(&set, "").as_bytes()).expect("parsed");
        let Model::Bpe(model) = &read.model else { panic!("a BPE model") };
        assert_eq!(model.options().unk_token.as_deref(), Some("<unk>"));
        assert!(model.options().fuse_unk);
        assert!(model.options().byte_fallback);
        assert!(model.options().ignore_merges);
        let absent = format!(r#"{{"type": "BPE", "vocab": {BPE_VOCAB}, "merges": []}}"#);
        let read = TokenizerFile::parse(file(&absent, "").as_bytes()).expect("parsed");
        let Model::Bpe(model) = &read.model else { panic!("a BPE model") };
        assert_eq!(model.options(), &BpeOptions::default());

        let error =
            refuse(&file(&format!(r#"{{"type": "BPE", "dropout": 0.1, "vocab": {BPE_VOCAB}, "merges": []}}"#), ""));
        assert_eq!(error.code(), Code::Unsupported);
        assert!(error.reason().contains("`dropout` 0.1"), "{error}");
        let error =
            refuse(&file(&format!(r#"{{"type": "BPE", "dropout": "x", "vocab": {BPE_VOCAB}, "merges": []}}"#), ""));
        assert!(error.reason().contains("`dropout` must be a number or null"), "{error}");
        let error = refuse(&file(&format!(r#"{{"type": "BPE", "vocab": {BPE_VOCAB}}}"#), ""));
        assert_eq!(error.code(), Code::Missing);
        assert_eq!(error.reason(), "model `BPE` lacks `merges`");
        let error = refuse(&file(r#"{"type": "BPE", "merges": []}"#, ""));
        assert_eq!(error.reason(), "model `BPE` lacks `vocab`");
        let error = refuse(&file(r#"{"type": "BPE", "vocab": [["a", 0.0]], "merges": []}"#, ""));
        assert!(error.reason().contains("array of 1 token-score pairs"), "{error}");
        let error = refuse(&file(&format!(r#"{{"type": "BPE", "vocab": {BPE_VOCAB}, "merges": ["a b c"]}}"#), ""));
        assert_eq!(error.code(), Code::Format);
        assert!(error.reason().contains("merge 0 is \"a b c\""), "{error}");
        let error = refuse(&file(&format!(r#"{{"type": "BPE", "vocab": {BPE_VOCAB}, "merges": [["a"]]}}"#), ""));
        assert_eq!(error.reason(), "merge 0 is not a pair of strings");
        let error =
            refuse(&file(&format!(r#"{{"type": "BPE", "vocab": {BPE_VOCAB}, "merges": [["a", "b", "c"]]}}"#), ""));
        assert_eq!(error.reason(), "merge 0 is not a pair of strings");
        let error =
            refuse(&file(&format!(r#"{{"type": "BPE", "vocab": {BPE_VOCAB}, "merges": [["a", "b"], 1]}}"#), ""));
        assert_eq!(error.reason(), "merge 1 must be a string or a pair of strings");
        let error = refuse(&file(&format!(r#"{{"type": "BPE", "vocab": {BPE_VOCAB}, "merges": [["a", "x"]]}}"#), ""));
        assert!(error.reason().starts_with("model `BPE`: merge 0: the vocabulary lacks `x`"), "{error}");
        let error = refuse(&file(
            &format!(r#"{{"type": "BPE", "unk_token": "<nope>", "vocab": {BPE_VOCAB}, "merges": []}}"#),
            "",
        ));
        assert_eq!(error.code(), Code::Missing);
        assert!(error.reason().contains("<nope>"), "{error}");
        let error = refuse(&file(
            &format!(r#"{{"type": "BPE", "vocab": {BPE_VOCAB}, "merges": [], "cache_capacity": 10}}"#),
            "",
        ));
        assert_eq!(error.code(), Code::Unsupported);
        assert_eq!(error.reason(), "model `BPE`: the option `cache_capacity` is not supported");
    }

    #[test]
    fn the_split_and_byte_level_stages_are_read() {
        let model = format!(r#"{{"type": "BPE", {BPE_OPTIONS}, "vocab": {BPE_VOCAB}, "merges": []}}"#);
        let pattern = super::super::split_patterns::QWEN2_PATTERN.replace('\\', "\\\\");
        let plain = ByteLevel { add_prefix_space: false, trim_offsets: false, use_regex: false };
        // The shape of the Qwen files: all three roles of `ByteLevel`, the scanner, the sequence of post-processors.
        let stages = format!(
            r#""pre_tokenizer": {{"type": "Sequence", "pretokenizers": [{{"type": "Split", "pattern": {{"Regex": "{pattern}"}}, "behavior": "Isolated", "invert": false}}, {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}}]}}, "post_processor": {{"type": "Sequence", "processors": [{{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}}, {{"type": "TemplateProcessing", "single": [{{"Sequence": {{"id": "A", "type_id": 0}}}}], "pair": [{{"Sequence": {{"id": "A", "type_id": 0}}}}, {{"Sequence": {{"id": "B", "type_id": 0}}}}]}}]}}, "decoder": {{"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true}},"#
        );
        let read = TokenizerFile::parse(file(&model, &stages).as_bytes()).expect("parsed");
        let split = Split { scanner: Scanner::Qwen2, behavior: SplitBehavior::Isolated };
        assert_eq!(
            read.pre_tokenizer,
            Some(PreTokenizer::Sequence(vec![PreTokenizer::Split(split), PreTokenizer::ByteLevel(plain)]))
        );
        let Some(PostProcessor::Sequence(processors)) = &read.post_processor else { panic!("a sequence") };
        assert_eq!(processors[0], PostProcessor::ByteLevel(plain));
        assert!(matches!(processors[1], PostProcessor::Template(_)));
        assert_eq!(read.post_processor.as_ref().expect("a stage").added_tokens(true), 0);
        let decoder = ByteLevel { add_prefix_space: true, trim_offsets: true, use_regex: true };
        assert_eq!(read.decoder, Some(Decoder::ByteLevel(decoder)));
        // `use_regex` absent is true, and `Removed` is read.
        let read = TokenizerFile::parse(
            file(&model, &format!(r#""pre_tokenizer": {{"type": "Split", "pattern": {{"Regex": "{pattern}"}}, "behavior": "Removed", "invert": false}}, "post_processor": {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true}},"#)).as_bytes(),
        )
        .expect("parsed");
        assert_eq!(
            read.pre_tokenizer,
            Some(PreTokenizer::Split(Split { scanner: Scanner::Qwen2, behavior: SplitBehavior::Removed }))
        );
        assert_eq!(
            read.post_processor,
            Some(PostProcessor::ByteLevel(ByteLevel { add_prefix_space: false, trim_offsets: true, use_regex: true }))
        );
    }

    #[test]
    fn the_split_and_byte_level_stages_refuse_by_name() {
        let model = format!(r#"{{"type": "BPE", {BPE_OPTIONS}, "vocab": {BPE_VOCAB}, "merges": []}}"#);
        let pattern = super::super::split_patterns::QWEN2_PATTERN.replace('\\', "\\\\");
        let error = refuse(&file(
            &model,
            r#""pre_tokenizer": {"type": "Split", "pattern": {"Regex": "\\s+"}, "behavior": "Isolated", "invert": false},"#,
        ));
        assert_eq!(error.code(), Code::Unsupported);
        assert_eq!(error.reason(), "pre-tokenizer `Split`: no scanner reproduces the pattern \"\\\\s+\"");
        let error = refuse(&file(
            &model,
            r#""pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "Isolated", "invert": false},"#,
        ));
        assert_eq!(error.code(), Code::Unsupported);
        assert!(error.reason().contains("string pattern \" \""), "{error}");
        let error = refuse(&file(
            &model,
            &format!(
                r#""pre_tokenizer": {{"type": "Split", "pattern": {{"Regex": "{pattern}"}}, "behavior": "MergedWithNext", "invert": false}},"#
            ),
        ));
        assert_eq!(error.code(), Code::Unsupported);
        assert_eq!(error.reason(), "pre-tokenizer `Split`: the behavior `MergedWithNext` is not supported");
        let error = refuse(&file(
            &model,
            &format!(
                r#""pre_tokenizer": {{"type": "Split", "pattern": {{"Regex": "{pattern}"}}, "behavior": "Sideways", "invert": false}},"#
            ),
        ));
        assert_eq!(error.code(), Code::Format);
        assert!(error.reason().contains("unknown behavior `Sideways`"), "{error}");
        let error = refuse(&file(
            &model,
            &format!(
                r#""pre_tokenizer": {{"type": "Split", "pattern": {{"Regex": "{pattern}"}}, "behavior": "Isolated", "invert": true}},"#
            ),
        ));
        assert_eq!(error.reason(), "pre-tokenizer `Split`: `invert` is not supported");
        let error = refuse(&file(
            &model,
            &format!(
                r#""pre_tokenizer": {{"type": "Split", "pattern": {{"Regex": "{pattern}"}}, "behavior": "Isolated"}},"#
            ),
        ));
        assert_eq!(error.reason(), "pre-tokenizer `Split` lacks `invert`");
        let error = refuse(&file(
            &model,
            r#""pre_tokenizer": {"type": "Split", "pattern": "x", "behavior": "Isolated", "invert": false},"#,
        ));
        assert!(error.reason().contains("object with one member"), "{error}");
        let error = refuse(&file(
            &model,
            r#""pre_tokenizer": {"type": "Split", "pattern": {"Glob": "x"}, "behavior": "Isolated", "invert": false},"#,
        ));
        assert!(error.reason().contains("found `Glob`"), "{error}");
        let error = refuse(&file(
            &model,
            r#""pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true},"#,
        ));
        assert_eq!(error.code(), Code::Unsupported);
        assert!(error.reason().contains("`use_regex` is true"), "{error}");
        let error = refuse(&file(
            &model,
            r#""pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false},"#,
        ));
        assert!(error.reason().contains("`use_regex` is true"), "{error}");
        let error = refuse(&file(&model, r#""pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false},"#));
        assert_eq!(error.reason(), "pre-tokenizer `ByteLevel` lacks `trim_offsets`");
        let error = refuse(&file(
            &model,
            r#""decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false, "extra": 1},"#,
        ));
        assert_eq!(error.reason(), "decoder `ByteLevel`: the option `extra` is not supported");
        let template = r#"{"type": "TemplateProcessing", "single": [{"Sequence": {"id": "A", "type_id": 0}}], "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 0}}]}"#;
        let error = refuse(&file(
            &model,
            &format!(r#""post_processor": {{"type": "Sequence", "processors": [{template}, {template}]}},"#),
        ));
        assert_eq!(error.code(), Code::Unsupported);
        assert_eq!(error.reason(), "post-processor `Sequence`: 2 templates, and the runtime applies one");
        let error = refuse(&file(&model, r#""post_processor": {"type": "Sequence", "processors": [null]},"#));
        assert_eq!(error.reason(), "post-processor `Sequence`: element 0 is null");
        let error = refuse(&file(&model, r#""post_processor": {"type": "Sequence", "processors": {}},"#));
        assert!(error.reason().contains("must be an array"), "{error}");
        let error = refuse(&file(&model, r#""post_processor": {"type": "Sequence"},"#));
        assert_eq!(error.reason(), "post-processor `Sequence` lacks `processors`");
    }

    #[test]
    fn the_metaspace_whitespace_split_and_sequence_pre_tokenisers_are_read() {
        let model = format!(r#"{{"type": "WordPiece", {WORDPIECE}, "vocab": {VOCAB}}}"#);
        let pre_tokenizer = |read: &TokenizerFile| read.pre_tokenizer.clone().expect("a pre-tokeniser");
        let always_split =
            PreTokenizer::Metaspace(Metaspace {
                replacement: '▁', prepend_scheme: PrependScheme::Always, split: true
            });
        // The current spelling.
        let read = TokenizerFile::parse(
            file(&model, r#""pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},"#).as_bytes(),
        )
        .expect("parsed");
        assert_eq!(pre_tokenizer(&read), always_split);
        let read = TokenizerFile::parse(
            file(&model, r#""pre_tokenizer": {"type": "Metaspace", "replacement": "_", "prepend_scheme": "first", "split": false},"#).as_bytes(),
        )
        .expect("parsed");
        assert_eq!(
            pre_tokenizer(&read),
            PreTokenizer::Metaspace(Metaspace { replacement: '_', prepend_scheme: PrependScheme::First, split: false })
        );
        // `add_prefix_space: false` with the scheme `never` beside it.
        let read = TokenizerFile::parse(
            file(&model, r#""pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "add_prefix_space": false, "prepend_scheme": "never"},"#).as_bytes(),
        )
        .expect("parsed");
        assert_eq!(
            pre_tokenizer(&read),
            PreTokenizer::Metaspace(Metaspace {
                replacement: '▁', prepend_scheme: PrependScheme::Never, split: true
            })
        );
        // The older spelling, as sat-3l-sm's file and the decoder beside it carry it.
        let read = TokenizerFile::parse(
            file(&model, r#""pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "str_rep": "▁", "add_prefix_space": true}, "decoder": {"type": "Metaspace", "replacement": "▁", "str_rep": "▁", "add_prefix_space": true},"#).as_bytes(),
        )
        .expect("parsed");
        assert_eq!(pre_tokenizer(&read), always_split);
        let PreTokenizer::Metaspace(metaspace) = always_split.clone() else { unreachable!() };
        assert_eq!(read.decoder, Some(Decoder::Metaspace(metaspace)));
        // `add_prefix_space: true` beside an explicit scheme, and alone.
        let read = TokenizerFile::parse(
            file(&model, r#""pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "add_prefix_space": true, "prepend_scheme": "always"},"#).as_bytes(),
        )
        .expect("parsed");
        assert_eq!(pre_tokenizer(&read), always_split);
        let read = TokenizerFile::parse(
            file(&model, r#""pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "add_prefix_space": true},"#)
                .as_bytes(),
        )
        .expect("parsed");
        assert_eq!(pre_tokenizer(&read), always_split);
        // The sequence of the XLM-R files.
        let read = TokenizerFile::parse(
            file(&model, r#""pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "WhitespaceSplit"}, {"type": "Metaspace", "replacement": "▁", "add_prefix_space": true}]},"#).as_bytes(),
        )
        .expect("parsed");
        assert_eq!(pre_tokenizer(&read), PreTokenizer::Sequence(vec![PreTokenizer::WhitespaceSplit, always_split]));

        // What the reference refuses, and what the runtime does not read.
        let error = refuse(&file(
            &model,
            r#""pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "add_prefix_space": false, "prepend_scheme": "always"},"#,
        ));
        assert_eq!(error.code(), Code::Format);
        assert_eq!(
            error.reason(),
            "pre-tokenizer `Metaspace`: `add_prefix_space` does not match declared `prepend_scheme`"
        );
        let error = refuse(&file(
            &model,
            r#""pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "add_prefix_space": false},"#,
        ));
        assert_eq!(error.code(), Code::Format);
        let error = refuse(&file(&model, r#""pre_tokenizer": {"type": "Metaspace", "replacement": "▁▁"},"#));
        assert!(error.reason().contains("must be one character"), "{error}");
        let error = refuse(&file(&model, r#""pre_tokenizer": {"type": "Metaspace"},"#));
        assert_eq!(error.reason(), "pre-tokenizer `Metaspace` lacks `replacement`");
        let error = refuse(&file(
            &model,
            r#""pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "sometimes"},"#,
        ));
        assert!(error.reason().contains("found `sometimes`"), "{error}");
        let error =
            refuse(&file(&model, r#""pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "str_rep": 1},"#));
        assert!(error.reason().contains("`str_rep` must be a string"), "{error}");
        let error =
            refuse(&file(&model, r#""pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "legacy": true},"#));
        assert_eq!(error.code(), Code::Unsupported);
        assert_eq!(error.reason(), "pre-tokenizer `Metaspace`: the option `legacy` is not supported");
        let error = refuse(&file(&model, r#""pre_tokenizer": {"type": "WhitespaceSplit", "extra": 1},"#));
        assert_eq!(error.reason(), "pre-tokenizer `WhitespaceSplit`: the option `extra` is not supported");
        let error = refuse(&file(&model, r#""pre_tokenizer": {"type": "Sequence", "pretokenizers": [null]},"#));
        assert_eq!(error.reason(), "pre-tokenizer `Sequence`: element 0 is null");
        let error = refuse(&file(
            &model,
            r#""pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "Punctuation"}]},"#,
        ));
        assert_eq!(error.reason(), "pre-tokenizer type `Punctuation` is not supported");
        let error = refuse(&file(&model, r#""pre_tokenizer": {"type": "Sequence", "pretokenizers": {}},"#));
        assert!(error.reason().contains("must be an array"), "{error}");
        let error = refuse(&file(&model, r#""pre_tokenizer": {"type": "Sequence"},"#));
        assert_eq!(error.reason(), "pre-tokenizer `Sequence` lacks `pretokenizers`");
    }

    #[test]
    fn an_unknown_model_type_and_a_wrong_vocabulary_shape_are_refused() {
        let error = refuse(&file(r#"{"type": "WordLevel", "vocab": {}, "unk_token": "[UNK]"}"#, ""));
        assert_eq!(error.code(), Code::Unsupported);
        assert!(error.reason().contains("model type `WordLevel`"), "{error}");
        let error = refuse(&file(&format!(r#"{{"type": "WordPiece", {WORDPIECE}, "vocab": [["a", 0.0]]}}"#), ""));
        assert!(error.reason().contains("array of 1 token-score pairs"), "{error}");
        let error = refuse(&file(&format!(r#"{{"type": "WordPiece", {WORDPIECE}}}"#), ""));
        assert_eq!(error.code(), Code::Missing);
        let error =
            refuse(&file(&format!(r#"{{"type": "WordPiece", {WORDPIECE}, "vocab": {VOCAB}, "merges": []}}"#), ""));
        assert_eq!(error.code(), Code::Unsupported);
        assert!(error.reason().contains("option `merges`"), "{error}");
        let error = refuse(&file(&format!(r#"{{"type": "WordPiece", {WORDPIECE}, "vocab": {{"a": 0, "a": 1}}}}"#), ""));
        assert!(error.reason().contains("appears twice"), "{error}");
        let error = refuse(&file(&format!(r#"{{"type": "WordPiece", {WORDPIECE}, "vocab": {{"a": -1}}}}"#), ""));
        assert!(error.reason().contains("not a 32-bit unsigned integer"), "{error}");
        let error = refuse(&file(&format!(r#"{{"type": "WordPiece", {WORDPIECE}, "vocab": {{"a": 0}}}}"#), ""));
        assert_eq!(error.code(), Code::Missing);
        assert!(error.reason().contains("[UNK]"), "{error}");
    }

    #[test]
    fn unknown_stages_options_and_members_are_refused_by_name() {
        let model = format!(r#"{{"type": "WordPiece", {WORDPIECE}, "vocab": {VOCAB}}}"#);
        let error = refuse(&file(&model, r#""normalizer": {"type": "NFKC"},"#));
        assert_eq!(error.code(), Code::Unsupported);
        assert_eq!(error.reason(), "normalizer type `NFKC` is not supported");
        let error = refuse(&file(&model, r#""normalizer": {"type": "NFC", "extra": 1},"#));
        assert_eq!(error.code(), Code::Unsupported);
        assert_eq!(error.reason(), "normalizer `NFC`: the option `extra` is not supported");
        let error = refuse(&file(&model, r#""pre_tokenizer": {"type": "Punctuation"},"#));
        assert_eq!(error.reason(), "pre-tokenizer type `Punctuation` is not supported");
        let error = refuse(&file(&model, r#""post_processor": {"type": "RobertaProcessing"},"#));
        assert_eq!(error.reason(), "post-processor type `RobertaProcessing` is not supported");
        let error = refuse(&file(&model, r#""decoder": {"type": "Fuse"},"#));
        assert_eq!(error.reason(), "decoder type `Fuse` is not supported");
        let error = refuse(&file(
            &model,
            r#""normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": null, "lowercase": true, "extra": 1},"#,
        ));
        assert_eq!(error.code(), Code::Unsupported);
        assert_eq!(error.reason(), "normalizer `BertNormalizer`: the option `extra` is not supported");
        let error = refuse(&file(&model, r#""normalizer": {"type": "BertNormalizer", "clean_text": true},"#));
        assert_eq!(error.code(), Code::Missing);
        assert_eq!(error.reason(), "normalizer `BertNormalizer` lacks `handle_chinese_chars`");
        let error = refuse(&file(&model, r#""normalizer": {"clean_text": true},"#));
        assert_eq!(error.reason(), "the normalizer lacks `type`");
        let error = refuse(&file(&model, r#""normalizer": [],"#));
        assert_eq!(error.reason(), "the normalizer must be an object, found an array");
        let error = refuse(&file(&model, r#""something": 1,"#));
        assert_eq!(error.code(), Code::Format);
        assert_eq!(error.reason(), "unknown member `something` of the tokenizer file");
        let error = refuse(&file(&model, r#""decoder": null, "decoder": null,"#));
        assert_eq!(error.reason(), "duplicate member `decoder`");
        let error = refuse(&format!(r#"{{"version": "2.0", "model": {model}}}"#));
        assert_eq!(error.code(), Code::Unsupported);
        let error = refuse(&format!(r#"{{"model": {model}}}"#));
        assert_eq!(error.reason(), "the tokenizer file lacks `version`");
        let error = refuse(r#"{"version": "1.0"}"#);
        assert_eq!(error.reason(), "the tokenizer file lacks `model`");
    }

    /// Standard base64 of `bytes`, for a charsmap written into a test file.
    fn base64(bytes: &[u8]) -> String {
        const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let mut bits = 0u32;
            for (index, &byte) in chunk.iter().enumerate() {
                bits |= u32::from(byte) << (16 - 8 * index);
            }
            for index in 0..4 {
                if index <= chunk.len() {
                    out.push(char::from(ALPHABET[((bits >> (18 - 6 * index)) & 63) as usize]));
                } else {
                    out.push('=');
                }
            }
        }
        out
    }

    /// A charsmap whose trie has a root and no key: a root unit with the
    /// offset 0, so its children would stand at the byte's position, and 255
    /// empty units behind it for them to be looked up in.
    fn empty_charsmap() -> String {
        let mut blob = Vec::new();
        blob.extend_from_slice(&(256u32 * 4).to_le_bytes());
        blob.extend_from_slice(&[0u8; 256 * 4]);
        base64(&blob)
    }

    #[test]
    fn the_precompiled_replace_and_sequence_normalisers_are_read() {
        let model = format!(r#"{{"type": "WordPiece", {WORDPIECE}, "vocab": {VOCAB}}}"#);
        let charsmap = empty_charsmap();
        let alone = format!(r#""normalizer": {{"type": "Precompiled", "precompiled_charsmap": "{charsmap}"}},"#);
        let read = TokenizerFile::parse(file(&model, &alone).as_bytes()).expect("parsed");
        let Some(Normalizer::Precompiled(precompiled)) = &read.normalizer else { panic!("a charsmap") };
        assert_eq!(precompiled.normalize("a  b"), "a  b");
        let sequence = format!(
            r#""normalizer": {{"type": "Sequence", "normalizers": [{{"type": "Precompiled", "precompiled_charsmap": "{charsmap}"}}, {{"type": "Replace", "pattern": {{"Regex": " {{2,}}"}}, "content": " "}}]}},"#
        );
        let read = TokenizerFile::parse(file(&model, &sequence).as_bytes()).expect("parsed");
        let Some(Normalizer::Sequence(stages)) = &read.normalizer else { panic!("a sequence") };
        assert_eq!(stages.len(), 2);
        assert!(matches!(stages[0], Normalizer::Precompiled(_)));
        assert_eq!(stages[1], Normalizer::Replace(Replace::SpaceRuns));
        assert_eq!(read.normalizer.as_ref().expect("a normaliser").normalize("a  b"), "a b");

        let error = refuse(&file(&model, r#""normalizer": {"type": "Precompiled", "precompiled_charsmap": "AAAA"},"#));
        assert_eq!(error.code(), Code::Format);
        assert!(error.reason().starts_with("normalizer `Precompiled`: the charsmap"), "{error}");
        let error = refuse(&file(&model, r#""normalizer": {"type": "Precompiled"},"#));
        assert_eq!(error.reason(), "normalizer `Precompiled` lacks `precompiled_charsmap`");
        let error = refuse(&file(
            &model,
            r#""normalizer": {"type": "Replace", "pattern": {"String": "''"}, "content": "\""},"#,
        ));
        assert_eq!(error.code(), Code::Unsupported);
        assert!(error.reason().contains("string pattern \"''\""), "{error}");
        let error = refuse(&file(&model, r#""normalizer": {"type": "Replace", "pattern": " {2,}", "content": " "},"#));
        assert!(error.reason().contains("object with one member"), "{error}");
        let error =
            refuse(&file(&model, r#""normalizer": {"type": "Replace", "pattern": {"Glob": "*"}, "content": " "},"#));
        assert!(error.reason().contains("found `Glob`"), "{error}");
        let error = refuse(&file(&model, r#""normalizer": {"type": "Sequence", "normalizers": [null]},"#));
        assert_eq!(error.reason(), "normalizer `Sequence`: element 0 is null");
        let error = refuse(&file(&model, r#""normalizer": {"type": "Sequence", "normalizers": [{"type": "NFKC"}]},"#));
        assert_eq!(error.reason(), "normalizer type `NFKC` is not supported");
        let error = refuse(&file(&model, r#""normalizer": {"type": "Sequence", "normalizers": {}},"#));
        assert!(error.reason().contains("must be an array"), "{error}");
    }

    #[test]
    fn the_nfc_normaliser_is_read_alone_and_in_a_sequence() {
        // The shape of the Qwen files: `NFC` with no option, before a
        // pre-tokeniser and a model the runtime does not read yet.
        let text = r#"{"version": "1.0", "normalizer": {"type": "NFC"}, "pre_tokenizer": {"type": "ByteLevel"}, "model": {"type": "BPE"}}"#;
        let normalizer = TokenizerFile::parse_normalizer_stage(text.as_bytes()).expect("the stage");
        assert_eq!(normalizer, Some(Normalizer::Nfc));
        assert_eq!(normalizer.expect("the stage").normalize("cafe\u{0301}"), "caf\u{E9}");
        let text = r#"{"normalizer": {"type": "Sequence", "normalizers": [{"type": "NFC"}, {"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "}]}}"#;
        let normalizer = TokenizerFile::parse_normalizer_stage(text.as_bytes()).expect("the stage");
        assert_eq!(
            normalizer,
            Some(Normalizer::Sequence(vec![Normalizer::Nfc, Normalizer::Replace(Replace::SpaceRuns)]))
        );
    }

    #[test]
    fn the_normaliser_stage_is_read_alone() {
        // A file with a pre-tokeniser the runtime does not read: the whole
        // file is refused, its normaliser alone is read.
        let charsmap = empty_charsmap();
        let text = format!(
            r#"{{"version": "1.0", "normalizer": {{"type": "Precompiled", "precompiled_charsmap": "{charsmap}"}}, "pre_tokenizer": {{"type": "Punctuation"}}, "model": {{"type": "Unigram", "unk_id": 0, "vocab": [["<unk>", 0.0]]}}}}"#
        );
        assert_eq!(refuse(&text).code(), Code::Unsupported);
        let normalizer = TokenizerFile::parse_normalizer_stage(text.as_bytes()).expect("the stage");
        assert!(matches!(normalizer, Some(Normalizer::Precompiled(_))));
        let none = TokenizerFile::parse_normalizer_stage(br#"{"version": "1.0", "normalizer": null, "model": {}}"#);
        assert_eq!(none.expect("read"), None);
        let absent = TokenizerFile::parse_normalizer_stage(br#"{"version": "1.0", "model": {}}"#);
        assert_eq!(absent.expect("read"), None);
        let error = TokenizerFile::parse_normalizer_stage(br#"{"normalizer": {"type": "NFKC"}}"#).unwrap_err();
        assert_eq!(error.reason(), "normalizer type `NFKC` is not supported");
        let error = TokenizerFile::read_normalizer_stage(Path::new("/nonexistent/tokenizer.json")).unwrap_err();
        assert_eq!(error.code(), Code::Io);
        assert_eq!(error.file(), Some(Path::new("/nonexistent/tokenizer.json")));
    }

    #[test]
    fn the_template_is_read_and_checked() {
        let model = format!(r#"{{"type": "WordPiece", {WORDPIECE}, "vocab": {VOCAB}}}"#);
        let template = r#""post_processor": {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}], "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}], "special_tokens": {"[CLS]": {"id": "[CLS]", "ids": [2], "tokens": ["[CLS]"]}}},"#;
        let read = TokenizerFile::parse(file(&model, template).as_bytes()).expect("parsed");
        let Some(PostProcessor::Template(template)) = read.post_processor else { panic!("a template") };
        assert_eq!(template.added_tokens(false), 1);
        assert_eq!(template.added_tokens(true), 0);
        // The defaults stand in for absent templates.
        let defaults = r#""post_processor": {"type": "TemplateProcessing"},"#;
        let read = TokenizerFile::parse(file(&model, defaults).as_bytes()).expect("parsed");
        assert!(matches!(read.post_processor, Some(PostProcessor::Template(_))));
        let missing = r#""post_processor": {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}]},"#;
        let error = refuse(&file(&model, missing));
        assert_eq!(error.code(), Code::Format);
        assert!(error.reason().contains("`[CLS]`, which the map lacks"), "{error}");
        let bad_piece =
            r#""post_processor": {"type": "TemplateProcessing", "single": [{"Sequence": {"id": "C", "type_id": 0}}]},"#;
        assert!(refuse(&file(&model, bad_piece)).reason().contains("`A` or `B`"));
        let bad_piece = r#""post_processor": {"type": "TemplateProcessing", "single": ["[CLS]:0"]},"#;
        assert!(refuse(&file(&model, bad_piece)).reason().contains("object with one member"));
    }

    #[test]
    fn truncation_padding_and_added_tokens_are_read() {
        let model = format!(r#"{{"type": "WordPiece", {WORDPIECE}, "vocab": {VOCAB}}}"#);
        let stages = r#""truncation": {"direction": "Left", "max_length": 512, "strategy": "OnlySecond", "stride": 2}, "padding": {"strategy": "BatchLongest", "direction": "Left", "pad_to_multiple_of": 8, "pad_id": 1, "pad_type_id": 0, "pad_token": "<pad>"}, "added_tokens": [{"id": 0, "content": "[UNK]", "single_word": false, "lstrip": true, "rstrip": false, "normalized": false, "special": true}],"#;
        let read = TokenizerFile::parse(file(&model, stages).as_bytes()).expect("parsed");
        assert_eq!(
            read.truncation,
            Some(Truncation {
                direction: Direction::Left,
                max_length: 512,
                strategy: TruncationStrategy::OnlySecond,
                stride: 2
            })
        );
        assert_eq!(
            read.padding,
            Some(Padding {
                strategy: PaddingStrategy::BatchLongest,
                direction: Direction::Left,
                pad_to_multiple_of: Some(8),
                pad_id: 1,
                pad_type_id: 0,
                pad_token: "<pad>".to_owned()
            })
        );
        assert_eq!(read.added_tokens.len(), 1);
        assert!(read.added_tokens[0].lstrip);
        assert!(read.added_tokens[0].special);
        let error = refuse(&file(&model, r#""truncation": {"max_length": 1, "strategy": "Sideways", "stride": 0},"#));
        assert!(error.reason().contains("Sideways"));
        let error = refuse(&file(
            &model,
            r#""padding": {"strategy": {"Fixed": -1}, "pad_id": 0, "pad_type_id": 0, "pad_token": "p"},"#,
        ));
        assert!(error.reason().contains("`Fixed`"));
        let error = refuse(&file(&model, r#""added_tokens": [{"id": 0, "content": "x"}],"#));
        assert_eq!(error.reason(), "added token 0 lacks `single_word`");
    }
}

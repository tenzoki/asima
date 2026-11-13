//! The character properties the tokenizers need, read from tables that
//! `tools/unicode-gen` generates out of the Unicode Character Database
//! (`make unicode-tables`, inputs under `data/ucd/<version>/`). No
//! operating-system text service is used: its data changes with the macOS
//! release, and token ids must not.
//!
//! **One Unicode version per reference component.** The reference tokenizer
//! is `tokenizers==0.23.3` (`bench/harness/requirements.lock`), built by
//! rustc 1.99.0; its BERT normaliser and pre-tokeniser and its precompiled
//! character map take their character properties from four sources that do
//! not share a version, so each table here carries the version of the
//! component it reproduces (plan line 275):
//!
//! | Table | Property | Reference component | Unicode |
//! |---|---|---|---|
//! | `tables_category.rs` | general category | crate `unicode_categories` 0.1.1, whose tables equal the rows of `UnicodeData.txt` 8.0.0 | 8.0.0 |
//! | `tables_white_space.rs` | `White_Space` | `char::is_whitespace` of the standard library of rustc 1.99.0 (`char::UNICODE_VERSION`) | 17.0.0 |
//! | `tables_decomposition.rs` | canonical decomposition, combining class | crate `unicode-normalization-alignments` 0.1.12 (`UNICODE_VERSION` in its `tables.rs`) | 9.0.0 |
//! | `tables_grapheme.rs` | `Grapheme_Cluster_Break`, `Extended_Pictographic`, `Indic_Conjunct_Break` | crate `unicode-segmentation` 1.13.3 (`UNICODE_VERSION` in its `tables.rs`), through which the precompiled character map segments | 17.0.0 |
//! | `tables_composition.rs` | primary composites, `NFC_Quick_Check` | the same crate as the decomposition, through which the `NFC` normaliser composes | 9.0.0 |
//! | `tables_category_regex.rs` | general category | the regex engine behind the `Split` pre-tokeniser, crate `onig` 6.5.3 over Oniguruma (`onig_sys` 69.9.3; `regex-syntax` 0.8.11 beside it carries the same version), from which the split pattern's `\p{L}` and `\p{N}` are read | 16.0.0 |
//!
//! `data/ucd/<version>/README.md` says how each version was established.
//! The two category tables serve different components and are read through
//! different functions: [`general_category`] is the 8.0.0 table of the
//! BERT normaliser and pre-tokeniser, [`regex_general_category`] the
//! 16.0.0 table of the split pattern ([`regex_is_letter`],
//! [`regex_is_number`]); the pattern's `\s` is the `White_Space` property
//! of [`is_whitespace`], which the reference's engine was probed to agree
//! with (`tokenizer/split_patterns.rs`).
//! The grapheme cluster rules over the fourth table are [`grapheme`]; the
//! NFC normaliser over the third and the fifth is [`nfc`].
//! The case mapping the normaliser's lowercase step takes is the standard
//! library's as well, 17.0.0 in the reference and in this project's own
//! toolchain (1.97.1); plan step 29 reads it from `char::to_lowercase`.
//!
//! **What the reference tests, exactly.** The normaliser's predicates
//! (`tokenizers/src/normalizers/bert.rs` and `pre_tokenizers/bert.rs` of
//! the pinned version) are reproduced here under the names
//! [`bert_is_whitespace`], [`bert_is_control`], [`bert_is_punctuation`] and
//! [`is_chinese_char`], with the crate's actual behaviour rather than its
//! comments: `is_other` in `unicode_categories` is Cc, Cf or Co and never
//! Cn, because `UnicodeData.txt` lists no unassigned code point and the
//! crate's tables are its rows (checked against the reference on
//! 2026-11-12: U+0378 survives `clean_text`, U+E001 does not). The
//! strip-accents step is NFD followed by the removal of every Mn character
//! of the 8.0.0 table, so a mark Unicode assigned after 8.0.0 survives it;
//! [`nfd`] and [`is_mark_nonspacing`] serve that step.
//!
//! The tables are run tables and one sorted map; each file's header states
//! the encoding and the lookup cost. The tests at the end check known code
//! points across scripts and, reading the UCD files the tables were
//! generated from, every assigned code point.

#[rustfmt::skip]
#[allow(clippy::unreadable_literal)]
mod tables_category;
#[rustfmt::skip]
#[allow(clippy::unreadable_literal)]
// Its `CATEGORIES` names the order the enum follows and is read by the test
// that checks the order; the lookups read the runs alone.
#[cfg_attr(not(test), allow(dead_code))]
mod tables_category_regex;
#[rustfmt::skip]
#[allow(clippy::unreadable_literal)]
mod tables_composition;
#[rustfmt::skip]
#[allow(clippy::unreadable_literal)]
mod tables_decomposition;
#[rustfmt::skip]
#[allow(clippy::unreadable_literal)]
mod tables_grapheme;
#[rustfmt::skip]
#[allow(clippy::unreadable_literal)]
mod tables_white_space;

pub mod grapheme;
pub mod nfc;

use std::ops::Deref;

/// The general category of a code point (UAX #44, table 12), in the order
/// the generated table indexes it: `Unassigned` is zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
#[allow(missing_docs)]
pub enum GeneralCategory {
    Unassigned,
    Control,
    Format,
    PrivateUse,
    Surrogate,
    LowercaseLetter,
    ModifierLetter,
    OtherLetter,
    TitlecaseLetter,
    UppercaseLetter,
    SpacingMark,
    EnclosingMark,
    NonspacingMark,
    DecimalNumber,
    LetterNumber,
    OtherNumber,
    ConnectorPunctuation,
    DashPunctuation,
    ClosePunctuation,
    FinalPunctuation,
    InitialPunctuation,
    OtherPunctuation,
    OpenPunctuation,
    CurrencySymbol,
    ModifierSymbol,
    MathSymbol,
    OtherSymbol,
    LineSeparator,
    ParagraphSeparator,
    SpaceSeparator,
}

impl GeneralCategory {
    /// Every category, at the index the table encodes it with.
    const ALL: [GeneralCategory; 30] = [
        Self::Unassigned,
        Self::Control,
        Self::Format,
        Self::PrivateUse,
        Self::Surrogate,
        Self::LowercaseLetter,
        Self::ModifierLetter,
        Self::OtherLetter,
        Self::TitlecaseLetter,
        Self::UppercaseLetter,
        Self::SpacingMark,
        Self::EnclosingMark,
        Self::NonspacingMark,
        Self::DecimalNumber,
        Self::LetterNumber,
        Self::OtherNumber,
        Self::ConnectorPunctuation,
        Self::DashPunctuation,
        Self::ClosePunctuation,
        Self::FinalPunctuation,
        Self::InitialPunctuation,
        Self::OtherPunctuation,
        Self::OpenPunctuation,
        Self::CurrencySymbol,
        Self::ModifierSymbol,
        Self::MathSymbol,
        Self::OtherSymbol,
        Self::LineSeparator,
        Self::ParagraphSeparator,
        Self::SpaceSeparator,
    ];

    /// The two-letter abbreviation of UAX #44.
    #[must_use]
    pub fn abbreviation(self) -> &'static str {
        tables_category::CATEGORIES[self as usize]
    }

    /// The category at a table index.
    fn from_index(index: u8) -> Self {
        Self::ALL[usize::from(index)]
    }

    /// Any of the five letter categories, `L*`.
    #[must_use]
    pub fn is_letter(self) -> bool {
        matches!(
            self,
            Self::LowercaseLetter
                | Self::ModifierLetter
                | Self::OtherLetter
                | Self::TitlecaseLetter
                | Self::UppercaseLetter
        )
    }

    /// Any of the three number categories, `N*`.
    #[must_use]
    pub fn is_number(self) -> bool {
        matches!(self, Self::DecimalNumber | Self::LetterNumber | Self::OtherNumber)
    }

    /// Any of the seven punctuation categories, `P*`.
    #[must_use]
    pub fn is_punctuation(self) -> bool {
        matches!(
            self,
            Self::ConnectorPunctuation
                | Self::DashPunctuation
                | Self::ClosePunctuation
                | Self::FinalPunctuation
                | Self::InitialPunctuation
                | Self::OtherPunctuation
                | Self::OpenPunctuation
        )
    }
}

/// The value of the run that holds `code` in a run table: the last start
/// not above `code`.
fn run_value(starts: &[u32], values: &[u8], code: u32) -> u8 {
    let index = starts.partition_point(|&start| start <= code);
    values[index - 1]
}

/// The general category of `c` in Unicode 8.0.0.
#[must_use]
pub fn general_category(c: char) -> GeneralCategory {
    let code = u32::from(c);
    let index = match usize::try_from(code) {
        Ok(small) if small < tables_category::LATIN1.len() => tables_category::LATIN1[small],
        _ => run_value(&tables_category::CATEGORY_STARTS, &tables_category::CATEGORY_VALUES, code),
    };
    GeneralCategory::from_index(index)
}

/// The general category of `c` in Unicode 16.0.0, the version of the
/// regex engine the reference applies a `Split` pre-tokeniser's pattern
/// with.
#[must_use]
pub fn regex_general_category(c: char) -> GeneralCategory {
    let code = u32::from(c);
    let index = match usize::try_from(code) {
        Ok(small) if small < tables_category_regex::LATIN1.len() => tables_category_regex::LATIN1[small],
        _ => run_value(&tables_category_regex::CATEGORY_STARTS, &tables_category_regex::CATEGORY_VALUES, code),
    };
    GeneralCategory::from_index(index)
}

/// The split pattern's `\p{L}`: any letter category of Unicode 16.0.0.
#[must_use]
pub fn regex_is_letter(c: char) -> bool {
    regex_general_category(c).is_letter()
}

/// The split pattern's `\p{N}`: any number category of Unicode 16.0.0.
#[must_use]
pub fn regex_is_number(c: char) -> bool {
    regex_general_category(c).is_number()
}

/// The `White_Space` property of Unicode 17.0.0, what the standard
/// library's `char::is_whitespace` answers in the reference.
#[must_use]
pub fn is_whitespace(c: char) -> bool {
    run_value(&tables_white_space::WHITE_SPACE_STARTS, &tables_white_space::WHITE_SPACE_VALUES, u32::from(c)) != 0
}

/// Any punctuation category, `P*`, of Unicode 8.0.0.
#[must_use]
pub fn is_punctuation(c: char) -> bool {
    general_category(c).is_punctuation()
}

/// The category Mn of Unicode 8.0.0, what the reference's strip-accents
/// step removes after NFD.
#[must_use]
pub fn is_mark_nonspacing(c: char) -> bool {
    general_category(c) == GeneralCategory::NonspacingMark
}

/// Cc, Cf or Co of Unicode 8.0.0: the reference's `is_other`, which leaves
/// out Cn (the module header says why) and cannot see Cs.
#[must_use]
pub fn is_other(c: char) -> bool {
    matches!(general_category(c), GeneralCategory::Control | GeneralCategory::Format | GeneralCategory::PrivateUse)
}

/// The canonical combining class of `c` in Unicode 9.0.0; 0 for a starter.
#[must_use]
pub fn combining_class(c: char) -> u8 {
    run_value(
        &tables_decomposition::COMBINING_CLASS_STARTS,
        &tables_decomposition::COMBINING_CLASS_VALUES,
        u32::from(c),
    )
}

/// The longest full canonical decomposition: the table's longest, or the
/// three jamo of a Hangul syllable.
const MAX_DECOMPOSITION_LEN: usize =
    if tables_decomposition::MAX_DECOMPOSITION_LEN > 3 { tables_decomposition::MAX_DECOMPOSITION_LEN } else { 3 };

/// The full canonical decomposition of one character, dereferencing to the
/// code points in the order of the mappings, not yet in canonical order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Decomposition {
    chars: [char; MAX_DECOMPOSITION_LEN],
    len: u8,
}

impl Deref for Decomposition {
    type Target = [char];

    fn deref(&self) -> &[char] {
        &self.chars[..usize::from(self.len)]
    }
}

const HANGUL_S_BASE: u32 = 0xAC00;
const HANGUL_L_BASE: u32 = 0x1100;
const HANGUL_V_BASE: u32 = 0x1161;
const HANGUL_T_BASE: u32 = 0x11A7;
const HANGUL_T_COUNT: u32 = 28;
const HANGUL_N_COUNT: u32 = 21 * HANGUL_T_COUNT;
const HANGUL_S_COUNT: u32 = 19 * HANGUL_N_COUNT;

/// The full canonical decomposition of `c` in Unicode 9.0.0, `None` for a
/// character that has none (a compatibility mapping is none). A Hangul
/// syllable decomposes arithmetically into its two or three jamo (The
/// Unicode Standard, chapter 3.12).
#[must_use]
#[expect(
    clippy::missing_panics_doc,
    reason = "the jamo ranges are assigned characters, so the conversions cannot fail"
)]
pub fn canonical_decomposition(c: char) -> Option<Decomposition> {
    let code = u32::from(c);
    let mut chars = ['\0'; MAX_DECOMPOSITION_LEN];
    if (HANGUL_S_BASE..HANGUL_S_BASE + HANGUL_S_COUNT).contains(&code) {
        let index = code - HANGUL_S_BASE;
        let leading = HANGUL_L_BASE + index / HANGUL_N_COUNT;
        let vowel = HANGUL_V_BASE + (index % HANGUL_N_COUNT) / HANGUL_T_COUNT;
        let trailing = index % HANGUL_T_COUNT;
        // The jamo ranges are assigned characters, so the conversions hold.
        chars[0] = char::from_u32(leading).expect("a leading jamo");
        chars[1] = char::from_u32(vowel).expect("a vowel jamo");
        let len = if trailing == 0 {
            2
        } else {
            chars[2] = char::from_u32(HANGUL_T_BASE + trailing).expect("a trailing jamo");
            3
        };
        return Some(Decomposition { chars, len });
    }
    let index = tables_decomposition::DECOMPOSITION_CODES.binary_search(&code).ok()?;
    let start = usize::from(tables_decomposition::DECOMPOSITION_OFFSETS[index]);
    let end = usize::from(tables_decomposition::DECOMPOSITION_OFFSETS[index + 1]);
    let decomposed = &tables_decomposition::DECOMPOSED[start..end];
    chars[..decomposed.len()].copy_from_slice(decomposed);
    Some(Decomposition { chars, len: decomposed.len() as u8 })
}

/// Normalisation form D of `text`, appended to `out` as characters: every
/// character fully decomposed ([`canonical_decomposition`]) and each run of
/// non-starters put in canonical order, a stable sort by
/// [`combining_class`] (UAX #15, section 3). What the reference's
/// strip-accents step runs before it drops the nonspacing marks.
pub fn nfd(text: &str, out: &mut Vec<char>) {
    let first = out.len();
    let mut classes: Vec<u8> = Vec::new();
    for c in text.chars() {
        let decomposed = canonical_decomposition(c);
        let chars: &[char] = match &decomposed {
            Some(decomposition) => decomposition,
            None => std::slice::from_ref(&c),
        };
        for &d in chars {
            let class = combining_class(d);
            out.push(d);
            classes.push(class);
            if class == 0 {
                continue;
            }
            // Bubble the non-starter back past every higher class in its run;
            // a starter ends the run, and an equal class keeps file order.
            let mut i = out.len() - first - 1;
            while i > 0 && classes[i - 1] > class {
                out.swap(first + i - 1, first + i);
                classes.swap(i - 1, i);
                i -= 1;
            }
        }
    }
}

/// The reference normaliser's `is_whitespace`: tab, line feed and carriage
/// return count as white space, and otherwise [`is_whitespace`] decides.
#[must_use]
pub fn bert_is_whitespace(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\r') || is_whitespace(c)
}

/// The reference normaliser's `is_control`: tab, line feed and carriage
/// return are not control characters, and otherwise [`is_other`] decides.
/// The normaliser's `clean_text` drops a character that is this, U+0000 or
/// U+FFFD.
#[must_use]
pub fn bert_is_control(c: char) -> bool {
    !matches!(c, '\t' | '\n' | '\r') && is_other(c)
}

/// The reference pre-tokeniser's `is_bert_punc`: ASCII punctuation (the 32
/// characters `char::is_ascii_punctuation` names, `$`, `+` and `^` among
/// them, whatever their category) or any `P*` category of Unicode 8.0.0.
#[must_use]
pub fn bert_is_punctuation(c: char) -> bool {
    c.is_ascii_punctuation() || is_punctuation(c)
}

/// The reference normaliser's `is_chinese_char`: the CJK unified ideograph
/// blocks, as fixed ranges and not as a property.
#[must_use]
pub fn is_chinese_char(c: char) -> bool {
    matches!(
        u32::from(c),
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x2_0000..=0x2_A6DF
            | 0x2_A700..=0x2_B73F
            | 0x2_B740..=0x2_B81F
            | 0x2_B920..=0x2_CEAF
            | 0xF900..=0xFAFF
            | 0x2_F800..=0x2_FA1F
    )
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::fs;
    use std::path::PathBuf;

    use super::*;

    fn ucd(version: &str, file: &str) -> String {
        let path: PathBuf = [env!("CARGO_MANIFEST_DIR"), "..", "data", "ucd", version, file].iter().collect();
        fs::read_to_string(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
    }

    /// Every code point and its row of a `UnicodeData.txt`, ranges expanded:
    /// (category, combining class, single-step canonical decomposition).
    fn unicode_data(version: &str) -> HashMap<u32, (String, u8, Vec<u32>)> {
        let text = ucd(version, "UnicodeData.txt");
        let mut rows = HashMap::new();
        let mut range_start = None;
        for line in text.lines() {
            let fields: Vec<&str> = line.split(';').collect();
            let code = u32::from_str_radix(fields[0], 16).unwrap();
            let decomposition = if fields[5].is_empty() || fields[5].starts_with('<') {
                Vec::new()
            } else {
                fields[5].split(' ').map(|c| u32::from_str_radix(c, 16).unwrap()).collect()
            };
            let row = (fields[2].to_string(), fields[3].parse::<u8>().unwrap(), decomposition);
            if fields[1].ends_with(", First>") {
                range_start = Some(code);
            } else if fields[1].ends_with(", Last>") {
                for code in range_start.take().unwrap()..=code {
                    rows.insert(code, row.clone());
                }
            } else {
                rows.insert(code, row);
            }
        }
        rows
    }

    fn category(c: char) -> &'static str {
        general_category(c).abbreviation()
    }

    #[test]
    fn the_enum_follows_the_generated_order() {
        for (index, name) in tables_category::CATEGORIES.iter().enumerate() {
            assert_eq!(GeneralCategory::from_index(index as u8).abbreviation(), *name);
            assert_eq!(GeneralCategory::ALL[index] as usize, index);
        }
        assert_eq!(tables_category_regex::CATEGORIES, tables_category::CATEGORIES);
        assert_eq!(GeneralCategory::Unassigned as u8, 0);
    }

    #[test]
    fn the_regex_classes_are_those_of_unicode_16() {
        // Probed against the reference's `Split` pre-tokeniser on 2026-11-13:
        // letters of 16.0.0 match `\p{L}`, letters of 17.0.0 do not.
        for c in ['a', '\u{10D50}', '\u{105C0}', '\u{1C89}', '\u{2EBF0}', '\u{1E900}', '\u{4E2D}', '\u{2B0}'] {
            assert!(regex_is_letter(c), "U+{:04X}", u32::from(c));
            assert!(!regex_is_number(c), "U+{:04X}", u32::from(c));
        }
        for c in ['\u{10940}', '\u{11DB0}', '\u{16EA0}', '1', ' ', '\u{301}', '!', '\u{378}'] {
            assert!(!regex_is_letter(c), "U+{:04X}", u32::from(c));
        }
        for c in ['1', '\u{966}', '\u{2160}', '\u{BD}', '\u{10D40}', '\u{16D70}'] {
            assert!(regex_is_number(c), "U+{:04X}", u32::from(c));
        }
        // The 8.0.0 table knows none of the later letters.
        assert_eq!(general_category('\u{10D50}'), GeneralCategory::Unassigned);
        assert_eq!(regex_general_category('\u{10D50}'), GeneralCategory::UppercaseLetter);
        assert_eq!(regex_general_category('\u{10940}'), GeneralCategory::Unassigned);
        assert_eq!(regex_general_category('\u{E9}'), GeneralCategory::LowercaseLetter);
    }

    #[test]
    fn known_code_points_across_scripts_have_their_category() {
        let expected = [
            ('A', "Lu"),
            ('a', "Ll"),
            ('\u{01C5}', "Lt"),
            ('\u{02B0}', "Lm"),
            ('\u{05D0}', "Lo"),
            ('\u{4E2D}', "Lo"),
            ('\u{AC00}', "Lo"),
            ('\u{2B820}', "Lo"),
            ('\u{0301}', "Mn"),
            ('\u{0903}', "Mc"),
            ('\u{20DD}', "Me"),
            ('0', "Nd"),
            ('\u{0966}', "Nd"),
            ('\u{2160}', "Nl"),
            ('\u{00BD}', "No"),
            ('_', "Pc"),
            ('\u{2014}', "Pd"),
            (')', "Pe"),
            ('\u{00BB}', "Pf"),
            ('\u{00AB}', "Pi"),
            ('!', "Po"),
            ('\u{3002}', "Po"),
            ('(', "Ps"),
            ('$', "Sc"),
            ('\u{20BE}', "Sc"),
            ('^', "Sk"),
            ('+', "Sm"),
            ('\u{00A9}', "So"),
            ('\u{2028}', "Zl"),
            ('\u{2029}', "Zp"),
            (' ', "Zs"),
            ('\u{3000}', "Zs"),
            ('\n', "Cc"),
            ('\u{009F}', "Cc"),
            ('\u{00AD}', "Cf"),
            ('\u{180E}', "Cf"),
            ('\u{E0001}', "Cf"),
            ('\u{E000}', "Co"),
            ('\u{E001}', "Co"),
            ('\u{F0000}', "Co"),
            ('\u{10FFFD}', "Co"),
            ('\u{0378}', "Cn"),
            ('\u{10FFFF}', "Cn"),
            // Assigned after 8.0.0: the bitcoin sign (9.0.0), a Gujarati sign (10.0.0), the hindu temple (12.0.0).
            ('\u{20BF}', "Cn"),
            ('\u{0AFA}', "Cn"),
            ('\u{1F6D5}', "Cn"),
        ];
        for (c, name) in expected {
            assert_eq!(category(c), name, "U+{:04X}", u32::from(c));
        }
    }

    #[test]
    fn white_space_is_the_property_of_17() {
        for c in ['\t', '\n', '\u{0B}', '\u{0C}', '\r', ' ', '\u{85}', '\u{A0}', '\u{1680}', '\u{2000}', '\u{200A}'] {
            assert!(is_whitespace(c), "U+{:04X}", u32::from(c));
        }
        for c in ['\u{2028}', '\u{2029}', '\u{202F}', '\u{205F}', '\u{3000}'] {
            assert!(is_whitespace(c), "U+{:04X}", u32::from(c));
        }
        for c in ['a', '\u{200B}', '\u{180E}', '\u{FEFF}', '\u{0}', '\u{10FFFF}'] {
            assert!(!is_whitespace(c), "U+{:04X}", u32::from(c));
        }
    }

    #[test]
    fn combining_classes_of_known_marks() {
        let expected = [
            ('a', 0),
            ('\u{0301}', 230),
            ('\u{0323}', 220),
            ('\u{093C}', 7),
            ('\u{3099}', 8),
            ('\u{05B0}', 10),
            ('\u{0F71}', 129),
            ('\u{0345}', 240),
            ('\u{0334}', 1),
            // Assigned in 9.0.0 with class 230, so the 9.0.0 table knows it.
            ('\u{1DFB}', 230),
            // Assigned in 10.0.0: unknown to the 9.0.0 table.
            ('\u{1DF6}', 0),
        ];
        for (c, class) in expected {
            assert_eq!(combining_class(c), class, "U+{:04X}", u32::from(c));
        }
    }

    fn decomposed(c: char) -> Option<Vec<char>> {
        canonical_decomposition(c).map(|d| d.to_vec())
    }

    #[test]
    fn decompositions_are_full_and_hangul_is_arithmetic() {
        assert_eq!(decomposed('\u{00E9}'), Some(vec!['e', '\u{0301}']));
        // Two steps in the file: U+1E69 -> U+1E63 U+0307 -> U+0073 U+0323 U+0307.
        assert_eq!(decomposed('\u{1E69}'), Some(vec!['s', '\u{0323}', '\u{0307}']));
        assert_eq!(decomposed('\u{1F82}'), Some(vec!['\u{03B1}', '\u{0313}', '\u{0300}', '\u{0345}']));
        assert_eq!(decomposed('\u{0958}'), Some(vec!['\u{0915}', '\u{093C}']));
        assert_eq!(decomposed('\u{3071}'), Some(vec!['\u{306F}', '\u{309A}']));
        assert_eq!(decomposed('\u{212B}'), Some(vec!['A', '\u{030A}']));
        assert_eq!(decomposed('\u{AC00}'), Some(vec!['\u{1100}', '\u{1161}']));
        assert_eq!(decomposed('\u{D55C}'), Some(vec!['\u{1112}', '\u{1161}', '\u{11AB}']));
        assert_eq!(decomposed('\u{D7A3}'), Some(vec!['\u{1112}', '\u{1175}', '\u{11C2}']));
        // No mapping, a compatibility mapping, and the code point after the last syllable.
        for c in ['a', '\u{1E9E}', '\u{00A0}', '\u{FB01}', '\u{2460}', '\u{D7A4}'] {
            assert_eq!(decomposed(c), None, "U+{:04X}", u32::from(c));
        }
    }

    fn nfd_string(text: &str) -> String {
        let mut out = Vec::new();
        nfd(text, &mut out);
        out.into_iter().collect()
    }

    #[test]
    fn nfd_decomposes_and_orders_the_marks() {
        assert_eq!(nfd_string("abc"), "abc");
        assert_eq!(nfd_string("caf\u{E9}"), "cafe\u{0301}");
        // U+1E9B U+0323: the dot below (220) moves before the dot above (230).
        assert_eq!(nfd_string("\u{1E9B}\u{0323}"), "\u{017F}\u{0323}\u{0307}");
        // Equal classes keep their order.
        assert_eq!(nfd_string("a\u{0301}\u{0300}"), "a\u{0301}\u{0300}");
        // A starter ends the run: the acute stays after the second base.
        assert_eq!(nfd_string("\u{0323}a\u{0301}"), "\u{0323}a\u{0301}");
        assert_eq!(nfd_string("\u{D55C}\u{AE00}"), "\u{1112}\u{1161}\u{11AB}\u{1100}\u{1173}\u{11AF}");
        assert_eq!(nfd_string("\u{0344}"), "\u{0308}\u{0301}");
        let mut out = vec!['x'];
        nfd("\u{E9}", &mut out);
        assert_eq!(out, vec!['x', 'e', '\u{0301}']);
    }

    #[test]
    fn the_reference_predicates_hold_where_it_was_probed() {
        // tokenizers 0.23.3, BertNormalizer(clean_text=True), 2026-11-12.
        assert!(bert_is_control('\u{E001}'));
        assert!(bert_is_control('\u{F0000}'));
        assert!(bert_is_control('\u{85}'));
        assert!(bert_is_control('\u{AD}'));
        assert!(bert_is_control('\u{200B}'));
        assert!(bert_is_control('\u{180E}'));
        assert!(!bert_is_control('\u{0378}'));
        assert!(!bert_is_control('\t'));
        assert!(!bert_is_control('\n'));
        assert!(!bert_is_control('\u{1680}'));
        assert!(!bert_is_control('\u{20BF}'));
        assert!(bert_is_whitespace('\t'));
        assert!(bert_is_whitespace('\u{1680}'));
        assert!(bert_is_whitespace('\u{2028}'));
        assert!(!bert_is_whitespace('\u{200B}'));
        // BertPreTokenizer, 2026-11-12: U+2E3F (7.0.0) splits, U+2E4F (11.0.0) and U+10EAD (13.0.0) do not.
        assert!(bert_is_punctuation('\u{A1}'));
        assert!(bert_is_punctuation('\u{2E3F}'));
        assert!(bert_is_punctuation('\u{0F3A}'));
        assert!(bert_is_punctuation('\u{1BFC}'));
        assert!(bert_is_punctuation('$'));
        assert!(bert_is_punctuation('^'));
        assert!(!bert_is_punctuation('\u{2E4F}'));
        assert!(!bert_is_punctuation('\u{10EAD}'));
        assert!(!bert_is_punctuation('a'));
        assert!(!bert_is_punctuation('\u{00A2}'));
        // strip_accents=True, 2026-11-12: marks of 10.0.0 and 13.0.0 survive.
        assert!(is_mark_nonspacing('\u{0301}'));
        assert!(is_mark_nonspacing('\u{0323}'));
        assert!(!is_mark_nonspacing('\u{0AFA}'));
        assert!(!is_mark_nonspacing('\u{1AC1}'));
        assert!(!is_mark_nonspacing('\u{11D47}'));
        assert!(is_chinese_char('\u{4E2D}'));
        assert!(is_chinese_char('\u{3400}'));
        assert!(is_chinese_char('\u{2F800}'));
        assert!(!is_chinese_char('\u{3041}'));
        assert!(!is_chinese_char('\u{AC00}'));
    }

    #[test]
    fn every_code_point_agrees_with_unicode_data_8() {
        let rows = unicode_data("8.0.0");
        let mut checked = 0usize;
        for code in 0..=0x10_FFFF_u32 {
            let Some(c) = char::from_u32(code) else { continue };
            let expected = rows.get(&code).map_or("Cn", |row| row.0.as_str());
            assert_eq!(category(c), expected, "U+{code:04X}");
            checked += 1;
        }
        assert_eq!(checked, 0x11_0000 - 0x800);
    }

    #[test]
    fn every_code_point_agrees_with_unicode_data_16() {
        let rows = unicode_data("16.0.0");
        let mut checked = 0usize;
        for code in 0..=0x10_FFFF_u32 {
            let Some(c) = char::from_u32(code) else { continue };
            let expected = rows.get(&code).map_or("Cn", |row| row.0.as_str());
            assert_eq!(regex_general_category(c).abbreviation(), expected, "U+{code:04X}");
            checked += 1;
        }
        assert_eq!(checked, 0x11_0000 - 0x800);
    }

    #[test]
    fn every_code_point_agrees_with_prop_list_17() {
        let text = ucd("17.0.0", "PropList.txt");
        let mut ranges = Vec::new();
        for line in text.lines() {
            let content = line.split('#').next().unwrap().trim();
            let Some((range, property)) = content.split_once(';') else { continue };
            if property.trim() != "White_Space" {
                continue;
            }
            let (first, last) = range.trim().split_once("..").unwrap_or((range.trim(), range.trim()));
            ranges.push((u32::from_str_radix(first, 16).unwrap(), u32::from_str_radix(last, 16).unwrap()));
        }
        assert!(!ranges.is_empty());
        for code in 0..=0x10_FFFF_u32 {
            let Some(c) = char::from_u32(code) else { continue };
            let expected = ranges.iter().any(|&(first, last)| (first..=last).contains(&code));
            assert_eq!(is_whitespace(c), expected, "U+{code:04X}");
        }
    }

    #[test]
    fn every_assigned_code_point_agrees_with_unicode_data_9() {
        let rows = unicode_data("9.0.0");
        let expand = |code: u32| -> Vec<u32> {
            let mut current = vec![code];
            loop {
                let next: Vec<u32> = current
                    .iter()
                    .flat_map(|c| match rows.get(c) {
                        Some((_, _, mapping)) if !mapping.is_empty() => mapping.clone(),
                        _ => vec![*c],
                    })
                    .collect();
                if next == current {
                    return current;
                }
                current = next;
            }
        };
        let mut with_decomposition = 0usize;
        for code in 0..=0x10_FFFF_u32 {
            let Some(c) = char::from_u32(code) else { continue };
            let (class, mapping) = rows.get(&code).map_or((0, &[][..]), |row| (row.1, row.2.as_slice()));
            assert_eq!(combining_class(c), class, "U+{code:04X}");
            let hangul = (0xAC00..=0xD7A3).contains(&code);
            match canonical_decomposition(c) {
                Some(decomposition) => {
                    assert!(!mapping.is_empty() || hangul, "U+{code:04X} has no mapping in the file");
                    if !hangul {
                        let expected: Vec<char> =
                            expand(code).into_iter().map(|c| char::from_u32(c).unwrap()).collect();
                        assert_eq!(&*decomposition, &expected[..], "U+{code:04X}");
                        with_decomposition += 1;
                    }
                }
                None => assert!(mapping.is_empty() && !hangul, "U+{code:04X} has a mapping in the file"),
            }
        }
        assert_eq!(with_decomposition, tables_decomposition::DECOMPOSITION_CODES.len());
    }
}

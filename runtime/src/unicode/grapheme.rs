//! Extended grapheme clusters of UAX #29, Unicode 17.0.0: the rules GB1 to
//! GB13 and GB999 over the properties of `tables_grapheme.rs`, as an
//! iterator over the byte ranges of the clusters of a string.
//!
//! **What the reference does.** The precompiled character map of the
//! reference tokenizer (`tokenizers==0.23.3`, `normalizers/precompiled.rs`)
//! is applied per grapheme cluster, and it segments through
//! `unicode_segmentation::UnicodeSegmentation::graphemes(true)` of the crate
//! `unicode-segmentation` 1.13.3 (`bindings/python/Cargo.lock` of the tag),
//! whose `src/tables.rs` states `UNICODE_VERSION: (u64, u64, u64) =
//! (17, 0, 0)` (read 2026-11-13 in the crate's source from crates.io). Its
//! `check_pair` and its three look-back handlers in `src/grapheme.rs` are
//! the rules below in the same order of precedence: GB3 before GB4 and GB5,
//! the Hangul rules GB6 to GB8, GB9 (`Extend`, `ZWJ`), `GB9a`
//! (`SpacingMark`), `GB9b` (`Prepend`), `GB9c` (the Indic conjunct
//! sequence), GB11 (the emoji ZWJ sequence), GB12 and GB13 (the regional
//! indicator pairs), GB999.
//!
//! **The state the look-back rules need** is carried forward instead of
//! read backward: the count of regional indicators ending at the previous
//! character (GB12, GB13), whether the previous character closes
//! `\p{Extended_Pictographic} Extend* ZWJ` (GB11), and whether it closes
//! `\p{InCB=Consonant} [\p{InCB=Extend} \p{InCB=Linker}]* \p{InCB=Linker}
//! [\p{InCB=Extend} \p{InCB=Linker}]*` (`GB9c`). The crate walks back over
//! the same characters with the same classification, so the two agree.
//!
//! The test at the end runs every line of `GraphemeBreakTest.txt` of the
//! same version (`data/ucd/17.0.0/`), the Unicode segmentation test file.

use super::run_value;
use super::tables_grapheme as tables;

/// The `Grapheme_Cluster_Break` property (UAX #29, table 2), in the order
/// the generated table indexes it: `Other` is zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
#[allow(missing_docs)]
pub enum ClusterBreak {
    Other,
    CR,
    LF,
    Control,
    Extend,
    ZWJ,
    RegionalIndicator,
    Prepend,
    SpacingMark,
    L,
    V,
    T,
    LV,
    LVT,
}

impl ClusterBreak {
    /// Every value, at the index the table encodes it with.
    const ALL: [ClusterBreak; 14] = [
        Self::Other,
        Self::CR,
        Self::LF,
        Self::Control,
        Self::Extend,
        Self::ZWJ,
        Self::RegionalIndicator,
        Self::Prepend,
        Self::SpacingMark,
        Self::L,
        Self::V,
        Self::T,
        Self::LV,
        Self::LVT,
    ];

    /// The value's name as UAX #29 spells it, `Regional_Indicator` among
    /// them.
    #[must_use]
    pub fn name(self) -> &'static str {
        tables::CLUSTER_BREAKS[self as usize]
    }
}

/// The second property a code point may carry beside its
/// `Grapheme_Cluster_Break`: `Extended_Pictographic` (GB11) or one value
/// of `Indic_Conjunct_Break` (`GB9c`). In the order the table indexes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Extra {
    /// Neither property.
    None,
    /// `Extended_Pictographic`.
    ExtendedPictographic,
    /// `InCB=Consonant`.
    InCbConsonant,
    /// `InCB=Extend`.
    InCbExtend,
    /// `InCB=Linker`.
    InCbLinker,
}

impl Extra {
    /// Every value, at the index the table encodes it with.
    const ALL: [Extra; 5] =
        [Self::None, Self::ExtendedPictographic, Self::InCbConsonant, Self::InCbExtend, Self::InCbLinker];

    /// The property's name, `Extended_Pictographic` or `InCB=<value>`, and
    /// `None` for neither.
    #[must_use]
    pub fn name(self) -> &'static str {
        tables::EXTRAS[self as usize]
    }
}

/// The two properties of one character.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Properties {
    /// The `Grapheme_Cluster_Break` value.
    pub cluster_break: ClusterBreak,
    /// The second property, if any.
    pub extra: Extra,
}

/// The two properties of `c` in Unicode 17.0.0.
#[must_use]
pub fn properties(c: char) -> Properties {
    let value = run_value(&tables::GRAPHEME_STARTS, &tables::GRAPHEME_VALUES, u32::from(c));
    Properties {
        cluster_break: ClusterBreak::ALL[usize::from(value & 0xF)],
        extra: Extra::ALL[usize::from(value >> 4)],
    }
}

/// Where the previous character stands in the emoji ZWJ sequence of GB11.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EmojiState {
    /// Outside a sequence.
    None,
    /// `\p{Extended_Pictographic} Extend*` ends at the previous character.
    Pictographic,
    /// `\p{Extended_Pictographic} Extend* ZWJ` ends at the previous character.
    AfterJoiner,
}

/// Where the previous character stands in the conjunct sequence of `GB9c`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConjunctState {
    /// Outside a sequence.
    None,
    /// `\p{InCB=Consonant} \p{InCB=Extend}*` ends at the previous character.
    Consonant,
    /// A linker has followed the consonant, with only `InCB=Extend` and
    /// `InCB=Linker` characters since.
    Linked,
}

/// The clusters of a string as byte ranges, from [`clusters`].
#[derive(Debug, Clone)]
pub struct Clusters<'a> {
    text: &'a str,
    position: usize,
    previous: Option<Properties>,
    regional_indicators: usize,
    emoji: EmojiState,
    conjunct: ConjunctState,
}

/// The extended grapheme clusters of `text`, each as its byte range
/// `(start, end)`, in order; the ranges cover the string without a gap.
#[must_use]
pub fn clusters(text: &str) -> Clusters<'_> {
    Clusters {
        text,
        position: 0,
        previous: None,
        regional_indicators: 0,
        emoji: EmojiState::None,
        conjunct: ConjunctState::None,
    }
}

impl Clusters<'_> {
    /// Takes `current` as the previous character of the next decision.
    fn advance(&mut self, current: Properties) {
        self.regional_indicators =
            if current.cluster_break == ClusterBreak::RegionalIndicator { self.regional_indicators + 1 } else { 0 };
        self.emoji = match (self.emoji, current.cluster_break, current.extra) {
            (_, _, Extra::ExtendedPictographic) | (EmojiState::Pictographic, ClusterBreak::Extend, _) => {
                EmojiState::Pictographic
            }
            (EmojiState::Pictographic, ClusterBreak::ZWJ, _) => EmojiState::AfterJoiner,
            _ => EmojiState::None,
        };
        self.conjunct = match (self.conjunct, current.extra) {
            (_, Extra::InCbConsonant) | (ConjunctState::Consonant, Extra::InCbExtend) => ConjunctState::Consonant,
            (ConjunctState::Consonant | ConjunctState::Linked, Extra::InCbLinker)
            | (ConjunctState::Linked, Extra::InCbExtend) => ConjunctState::Linked,
            _ => ConjunctState::None,
        };
        self.previous = Some(current);
    }

    /// Whether a boundary lies between the previous character and `current`.
    #[expect(
        clippy::match_same_arms,
        reason = "the arms are the rules of UAX #29 in their order of precedence; GB3 must stand before GB4"
    )]
    fn breaks_before(&self, previous: Properties, current: Properties) -> bool {
        use ClusterBreak::{CR, Control, Extend, L, LF, LV, LVT, Prepend, RegionalIndicator, SpacingMark, T, V, ZWJ};
        match (previous.cluster_break, current.cluster_break) {
            (CR, LF) => false,                                               // GB3
            (Control | CR | LF, _) | (_, Control | CR | LF) => true,         // GB4, GB5
            (L, L | V | LV | LVT) | (LV | V, V | T) | (LVT | T, T) => false, // GB6, GB7, GB8
            (_, Extend | ZWJ | SpacingMark) | (Prepend, _) => false,         // GB9, GB9a, GB9b
            (before, after) => {
                let conjunct = self.conjunct == ConjunctState::Linked && current.extra == Extra::InCbConsonant; // GB9c
                let emoji = self.emoji == EmojiState::AfterJoiner && current.extra == Extra::ExtendedPictographic; // GB11
                let regional =
                    before == RegionalIndicator && after == RegionalIndicator && self.regional_indicators % 2 == 1; // GB12, GB13
                !(conjunct || emoji || regional) // GB999
            }
        }
    }
}

impl Iterator for Clusters<'_> {
    type Item = (usize, usize);

    fn next(&mut self) -> Option<(usize, usize)> {
        let start = self.position;
        let rest = &self.text[start..];
        let mut chars = rest.char_indices();
        let (_, first) = chars.next()?;
        self.advance(properties(first));
        let mut end = start + first.len_utf8();
        for (offset, c) in chars {
            let current = properties(c);
            let previous = self.previous.expect("the first character was taken");
            if self.breaks_before(previous, current) {
                break;
            }
            self.advance(current);
            end = start + offset + c.len_utf8();
        }
        self.position = end;
        Some((start, end))
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use super::*;

    fn ucd(file: &str) -> String {
        let path: PathBuf = [env!("CARGO_MANIFEST_DIR"), "..", "data", "ucd", "17.0.0", file].iter().collect();
        fs::read_to_string(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
    }

    fn cluster_strings(text: &str) -> Vec<&str> {
        clusters(text).map(|(start, end)| &text[start..end]).collect()
    }

    #[test]
    fn the_enums_follow_the_generated_order() {
        for (index, name) in tables::CLUSTER_BREAKS.iter().enumerate() {
            let value = ClusterBreak::ALL[index];
            let expected = match value {
                ClusterBreak::Other => "Other",
                ClusterBreak::CR => "CR",
                ClusterBreak::LF => "LF",
                ClusterBreak::Control => "Control",
                ClusterBreak::Extend => "Extend",
                ClusterBreak::ZWJ => "ZWJ",
                ClusterBreak::RegionalIndicator => "Regional_Indicator",
                ClusterBreak::Prepend => "Prepend",
                ClusterBreak::SpacingMark => "SpacingMark",
                ClusterBreak::L => "L",
                ClusterBreak::V => "V",
                ClusterBreak::T => "T",
                ClusterBreak::LV => "LV",
                ClusterBreak::LVT => "LVT",
            };
            assert_eq!(*name, expected, "index {index}");
            assert_eq!(value.name(), expected);
            assert_eq!(value as usize, index);
        }
        for (index, name) in tables::EXTRAS.iter().enumerate() {
            let value = Extra::ALL[index];
            let expected = match value {
                Extra::None => "None",
                Extra::ExtendedPictographic => "Extended_Pictographic",
                Extra::InCbConsonant => "InCB=Consonant",
                Extra::InCbExtend => "InCB=Extend",
                Extra::InCbLinker => "InCB=Linker",
            };
            assert_eq!(*name, expected, "index {index}");
            assert_eq!(value.name(), expected);
            assert_eq!(value as usize, index);
        }
    }

    #[test]
    fn known_code_points_have_their_properties() {
        let expected = [
            ('a', ClusterBreak::Other, Extra::None),
            ('\r', ClusterBreak::CR, Extra::None),
            ('\n', ClusterBreak::LF, Extra::None),
            ('\0', ClusterBreak::Control, Extra::None),
            ('\u{AD}', ClusterBreak::Control, Extra::None),
            ('\u{0301}', ClusterBreak::Extend, Extra::InCbExtend),
            ('\u{200D}', ClusterBreak::ZWJ, Extra::InCbExtend),
            ('\u{1F1E6}', ClusterBreak::RegionalIndicator, Extra::None),
            ('\u{0600}', ClusterBreak::Prepend, Extra::None),
            ('\u{0903}', ClusterBreak::SpacingMark, Extra::None),
            ('\u{1100}', ClusterBreak::L, Extra::None),
            ('\u{1161}', ClusterBreak::V, Extra::None),
            ('\u{11A8}', ClusterBreak::T, Extra::None),
            ('\u{AC00}', ClusterBreak::LV, Extra::None),
            ('\u{AC01}', ClusterBreak::LVT, Extra::None),
            ('\u{A9}', ClusterBreak::Other, Extra::ExtendedPictographic),
            ('\u{1F600}', ClusterBreak::Other, Extra::ExtendedPictographic),
            ('\u{0915}', ClusterBreak::Other, Extra::InCbConsonant),
            ('\u{094D}', ClusterBreak::Extend, Extra::InCbLinker),
            ('\u{FE0F}', ClusterBreak::Extend, Extra::InCbExtend),
            ('\u{10FFFF}', ClusterBreak::Other, Extra::None),
        ];
        for (c, cluster_break, extra) in expected {
            assert_eq!(properties(c), Properties { cluster_break, extra }, "U+{:04X}", u32::from(c));
        }
    }

    #[test]
    fn clusters_of_plain_and_combined_text() {
        assert!(cluster_strings("").is_empty());
        assert_eq!(cluster_strings("abc"), ["a", "b", "c"]);
        assert_eq!(cluster_strings("e\u{0301}x"), ["e\u{0301}", "x"]);
        assert_eq!(cluster_strings("\r\n\n\r"), ["\r\n", "\n", "\r"]);
        assert_eq!(cluster_strings("\u{1100}\u{1161}\u{11A8}\u{AC00}"), ["\u{1100}\u{1161}\u{11A8}", "\u{AC00}"]);
        // Two flags, then a lone regional indicator.
        assert_eq!(
            cluster_strings("\u{1F1E9}\u{1F1EA}\u{1F1EB}\u{1F1F7}\u{1F1E6}"),
            ["\u{1F1E9}\u{1F1EA}", "\u{1F1EB}\u{1F1F7}", "\u{1F1E6}"]
        );
        // The family emoji: pictographs joined by ZWJ are one cluster, and a
        // ZWJ before a letter is not.
        assert_eq!(
            cluster_strings("\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}\u{200D}a"),
            ["\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}\u{200D}", "a"]
        );
        // A Devanagari conjunct (ka, virama, ssa) is one cluster; without the
        // virama the consonants are two.
        assert_eq!(cluster_strings("\u{0915}\u{094D}\u{0937}"), ["\u{0915}\u{094D}\u{0937}"]);
        assert_eq!(cluster_strings("\u{0915}\u{0937}"), ["\u{0915}", "\u{0937}"]);
        // A prepend joins the next character, a spacing mark the previous.
        assert_eq!(cluster_strings("\u{0600}a\u{0903}"), ["\u{0600}a\u{0903}"]);
        let text = "a\u{0301}\u{1F1E9}\u{1F1EA}z";
        let ranges: Vec<(usize, usize)> = clusters(text).collect();
        assert_eq!(ranges, [(0, 3), (3, 11), (11, 12)]);
    }

    /// Every line of the segmentation test file: the clusters of its string
    /// are exactly the stretches between its `÷` marks.
    #[test]
    fn every_line_of_the_grapheme_break_test_file_passes() {
        let text = ucd("GraphemeBreakTest.txt");
        let mut lines = 0usize;
        for (index, line) in text.lines().enumerate() {
            let content = line.split('#').next().unwrap().trim();
            if content.is_empty() {
                continue;
            }
            let mut string = String::new();
            let mut expected_breaks = Vec::new();
            for token in content.split_whitespace() {
                match token {
                    "÷" => expected_breaks.push(string.len()),
                    "×" => {}
                    hex => string.push(char::from_u32(u32::from_str_radix(hex, 16).unwrap()).unwrap()),
                }
            }
            let mut actual_breaks = vec![0];
            actual_breaks.extend(clusters(&string).map(|(_, end)| end));
            assert_eq!(actual_breaks, expected_breaks, "line {}: {content}", index + 1);
            lines += 1;
        }
        assert_eq!(lines, 766, "the data lines of GraphemeBreakTest.txt");
    }

    /// The ranges `(first, last, value)` of a property file, the fields
    /// joined by `=` for a two-field line.
    fn ranges(file: &str) -> Vec<(u32, u32, String)> {
        let text = ucd(file);
        let mut ranges = Vec::new();
        for line in text.lines() {
            let content = line.split('#').next().unwrap().trim();
            if content.is_empty() {
                continue;
            }
            let mut parts = content.split(';').map(str::trim);
            let range = parts.next().unwrap();
            let value = parts.collect::<Vec<&str>>().join("=");
            let (first, last) = range.split_once("..").unwrap_or((range, range));
            ranges.push((u32::from_str_radix(first, 16).unwrap(), u32::from_str_radix(last, 16).unwrap(), value));
        }
        ranges
    }

    #[test]
    fn every_code_point_agrees_with_the_three_property_files() {
        let breaks = ranges("GraphemeBreakProperty.txt");
        let pictographic: Vec<(u32, u32)> = ranges("emoji-data.txt")
            .into_iter()
            .filter(|(_, _, value)| value == "Extended_Pictographic")
            .map(|(first, last, _)| (first, last))
            .collect();
        let conjunct: Vec<(u32, u32, String)> = ranges("DerivedCoreProperties.txt")
            .into_iter()
            .filter(|(_, _, value)| value.starts_with("InCB="))
            .collect();
        let find = |table: &[(u32, u32, String)], code: u32| -> Option<String> {
            table.iter().find(|(first, last, _)| (*first..=*last).contains(&code)).map(|(_, _, value)| value.clone())
        };
        for code in 0..=0x10_FFFF_u32 {
            let Some(c) = char::from_u32(code) else { continue };
            let actual = properties(c);
            let expected_break = find(&breaks, code).unwrap_or_else(|| "Other".to_owned());
            assert_eq!(actual.cluster_break.name(), expected_break, "U+{code:04X}");
            let expected_extra = if pictographic.iter().any(|&(first, last)| (first..=last).contains(&code)) {
                "Extended_Pictographic".to_owned()
            } else {
                find(&conjunct, code).unwrap_or_else(|| "None".to_owned())
            };
            assert_eq!(actual.extra.name(), expected_extra, "U+{code:04X}");
        }
    }
}

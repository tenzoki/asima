//! Normalisation form C of UAX #15, Unicode 9.0.0: canonical decomposition
//! and ordering ([`nfd`] of the parent module, over `tables_decomposition.rs`),
//! then canonical composition over the primary composites of
//! `tables_composition.rs` and the algorithmic Hangul cases, with a fast
//! path that hands the input back unchanged when the quick check of
//! UAX #15, section 9, proves it normalised already.
//!
//! **What the reference does.** The `NFC` normaliser of the reference
//! tokenizer (`tokenizers==0.23.3`, `normalizers/unicode.rs`) calls
//! `NormalizedString::nfc`, which runs `UnicodeNormalization::nfc` of the
//! crate `unicode-normalization-alignments` 0.1.12 over the whole string,
//! the same crate and version whose decomposition data `tables_decomposition.rs`
//! carries (`UNICODE_VERSION: (u64, u64, u64) = (9, 0, 0)` in its
//! `src/tables.rs`, read 2026-11-13 in the crate's source from crates.io).
//! Its `recompose.rs` is the standard algorithm: the fully decomposed and
//! canonically ordered characters, then for each one the composition with
//! the last starter unless a character between them has a combining class
//! of 0 or at least its own (the blocking rule, UAX #15, D115), with
//! `compose_hangul` for the jamo (L+V to LV, LV+T to LVT for a trailing
//! jamo above the filler U+11A7) before the pair table. It never consults
//! the quick check, so the fast path here is this project's own; it is
//! exact because a string of `NFC_Quick_Check` `Yes` characters in canonical
//! order is in NFC by UAX #15, section 9, and the tests at the end hold the
//! two paths to one result over the whole conformance file.
//!
//! The conformance test is `runtime/tests/nfc_conformance.rs`, every line
//! of `NormalizationTest.txt` of the same version (`data/ucd/9.0.0/`).

use std::borrow::Cow;

use super::tables_composition as tables;
use super::{combining_class, nfd, run_value};

/// The `NFC_Quick_Check` property (UAX #15, section 9), as the generated
/// table encodes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuickCheck {
    /// The character occurs in NFC and never composes with the one before
    /// it: a string of these, in canonical order, is in NFC.
    Yes,
    /// The character may compose with the one before it: only the full
    /// algorithm decides.
    Maybe,
    /// The character never occurs in NFC: a full composition exclusion.
    No,
}

/// The `NFC_Quick_Check` value of `c` in Unicode 9.0.0.
#[must_use]
pub fn quick_check(c: char) -> QuickCheck {
    match run_value(&tables::NFC_QC_STARTS, &tables::NFC_QC_VALUES, u32::from(c)) {
        0 => QuickCheck::Yes,
        1 => QuickCheck::Maybe,
        _ => QuickCheck::No,
    }
}

const HANGUL_S_BASE: u32 = 0xAC00;
const HANGUL_L_BASE: u32 = 0x1100;
const HANGUL_V_BASE: u32 = 0x1161;
const HANGUL_T_BASE: u32 = 0x11A7;
const HANGUL_L_COUNT: u32 = 19;
const HANGUL_V_COUNT: u32 = 21;
const HANGUL_T_COUNT: u32 = 28;
const HANGUL_N_COUNT: u32 = HANGUL_V_COUNT * HANGUL_T_COUNT;
const HANGUL_S_COUNT: u32 = HANGUL_L_COUNT * HANGUL_N_COUNT;

/// The Hangul composition (The Unicode Standard, chapter 3.12): a leading
/// and a vowel jamo make an LV syllable, an LV syllable and a trailing jamo
/// other than the filler make an LVT syllable.
fn compose_hangul(first: char, second: char) -> Option<char> {
    let (a, b) = (u32::from(first), u32::from(second));
    let leading = HANGUL_L_BASE..HANGUL_L_BASE + HANGUL_L_COUNT;
    let vowel = HANGUL_V_BASE..HANGUL_V_BASE + HANGUL_V_COUNT;
    let trailing = HANGUL_T_BASE + 1..HANGUL_T_BASE + HANGUL_T_COUNT;
    let syllable = HANGUL_S_BASE..HANGUL_S_BASE + HANGUL_S_COUNT;
    let composed = if leading.contains(&a) && vowel.contains(&b) {
        HANGUL_S_BASE + (a - HANGUL_L_BASE) * HANGUL_N_COUNT + (b - HANGUL_V_BASE) * HANGUL_T_COUNT
    } else if syllable.contains(&a) && (a - HANGUL_S_BASE).is_multiple_of(HANGUL_T_COUNT) && trailing.contains(&b) {
        a + (b - HANGUL_T_BASE)
    } else {
        return None;
    };
    // Every Hangul syllable is an assigned character, so the conversion holds.
    char::from_u32(composed)
}

/// The primary composite of `first` followed by `second` in Unicode 9.0.0,
/// `None` when the pair has none: the Hangul cases arithmetically, every
/// other pair from the table.
#[must_use]
pub fn compose_pair(first: char, second: char) -> Option<char> {
    if let Some(syllable) = compose_hangul(first, second) {
        return Some(syllable);
    }
    let index = tables::COMPOSITION_PAIRS.binary_search(&(first, second)).ok()?;
    Some(tables::COMPOSITES[index])
}

/// Whether the quick check proves `text` normalised: every character
/// `Yes`, and no non-starter after a character of a higher combining class
/// (UAX #15, section 9). `false` means only that the full algorithm has to
/// decide.
#[must_use]
pub fn is_nfc_quick(text: &str) -> bool {
    let mut last_class = 0u8;
    for c in text.chars() {
        if c.is_ascii() {
            // ASCII is `Yes` and a starter, so it needs no table.
            last_class = 0;
            continue;
        }
        let class = combining_class(c);
        if class != 0 && last_class > class {
            return false;
        }
        if quick_check(c) != QuickCheck::Yes {
            return false;
        }
        last_class = class;
    }
    true
}

/// Canonical composition in place over fully decomposed, canonically
/// ordered characters (UAX #15, D117): each character composes with the
/// last starter unless a kept character between them blocks it, a starter
/// or one whose class is at least its own.
fn compose(chars: &mut Vec<char>) {
    let mut written = 0usize;
    let mut starter: Option<usize> = None;
    let mut last_class = 0u8;
    for read in 0..chars.len() {
        let c = chars[read];
        let class = combining_class(c);
        if let Some(position) = starter {
            // The characters kept after the starter are non-starters in
            // ascending class order, so the last one's class is the highest.
            let blocked = written > position + 1 && last_class >= class;
            if !blocked && let Some(composite) = compose_pair(chars[position], c) {
                chars[position] = composite;
                continue;
            }
        }
        if class == 0 {
            starter = Some(written);
        }
        last_class = class;
        chars[written] = c;
        written += 1;
    }
    chars.truncate(written);
}

/// Normalisation form C by the full algorithm, whatever the quick check
/// would say.
fn nfc_full(text: &str) -> String {
    let mut chars = Vec::with_capacity(text.len());
    nfd(text, &mut chars);
    compose(&mut chars);
    chars.into_iter().collect()
}

/// Normalisation form C of `text`, Unicode 9.0.0. Text the quick check
/// proves normalised, the usual case, is handed back borrowed after one
/// scan; anything else is decomposed, ordered and composed into a new
/// string.
#[must_use]
pub fn nfc(text: &str) -> Cow<'_, str> {
    if is_nfc_quick(text) { Cow::Borrowed(text) } else { Cow::Owned(nfc_full(text)) }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn the_quick_check_of_known_characters() {
        assert_eq!(quick_check('a'), QuickCheck::Yes);
        assert_eq!(quick_check('\u{E9}'), QuickCheck::Yes);
        assert_eq!(quick_check('\u{AC00}'), QuickCheck::Yes);
        assert_eq!(quick_check('\u{4E2D}'), QuickCheck::Yes);
        assert_eq!(quick_check('\u{0301}'), QuickCheck::Maybe);
        assert_eq!(quick_check('\u{3099}'), QuickCheck::Maybe);
        assert_eq!(quick_check('\u{1161}'), QuickCheck::Maybe);
        assert_eq!(quick_check('\u{11A8}'), QuickCheck::Maybe);
        assert_eq!(quick_check('\u{11A7}'), QuickCheck::Yes);
        assert_eq!(quick_check('\u{1100}'), QuickCheck::Yes);
        assert_eq!(quick_check('\u{0340}'), QuickCheck::No);
        assert_eq!(quick_check('\u{0958}'), QuickCheck::No);
        assert_eq!(quick_check('\u{212B}'), QuickCheck::No);
        assert_eq!(quick_check('\u{F900}'), QuickCheck::No);
        assert_eq!(quick_check('\u{2F800}'), QuickCheck::No);
        // The non-starter decompositions of 9.0.0, derived and not listed.
        for c in ['\u{0344}', '\u{0F73}', '\u{0F75}', '\u{0F81}'] {
            assert_eq!(quick_check(c), QuickCheck::No, "U+{:04X}", u32::from(c));
        }
    }

    #[test]
    fn pairs_compose_to_primary_composites_only() {
        assert_eq!(compose_pair('e', '\u{0301}'), Some('\u{E9}'));
        assert_eq!(compose_pair('A', '\u{030A}'), Some('\u{C5}'));
        assert_eq!(compose_pair('\u{1E63}', '\u{0307}'), Some('\u{1E69}'));
        assert_eq!(compose_pair('\u{306F}', '\u{309A}'), Some('\u{3071}'));
        assert_eq!(compose_pair('\u{11099}', '\u{110BA}'), Some('\u{1109A}'));
        // Excluded by the list (U+0958), a singleton's source, a non-starter
        // decomposition (U+0344), and a pair that is no decomposition.
        assert_eq!(compose_pair('\u{0915}', '\u{093C}'), None);
        assert_eq!(compose_pair('\u{0308}', '\u{0301}'), None);
        assert_eq!(compose_pair('a', 'b'), None);
        assert_eq!(compose_pair('a', '\u{0301}'), Some('\u{E1}'));
        // Hangul: L+V, LV+T, and the two cases that do not compose.
        assert_eq!(compose_pair('\u{1100}', '\u{1161}'), Some('\u{AC00}'));
        assert_eq!(compose_pair('\u{AC00}', '\u{11A8}'), Some('\u{AC01}'));
        assert_eq!(compose_pair('\u{1112}', '\u{1161}'), Some('\u{D558}'));
        assert_eq!(compose_pair('\u{D558}', '\u{11AB}'), Some('\u{D55C}'));
        assert_eq!(compose_pair('\u{C8E0}', '\u{11A7}'), None);
        assert_eq!(compose_pair('\u{AC01}', '\u{11A8}'), None);
        assert_eq!(compose_pair('\u{1100}', '\u{11A8}'), None);
    }

    #[test]
    fn the_fast_path_borrows_and_the_full_path_composes() {
        assert!(matches!(nfc(""), Cow::Borrowed("")));
        assert!(matches!(nfc("plain ascii"), Cow::Borrowed(_)));
        assert!(matches!(nfc("caf\u{E9} \u{4E2D}\u{6587} \u{D55C}\u{AE00}"), Cow::Borrowed(_)));
        assert!(matches!(nfc("cafe\u{0301}"), Cow::Owned(_)));
        assert_eq!(nfc("cafe\u{0301}"), "caf\u{E9}");
        assert_eq!(nfc("\u{1112}\u{1161}\u{11AB}\u{1100}\u{1173}\u{11AF}"), "\u{D55C}\u{AE00}");
        // Decomposed, reordered, composed: dot below first, then dot above.
        assert_eq!(nfc("\u{1E0A}\u{0323}"), "\u{1E0C}\u{0307}");
        // A singleton is replaced, an excluded composite decomposed.
        assert_eq!(nfc("\u{212B}"), "\u{C5}");
        assert_eq!(nfc("\u{0958}"), "\u{0915}\u{093C}");
        // A lower class between does not block: the cedilla (202) composes
        // with nothing here, and the acute (230) still reaches the `a`.
        assert_eq!(nfc("a\u{0327}\u{0301}"), "\u{E1}\u{0327}");
        // An equal class blocks: the second acute cannot pass the first.
        assert_eq!(nfc("e\u{0301}\u{0301}"), "\u{E9}\u{0301}");
        // A leading non-starter stands alone.
        assert_eq!(nfc("\u{0301}a"), "\u{0301}a");
        assert!(matches!(nfc("\u{0301}a"), Cow::Owned(_)));
        // Out of canonical order with `Yes` characters only still takes the full path.
        assert!(!is_nfc_quick("a\u{0301}"));
        assert!(!is_nfc_quick("\u{05B0}\u{05B1}\u{05B0}"));
    }

    /// Every column of every data line of `NormalizationTest.txt` 9.0.0 as
    /// a string.
    fn conformance_strings() -> Vec<String> {
        let path: PathBuf =
            [env!("CARGO_MANIFEST_DIR"), "..", "data", "ucd", "9.0.0", "NormalizationTest.txt"].iter().collect();
        let text = fs::read_to_string(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        let mut strings = Vec::new();
        for line in text.lines() {
            let content = line.split('#').next().unwrap_or("").trim();
            if content.is_empty() || content.starts_with('@') {
                continue;
            }
            for column in content.split(';').take(5) {
                strings.push(
                    column
                        .split_whitespace()
                        .map(|code| char::from_u32(u32::from_str_radix(code, 16).unwrap()).unwrap())
                        .collect(),
                );
            }
        }
        strings
    }

    #[test]
    fn the_fast_path_agrees_with_the_full_algorithm_over_the_conformance_file() {
        let strings = conformance_strings();
        assert_eq!(strings.len(), 18_722 * 5, "five columns of every data line");
        let mut borrowed = 0usize;
        for string in &strings {
            let fast = nfc(string);
            if matches!(fast, Cow::Borrowed(_)) {
                borrowed += 1;
            }
            assert_eq!(fast, nfc_full(string), "{string:?}");
        }
        assert!(borrowed > 0, "the fast path never fired");
    }
}

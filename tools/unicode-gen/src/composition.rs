//! The table kind `composition`: the primary composites of UAX #15 and the
//! `NFC_Quick_Check` property, from `UnicodeData.txt` and
//! `CompositionExclusions.txt`.
//!
//! A primary composite is a character whose single-step canonical
//! decomposition is a pair and which is not a full composition exclusion
//! (UAX #15, D107 and D108): not a singleton (a decomposition of one
//! character), not a non-starter decomposition (the character or the first
//! character of its decomposition has a combining class other than 0), and
//! not listed in `CompositionExclusions.txt`. Both derived sets are
//! computed here; the file lists them only as comments.
//!
//! `NFC_Quick_Check` (UAX #15, section 9) follows from the same sets: `No`
//! for every full composition exclusion, which never occurs in NFC;
//! `Maybe` for every character that can combine with the one before it,
//! the second of every primary composite pair and the Hangul vowel and
//! trailing jamo; `Yes` for everything else. `DerivedNormalizationProps.txt`
//! carries the same property, and the generated table was compared with it
//! and with the reference crate's table when it was first generated.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::emit::{Item, Table, run_items, runs, search_steps};
use crate::ucd::{self, Assigned};
use crate::{Failure, Inputs};

/// The Hangul vowel jamo, which combine with a leading jamo (The Unicode
/// Standard, chapter 3.12): `Maybe` under the quick check.
const HANGUL_VOWELS: std::ops::RangeInclusive<u32> = 0x1161..=0x1175;
/// The Hangul trailing jamo that combine with an LV syllable, the filler
/// U+11A7 left out: `Maybe` under the quick check.
const HANGUL_TRAILERS: std::ops::RangeInclusive<u32> = 0x11A8..=0x11C2;

/// Builds the table from `<ucd dir>/UnicodeData.txt` and
/// `<ucd dir>/CompositionExclusions.txt`.
pub fn generate(ucd_dir: &Path, version: &str, inputs: &mut Inputs) -> Result<Table, Failure> {
    let data_path = inputs.record(ucd_dir.join("UnicodeData.txt"))?;
    let entries = ucd::read_unicode_data(&data_path)?;
    let exclusions_path = inputs.record(ucd_dir.join("CompositionExclusions.txt"))?;
    let listed = ucd::read_code_points(&exclusions_path)?;

    let derived = Derived::from(&entries, &listed)?;
    let (quick_check_starts, quick_check_values) = runs(|code| derived.quick_check(code));
    let pairs: Vec<(u32, u32)> = derived.composites.keys().copied().collect();
    let composites: Vec<u32> = derived.composites.values().copied().collect();
    let mut items = vec![
        Item::Array {
            name: "COMPOSITION_PAIRS".to_string(),
            doc: "The canonical decomposition pairs of the primary composites, ascending.".to_string(),
            ty: "(char, char)".to_string(),
            values: pairs.iter().map(|(first, second)| format!("('\\u{{{first:X}}}', '\\u{{{second:X}}}')")).collect(),
            per_line: 5,
        },
        Item::Array {
            name: "COMPOSITES".to_string(),
            doc: "The primary composite of each pair, in the order of the pairs.".to_string(),
            ty: "char".to_string(),
            values: composites.iter().map(|code| format!("'\\u{{{code:X}}}'")).collect(),
            per_line: 8,
        },
    ];
    items.extend(run_items("NFC_QC", "`NFC_Quick_Check` value", &quick_check_starts, &quick_check_values));
    Ok(Table {
        version: version.to_string(),
        purpose: "The primary composites of canonical composition and the `NFC_Quick_Check` property of every \
                  code point."
            .to_string(),
        inputs: inputs.take(),
        notes: vec![
            format!(
                "Encoding of the composites: a sorted map. `COMPOSITION_PAIRS` holds the {} canonical \
                 decomposition pairs (first, second) of the primary composites, ascending in that order, and \
                 `COMPOSITES[i]` is the composite of pair `i`. A primary composite is a character whose \
                 single-step canonical decomposition in `UnicodeData.txt` is a pair and which is not a full \
                 composition exclusion: {} singletons, {} non-starter decompositions and the {} characters \
                 `CompositionExclusions.txt` lists are left out. Hangul syllables are not in the table: their \
                 composition is arithmetic and the runtime computes it.",
                pairs.len(),
                derived.singletons,
                derived.non_starter_decompositions,
                listed.len()
            ),
            format!(
                "Encoding of the quick check: a run table, as `tables_category.rs` describes it, with the \
                 value 0 for `Yes`, 1 for `Maybe` (the {} characters that can combine with the one before \
                 them: the second of every pair, the Hangul vowel jamo U+1161 to U+1175 and the trailing jamo \
                 U+11A8 to U+11C2) and 2 for `No` (the {} full composition exclusions); {} runs.",
                derived.maybe.len(),
                derived.excluded.len(),
                quick_check_starts.len()
            ),
            format!(
                "Lookup cost: one binary search over the pairs, at most {} comparisons, for a composite; one \
                 binary search over the run starts, at most {} comparisons, for the quick check.",
                search_steps(pairs.len()),
                search_steps(quick_check_starts.len())
            ),
        ],
        items,
    })
}

/// The sets UAX #15 derives from the two files.
struct Derived {
    /// The primary composites, keyed by the decomposition pair.
    composites: BTreeMap<(u32, u32), u32>,
    /// The full composition exclusions: `NFC_Quick_Check` `No`.
    excluded: BTreeSet<u32>,
    /// The characters that can combine with the one before them:
    /// `NFC_Quick_Check` `Maybe`.
    maybe: BTreeSet<u32>,
    /// How many of the exclusions are singletons, for the header.
    singletons: usize,
    /// How many of the exclusions are non-starter decompositions, for the
    /// header.
    non_starter_decompositions: usize,
}

impl Derived {
    fn from(entries: &[Assigned], listed: &[u32]) -> Result<Self, Failure> {
        let combining: BTreeMap<u32, u8> = entries.iter().map(|entry| (entry.code, entry.combining_class)).collect();
        let class = |code: u32| combining.get(&code).copied().unwrap_or(0);
        let listed_set: BTreeSet<u32> = listed.iter().copied().collect();
        let mut composites = BTreeMap::new();
        let mut excluded = BTreeSet::new();
        let mut singletons = 0usize;
        let mut non_starter_decompositions = 0usize;
        let mut decomposable = BTreeSet::new();
        for entry in entries.iter().filter(|entry| !entry.canonical_decomposition.is_empty()) {
            decomposable.insert(entry.code);
            match entry.canonical_decomposition[..] {
                [_] => {
                    singletons += 1;
                    excluded.insert(entry.code);
                }
                [first, second] => {
                    if entry.combining_class != 0 || class(first) != 0 {
                        non_starter_decompositions += 1;
                        excluded.insert(entry.code);
                    } else if listed_set.contains(&entry.code) {
                        excluded.insert(entry.code);
                    } else if let Some(other) = composites.insert((first, second), entry.code) {
                        return Err(Failure::new(format!(
                            "U+{first:04X} U+{second:04X} is the decomposition of both U+{other:04X} and U+{:04X}",
                            entry.code
                        )));
                    }
                }
                _ => {
                    return Err(Failure::new(format!(
                        "U+{:04X} has a single-step canonical decomposition of {} code points",
                        entry.code,
                        entry.canonical_decomposition.len()
                    )));
                }
            }
        }
        if let Some(code) = listed.iter().find(|code| !decomposable.contains(code)) {
            return Err(Failure::new(format!(
                "CompositionExclusions.txt lists U+{code:04X}, which has no canonical decomposition"
            )));
        }
        if let Some(code) = listed.iter().find(|code| !excluded.contains(code)) {
            return Err(Failure::new(format!("U+{code:04X} is listed as excluded but survived as a composite")));
        }
        let mut maybe: BTreeSet<u32> = composites.keys().map(|&(_, second)| second).collect();
        maybe.extend(HANGUL_VOWELS);
        maybe.extend(HANGUL_TRAILERS);
        if let Some(code) = maybe.iter().find(|code| excluded.contains(code)) {
            return Err(Failure::new(format!("U+{code:04X} is both excluded and a second of a pair")));
        }
        Ok(Self { composites, excluded, maybe, singletons, non_starter_decompositions })
    }

    /// The `NFC_Quick_Check` value of `code` as the run table encodes it:
    /// 0 `Yes`, 1 `Maybe`, 2 `No`.
    fn quick_check(&self, code: u32) -> u8 {
        if self.excluded.contains(&code) {
            return 2;
        }
        u8::from(self.maybe.contains(&code))
    }
}

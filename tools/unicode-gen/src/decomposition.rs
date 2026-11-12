//! The table kind `decomposition`: the full canonical decomposition and the
//! canonical combining class of every code point, from `UnicodeData.txt`.

use std::collections::BTreeMap;
use std::path::Path;

use crate::emit::{Item, Table, run_items, runs, search_steps};
use crate::ucd::{self, Assigned, LAST_CODE_POINT};
use crate::{Failure, Inputs};

/// The Hangul syllables, whose decomposition is arithmetic (The Unicode
/// Standard, chapter 3.12) and which the table therefore leaves out.
const HANGUL_SYLLABLES: std::ops::RangeInclusive<u32> = 0xAC00..=0xD7A3;

/// Builds the table from `<ucd dir>/UnicodeData.txt`.
pub fn generate(ucd_dir: &Path, version: &str, inputs: &mut Inputs) -> Result<Table, Failure> {
    let path = inputs.record(ucd_dir.join("UnicodeData.txt"))?;
    let entries = ucd::read_unicode_data(&path)?;

    let mut combining = vec![0u8; LAST_CODE_POINT as usize + 1];
    for entry in &entries {
        combining[entry.code as usize] = entry.combining_class;
    }
    let (combining_starts, combining_values) = runs(|code| combining[code as usize]);
    let full = full_decompositions(&entries)?;
    let (mut items, longest) = decomposition_items(&full)?;
    items.extend(run_items("COMBINING_CLASS", "canonical combining class", &combining_starts, &combining_values));
    Ok(Table {
        version: version.to_string(),
        purpose: "The full canonical decomposition and the canonical combining class of every code point.".to_string(),
        inputs: inputs.take(),
        notes: vec![
            format!(
                "Encoding of the decompositions: a sorted map. `DECOMPOSITION_CODES` holds the {} code points with \
                 a canonical decomposition, ascending; entry `i` decomposes to \
                 `DECOMPOSED[DECOMPOSITION_OFFSETS[i]..DECOMPOSITION_OFFSETS[i + 1]]`, at most {longest} code \
                 points. Each decomposition is the full one, the single-step mappings of `UnicodeData.txt` \
                 applied until none applies, so that a lookup needs no recursion; it is not reordered by combining \
                 class, which the normaliser does over the whole string. Hangul syllables (U+AC00 to U+D7A3) are \
                 not in the table: their decomposition is arithmetic and the runtime computes it.",
                full.len()
            ),
            format!(
                "Encoding of the combining classes: a run table, as `tables_category.rs` describes it, with the \
                 class as the value; {} runs. Most code points are class 0.",
                combining_starts.len()
            ),
            format!(
                "Lookup cost: one binary search over the codes, at most {} comparisons, for a decomposition; one \
                 binary search over the run starts, at most {} comparisons, for a combining class.",
                search_steps(full.len()),
                search_steps(combining_starts.len())
            ),
        ],
        items,
    })
}

/// The full canonical decomposition of every code point that has a mapping:
/// the single-step mappings applied until none applies. The standard bounds
/// the depth, so a mapping still expanding after eight rounds is a broken
/// input, as is a Hangul syllable with a mapping of its own.
fn full_decompositions(entries: &[Assigned]) -> Result<BTreeMap<u32, Vec<u32>>, Failure> {
    let mut single_step: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for entry in entries.iter().filter(|entry| !entry.canonical_decomposition.is_empty()) {
        if HANGUL_SYLLABLES.contains(&entry.code) {
            return Err(Failure::new(format!("U+{:04X} is a Hangul syllable with a decomposition", entry.code)));
        }
        single_step.insert(entry.code, entry.canonical_decomposition.clone());
    }
    let mut full = BTreeMap::new();
    for (&code, mapping) in &single_step {
        let mut expanded = mapping.clone();
        let mut depth = 0;
        loop {
            let next: Vec<u32> =
                expanded.iter().flat_map(|c| single_step.get(c).cloned().unwrap_or_else(|| vec![*c])).collect();
            if next == expanded {
                break;
            }
            expanded = next;
            depth += 1;
            if depth > 8 {
                return Err(Failure::new(format!("the decomposition of U+{code:04X} does not terminate")));
            }
        }
        full.insert(code, expanded);
    }
    Ok(full)
}

/// The four items of the sorted map, and the longest decomposition.
fn decomposition_items(full: &BTreeMap<u32, Vec<u32>>) -> Result<(Vec<Item>, usize), Failure> {
    let mut codes = Vec::with_capacity(full.len());
    let mut offsets = Vec::with_capacity(full.len() + 1);
    let mut pool: Vec<u32> = Vec::new();
    let mut longest = 0usize;
    for (&code, expanded) in full {
        codes.push(code);
        offsets.push(pool.len());
        pool.extend_from_slice(expanded);
        longest = longest.max(expanded.len());
    }
    offsets.push(pool.len());
    if pool.len() > usize::from(u16::MAX) {
        return Err(Failure::new(format!("{} decomposed code points do not fit u16 offsets", pool.len())));
    }
    let items = vec![
        Item::Const {
            name: "MAX_DECOMPOSITION_LEN".to_string(),
            doc: "The longest full canonical decomposition in the table, in code points.".to_string(),
            ty: "usize".to_string(),
            value: longest.to_string(),
        },
        Item::Array {
            name: "DECOMPOSITION_CODES".to_string(),
            doc: "The code points that have a canonical decomposition, ascending, Hangul syllables excepted."
                .to_string(),
            ty: "u32".to_string(),
            values: codes.iter().map(|code| format!("0x{code:X}")).collect(),
            per_line: 10,
        },
        Item::Array {
            name: "DECOMPOSITION_OFFSETS".to_string(),
            doc: "Where each code point's decomposition starts in `DECOMPOSED`; the next entry is where it ends."
                .to_string(),
            ty: "u16".to_string(),
            values: offsets.iter().map(ToString::to_string).collect(),
            per_line: 16,
        },
        Item::Array {
            name: "DECOMPOSED".to_string(),
            doc: "The full canonical decompositions, one after another.".to_string(),
            ty: "char".to_string(),
            values: pool.iter().map(|code| format!("'\\u{{{code:X}}}'")).collect(),
            per_line: 8,
        },
    ];
    Ok((items, longest))
}

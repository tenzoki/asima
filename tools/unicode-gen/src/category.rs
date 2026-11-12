//! The table kind `category`: the general category of every code point, from
//! `UnicodeData.txt`.

use std::path::Path;

use crate::emit::{Item, Table, run_items, runs, search_steps};
use crate::ucd::{self, LAST_CODE_POINT};
use crate::{Failure, Inputs};

/// The categories in the order of their index in the table. `Cn` is first so
/// that an unassigned code point, which `UnicodeData.txt` never lists, is the
/// value zero. The runtime's enum follows this order and its test checks it
/// against the `CATEGORIES` constant the table carries.
pub const CATEGORIES: [&str; 30] = [
    "Cn", "Cc", "Cf", "Co", "Cs", "Ll", "Lm", "Lo", "Lt", "Lu", "Mc", "Me", "Mn", "Nd", "Nl", "No", "Pc", "Pd", "Pe",
    "Pf", "Pi", "Po", "Ps", "Sc", "Sk", "Sm", "So", "Zl", "Zp", "Zs",
];

/// Builds the table from `<ucd dir>/UnicodeData.txt`.
pub fn generate(ucd_dir: &Path, version: &str, inputs: &mut Inputs) -> Result<Table, Failure> {
    let path = inputs.record(ucd_dir.join("UnicodeData.txt"))?;
    let entries = ucd::read_unicode_data(&path)?;
    let mut categories = vec![0u8; LAST_CODE_POINT as usize + 1];
    for entry in &entries {
        let index = CATEGORIES.iter().position(|name| name.as_bytes() == entry.category).ok_or_else(|| {
            Failure::new(format!("U+{:04X} has the unknown category {:?}", entry.code, entry.category))
        })?;
        categories[entry.code as usize] = index as u8;
    }
    let (starts, values) = runs(|code| categories[code as usize]);
    let mut items = vec![
        Item::Array {
            name: "CATEGORIES".to_string(),
            doc: "The abbreviation of the category at each index of the values below.".to_string(),
            ty: "&str".to_string(),
            values: CATEGORIES.iter().map(|name| format!("{name:?}")).collect(),
            per_line: 15,
        },
        Item::Array {
            name: "LATIN1".to_string(),
            doc: "The category index of each code point below U+0100, read directly.".to_string(),
            ty: "u8".to_string(),
            values: categories[..256].iter().map(ToString::to_string).collect(),
            per_line: 32,
        },
    ];
    items.extend(run_items("CATEGORY", "category index", &starts, &values));
    Ok(Table {
        version: version.to_string(),
        purpose: "The general category of every code point.".to_string(),
        inputs: inputs.take(),
        notes: vec![
            format!(
                "Encoding: a run table. `CATEGORY_STARTS` holds the first code point of each of the {} runs of \
                 equal category, ascending, and `CATEGORY_VALUES` the category index of each run; a run ends where \
                 the next starts, the last at U+10FFFF. `LATIN1` repeats the first 256 values for a direct read. \
                 Runs rather than a two-level trie because the table is read as source: {} entries of five bytes \
                 are a few kilobytes that fit the cache, and a diff shows a changed range as one line.",
                starts.len(),
                starts.len()
            ),
            format!(
                "Lookup cost: one index for a code point below U+0100, else one binary search over the starts, at \
                 most {} comparisons.",
                search_steps(starts.len())
            ),
        ],
        items,
    })
}

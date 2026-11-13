//! The table kind `grapheme`: the properties the extended grapheme cluster
//! rules of UAX #29 read, from `GraphemeBreakProperty.txt` (the
//! `Grapheme_Cluster_Break` property), `emoji-data.txt`
//! (`Extended_Pictographic`) and `DerivedCoreProperties.txt`
//! (`Indic_Conjunct_Break`, `InCB`), all three flat under the version's
//! directory as step 28 laid the files out.
//!
//! The three properties go into one run table, so that the runtime does one
//! binary search per character: the low four bits of a value are the
//! `Grapheme_Cluster_Break` index of [`CLUSTER_BREAKS`], the high four bits
//! the index of [`EXTRAS`], the second property a code point may carry
//! (`Extended_Pictographic`, or one `InCB` value). A code point with two
//! second properties, or with a second property beside a
//! `Grapheme_Cluster_Break` other than `Other`, would not fit the reference
//! crate's single category per code point either; the generator refuses it,
//! so that the encoding states a fact the inputs were checked for.

use std::path::Path;

use crate::emit::{Item, Table, run_items, runs, search_steps};
use crate::ucd::{self, LAST_CODE_POINT};
use crate::{Failure, Inputs};

/// The `Grapheme_Cluster_Break` values in the order of their index, the
/// property's default `Other` (`XX`, what the file omits) first. The
/// runtime's enum follows this order and its test checks it against the
/// `CLUSTER_BREAKS` constant the table carries.
pub const CLUSTER_BREAKS: [&str; 14] = [
    "Other",
    "CR",
    "LF",
    "Control",
    "Extend",
    "ZWJ",
    "Regional_Indicator",
    "Prepend",
    "SpacingMark",
    "L",
    "V",
    "T",
    "LV",
    "LVT",
];

/// The second property a code point may carry, `None` first.
pub const EXTRAS: [&str; 5] = ["None", "Extended_Pictographic", "InCB=Consonant", "InCB=Extend", "InCB=Linker"];

/// Builds the table from the three files under `<ucd dir>`.
pub fn generate(ucd_dir: &Path, version: &str, inputs: &mut Inputs) -> Result<Table, Failure> {
    let mut breaks = vec![0u8; LAST_CODE_POINT as usize + 1];
    let mut extras = vec![0u8; LAST_CODE_POINT as usize + 1];

    let path = inputs.record(ucd_dir.join("GraphemeBreakProperty.txt"))?;
    for line in ucd::read_property_lines(&path)? {
        let [value] = line.fields.as_slice() else {
            return Err(Failure::at(&path, line.number, "a line carries more than one field"));
        };
        let index = CLUSTER_BREAKS
            .iter()
            .position(|name| name == value)
            .ok_or_else(|| Failure::at(&path, line.number, &format!("unknown Grapheme_Cluster_Break value {value}")))?;
        for code in line.first..=line.last {
            if breaks[code as usize] != 0 {
                return Err(Failure::at(&path, line.number, &format!("U+{code:04X} is assigned twice")));
            }
            breaks[code as usize] = index as u8;
        }
    }

    let path = inputs.record(ucd_dir.join("emoji-data.txt"))?;
    let mut pictographic = 0usize;
    for line in ucd::read_property_lines(&path)? {
        if line.fields.as_slice() != ["Extended_Pictographic"] {
            continue;
        }
        for code in line.first..=line.last {
            set_extra(&mut extras, &breaks, code, 1, &path, line.number)?;
            pictographic += 1;
        }
    }
    if pictographic == 0 {
        return Err(Failure::new(format!("{}: no line assigns Extended_Pictographic", path.display())));
    }

    let path = inputs.record(ucd_dir.join("DerivedCoreProperties.txt"))?;
    let mut conjunct = 0usize;
    for line in ucd::read_property_lines(&path)? {
        let [property, value] = line.fields.as_slice() else { continue };
        if property != "InCB" {
            continue;
        }
        let extra = match value.as_str() {
            "Consonant" => 2,
            "Extend" => 3,
            "Linker" => 4,
            other => return Err(Failure::at(&path, line.number, &format!("unknown InCB value {other}"))),
        };
        for code in line.first..=line.last {
            set_extra(&mut extras, &breaks, code, extra, &path, line.number)?;
            conjunct += 1;
        }
    }
    if conjunct == 0 {
        return Err(Failure::new(format!("{}: no line assigns InCB", path.display())));
    }

    let (starts, values) = runs(|code| breaks[code as usize] | (extras[code as usize] << 4));
    let mut items = vec![
        Item::Array {
            name: "CLUSTER_BREAKS".to_string(),
            doc: "The `Grapheme_Cluster_Break` value at each index of the low four bits of the values below."
                .to_string(),
            ty: "&str".to_string(),
            values: CLUSTER_BREAKS.iter().map(|name| format!("{name:?}")).collect(),
            per_line: 7,
        },
        Item::Array {
            name: "EXTRAS".to_string(),
            doc: "The second property at each index of the high four bits of the values below.".to_string(),
            ty: "&str".to_string(),
            values: EXTRAS.iter().map(|name| format!("{name:?}")).collect(),
            per_line: 5,
        },
    ];
    items.extend(run_items("GRAPHEME", "grapheme properties", &starts, &values));
    Ok(Table {
        version: version.to_string(),
        purpose: "The properties of every code point that the extended grapheme cluster rules of UAX #29 read."
            .to_string(),
        inputs: inputs.take(),
        notes: vec![
            format!(
                "Encoding: a run table, as `tables_category.rs` describes it, with {} runs. The low four bits of a \
                 value index `CLUSTER_BREAKS`, the `Grapheme_Cluster_Break` property (`Other` is 0, the default of \
                 the code points `GraphemeBreakProperty.txt` omits); the high four bits index `EXTRAS`, the \
                 second property a code point may carry: `Extended_Pictographic` from `emoji-data.txt`, or one \
                 `Indic_Conjunct_Break` value from `DerivedCoreProperties.txt`. The generator checked that no \
                 code point carries two second properties, and that every second property stands on a code \
                 point whose `Grapheme_Cluster_Break` is `Other`, `Extend` or `ZWJ`.",
                starts.len()
            ),
            format!(
                "Lookup cost: one binary search over the starts, at most {} comparisons.",
                search_steps(starts.len())
            ),
        ],
        items,
    })
}

/// Records the second property `extra` of `code`, refusing a second one and
/// a combination the encoding does not promise (the module header).
fn set_extra(
    extras: &mut [u8],
    breaks: &[u8],
    code: u32,
    extra: u8,
    path: &Path,
    number: usize,
) -> Result<(), Failure> {
    let index = code as usize;
    if extras[index] != 0 {
        return Err(Failure::at(
            path,
            number,
            &format!("U+{code:04X} carries {} and {}", EXTRAS[usize::from(extras[index])], EXTRAS[usize::from(extra)]),
        ));
    }
    let cluster_break = CLUSTER_BREAKS[usize::from(breaks[index])];
    let compatible = match extra {
        // Extended_Pictographic and InCB=Consonant stand on base characters.
        1 | 2 => cluster_break == "Other",
        // InCB=Extend and InCB=Linker stand on marks and on the zero width joiner.
        _ => cluster_break == "Extend" || cluster_break == "ZWJ",
    };
    if !compatible {
        return Err(Failure::at(
            path,
            number,
            &format!(
                "U+{code:04X} carries {} beside Grapheme_Cluster_Break {cluster_break}",
                EXTRAS[usize::from(extra)]
            ),
        ));
    }
    extras[index] = extra;
    Ok(())
}

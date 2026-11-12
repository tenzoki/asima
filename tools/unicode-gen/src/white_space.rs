//! The table kind `white-space`: the `White_Space` property, from
//! `PropList.txt`.

use std::path::Path;

use crate::emit::{Table, run_items, runs, search_steps};
use crate::ucd;
use crate::{Failure, Inputs};

/// Builds the table from `<ucd dir>/PropList.txt`.
pub fn generate(ucd_dir: &Path, version: &str, inputs: &mut Inputs) -> Result<Table, Failure> {
    let path = inputs.record(ucd_dir.join("PropList.txt"))?;
    let ranges = ucd::read_prop_list(&path, "White_Space")?;
    let (starts, values) = runs(|code| u8::from(ranges.iter().any(|&(first, last)| (first..=last).contains(&code))));
    Ok(Table {
        version: version.to_string(),
        purpose: "The `White_Space` property of every code point.".to_string(),
        inputs: inputs.take(),
        notes: vec![
            format!(
                "Encoding: a run table, as `tables_category.rs` describes it, with the value 1 inside the property \
                 and 0 outside; {} runs.",
                starts.len()
            ),
            format!(
                "Lookup cost: one binary search over the starts, at most {} comparisons.",
                search_steps(starts.len())
            ),
        ],
        items: run_items("WHITE_SPACE", "membership", &starts, &values),
    })
}

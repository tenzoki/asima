//! The NFC normaliser against `NormalizationTest.txt` of Unicode 9.0.0
//! (`data/ucd/9.0.0/`), the version of the reference's normalisation crate
//! (the header of `runtime/src/unicode/nfc.rs` says how it was established).
//! Every data line of the file carries five columns, `c1` to `c5`, and the
//! file's conformance clause for NFC is
//!
//!     c2 == NFC(c1) == NFC(c2) == NFC(c3)
//!     c4 == NFC(c4) == NFC(c5)
//!
//! over all four parts, plus the invariant that every code point not
//! occurring in `c1` of Part 1 is unchanged under NFC. Both are checked
//! here; the test reads the file from `data/ucd/9.0.0/` and pins the line
//! count, so that a changed file is noticed.

use std::collections::HashSet;
use std::path::PathBuf;

use asima::unicode::nfc::nfc;

/// One data line: the five columns as strings, and the part it stands in.
struct Line {
    number: usize,
    part: usize,
    columns: [String; 5],
}

fn read_lines() -> Vec<Line> {
    let path: PathBuf =
        [env!("CARGO_MANIFEST_DIR"), "..", "data", "ucd", "9.0.0", "NormalizationTest.txt"].iter().collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let mut lines = Vec::new();
    let mut part = usize::MAX;
    for (index, line) in text.lines().enumerate() {
        let number = index + 1;
        let content = line.split('#').next().unwrap_or("").trim();
        if content.is_empty() {
            continue;
        }
        if let Some(rest) = content.strip_prefix("@Part") {
            part = rest.trim().parse().unwrap_or_else(|_| panic!("line {number}: a part number"));
            continue;
        }
        assert!(part != usize::MAX, "line {number}: a data line before the first part");
        let mut columns = content.split(';').map(|column| {
            column
                .split_whitespace()
                .map(|code| {
                    let code = u32::from_str_radix(code, 16).unwrap_or_else(|_| panic!("line {number}: {code:?}"));
                    char::from_u32(code).unwrap_or_else(|| panic!("line {number}: U+{code:04X} is no character"))
                })
                .collect::<String>()
        });
        let columns = std::array::from_fn(|i| columns.next().unwrap_or_else(|| panic!("line {number}: column {i}")));
        lines.push(Line { number, part, columns });
    }
    lines
}

#[test]
fn every_line_of_the_normalization_test_file_holds_and_the_rest_is_unchanged() {
    let lines = read_lines();
    assert_eq!(lines.len(), 18_722, "the data lines of NormalizationTest.txt 9.0.0");
    let mut per_part = [0usize; 4];
    let mut in_part_1 = HashSet::new();
    for line in &lines {
        let [c1, c2, c3, c4, c5] = &line.columns;
        assert_eq!(nfc(c1), *c2, "line {}: NFC(c1) != c2", line.number);
        assert_eq!(nfc(c2), *c2, "line {}: NFC(c2) != c2", line.number);
        assert_eq!(nfc(c3), *c2, "line {}: NFC(c3) != c2", line.number);
        assert_eq!(nfc(c4), *c4, "line {}: NFC(c4) != c4", line.number);
        assert_eq!(nfc(c5), *c4, "line {}: NFC(c5) != c4", line.number);
        per_part[line.part] += 1;
        if line.part == 1 {
            let mut chars = c1.chars();
            let c = chars.next().expect("a character in c1");
            assert!(chars.next().is_none(), "line {}: Part 1 lists one code point per line", line.number);
            in_part_1.insert(c);
        }
    }
    assert_eq!(per_part, [25, 16_894, 1_628, 175], "lines per part");
    let mut unchanged = 0usize;
    for code in 0..=0x10_FFFF_u32 {
        let Some(c) = char::from_u32(code) else { continue };
        if in_part_1.contains(&c) {
            continue;
        }
        let text = c.to_string();
        assert_eq!(nfc(&text), text, "U+{code:04X} is not in Part 1 and changes under NFC");
        unchanged += 1;
    }
    assert_eq!(unchanged + in_part_1.len(), 0x11_0000 - 0x800);
    println!(
        "nfc-conformance: {} lines passed (Part 0: {}, Part 1: {}, Part 2: {}, Part 3: {}); {unchanged} code points outside Part 1 unchanged",
        lines.len(),
        per_part[0],
        per_part[1],
        per_part[2],
        per_part[3]
    );
}

//! Readers of the Unicode Character Database files the table kinds take, in
//! the two formats UAX #44 fixes: `UnicodeData.txt` with its fifteen fields
//! ([`read_unicode_data`]), and the property files, one range and one or
//! more value fields per line ([`read_property_lines`], used for
//! `PropList.txt`, `GraphemeBreakProperty.txt`, `emoji-data.txt` and
//! `DerivedCoreProperties.txt`), and the one-code-point-per-line list of
//! `CompositionExclusions.txt` ([`read_code_points`]). A line the reader
//! cannot read is a [`Failure`] naming the file and the line.

use std::fs;
use std::path::Path;

use crate::Failure;

/// The last code point of the Unicode code space.
pub const LAST_CODE_POINT: u32 = 0x10_FFFF;

/// One assigned code point of `UnicodeData.txt`, with the fields the tables
/// take. A range the file writes as a `<..., First>` and `<..., Last>` pair
/// is expanded into one entry per code point.
#[derive(Debug, Clone)]
pub struct Assigned {
    /// The code point.
    pub code: u32,
    /// The general category, its two-letter abbreviation (field 2).
    pub category: [u8; 2],
    /// The canonical combining class (field 3).
    pub combining_class: u8,
    /// The canonical decomposition mapping (field 5), one step, empty when
    /// the character has none or only a compatibility mapping (a `<tag>`).
    pub canonical_decomposition: Vec<u32>,
}

/// Every assigned code point of a `UnicodeData.txt`, in file order, ranges
/// expanded.
pub fn read_unicode_data(path: &Path) -> Result<Vec<Assigned>, Failure> {
    let text = read(path)?;
    let mut entries = Vec::with_capacity(300_000);
    let mut range_start: Option<(u32, String)> = None;
    for (index, line) in text.lines().enumerate() {
        let number = index + 1;
        let fields: Vec<&str> = line.split(';').collect();
        if fields.len() != 15 {
            return Err(Failure::at(path, number, &format!("{} fields where UnicodeData.txt has 15", fields.len())));
        }
        let code = parse_code(fields[0]).map_err(|reason| Failure::at(path, number, &reason))?;
        let name = fields[1];
        let category = parse_category(fields[2]).map_err(|reason| Failure::at(path, number, &reason))?;
        let combining_class: u8 = fields[3]
            .parse()
            .map_err(|_| Failure::at(path, number, &format!("combining class {:?} is not a byte", fields[3])))?;
        let canonical_decomposition = if fields[5].is_empty() || fields[5].starts_with('<') {
            Vec::new()
        } else {
            fields[5]
                .split(' ')
                .map(parse_code)
                .collect::<Result<Vec<u32>, String>>()
                .map_err(|reason| Failure::at(path, number, &reason))?
        };
        if let Some(stem) = name.strip_suffix(", First>") {
            if range_start.is_some() {
                return Err(Failure::at(path, number, "a range starts inside a range"));
            }
            range_start = Some((code, stem.to_string()));
            continue;
        }
        if let Some(stem) = name.strip_suffix(", Last>") {
            let Some((first, first_stem)) = range_start.take() else {
                return Err(Failure::at(path, number, "a range ends without a start"));
            };
            if first_stem != stem || first > code {
                return Err(Failure::at(path, number, &format!("the range end {stem:?} does not match its start")));
            }
            if !canonical_decomposition.is_empty() {
                return Err(Failure::at(path, number, "a range carries a decomposition"));
            }
            for code in first..=code {
                entries.push(Assigned { code, category, combining_class, canonical_decomposition: Vec::new() });
            }
            continue;
        }
        entries.push(Assigned { code, category, combining_class, canonical_decomposition });
    }
    if range_start.is_some() {
        return Err(Failure::new(format!("{}: the file ends inside a range", path.display())));
    }
    Ok(entries)
}

/// One line of a property file: a code point range and the fields after it,
/// trimmed, the comment removed. `PropList.txt`, `GraphemeBreakProperty.txt`
/// and `emoji-data.txt` carry one field, the property or its value;
/// `DerivedCoreProperties.txt` carries two for `InCB` (the property and its
/// value) and one otherwise.
#[derive(Debug, Clone)]
pub struct PropertyLine {
    /// The first code point of the range.
    pub first: u32,
    /// The last code point of the range, equal to `first` for a single one.
    pub last: u32,
    /// The fields after the range, in order.
    pub fields: Vec<String>,
    /// The line number, for a failure the caller reports.
    pub number: usize,
}

/// Every data line of a property file, in file order.
pub fn read_property_lines(path: &Path) -> Result<Vec<PropertyLine>, Failure> {
    let text = read(path)?;
    let mut lines = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let number = index + 1;
        let content = line.split('#').next().unwrap_or("").trim();
        if content.is_empty() {
            continue;
        }
        let mut parts = content.split(';').map(str::trim);
        let range = parts.next().unwrap_or("");
        let fields: Vec<String> = parts.map(str::to_owned).collect();
        if fields.is_empty() {
            return Err(Failure::at(path, number, "no `;` between the range and the property"));
        }
        let (first, last) = match range.split_once("..") {
            Some((first, last)) => (first, last),
            None => (range, range),
        };
        let first = parse_code(first).map_err(|reason| Failure::at(path, number, &reason))?;
        let last = parse_code(last).map_err(|reason| Failure::at(path, number, &reason))?;
        if first > last {
            return Err(Failure::at(path, number, &format!("the range {range} runs backwards")));
        }
        lines.push(PropertyLine { first, last, fields, number });
    }
    Ok(lines)
}

/// The code point ranges a one-field property file assigns to `property`,
/// in file order. A property the file never names is a failure, because an
/// empty table would be a silent wrong answer.
pub fn read_prop_list(path: &Path, property: &str) -> Result<Vec<(u32, u32)>, Failure> {
    let ranges: Vec<(u32, u32)> = read_property_lines(path)?
        .iter()
        .filter(|line| line.fields.len() == 1 && line.fields[0] == property)
        .map(|line| (line.first, line.last))
        .collect();
    if ranges.is_empty() {
        return Err(Failure::new(format!("{}: no line assigns the property {property}", path.display())));
    }
    Ok(ranges)
}

/// Every code point of a file that lists one per line before an optional
/// comment, `CompositionExclusions.txt` among them, in file order. A file
/// that lists none is a failure, because an empty exclusion list would be a
/// silent wrong answer.
pub fn read_code_points(path: &Path) -> Result<Vec<u32>, Failure> {
    let text = read(path)?;
    let mut codes = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let content = line.split('#').next().unwrap_or("").trim();
        if content.is_empty() {
            continue;
        }
        if content.contains(char::is_whitespace) || content.contains(';') {
            return Err(Failure::at(path, index + 1, "more than one code point on the line"));
        }
        codes.push(parse_code(content).map_err(|reason| Failure::at(path, index + 1, &reason))?);
    }
    if codes.is_empty() {
        return Err(Failure::new(format!("{}: no line lists a code point", path.display())));
    }
    Ok(codes)
}

fn read(path: &Path) -> Result<String, Failure> {
    fs::read_to_string(path).map_err(|error| Failure::new(format!("{}: {error}", path.display())))
}

fn parse_code(text: &str) -> Result<u32, String> {
    let code = u32::from_str_radix(text, 16).map_err(|_| format!("{text:?} is not a hexadecimal code point"))?;
    if code > LAST_CODE_POINT {
        return Err(format!("{text} lies beyond U+10FFFF"));
    }
    Ok(code)
}

fn parse_category(text: &str) -> Result<[u8; 2], String> {
    let bytes = text.as_bytes();
    if bytes.len() == 2 && bytes[0].is_ascii_uppercase() && bytes[1].is_ascii_lowercase() {
        Ok([bytes[0], bytes[1]])
    } else {
        Err(format!("{text:?} is not a general category abbreviation"))
    }
}

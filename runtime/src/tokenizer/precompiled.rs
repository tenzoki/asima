//! The `Precompiled` normaliser: `SentencePiece`'s precompiled character map,
//! carried in `tokenizer.json` as base64 under `precompiled_charsmap`, read
//! and applied as the reference does it (`normalizers/precompiled.rs` of
//! `tokenizers==0.23.3`, over the crate `spm_precompiled` 0.1.4 that the
//! tag's `bindings/python/Cargo.lock` pins; both read 2026-11-13).
//!
//! **The blob** (`spm_precompiled`'s `parse` and `SentencePiece`'s
//! `normalizer.cc`): a little-endian `u32` with the byte size of the trie,
//! then the trie as that many bytes of little-endian `u32` units, then the
//! table of normalised strings as UTF-8, each entry ended by a NUL byte.
//! The trie is a darts-clone double array keyed by the UTF-8 bytes of the
//! source strings; a unit carries its label in the low eight bits, the
//! leaf flag in bit 8, and its offset in the bits above bit 9, shifted left
//! by eight more when bit 9 is set. A node's children stand at `base ^
//! byte`, where `base` is the node's position xor its offset; the value of
//! a key that ends at a node is the low 31 bits of the unit at `base`, an
//! offset into the table of normalised strings.
//!
//! **The lookup** ([`Precompiled::transform`]) is the reference's
//! `common_prefix_search` followed by `results[0]`: the trie is walked along
//! the bytes of the chunk, a NUL byte ends the walk, and the *first* key
//! that ends on the way, the shortest prefix of the chunk the map knows, is
//! the match, whatever longer keys the chunk would also match. The
//! replacement is the table entry from the value up to its NUL, and may be
//! empty, which deletes the chunk.
//!
//! **The application** ([`Precompiled::normalize`]) is the reference's
//! `Precompiled::normalize` step by step: the text is cut into extended
//! grapheme clusters ([`clusters`]); a cluster shorter than six bytes is
//! looked up whole and, when the map knows it, replaced as one; otherwise,
//! and for every cluster of six bytes or more, each character of the
//! cluster is looked up on its own and replaced when known, kept when not.
//! The reference's own comment calls this "weird" and "broken" and keeps it
//! because the XLM-R, mBART and Marian tokenizers depend on it; the
//! whole-cluster match replaces the *whole* cluster by the entry of its
//! shortest known prefix, so the lookup order above is part of the result
//! and is kept as it stands.
//!
//! **What is refused at load.** A blob the reference could not parse (fewer
//! than four bytes, a trie size the blob does not hold, a table that is not
//! UTF-8) is a format error, as it is there. Beyond the reference, the trie
//! is walked once at load and a unit that points outside the array, or an
//! entry offset that is not a character boundary of the table, is refused
//! too: the reference indexes without a check and would panic on such a
//! blob when a text reaches the bad unit, and a refusal that names the
//! fault at load is the same outcome without the panic. The walk visits
//! each child base once: darts-clone builds the array from a DAWG and lets
//! keys with a common suffix share one subtree, so the array is not a tree
//! and a walk over paths would repeat the shared subtrees (the model set's
//! blob reaches 28 831 units over far more paths). The trie size must be a
//! multiple of four, which the reference rounds down silently; the six
//! blobs of the model set are one blob (`normalizer_exact` compares every
//! model's), and it passes every check.

use std::fmt;

use crate::error::Error;
use crate::unicode::grapheme::clusters;

/// The character map, ready to apply.
#[derive(Clone, PartialEq, Eq)]
pub struct Precompiled {
    /// The double-array trie, one unit per entry.
    trie: Vec<u32>,
    /// The table of normalised strings, NUL-separated.
    normalized: String,
}

impl fmt::Debug for Precompiled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Precompiled")
            .field("trie_units", &self.trie.len())
            .field("normalized_bytes", &self.normalized.len())
            .finish()
    }
}

/// The longest chunk the whole-cluster lookup takes, in bytes: a cluster of
/// this length or more is looked up character by character.
const WHOLE_CLUSTER_LIMIT: usize = 6;

// The unit fields of a darts-clone double array, as `spm_precompiled` reads them.

fn has_leaf(unit: u32) -> bool {
    (unit >> 8) & 1 == 1
}

fn value(unit: u32) -> u32 {
    unit & 0x7FFF_FFFF
}

fn label(unit: u32) -> u32 {
    unit & (0x8000_0000 | 0xFF)
}

fn offset(unit: u32) -> u32 {
    (unit >> 10) << ((unit & (1 << 9)) >> 6)
}

impl Precompiled {
    /// The map from the base64 text of `precompiled_charsmap`.
    pub fn from_base64(text: &str) -> Result<Precompiled, Error> {
        Precompiled::from_blob(&decode_base64(text)?)
    }

    /// The map from the decoded blob.
    pub fn from_blob(blob: &[u8]) -> Result<Precompiled, Error> {
        let Some(size) = blob.get(..4) else {
            return Err(Error::format(format!("the charsmap has {} bytes, fewer than its size field", blob.len())));
        };
        let trie_bytes = u32::from_le_bytes([size[0], size[1], size[2], size[3]]) as usize;
        if !trie_bytes.is_multiple_of(4) {
            return Err(Error::format(format!("the charsmap's trie size {trie_bytes} is not a multiple of four")));
        }
        let Some(trie) = blob.get(4..4 + trie_bytes) else {
            return Err(Error::format(format!(
                "the charsmap's trie size {trie_bytes} exceeds the {} bytes after the size field",
                blob.len() - 4
            )));
        };
        let trie: Vec<u32> =
            trie.chunks_exact(4).map(|unit| u32::from_le_bytes([unit[0], unit[1], unit[2], unit[3]])).collect();
        let normalized = String::from_utf8(blob[4 + trie_bytes..].to_vec()).map_err(|error| {
            Error::format(format!("the charsmap's table of normalised strings is not UTF-8: {error}"))
        })?;
        let precompiled = Precompiled { trie, normalized };
        precompiled.check()?;
        Ok(precompiled)
    }

    /// Walks the whole trie once, each child base once: every unit a lookup
    /// can reach lies inside the array, and every entry offset is a
    /// character boundary of the table (the module header says why).
    fn check(&self) -> Result<(), Error> {
        let Some(&root) = self.trie.first() else {
            return Err(Error::format("the charsmap's trie is empty"));
        };
        let mut visited = vec![false; self.trie.len()];
        let mut pending = vec![offset(root) as usize];
        while let Some(base) = pending.pop() {
            let Some(seen) = visited.get_mut(base) else {
                return Err(Error::format(format!(
                    "the charsmap's trie points at unit {base} outside its {} units",
                    self.trie.len()
                )));
            };
            if std::mem::replace(seen, true) {
                continue;
            }
            for byte in 1..=255u32 {
                let position = base ^ byte as usize;
                let Some(&unit) = self.trie.get(position) else {
                    return Err(Error::format(format!(
                        "the charsmap's trie points at unit {position} outside its {} units",
                        self.trie.len()
                    )));
                };
                if label(unit) != byte {
                    continue;
                }
                let child = position ^ offset(unit) as usize;
                if has_leaf(unit) {
                    let Some(&leaf) = self.trie.get(child) else {
                        return Err(Error::format(format!(
                            "the charsmap's trie points at unit {child} outside its {} units",
                            self.trie.len()
                        )));
                    };
                    let entry = value(leaf) as usize;
                    if !self.normalized.is_char_boundary(entry) {
                        return Err(Error::format(format!(
                            "the charsmap's entry offset {entry} is not a character boundary of its {}-byte table",
                            self.normalized.len()
                        )));
                    }
                }
                pending.push(child);
            }
        }
        Ok(())
    }

    /// The normalised form of the shortest prefix of `chunk` the map knows,
    /// `None` when it knows none (the module header, "The lookup").
    #[must_use]
    pub fn transform(&self, chunk: &str) -> Option<&str> {
        let mut position = 0usize;
        let mut unit = self.trie[0];
        position ^= offset(unit) as usize;
        for &byte in chunk.as_bytes() {
            if byte == 0 {
                break;
            }
            position ^= usize::from(byte);
            // `check` walked every reachable unit, so the position is inside the array.
            unit = *self.trie.get(position)?;
            if label(unit) != u32::from(byte) {
                return None;
            }
            position ^= offset(unit) as usize;
            if has_leaf(unit) {
                let start = value(*self.trie.get(position)?) as usize;
                let rest = &self.normalized[start..];
                let end = rest.find('\0').unwrap_or(rest.len());
                return Some(&rest[..end]);
            }
        }
        None
    }

    /// `text` normalised as the reference's `Precompiled::normalize` does it
    /// (the module header, "The application").
    #[must_use]
    pub fn normalize(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut buffer = [0u8; 4];
        for (start, end) in clusters(text) {
            let cluster = &text[start..end];
            if cluster.len() < WHOLE_CLUSTER_LIMIT
                && let Some(replacement) = self.transform(cluster)
            {
                out.push_str(replacement);
                continue;
            }
            for c in cluster.chars() {
                match self.transform(c.encode_utf8(&mut buffer)) {
                    Some(replacement) => out.push_str(replacement),
                    None => out.push(c),
                }
            }
        }
        out
    }
}

/// The bytes of standard base64 with `=` padding (RFC 4648, section 4): the
/// length a multiple of four, no line breaks, no other character.
pub fn decode_base64(text: &str) -> Result<Vec<u8>, Error> {
    let bytes = text.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return Err(Error::format(format!("base64 text of {} characters, not a multiple of four", bytes.len())));
    }
    let padding = bytes.iter().rev().take_while(|&&b| b == b'=').count();
    if padding > 2 {
        return Err(Error::format("base64 text with more than two padding characters"));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for (index, quad) in bytes.chunks_exact(4).enumerate() {
        let last = index == bytes.len() / 4 - 1;
        let mut bits = 0u32;
        let mut digits = 0usize;
        for (column, &b) in quad.iter().enumerate() {
            let digit = match b {
                b'A'..=b'Z' => b - b'A',
                b'a'..=b'z' => b - b'a' + 26,
                b'0'..=b'9' => b - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                b'=' if last && column >= 4 - padding => continue,
                other => {
                    return Err(Error::format(format!(
                        "base64 text with the character {:?} at position {}",
                        char::from(other),
                        index * 4 + column
                    )));
                }
            };
            bits = (bits << 6) | u32::from(digit);
            digits += 1;
        }
        match digits {
            4 => out.extend_from_slice(&[(bits >> 16) as u8, (bits >> 8) as u8, bits as u8]),
            3 => out.extend_from_slice(&[(bits >> 10) as u8, (bits >> 2) as u8]),
            2 => out.push((bits >> 4) as u8),
            _ => return Err(Error::format("base64 text whose last group holds one digit")),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Code;

    #[test]
    fn base64_decodes_and_refuses() {
        assert_eq!(decode_base64("").unwrap(), b"");
        assert_eq!(decode_base64("TQ==").unwrap(), b"M");
        assert_eq!(decode_base64("TWE=").unwrap(), b"Ma");
        assert_eq!(decode_base64("TWFu").unwrap(), b"Man");
        assert_eq!(decode_base64("AAAAgAA=").unwrap(), [0, 0, 0, 0x80, 0]);
        assert_eq!(decode_base64("+/8=").unwrap(), [0xFB, 0xFF]);
        for bad in ["TQ=", "TQ=A", "T===", "TW F", "TQ.=", "====", "A==="] {
            let error = decode_base64(bad).unwrap_err();
            assert_eq!(error.code(), Code::Format, "{bad}");
        }
        assert!(decode_base64("TW F").unwrap_err().reason().contains("' ' at position 2"));
    }

    /// A unit of the double array from its fields.
    fn unit(label: u32, leaf: bool, offset: u32) -> u32 {
        assert!(offset < (1 << 22));
        label | (u32::from(leaf) << 8) | (offset << 10)
    }

    /// A trie over the keys `a` (entry 0, `X`), `ab` (entry 2, `YZ`) and
    /// `é` (entry 5, the empty string), laid out by hand: the root's
    /// children at base 0x100, those of `a` at 0x200, of `ab` at 0x300, of
    /// the lead byte of `é` at 0x400 and of `é` at 0x500.
    fn tiny_blob() -> Vec<u8> {
        let mut units = vec![0u32; 0x600];
        units[0] = unit(0, false, 0x100);
        units[0x161] = unit(0x61, true, 0x161 ^ 0x200);
        units[0x200] = 0x8000_0000;
        units[0x262] = unit(0x62, true, 0x262 ^ 0x300);
        units[0x300] = 0x8000_0000 | 2;
        units[0x1C3] = unit(0xC3, false, 0x1C3 ^ 0x400);
        units[0x4A9] = unit(0xA9, true, 0x4A9 ^ 0x500);
        units[0x500] = 0x8000_0000 | 5;
        blob(&units, b"X\0YZ\0\0")
    }

    fn blob(units: &[u32], normalized: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&((units.len() * 4) as u32).to_le_bytes());
        for unit in units {
            out.extend_from_slice(&unit.to_le_bytes());
        }
        out.extend_from_slice(normalized);
        out
    }

    #[test]
    fn the_lookup_takes_the_shortest_known_prefix() {
        let map = Precompiled::from_blob(&tiny_blob()).expect("a well-formed blob");
        assert_eq!(map.transform("a"), Some("X"));
        assert_eq!(map.transform("ab"), Some("X"));
        assert_eq!(map.transform("abc"), Some("X"));
        assert_eq!(map.transform("b"), None);
        assert_eq!(map.transform("\u{E9}"), Some(""));
        assert_eq!(map.transform("\u{E8}"), None);
        assert_eq!(map.transform(""), None);
        assert_eq!(map.transform("\0a"), None);
        assert_eq!(format!("{map:?}"), "Precompiled { trie_units: 1536, normalized_bytes: 6 }");
    }

    #[test]
    fn normalisation_goes_per_cluster_then_per_character() {
        let map = Precompiled::from_blob(&tiny_blob()).expect("a well-formed blob");
        assert_eq!(map.normalize(""), "");
        assert_eq!(map.normalize("ab"), "Xb");
        assert_eq!(map.normalize("b\u{E9}b"), "bb");
        // The cluster `a` + acute is three bytes, so it is looked up whole, and
        // its shortest known prefix `a` decides: the whole cluster becomes `X`
        // and the acute is gone. That is the reference's behaviour (the
        // module header, "The application").
        assert_eq!(map.normalize("a\u{0301}"), "X");
        // A cluster of six bytes or more skips the whole-cluster lookup: the
        // cluster `a` + three marks is nine bytes, so its characters are looked
        // up one by one, `a` is replaced and the marks stay.
        assert_eq!(map.normalize("a\u{0301}\u{0302}\u{0303}"), "X\u{0301}\u{0302}\u{0303}");
        // Four bytes: looked up whole, and the known prefix `é` maps to the
        // empty string, which deletes the acute with it.
        assert_eq!(map.normalize("\u{E9}\u{0301}"), "");
        // Six bytes: one by one, so only `é` is deleted.
        assert_eq!(map.normalize("\u{E9}\u{0301}\u{0302}"), "\u{0301}\u{0302}");
    }

    #[test]
    fn a_malformed_blob_is_refused_by_name() {
        let refuse = |blob: &[u8]| {
            let error = Precompiled::from_blob(blob).unwrap_err();
            assert_eq!(error.code(), Code::Format);
            error.reason().to_owned()
        };
        assert!(refuse(&[1, 2]).contains("fewer than its size field"));
        assert!(refuse(&[6, 0, 0, 0, 1, 2, 3, 4, 5, 6]).contains("not a multiple of four"));
        assert!(refuse(&[8, 0, 0, 0, 1, 2, 3, 4]).contains("exceeds the 4 bytes"));
        assert!(refuse(&[0, 0, 0, 0]).contains("trie is empty"));
        assert!(refuse(&blob(&[0], &[0xFF])).contains("not UTF-8"));
        // The root's children would stand beyond the array.
        assert!(refuse(&blob(&[unit(0, false, 0x100)], b"")).contains("outside its 1 units"));
        // An entry offset inside a two-byte character.
        let mut units = vec![0u32; 0x300];
        units[0] = unit(0, false, 0x100);
        units[0x161] = unit(0x61, true, 0x161 ^ 0x200);
        units[0x200] = 0x8000_0000 | 1;
        assert!(refuse(&blob(&units, "\u{E9}\0".as_bytes())).contains("not a character boundary"));
        // A child base beyond the array, reached through a leaf node.
        let mut units = vec![0u32; 0x200];
        units[0] = unit(0, false, 0x100);
        units[0x161] = unit(0x61, true, 0x161 ^ 0x400);
        assert!(refuse(&blob(&units, b"")).contains("unit 1024 outside its 512 units"));
    }

    /// Two nodes whose children share one base, as darts-clone lays out
    /// keys with a common suffix: the walk at load visits the base once and
    /// the lookup follows either path.
    #[test]
    fn a_shared_subtree_is_accepted() {
        let mut units = vec![0u32; 0x300];
        units[0] = unit(0, false, 0x100);
        // `a` and `b` both continue at base 0x200, where `c` ends a key.
        units[0x161] = unit(0x61, false, 0x161 ^ 0x200);
        units[0x162] = unit(0x62, false, 0x162 ^ 0x200);
        units[0x263] = unit(0x63, true, 0x263 ^ 0x200);
        units[0x200] = 0x8000_0000;
        let map = Precompiled::from_blob(&blob(&units, b"Z\0")).expect("a shared subtree");
        assert_eq!(map.transform("ac"), Some("Z"));
        assert_eq!(map.transform("bc"), Some("Z"));
        assert_eq!(map.transform("c"), None);
    }
}

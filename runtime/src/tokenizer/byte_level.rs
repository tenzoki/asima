//! The `ByteLevel` stage of the reference
//! (`tokenizers/src/pre_tokenizers/byte_level.rs` of `tokenizers==0.23.3`),
//! which serves as pre-tokeniser, post-processor and decoder.
//!
//! **The byte-to-character table.** The 256 byte values are mapped to 256
//! characters so that a BPE vocabulary can hold any byte as a printable
//! string: the 188 bytes of the printable ASCII range (`!` to `~`) and of
//! the Latin-1 ranges U+00A1 to U+00AC and U+00AE to U+00FF stand for
//! themselves, and the 68 others (the controls, the space, U+007F to U+00A0
//! and the soft hyphen U+00AD) take U+0100 onwards in byte order, so that a
//! space is `Ġ` (U+0120) and a line feed `Ċ` (U+010A). [`BYTE_TO_CHAR`] is
//! that table as the reference's `bytes_char` builds it, and
//! [`char_to_byte`] its inverse.
//!
//! **As a pre-tokeniser** the stage maps each piece's UTF-8 bytes through
//! the table, after prepending a space to a piece that does not start with
//! one when `add_prefix_space` is set. The reference's `use_regex` splits
//! the piece with the GPT-2 pattern first; the files of the model set set it
//! to `false` and split through a `Split` stage before this one, and
//! `use_regex: true` is refused at load. **As a post-processor** the stage
//! changes nothing the runtime returns: `trim_offsets` moves the offsets
//! of the tokens, which the runtime does not keep, and it adds no token.
//! **As a decoder** ([`decode`]) each token's characters are mapped back to
//! bytes, a token with a character outside the table contributing its own
//! bytes, and the bytes are read as UTF-8 with the replacement character
//! for what is not.

use super::Piece;

/// The character each byte value maps to.
pub static BYTE_TO_CHAR: [char; 256] = byte_to_char_table();

/// The byte value of each character below U+0144, or none.
static CHAR_TO_BYTE: [Option<u8>; MAPPED_CHARS] = char_to_byte_table();

/// One past the highest mapped character: 188 bytes stand for themselves
/// below U+0100, the other 68 take U+0100 to U+0143.
const MAPPED_CHARS: usize = 0x144;

const fn stands_for_itself(byte: u8) -> bool {
    matches!(byte, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF)
}

const fn byte_to_char_table() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut shifted = 0u32;
    let mut byte = 0usize;
    while byte < 256 {
        let code = if stands_for_itself(byte as u8) {
            byte as u32
        } else {
            shifted += 1;
            0xFF + shifted
        };
        // Every code is below U+0144, a character.
        table[byte] = match char::from_u32(code) {
            Some(c) => c,
            None => unreachable!(),
        };
        byte += 1;
    }
    table
}

const fn char_to_byte_table() -> [Option<u8>; MAPPED_CHARS] {
    let mut table = [None; MAPPED_CHARS];
    let mut byte = 0usize;
    while byte < 256 {
        table[BYTE_TO_CHAR[byte] as usize] = Some(byte as u8);
        byte += 1;
    }
    table
}

/// The byte value a character of the table stands for; `None` for every
/// other character.
#[must_use]
pub fn char_to_byte(c: char) -> Option<u8> {
    CHAR_TO_BYTE.get(c as usize).copied().flatten()
}

/// `text` with every byte mapped through the table, appended to `out`.
pub fn map_bytes(text: &str, out: &mut String) {
    out.reserve(text.len() * 2);
    out.extend(text.bytes().map(|byte| BYTE_TO_CHAR[usize::from(byte)]));
}

/// The text of `tokens`, each mapped back to bytes: the reference's
/// `decode_chain`.
#[must_use]
pub fn decode(tokens: &[&str]) -> String {
    let mut bytes = Vec::with_capacity(tokens.iter().map(|token| token.len()).sum());
    for token in tokens {
        append_bytes(token, &mut bytes);
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// The bytes one token stands for, appended to `out`: its characters
/// mapped back through the table, or its own UTF-8 bytes when one of its
/// characters is outside the table.
pub fn append_bytes(token: &str, out: &mut Vec<u8>) {
    let start = out.len();
    for c in token.chars() {
        let Some(byte) = char_to_byte(c) else {
            out.truncate(start);
            out.extend_from_slice(token.as_bytes());
            return;
        };
        out.push(byte);
    }
}

/// The stage, with the file's three options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByteLevel {
    /// Prepend a space to a piece that does not start with one.
    pub add_prefix_space: bool,
    /// Trim the offsets of the tokens, which the runtime does not keep.
    pub trim_offsets: bool,
    /// Split with the GPT-2 pattern first; refused at load as a pre-tokeniser.
    pub use_regex: bool,
}

impl ByteLevel {
    /// Appends the piece `text` becomes to `out`: its bytes mapped, after
    /// the optional prefix space. An empty piece gives nothing, as the
    /// reference drops an empty split.
    pub fn split(&self, text: &str, leading: bool, out: &mut Vec<Piece>) {
        let mut mapped = String::new();
        if self.add_prefix_space && !text.starts_with(' ') {
            mapped.push(BYTE_TO_CHAR[usize::from(b' ')]);
        }
        map_bytes(text, &mut mapped);
        if !mapped.is_empty() {
            out.push(Piece { text: mapped, leading });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mapped(text: &str) -> String {
        let mut out = String::new();
        map_bytes(text, &mut out);
        out
    }

    #[test]
    fn the_table_is_the_references() {
        assert_eq!(BYTE_TO_CHAR[usize::from(b'!')], '!');
        assert_eq!(BYTE_TO_CHAR[usize::from(b'~')], '~');
        assert_eq!(BYTE_TO_CHAR[0xA1], '\u{A1}');
        assert_eq!(BYTE_TO_CHAR[0xFF], '\u{FF}');
        assert_eq!(BYTE_TO_CHAR[0], '\u{100}');
        assert_eq!(BYTE_TO_CHAR[usize::from(b'\t')], '\u{109}');
        assert_eq!(BYTE_TO_CHAR[usize::from(b'\n')], '\u{10A}');
        assert_eq!(BYTE_TO_CHAR[usize::from(b' ')], '\u{120}');
        assert_eq!(BYTE_TO_CHAR[0x7F], '\u{121}');
        assert_eq!(BYTE_TO_CHAR[0xA0], '\u{142}');
        assert_eq!(BYTE_TO_CHAR[0xAD], '\u{143}');
        // 256 distinct characters, every one below U+0144, and the inverse holds.
        let mut seen = [false; MAPPED_CHARS];
        for byte in 0..=u8::MAX {
            let c = BYTE_TO_CHAR[usize::from(byte)];
            assert!(!seen[c as usize], "{c:?} twice");
            seen[c as usize] = true;
            assert_eq!(char_to_byte(c), Some(byte));
        }
        assert_eq!(seen.iter().filter(|&&seen| seen).count(), 256);
        for c in [' ', '\n', '\u{80}', '\u{AD}', '\u{144}', '\u{4E2D}', '\u{10FFFF}'] {
            assert_eq!(char_to_byte(c), None, "{c:?}");
        }
    }

    #[test]
    fn mapping_and_decoding_round_trip() {
        assert_eq!(mapped("Hello my friend"), "Hello\u{120}my\u{120}friend");
        assert_eq!(mapped("i\u{2B62}j"), "i\u{E2}\u{143}\u{A2}j");
        assert_eq!(mapped(""), "");
        let samples = ["", "Hello my friend, how is your day going?", "i\u{2B62}j", "\u{1F600}\u{200D}\u{1F600}\n\t\0"];
        for sample in samples {
            assert_eq!(decode(&[mapped(sample).as_str()]), sample);
            let tokens: Vec<String> = mapped(sample).chars().map(String::from).collect();
            let tokens: Vec<&str> = tokens.iter().map(String::as_str).collect();
            assert_eq!(decode(&tokens), sample);
        }
        // The reference's `decode_chain` of separate tokens, and a token outside the table.
        assert_eq!(decode(&["Hello", "\u{120}my", "\u{120}friend", ",", "?"]), "Hello my friend,?");
        assert_eq!(decode(&["Hello", "\u{120}there", "\u{120}", "[PA D]"]), "Hello there [PA D]");
        // Bytes that are not UTF-8 become the replacement character.
        assert_eq!(decode(&["\u{E2}", "x"]), "\u{FFFD}x");
    }

    #[test]
    fn the_pre_tokeniser_maps_each_piece_and_may_prepend_a_space() {
        let plain = ByteLevel { add_prefix_space: false, trim_offsets: false, use_regex: false };
        let mut out = Vec::new();
        plain.split("Hello", true, &mut out);
        plain.split(" there", false, &mut out);
        plain.split("", false, &mut out);
        assert_eq!(
            out,
            [
                Piece { text: "Hello".to_owned(), leading: true },
                Piece { text: "\u{120}there".to_owned(), leading: false }
            ]
        );
        let prefixed = ByteLevel { add_prefix_space: true, trim_offsets: true, use_regex: false };
        let mut out = Vec::new();
        prefixed.split("Hello", true, &mut out);
        prefixed.split(" there", false, &mut out);
        prefixed.split("", false, &mut out);
        let texts: Vec<&str> = out.iter().map(|piece| piece.text.as_str()).collect();
        assert_eq!(texts, ["\u{120}Hello", "\u{120}there", "\u{120}"]);
    }
}

//! The `Metaspace` pre-tokeniser of the reference
//! (`tokenizers/src/pre_tokenizers/metaspace.rs` of `tokenizers==0.23.3`).
//! On each piece it receives: every space (U+0020 alone, not the other
//! white space) becomes the replacement character, the character is
//! prepended by the scheme, and, with `split`, the piece is cut before
//! every occurrence of the character, each occurrence staying with what
//! follows it (the reference's `MergedWithNext`); without `split` the piece
//! goes on whole.
//!
//! **The prepend schemes.** `always` prepends to every piece that does not
//! already begin with the character; `never` prepends nothing; `first`
//! prepends only to a piece whose original offset is 0, which the reference
//! reads off the alignment of the piece to the input. This module gets the
//! same fact as [`Piece::leading`]: the piece begins where the input
//! begins, with no added token and no removed white space before it. One
//! reading of the reference's alignment is carried over without a file to
//! check it against: a normaliser that removes or expands the first
//! character leaves the piece's original offset at 0, so `leading` stays
//! true through normalisation.
//!
//! **The two spellings of the file.** The current one is `replacement`,
//! `prepend_scheme` and `split`; the older one, written before the scheme
//! existed, is `replacement`, `add_prefix_space` and a `str_rep` the
//! reference reads and discards. The reference's reader (its `Deserialize`)
//! settles what the older spelling means: `prepend_scheme` absent is
//! `always`, `split` absent is `true`, and `add_prefix_space: false`
//! demands a `prepend_scheme` of `never` beside it, refusing the file
//! otherwise. So `add_prefix_space: true` without a scheme, the spelling in
//! the files of sat-3l-sm (with `str_rep`), multilingual-e5-base,
//! xlm-roberta-base-mapa_coarse-ner and bge-m3 (read 2026-11-13 under
//! `models/`), is `always` with `split`, the same stage the files of
//! snowflake-arctic-embed-m-v2.0 and bge-m3-zeroshot-v2.0-c spell out as
//! `prepend_scheme: always`; [`super::file`] applies these rules.

use super::Piece;

/// Where the replacement character is prepended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrependScheme {
    /// To every piece.
    Always,
    /// To the piece that begins where the input begins.
    First,
    /// Nowhere.
    Never,
}

/// The stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Metaspace {
    /// The character that stands for a space.
    pub replacement: char,
    /// Where it is prepended.
    pub prepend_scheme: PrependScheme,
    /// Whether the piece is cut before each occurrence.
    pub split: bool,
}

impl Metaspace {
    /// Appends the pieces of `text` to `out`; `leading` says whether `text`
    /// begins where the input begins.
    pub fn split(&self, text: &str, leading: bool, out: &mut Vec<Piece>) {
        if text.is_empty() {
            return;
        }
        let mut marker = [0u8; 4];
        let marker = self.replacement.encode_utf8(&mut marker);
        let mut replaced = text.replace(' ', marker);
        let prepend = match self.prepend_scheme {
            PrependScheme::Always => !replaced.starts_with(self.replacement),
            PrependScheme::First => leading && !replaced.starts_with(self.replacement),
            PrependScheme::Never => false,
        };
        if prepend {
            replaced.insert(0, self.replacement);
        }
        if !self.split {
            out.push(Piece { text: replaced, leading });
            return;
        }
        let mut start = 0;
        for (offset, c) in replaced.char_indices() {
            if c == self.replacement && offset > start {
                out.push(Piece { text: replaced[start..offset].to_owned(), leading: leading && start == 0 });
                start = offset;
            }
        }
        out.push(Piece { text: replaced[start..].to_owned(), leading: leading && start == 0 });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stage(prepend_scheme: PrependScheme, split: bool) -> Metaspace {
        Metaspace { replacement: '▁', prepend_scheme, split }
    }

    fn pieces(stage: Metaspace, text: &str, leading: bool) -> Vec<(String, bool)> {
        let mut out = Vec::new();
        stage.split(text, leading, &mut out);
        out.into_iter().map(|piece| (piece.text, piece.leading)).collect()
    }

    fn texts(stage: Metaspace, text: &str, leading: bool) -> Vec<String> {
        pieces(stage, text, leading).into_iter().map(|(text, _)| text).collect()
    }

    #[test]
    fn the_references_basic_cases() {
        let always = stage(PrependScheme::Always, true);
        assert_eq!(texts(always, "Hey friend!", true), ["▁Hey", "▁friend!"]);
        assert_eq!(texts(always, "Hey   friend!", true), ["▁Hey", "▁", "▁", "▁friend!"]);
        // A leading space is the marker, merged with what follows: one piece.
        assert_eq!(texts(always, " Hey", true), ["▁Hey"]);
        assert_eq!(texts(always, "  Hey", true), ["▁", "▁Hey"]);
        assert_eq!(texts(always, "▁Hey", true), ["▁Hey"]);
        assert_eq!(texts(always, "Hey ", true), ["▁Hey", "▁"]);
        assert_eq!(texts(always, " ", true), ["▁"]);
        assert!(texts(always, "", true).is_empty());
        // Only the space is replaced: a tab and a no-break space stay.
        assert_eq!(texts(always, "a\tb\u{A0}c", true), ["▁a\tb\u{A0}c"]);
        // `always` prepends whether or not the piece is leading.
        assert_eq!(texts(always, "world", false), ["▁world"]);
    }

    #[test]
    fn the_prepend_variants() {
        let never = stage(PrependScheme::Never, true);
        assert_eq!(texts(never, "Hey friend!", true), ["Hey", "▁friend!"]);
        assert_eq!(texts(never, " Hey", true), ["▁Hey"]);
        let first = stage(PrependScheme::First, true);
        assert_eq!(
            pieces(first, "Hey my friend", true),
            [("▁Hey".to_owned(), true), ("▁my".to_owned(), false), ("▁friend".to_owned(), false)]
        );
        // A piece that does not begin where the input begins (after an added
        // token, or after removed white space) gets no marker.
        assert_eq!(texts(first, "how are you", false), ["how", "▁are", "▁you"]);
        assert_eq!(texts(first, " you", false), ["▁you"]);
    }

    #[test]
    fn without_split_the_piece_goes_on_whole() {
        // The reference's `non_legacy_meta_space` with `First` and no split.
        let first = stage(PrependScheme::First, false);
        assert_eq!(pieces(first, "Hey my friend ", true), [("▁Hey▁my▁friend▁".to_owned(), true)]);
        assert_eq!(pieces(first, "how▁are you", false), [("how▁are▁you".to_owned(), false)]);
        let always = stage(PrependScheme::Always, false);
        assert_eq!(texts(always, "Hey my friend", true), ["▁Hey▁my▁friend"]);
    }

    #[test]
    fn another_replacement_character() {
        let underscore = Metaspace { replacement: '_', prepend_scheme: PrependScheme::Always, split: true };
        assert_eq!(texts(underscore, "a b", true), ["_a", "_b"]);
        assert_eq!(texts(underscore, "a▁b", true), ["_a▁b"]);
    }
}

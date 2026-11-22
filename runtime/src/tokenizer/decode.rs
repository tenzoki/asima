//! Ids back to text, as the reference's `TokenizerImpl::decode`
//! (`tokenizers/src/tokenizer/mod.rs` of `tokenizers==0.23.3`) does it:
//! each id becomes its string, an added token's content first (the
//! normalised content for a token matched after normalisation) and the
//! model's entry otherwise, an id neither knows is passed over, and with
//! `skip_special_tokens` every string that is a special token's content is
//! left out. The strings then go through the decoder stage: the byte-level
//! decoder maps them back to bytes ([`super::byte_level::decode`]); without
//! a decoder they are joined with a space. The `WordPiece` and `Metaspace`
//! decoders are read and kept but not applied: the models that carry them
//! are encoders, which return no text, and decoding through one is an
//! error naming it.
//!
//! **Streaming** (plan step 46). Generation returns its text piece by
//! piece, one or more ids at a time, and the pieces joined must be the
//! text [`Tokenizer::decode`] gives for all the ids at once. A byte-level
//! token can end inside a character, so a piece cannot be decoded on its
//! own: [`DecodeStream`] keeps the bytes of an incomplete UTF-8 sequence at
//! the end and returns them with the piece that completes them. A sequence
//! that can no longer become valid is the replacement character at once,
//! one per maximal invalid part as `String::from_utf8_lossy` writes them,
//! and [`DecodeStream::finish`] writes the bytes still held the same way.
//! Only the byte-level decoder streams: it is the decoder of both
//! generative models, and the space-joining fallback would need a rule for
//! where one piece ends that the reference does not state.

use super::{Decoder, Tokenizer, byte_level};
use crate::error::Error;

impl Tokenizer {
    /// The text of `ids`; with `skip_special_tokens`, without the special
    /// tokens among them.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, Error> {
        let tokens = self.tokens_of(ids, skip_special_tokens);
        match &self.decoder {
            Some(Decoder::ByteLevel(_)) => Ok(byte_level::decode(&tokens)),
            Some(other) => Err(not_applied(other)),
            None => Ok(tokens.join(" ")),
        }
    }

    /// The text the ids of the next piece complete, given what `stream`
    /// holds from the pieces before: the same text as [`decode`] over all
    /// the ids so far, cut where each piece ends, less an incomplete
    /// character at the end, which a later piece or
    /// [`DecodeStream::finish`] returns. Refused for a tokenizer without
    /// the byte-level decoder.
    ///
    /// [`decode`]: Tokenizer::decode
    pub fn decode_piece(&self, stream: &mut DecodeStream, ids: &[u32]) -> Result<String, Error> {
        match &self.decoder {
            Some(Decoder::ByteLevel(_)) => {}
            Some(other) => return Err(not_applied(other)),
            None => {
                return Err(Error::unsupported(
                    "decoding piece by piece needs the decoder `ByteLevel`, and the file has none",
                ));
            }
        }
        for token in self.tokens_of(ids, stream.skip_special_tokens) {
            byte_level::append_bytes(token, &mut stream.pending);
        }
        Ok(stream.take_complete())
    }

    /// The strings of `ids` (the module header).
    fn tokens_of(&self, ids: &[u32], skip_special_tokens: bool) -> Vec<&str> {
        let mut tokens: Vec<&str> = Vec::with_capacity(ids.len());
        for &id in ids {
            let Some(token) = self.added.id_to_token(id).or_else(|| self.model.id_to_token(id)) else { continue };
            if skip_special_tokens && self.added.is_special(token) {
                continue;
            }
            tokens.push(token);
        }
        tokens
    }
}

/// The error for a decoder that is read but not applied.
fn not_applied(decoder: &Decoder) -> Error {
    let name = match decoder {
        Decoder::WordPiece { .. } => "WordPiece",
        Decoder::Metaspace(_) => "Metaspace",
        Decoder::ByteLevel(_) => "ByteLevel",
    };
    Error::unsupported(format!("decoding through the decoder `{name}` is not supported"))
}

/// The state of one decoding piece by piece: the bytes of a character
/// whose last bytes have not come yet.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DecodeStream {
    skip_special_tokens: bool,
    pending: Vec<u8>,
}

impl DecodeStream {
    /// A stream that decodes as [`Tokenizer::decode`] with
    /// `skip_special_tokens`.
    #[must_use]
    pub fn new(skip_special_tokens: bool) -> DecodeStream {
        DecodeStream { skip_special_tokens, pending: Vec::new() }
    }

    /// Whether bytes of an incomplete character are held.
    #[must_use]
    pub fn is_holding(&self) -> bool {
        !self.pending.is_empty()
    }

    /// The text of the bytes still held, the replacement character for an
    /// incomplete character at the end: what [`Tokenizer::decode`] writes
    /// for a sequence that ends there.
    #[must_use]
    pub fn finish(self) -> String {
        String::from_utf8_lossy(&self.pending).into_owned()
    }

    /// The text of the held bytes up to an incomplete sequence at their
    /// end, which stays held.
    fn take_complete(&mut self) -> String {
        let mut text = String::new();
        let mut at = 0;
        loop {
            match std::str::from_utf8(&self.pending[at..]) {
                Ok(valid) => {
                    text.push_str(valid);
                    at = self.pending.len();
                    break;
                }
                Err(error) => {
                    let valid_end = at + error.valid_up_to();
                    // The bytes up to `valid_end` were just checked as UTF-8.
                    text.push_str(std::str::from_utf8(&self.pending[at..valid_end]).unwrap_or_default());
                    // No error length: the bytes after `valid_end` are an incomplete character, held.
                    let Some(invalid) = error.error_len() else {
                        at = valid_end;
                        break;
                    };
                    text.push(char::REPLACEMENT_CHARACTER);
                    at = valid_end + invalid;
                }
            }
        }
        self.pending.drain(..at);
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A byte-level file whose vocabulary splits multi-byte characters
    /// across entries: `é` (C3 A9) as `Ã` + `©`, and `€` (E2 82 AC) as
    /// `â` + `Ĥ` + `¬`.
    fn tokenizer() -> Tokenizer {
        let vocab = ["H", "i", "\u{C3}", "\u{A9}", "\u{E2}", "\u{124}", "\u{AC}", "\u{120}", "<s>", "\u{C3}\u{A9}"];
        let vocab: Vec<String> = vocab.iter().enumerate().map(|(id, token)| format!("\"{token}\": {id}")).collect();
        let file = format!(
            r#"{{
  "version": "1.0", "truncation": null, "padding": null,
  "added_tokens": [{{"id": 8, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}}],
  "normalizer": null, "pre_tokenizer": null, "post_processor": null,
  "decoder": {{"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true}},
  "model": {{"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": true, "vocab": {{{}}}, "merges": []}}
}}"#,
            vocab.join(", ")
        );
        Tokenizer::parse(file.as_bytes()).unwrap_or_else(|error| panic!("{error}"))
    }

    /// The pieces of `ids` decoded one id at a time, and the stream's end.
    fn pieces(tokenizer: &Tokenizer, ids: &[u32], skip_special_tokens: bool) -> (Vec<String>, String) {
        let mut stream = DecodeStream::new(skip_special_tokens);
        let pieces = ids.iter().map(|&id| tokenizer.decode_piece(&mut stream, &[id]).expect("decoded")).collect();
        (pieces, stream.finish())
    }

    #[test]
    fn a_character_split_across_tokens_comes_with_the_piece_that_completes_it() {
        let tokenizer = tokenizer();
        // "Hé€i": H, C3 | A9, E2 | 82 | AC, i.
        let ids = [0, 2, 3, 4, 5, 6, 1];
        let (pieces, end) = pieces(&tokenizer, &ids, true);
        assert_eq!(pieces, ["H", "", "\u{E9}", "", "", "\u{20AC}", "i"]);
        assert_eq!(end, "");
        assert_eq!(pieces.concat(), tokenizer.decode(&ids, true).expect("decoded"));
        // Several ids at once, and a piece that completes one character and starts the next.
        let mut stream = DecodeStream::new(true);
        assert_eq!(tokenizer.decode_piece(&mut stream, &[0, 2]).expect("decoded"), "H");
        assert!(stream.is_holding());
        assert_eq!(tokenizer.decode_piece(&mut stream, &[3, 4, 5]).expect("decoded"), "\u{E9}");
        assert_eq!(tokenizer.decode_piece(&mut stream, &[6]).expect("decoded"), "\u{20AC}");
        assert!(!stream.is_holding());
        assert_eq!(tokenizer.decode_piece(&mut stream, &[]).expect("decoded"), "");
    }

    #[test]
    fn invalid_and_unfinished_bytes_are_replaced_as_the_whole_decode_replaces_them() {
        let tokenizer = tokenizer();
        for ids in [
            // A continuation byte alone, then text.
            &[3, 0][..],
            // A lead byte followed by a letter: invalid at once.
            &[2, 0, 1],
            // A three-byte character cut after two bytes, then a new character.
            &[4, 5, 9, 1],
            // The text ends inside a character.
            &[0, 4, 5],
            &[2],
        ] {
            let (pieces, end) = pieces(&tokenizer, ids, true);
            assert_eq!(pieces.concat() + &end, tokenizer.decode(ids, true).expect("decoded"), "{ids:?}");
        }
        let (pieces, end) = pieces(&tokenizer, &[0, 4, 5], true);
        assert_eq!(pieces, ["H", "", ""]);
        assert_eq!(end, "\u{FFFD}");
    }

    #[test]
    fn special_tokens_are_kept_or_skipped_as_in_the_whole_decode() {
        let tokenizer = tokenizer();
        let ids = [8, 0, 8, 1];
        assert_eq!(pieces(&tokenizer, &ids, false).0.concat(), "<s>H<s>i");
        assert_eq!(pieces(&tokenizer, &ids, true).0.concat(), "Hi");
        assert_eq!(tokenizer.decode(&ids, false).expect("decoded"), "<s>H<s>i");
    }
}

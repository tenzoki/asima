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
//! error naming it. Generation (plan steps 46 and 53) decodes through this
//! function piece by piece.

use super::{Decoder, Tokenizer, byte_level};
use crate::error::Error;

impl Tokenizer {
    /// The text of `ids`; with `skip_special_tokens`, without the special
    /// tokens among them.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, Error> {
        let mut tokens: Vec<&str> = Vec::with_capacity(ids.len());
        for &id in ids {
            let Some(token) = self.added.id_to_token(id).or_else(|| self.model.id_to_token(id)) else { continue };
            if skip_special_tokens && self.added.is_special(token) {
                continue;
            }
            tokens.push(token);
        }
        match &self.decoder {
            Some(Decoder::ByteLevel(_)) => Ok(byte_level::decode(&tokens)),
            Some(Decoder::WordPiece { .. }) => {
                Err(Error::unsupported("decoding through the decoder `WordPiece` is not supported"))
            }
            Some(Decoder::Metaspace(_)) => {
                Err(Error::unsupported("decoding through the decoder `Metaspace` is not supported"))
            }
            None => Ok(tokens.join(" ")),
        }
    }
}

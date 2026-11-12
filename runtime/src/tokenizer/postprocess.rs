//! The template post-processor of the reference
//! (`tokenizers/src/processors/template.rs` of `tokenizers==0.23.3`) and
//! the shortening of a sequence or a pair to a limit.
//!
//! **The template.** The file gives two templates, `single` for one text and
//! `pair` for two, each a list of pieces: a sequence (`A` or `B`) with the
//! type id its tokens get, or a special token named in the file's
//! `special_tokens` map with its ids and its type id. Applying a template
//! writes the pieces in order; the special tokens are always added, because
//! the runtime encodes for a model and never for a trainer. The file is
//! checked as the reference's builder checks it (`validate`): every special
//! token the templates name is in the map, and `pair` names both sequences.
//! Beyond that, `single` may not name `B`, which the reference does not
//! check and would panic on.
//!
//! **The shortening.** The reference truncates before it applies the
//! template, to `max_length` less the special tokens the template adds, by
//! the strategy `LongestFirst` and the direction `Right` of its
//! `truncate_encodings`: a single sequence keeps its first `max_length`
//! ids; of a pair the longer one gives first, until both share the limit.
//! [`shorten_longest_first`] is that function; it reports whether an id was
//! removed, which is the flag the interface returns (spec C2.4). The limit
//! is the caller's: the file's own `truncation` member is read and kept, but
//! not applied, as the reference runner of plan step 10 switched it off.

use std::collections::HashMap;
use std::mem;

use super::Encoding;
use crate::error::Error;

/// Which of the two sequences a template piece stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SequenceId {
    /// The first, or only, text.
    A,
    /// The second text of a pair.
    B,
}

/// One piece of a template as the file states it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    /// A sequence and the type id its tokens get.
    Sequence {
        /// Which sequence.
        id: SequenceId,
        /// The type id.
        type_id: u32,
    },
    /// A special token of the file's map and the type id it gets.
    SpecialToken {
        /// The name in the map.
        id: String,
        /// The type id.
        type_id: u32,
    },
}

/// One entry of the file's `special_tokens` map.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecialToken {
    /// The name the pieces refer to.
    pub id: String,
    /// The ids written for it, one or more.
    pub ids: Vec<u32>,
    /// The vocabulary strings of those ids.
    pub tokens: Vec<String>,
}

/// A piece with its special token's ids looked up.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Resolved {
    Sequence { id: SequenceId, type_id: u32 },
    Special { ids: Vec<u32>, type_id: u32 },
}

/// The post-processor: both templates, resolved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TemplateProcessing {
    single: Vec<Resolved>,
    pair: Vec<Resolved>,
    added_single: usize,
    added_pair: usize,
}

impl TemplateProcessing {
    /// The post-processor over the file's two templates and its map; an
    /// error is a format error naming what the templates get wrong.
    pub fn new(single: &[Piece], pair: &[Piece], special_tokens: &[SpecialToken]) -> Result<Self, Error> {
        let map: HashMap<&str, &SpecialToken> = special_tokens.iter().map(|token| (token.id.as_str(), token)).collect();
        for token in special_tokens {
            if token.ids.len() != token.tokens.len() {
                return Err(Error::format(format!(
                    "special token `{}` has {} ids and {} tokens",
                    token.id,
                    token.ids.len(),
                    token.tokens.len()
                )));
            }
        }
        if single.iter().any(|piece| matches!(piece, Piece::Sequence { id: SequenceId::B, .. })) {
            return Err(Error::format("the `single` template names the sequence B"));
        }
        let names_sequence =
            |id| pair.iter().any(|piece| matches!(piece, Piece::Sequence { id: that, .. } if *that == id));
        if !(names_sequence(SequenceId::A) && names_sequence(SequenceId::B)) {
            return Err(Error::format("the `pair` template must name both sequences"));
        }
        let resolve = |pieces: &[Piece]| -> Result<Vec<Resolved>, Error> {
            pieces
                .iter()
                .map(|piece| match piece {
                    Piece::Sequence { id, type_id } => Ok(Resolved::Sequence { id: *id, type_id: *type_id }),
                    Piece::SpecialToken { id, type_id } => match map.get(id.as_str()) {
                        Some(token) => Ok(Resolved::Special { ids: token.ids.clone(), type_id: *type_id }),
                        None => Err(Error::format(format!(
                            "the template names the special token `{id}`, which the map lacks"
                        ))),
                    },
                })
                .collect()
        };
        let single = resolve(single)?;
        let pair = resolve(pair)?;
        let added = |pieces: &[Resolved]| {
            pieces.iter().map(|piece| if let Resolved::Special { ids, .. } = piece { ids.len() } else { 0 }).sum()
        };
        let added_single = added(&single);
        let added_pair = added(&pair);
        Ok(TemplateProcessing { single, pair, added_single, added_pair })
    }

    /// The number of ids the template adds to a single text or to a pair.
    #[must_use]
    pub fn added_tokens(&self, pair: bool) -> usize {
        if pair { self.added_pair } else { self.added_single }
    }

    /// Writes `first`, or `first` and `second`, through the matching
    /// template into `out`.
    pub fn apply(&self, first: &[u32], second: Option<&[u32]>, out: &mut Encoding) {
        let template = if second.is_some() { &self.pair } else { &self.single };
        for piece in template {
            match piece {
                Resolved::Sequence { id, type_id } => {
                    let ids = match id {
                        SequenceId::A => first,
                        // `single` never names B (checked in `new`), so B stands for the pair's second text.
                        SequenceId::B => second.unwrap_or(&[]),
                    };
                    out.ids.extend_from_slice(ids);
                    out.type_ids.extend(std::iter::repeat_n(*type_id, ids.len()));
                }
                Resolved::Special { ids, type_id } => {
                    out.ids.extend_from_slice(ids);
                    out.type_ids.extend(std::iter::repeat_n(*type_id, ids.len()));
                }
            }
        }
    }
}

/// Shortens `first`, or `first` and `second`, so that together they hold at
/// most `max_length` ids, as the reference's `LongestFirst` strategy with
/// the direction `Right` does: ids are removed from the end, and of a pair
/// the longer sequence gives until both are within the limit. Returns
/// whether an id was removed.
pub fn shorten_longest_first(first: &mut Vec<u32>, second: Option<&mut Vec<u32>>, max_length: usize) -> bool {
    let total = first.len() + second.as_ref().map_or(0, |second| second.len());
    if total <= max_length {
        return false;
    }
    match second {
        None => first.truncate(max_length),
        Some(second) => {
            let mut n1 = first.len();
            let mut n2 = second.len();
            // n1 is the shorter of the two while the lengths are decided.
            let swapped = n1 > n2;
            if swapped {
                mem::swap(&mut n1, &mut n2);
            }
            n2 = if n1 > max_length { n1 } else { n1.max(max_length - n1) };
            if n1 + n2 > max_length {
                n1 = max_length / 2;
                n2 = n1 + max_length % 2;
            }
            if swapped {
                mem::swap(&mut n1, &mut n2);
            }
            first.truncate(n1);
            second.truncate(n2);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn special(id: &str, ids: &[u32]) -> SpecialToken {
        SpecialToken { id: id.to_owned(), ids: ids.to_vec(), tokens: ids.iter().map(ToString::to_string).collect() }
    }

    fn sequence(id: SequenceId, type_id: u32) -> Piece {
        Piece::Sequence { id, type_id }
    }

    fn token(id: &str, type_id: u32) -> Piece {
        Piece::SpecialToken { id: id.to_owned(), type_id }
    }

    fn bert() -> TemplateProcessing {
        let single = [token("[CLS]", 0), sequence(SequenceId::A, 0), token("[SEP]", 0)];
        let pair = [
            token("[CLS]", 0),
            sequence(SequenceId::A, 0),
            token("[SEP]", 0),
            sequence(SequenceId::B, 1),
            token("[SEP]", 1),
        ];
        TemplateProcessing::new(&single, &pair, &[special("[CLS]", &[101]), special("[SEP]", &[102])]).expect("valid")
    }

    #[test]
    fn the_bert_templates_apply_to_a_text_and_to_a_pair() {
        let template = bert();
        assert_eq!(template.added_tokens(false), 2);
        assert_eq!(template.added_tokens(true), 3);
        let mut out = Encoding::default();
        template.apply(&[7, 8], None, &mut out);
        assert_eq!(out.ids, [101, 7, 8, 102]);
        assert_eq!(out.type_ids, [0, 0, 0, 0]);
        let mut out = Encoding::default();
        template.apply(&[7, 8], Some(&[9]), &mut out);
        assert_eq!(out.ids, [101, 7, 8, 102, 9, 102]);
        assert_eq!(out.type_ids, [0, 0, 0, 0, 1, 1]);
        let mut out = Encoding::default();
        template.apply(&[], None, &mut out);
        assert_eq!(out.ids, [101, 102]);
    }

    #[test]
    fn a_special_token_may_stand_for_several_ids() {
        let single = [token("<s>", 0), sequence(SequenceId::A, 0)];
        let pair = [sequence(SequenceId::A, 0), sequence(SequenceId::B, 0)];
        let template = TemplateProcessing::new(&single, &pair, &[special("<s>", &[1, 2])]).expect("valid");
        assert_eq!(template.added_tokens(false), 2);
        assert_eq!(template.added_tokens(true), 0);
        let mut out = Encoding::default();
        template.apply(&[7], None, &mut out);
        assert_eq!(out.ids, [1, 2, 7]);
    }

    #[test]
    fn the_templates_are_checked_at_load() {
        let a = sequence(SequenceId::A, 0);
        let b = sequence(SequenceId::B, 1);
        let reason = |single: &[Piece], pair: &[Piece], tokens: &[SpecialToken]| {
            TemplateProcessing::new(single, pair, tokens).unwrap_err().reason().to_owned()
        };
        let both = [a.clone(), b.clone()];
        assert!(reason(&[token("[CLS]", 0), a.clone()], &both, &[]).contains("`[CLS]`"));
        assert!(reason(std::slice::from_ref(&a), std::slice::from_ref(&a), &[]).contains("both sequences"));
        assert!(reason(std::slice::from_ref(&a), &[b.clone(), b.clone()], &[]).contains("both sequences"));
        assert!(reason(std::slice::from_ref(&b), &both, &[]).contains("sequence B"));
        let uneven = SpecialToken { id: "x".to_owned(), ids: vec![1], tokens: vec![] };
        assert!(reason(std::slice::from_ref(&a), &both, &[uneven]).contains("1 ids and 0 tokens"));
    }

    fn shorten(first: &[u32], second: Option<&[u32]>, max_length: usize) -> (Vec<u32>, Option<Vec<u32>>, bool) {
        let mut first = first.to_vec();
        let mut second = second.map(<[u32]>::to_vec);
        let shortened = shorten_longest_first(&mut first, second.as_mut(), max_length);
        (first, second, shortened)
    }

    #[test]
    fn a_single_sequence_keeps_its_first_ids() {
        assert_eq!(shorten(&[1, 2, 3], None, 3), (vec![1, 2, 3], None, false));
        assert_eq!(shorten(&[1, 2, 3], None, 2), (vec![1, 2], None, true));
        assert_eq!(shorten(&[1, 2, 3], None, 0), (vec![], None, true));
        assert_eq!(shorten(&[], None, 0), (vec![], None, false));
    }

    #[test]
    fn a_pair_gives_from_the_longer_sequence_first() {
        // Only the longer one is cut.
        assert_eq!(shorten(&[1, 2, 3, 4], Some(&[5]), 3), (vec![1, 2], Some(vec![5]), true));
        assert_eq!(shorten(&[5], Some(&[1, 2, 3, 4]), 3), (vec![5], Some(vec![1, 2]), true));
        // Both are cut, the odd id going to the second.
        assert_eq!(shorten(&[1, 2, 3], Some(&[4, 5, 6]), 3), (vec![1], Some(vec![4, 5]), true));
        assert_eq!(shorten(&[1, 2, 3], Some(&[4, 5, 6]), 4), (vec![1, 2], Some(vec![4, 5]), true));
        // Nothing to cut.
        assert_eq!(shorten(&[1], Some(&[2, 3]), 3), (vec![1], Some(vec![2, 3]), false));
        // The limit zero empties both.
        assert_eq!(shorten(&[1], Some(&[2, 3]), 0), (vec![], Some(vec![]), true));
    }
}

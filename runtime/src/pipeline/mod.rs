//! The pipelines over a loaded model: what a call takes, what it returns,
//! and the CPU bookkeeping between the two. [`embed`] is the embedding
//! pipeline; the label pipelines and the generation pipeline follow in the
//! plan's later steps. The request and result types here are what the C
//! interface of step 31 wraps.
//!
//! # The packed batch
//!
//! A call's texts are tokenised in parallel, sorted by length and cut into
//! batches of [`BATCH_SEQUENCES`] sequences ([`pack`]): the layout
//! `sorted-s16` the kernel bound of step 23 found faster than the whole
//! request as one batch on both first models
//! (`bench/results/kernel-bounds/encoders.json`, 0.932 s against 0.978 s on
//! all-MiniLM-L6-v2 and 2.022 s against 2.033 s on bge-small-en-v1.5), and
//! the layout the selection records of llama.cpp and MLX found best for the
//! encoders. Inside a batch the sequences lie back to back from row 0 with
//! an extent table and no padding; the ids of every batch lie back to back
//! in one buffer, so a batch's ids are an offset into it. The permutation
//! back to the caller's order is kept with the plan.

pub mod embed;
pub mod timers;

use crate::gpu::routines::Extent;

/// The sequences of one packed batch (module header).
pub const BATCH_SEQUENCES: usize = 16;

/// What a caller may set for an embedding call.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EmbedOptions {
    /// Put in front of every text before tokenisation: the query
    /// instruction of bge-small-en-v1.5, the `query: ` of the E5 family.
    /// The caller applies the prefix its role prescribes; the runtime adds
    /// none of its own.
    pub prefix: Option<String>,
    /// Keep the first `n` dimensions of the vector, normalised again (the
    /// cut of snowflake-arctic-embed-m-v2.0's model card); the whole vector
    /// without it.
    pub dimensions: Option<usize>,
    /// Shorten every text to this many tokens, special tokens included;
    /// the model's own limit without it ([`crate::model::Model::token_limit`]).
    pub token_limit: Option<usize>,
}

/// One text's embedding.
#[derive(Debug, Clone, PartialEq)]
pub struct Embedding {
    /// The vector, `dimension` values, unit length where the model
    /// normalises.
    pub vector: Vec<f32>,
    /// Whether the text was shortened to the token limit.
    pub shortened: bool,
    /// The tokens the text was embedded from, special tokens included.
    pub tokens: usize,
}

/// What an embedding call returns, one entry per text in the caller's
/// order.
#[derive(Debug, Clone, PartialEq)]
pub struct EmbedResult {
    /// The length of every vector.
    pub dimension: usize,
    /// The embeddings.
    pub embeddings: Vec<Embedding>,
}

/// One packed batch of a plan: which sequences, in the sorted order, and
/// their extents from row 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedBatch {
    /// The first sequence of the batch, as an index into [`Plan::order`].
    pub first: usize,
    /// The extents, one per sequence, rows from 0.
    pub extents: Vec<Extent>,
    /// The rows of the batch.
    pub tokens: u32,
    /// The longest sequence.
    pub max_length: u32,
    /// The first token of the batch in the ids of the whole plan.
    pub token_start: usize,
}

impl PackedBatch {
    /// The sequences of the batch.
    #[must_use]
    pub fn sequences(&self) -> usize {
        self.extents.len()
    }
}

/// How a call's sequences are packed: the sorted order and the batches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    /// The caller's indices in length order, shortest first.
    pub order: Vec<usize>,
    /// The batches, in order.
    pub batches: Vec<PackedBatch>,
    /// The tokens of every sequence together.
    pub tokens: usize,
}

impl Plan {
    /// The most rows in one batch.
    #[must_use]
    pub fn largest_tokens(&self) -> u32 {
        self.batches.iter().map(|batch| batch.tokens).max().unwrap_or(0)
    }

    /// The most sequences in one batch.
    #[must_use]
    pub fn largest_sequences(&self) -> u32 {
        self.batches.iter().map(|batch| batch.sequences() as u32).max().unwrap_or(0)
    }
}

/// Packs sequences of `lengths` (module header). A sequence has at least
/// one token; the sort is stable, so equal lengths keep the caller's order.
#[must_use]
pub fn pack(lengths: &[usize]) -> Plan {
    let mut order: Vec<usize> = (0..lengths.len()).collect();
    order.sort_by_key(|&index| lengths[index]);
    let mut batches = Vec::with_capacity(order.len().div_ceil(BATCH_SEQUENCES));
    let mut token_start = 0usize;
    for (number, chunk) in order.chunks(BATCH_SEQUENCES).enumerate() {
        let chunk_lengths: Vec<u32> = chunk.iter().map(|&index| lengths[index] as u32).collect();
        let tokens: u32 = chunk_lengths.iter().sum();
        batches.push(PackedBatch {
            first: number * BATCH_SEQUENCES,
            extents: Extent::packed(&chunk_lengths),
            tokens,
            max_length: chunk_lengths.iter().copied().max().unwrap_or(0),
            token_start,
        });
        token_start += tokens as usize;
    }
    Plan { order, batches, tokens: token_start }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequences_are_sorted_and_cut_into_batches_of_sixteen() {
        let lengths: Vec<usize> = (0..35).map(|index| 40 - index).collect();
        let plan = pack(&lengths);
        assert_eq!(plan.order[0], 34, "the shortest first");
        assert_eq!(plan.order[34], 0);
        assert_eq!(plan.batches.len(), 3);
        assert_eq!(plan.batches[0].sequences(), 16);
        assert_eq!(plan.batches[2].sequences(), 3);
        assert_eq!(plan.batches[0].first, 0);
        assert_eq!(plan.batches[1].first, 16);
        assert_eq!(plan.batches[2].first, 32);
        assert_eq!(plan.batches[0].extents[0], Extent { start: 0, length: 6 });
        assert_eq!(plan.batches[0].extents[1], Extent { start: 6, length: 7 });
        assert_eq!(plan.batches[0].tokens, (6..22).sum::<u32>());
        assert_eq!(plan.batches[0].max_length, 21);
        assert_eq!(plan.batches[1].token_start, plan.batches[0].tokens as usize);
        assert_eq!(plan.tokens, lengths.iter().sum::<usize>());
        assert_eq!(plan.largest_tokens(), plan.batches[1].tokens);
        assert_eq!(plan.largest_sequences(), 16);
    }

    #[test]
    fn equal_lengths_keep_the_callers_order_and_an_empty_call_packs_nothing() {
        let plan = pack(&[3, 3, 2, 3]);
        assert_eq!(plan.order, [2, 0, 1, 3]);
        assert_eq!(plan.batches.len(), 1);
        let empty = pack(&[]);
        assert!(empty.batches.is_empty());
        assert_eq!(empty.largest_tokens(), 0);
    }
}

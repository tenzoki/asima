//! The pipelines over a loaded model: what a call takes, what it returns,
//! and the CPU bookkeeping between the two. [`embed`] is the embedding
//! pipeline (step 30), [`label_tokens`] and [`label_pairs`] the two label
//! pipelines (step 37); the generation pipeline follows in the plan's later
//! steps. The request and result types here are what the C interface of
//! step 31 wraps.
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
//!
//! # What the three pipelines share
//!
//! The stages every pipeline runs are here, so that each pipeline is the
//! part that differs: [`tokenise_parallel`] (standard library threads, as
//! many as the machine has cores and never more than items), [`pack`], the
//! upload of ids and extents ([`PlanBuffers`]), the GPU passes
//! ([`run_plan`]: one command buffer per packed batch, or one per dispatch
//! for a batch with a sequence over [`OnePass::SPLIT_LENGTH`] tokens, at
//! most [`IN_FLIGHT`] committed ahead of the GPU, the batches sharing one
//! workspace, which is sound because command buffers of one queue run in
//! the order they are committed), and the return to the caller's order
//! ([`unsort`]). With [`Timers`] handed in, every CPU stage is timed and
//! the GPU section runs through a [`Timed`] sink, one command buffer per
//! dispatch, waited for batch by batch (`timers`); without them nothing is
//! timed.

pub mod embed;
pub mod label_pairs;
pub mod label_tokens;
pub mod timers;

use std::thread;
use std::time::Instant;

use crate::error::Error;
use crate::gpu::routines::{Extent, Operand, Precision};
use crate::gpu::{Buffer, Device, SubmittedPass};
use crate::model::encoder_bert::{BatchInputs, BatchOutput, OnePass, Pipelines, Run, Timed, Workspace};
use crate::model::{Model, ModelPath};
use crate::tokenizer::Encoding;
use timers::{CpuStage, Timers};

/// The sequences of one packed batch (module header).
pub const BATCH_SEQUENCES: usize = 16;

/// The command buffers committed ahead of the GPU before the oldest is
/// waited for: the CPU encodes ahead without running away.
pub const IN_FLIGHT: usize = 8;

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
    /// Refuse a text over the token limit with
    /// [`Code::Argument`](crate::error::Code::Argument) naming it, instead
    /// of shortening it with the flag (the spec's C2: shortening is the
    /// default, the error is asked for).
    pub refuse_over_limit: bool,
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

/// What a caller may set for a label call. The window settings are those
/// of wtpsplit's `extract` and of ax-k2-1's two token-label packages
/// (`bench/harness/adapters/ort.py`, `TOKEN_LABEL_SETTINGS`), which the
/// token-label pipeline mirrors (`label_tokens`, module header); a pair
/// call reads the token limit alone.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LabelOptions {
    /// The longest sequence the model sees, special tokens included: the
    /// window of a token-label call, the limit of a pair; the model's own
    /// limit without it ([`crate::model::Model::token_limit`]).
    pub token_limit: Option<usize>,
    /// Token labels: run a text over the window in windows advanced by
    /// this many tokens and average the scores where they overlap; without
    /// it such a text is shortened to the window with the flag.
    pub stride: Option<usize>,
    /// Token labels in windows: whether the last window holds the rest of
    /// the text (ax-k2-1's named-entity package) instead of being pulled
    /// back to hold a full body (wtpsplit, ax-k2-1's sentence package).
    pub last_window_remainder: bool,
    /// Token labels: whether the ids and labels leave out the template's
    /// special tokens, as wtpsplit reports; with it unset they carry them,
    /// as the reference library's token classifier reports.
    pub drop_special_positions: bool,
    /// Token labels of a head with one score per token: the probability
    /// above which the label is 1; 0.5 without it. wtpsplit's threshold for
    /// its `sm` models is 0.25.
    pub threshold: Option<f32>,
    /// Refuse a text or pair over the token limit with
    /// [`Code::Argument`](crate::error::Code::Argument) naming it, instead
    /// of shortening it with the flag; a token-label call with a stride
    /// shortens nothing, so there it refuses nothing.
    pub refuse_over_limit: bool,
}

impl LabelOptions {
    /// The threshold of a one-score head without one set.
    pub const DEFAULT_THRESHOLD: f32 = 0.5;

    /// The threshold, set or default.
    #[must_use]
    pub fn threshold(&self) -> f32 {
        self.threshold.unwrap_or(Self::DEFAULT_THRESHOLD)
    }
}

/// One text's token labels.
#[derive(Debug, Clone, PartialEq)]
pub struct LabelledText {
    /// The token ids the labels stand for, the template's special tokens
    /// included unless the call dropped them.
    pub ids: Vec<u32>,
    /// One label per id, an index into the head's names.
    pub labels: Vec<u32>,
    /// One probability per id, the one the label was decided from
    /// (`crate::model::heads::token_label`).
    pub scores: Vec<f32>,
    /// Whether the text was shortened to the token limit.
    pub shortened: bool,
    /// The windows the text ran in: 1 unless the call set a stride and the
    /// text was over the window.
    pub windows: usize,
}

/// What a token-label call returns, one entry per text in the caller's
/// order.
#[derive(Debug, Clone, PartialEq)]
pub struct LabelTokensResult {
    /// The label names, in id order, one per label the call decides: the
    /// head's names for a head with several scores; for a head with one
    /// score the empty string for 0 and the head's one name for 1
    /// (`label_tokens::label_names_for`).
    pub names: Vec<String>,
    /// The texts.
    pub texts: Vec<LabelledText>,
}

/// One pair's label.
#[derive(Debug, Clone, PartialEq)]
pub struct LabelledPair {
    /// The label, an index into the head's names: the argmax of the
    /// probabilities.
    pub label: u32,
    /// The softmax over the head's scores, one per name.
    pub probabilities: Vec<f32>,
    /// Whether the pair was shortened to the token limit.
    pub shortened: bool,
    /// The tokens the pair was encoded to, special tokens included.
    pub tokens: usize,
}

/// What a pair-label call returns, one entry per pair in the caller's
/// order.
#[derive(Debug, Clone, PartialEq)]
pub struct LabelPairsResult {
    /// The head's label names, in id order.
    pub names: Vec<String>,
    /// The pairs.
    pub pairs: Vec<LabelledPair>,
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

    /// The longest sequence of any batch.
    #[must_use]
    pub fn largest_max_length(&self) -> u32 {
        self.batches.iter().map(|batch| batch.max_length).max().unwrap_or(0)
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

/// The sorted items back in the caller's order: entry `order[s]` of the
/// result is `sorted[s]`.
pub(crate) fn unsort<T>(order: &[usize], sorted: Vec<T>) -> Vec<T> {
    debug_assert_eq!(order.len(), sorted.len());
    let mut slots: Vec<Option<T>> = Vec::with_capacity(sorted.len());
    slots.resize_with(sorted.len(), || None);
    for (item, &original) in sorted.into_iter().zip(order) {
        slots[original] = Some(item);
    }
    slots.into_iter().map(|slot| slot.expect("every caller index stands once in the order")).collect()
}

/// Runs `body` as `stage` when timers are on, plainly otherwise.
pub(crate) fn timed<T>(timers: &mut Option<&mut Timers>, stage: CpuStage, body: impl FnOnce() -> T) -> T {
    match timers {
        Some(timers) => timers.time(stage, body),
        None => body(),
    }
}

/// The token limit of a call: the caller's, checked against the position
/// table, or the model's own.
pub(crate) fn limit_for(model: &Model, requested: Option<usize>) -> Result<usize, Error> {
    match requested {
        None => Ok(model.token_limit()),
        Some(limit) if limit >= 1 && limit <= model.positions() => Ok(limit),
        Some(limit) => Err(Error::argument(format!(
            "a token limit of {limit}; the model's position table holds {} tokens",
            model.positions()
        ))),
    }
}

/// The error of a call that refuses shortening: entry `index` of `what`
/// (`texts`, `pairs`) has `tokens` tokens over `limit`.
pub(crate) fn over_limit(what: &str, index: usize, tokens: usize, limit: usize) -> Error {
    Error::argument(format!(
        "{what}[{index}] has {tokens} tokens, special tokens included, over the limit of {limit}; the call refuses shortening"
    ))
}

/// `encode` over every item, in parallel on standard library threads, the
/// results in the items' order.
pub(crate) fn tokenise_parallel<I: Sync, T: Send>(items: &[I], encode: impl Fn(&I) -> T + Sync) -> Vec<T> {
    let threads = thread::available_parallelism().map_or(1, usize::from).min(items.len()).max(1);
    if threads == 1 {
        return items.iter().map(&encode).collect();
    }
    let per_thread = items.len().div_ceil(threads);
    let encode = &encode;
    thread::scope(|scope| {
        let handles: Vec<_> = items
            .chunks(per_thread)
            .map(|chunk| scope.spawn(move || chunk.iter().map(encode).collect::<Vec<_>>()))
            .collect();
        handles.into_iter().flat_map(|handle| handle.join().expect("a tokenising thread does not panic")).collect()
    })
}

/// The ids and extents of a whole plan on the GPU.
pub(crate) struct PlanBuffers {
    pub(crate) ids: Buffer,
    pub(crate) extents: Buffer,
}

impl PlanBuffers {
    /// Uploads the ids of `encodings` in the plan's order and the extents
    /// of every batch.
    pub(crate) fn new(device: &Device, plan: &Plan, encodings: &[Encoding]) -> Result<PlanBuffers, Error> {
        let mut ids = device.new_buffer((plan.tokens * 4).max(4))?;
        let mut extents = device.new_buffer((plan.order.len() * 8).max(8))?;
        {
            // SAFETY: fresh buffers, no pass uses them yet.
            let (id_bytes, extent_bytes) = unsafe { (ids.bytes_mut(), extents.bytes_mut()) };
            let mut at = 0usize;
            for &original in &plan.order {
                for id in &encodings[original].ids {
                    id_bytes[at..at + 4].copy_from_slice(&id.to_ne_bytes());
                    at += 4;
                }
            }
            let mut at = 0usize;
            for extent in plan.batches.iter().flat_map(|batch| batch.extents.iter()) {
                extent_bytes[at..at + 4].copy_from_slice(&extent.start.to_ne_bytes());
                extent_bytes[at + 4..at + 8].copy_from_slice(&extent.length.to_ne_bytes());
                at += 8;
            }
        }
        Ok(PlanBuffers { ids, extents })
    }
}

/// The weight files' buffers in file order; an error if a file is not wrapped.
pub(crate) fn weight_buffers(model: &Model) -> Result<Vec<&Buffer>, Error> {
    model
        .weights()
        .buffers()
        .map(|buffer| buffer.ok_or_else(|| Error::gpu("a weight file is not wrapped as a GPU buffer")))
        .collect()
}

/// The model's workspace, made or grown to take `tokens` rows in `sequences`
/// sequences, the longest of `max_length` tokens.
pub(crate) fn workspace_for<'g>(
    guard: &'g mut Option<Workspace>,
    device: &Device,
    path: &ModelPath,
    tokens: u32,
    sequences: u32,
    max_length: u32,
) -> Result<&'g Workspace, Error> {
    let fits = guard.as_ref().is_some_and(|workspace| workspace.fits(tokens, sequences, max_length));
    if !fits {
        *guard = Some(Workspace::new(device, path, tokens, sequences, max_length)?);
    }
    Ok(guard.as_ref().expect("a workspace was made"))
}

/// The GPU passes of a plan (module header, `# What the three pipelines
/// share`): every batch encoded through `path` with the output `output`
/// names for it, and every pass completed before this returns.
pub(crate) fn run_plan<'o>(
    model: &Model,
    path: &ModelPath,
    pipelines: &Pipelines<'_>,
    plan: &Plan,
    inputs: &PlanBuffers,
    timers: &mut Option<&mut Timers>,
    output: impl Fn(&PackedBatch) -> Option<BatchOutput<'o>>,
) -> Result<(), Error> {
    let device = model.device();
    let buffers = path.buffers(weight_buffers(model)?);
    let mut guard = model.workspace().lock().map_err(|_| Error::gpu("the workspace lock is poisoned"))?;
    let workspace = workspace_for(
        &mut guard,
        device,
        path,
        plan.largest_tokens(),
        plan.largest_sequences(),
        plan.largest_max_length(),
    )?;
    let run = Run { pipelines, workspace, buffers: &buffers };

    let gpu_started = Instant::now();
    let mut in_flight: Vec<SubmittedPass> = Vec::with_capacity(IN_FLIGHT + 1);
    let mut extent_start = 0usize;
    for batch in &plan.batches {
        let sequences = batch.sequences();
        let batch_inputs = BatchInputs {
            tokens: batch.tokens,
            sequences: sequences as u32,
            max_length: batch.max_length,
            ids: Operand { buffer: &inputs.ids, offset: batch.token_start * 4 },
            extents: Operand { buffer: &inputs.extents, offset: extent_start * 8 },
            output: output(batch),
        };
        extent_start += sequences;
        if let Some(timers) = timers.as_deref_mut() {
            // One command buffer per dispatch, waited for per batch: the
            // stage shares, not the plain wall time (timers).
            let mut sink = Timed::new(device);
            path.encode(&run, &batch_inputs, &mut sink)?;
            sink.finish(timers)?;
        } else {
            // One command buffer per batch, or one per dispatch for a batch
            // with a long sequence (`OnePass`).
            let mut sink = OnePass::new(device, batch.max_length);
            path.encode(&run, &batch_inputs, &mut sink)?;
            in_flight.extend(sink.finish()?);
            while in_flight.len() > IN_FLIGHT {
                in_flight.remove(0).wait()?;
            }
        }
    }
    for pass in in_flight {
        pass.wait()?;
    }
    drop(guard);
    if let Some(timers) = timers.as_deref_mut() {
        timers.add_cpu(CpuStage::Gpu, gpu_started.elapsed().as_secs_f64());
    }
    Ok(())
}

/// The first `count` values of a buffer of `precision`, as f32.
///
/// # Safety
///
/// Every pass that wrote the buffer has completed.
pub(crate) unsafe fn read_values(buffer: &Buffer, precision: Precision, count: usize) -> Vec<f32> {
    // SAFETY: the caller's contract above.
    let bytes = unsafe { buffer.bytes() };
    match precision {
        Precision::F32 => bytes[..count * 4]
            .chunks_exact(4)
            .map(|chunk| f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect(),
        Precision::F16 => bytes[..count * 2]
            .chunks_exact(2)
            .map(|chunk| crate::gpu::reference::f16_to_f32(u16::from_ne_bytes([chunk[0], chunk[1]])))
            .collect(),
    }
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
        assert_eq!(plan.largest_max_length(), 40);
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

    #[test]
    fn unsort_puts_the_sorted_items_back_and_the_parallel_map_keeps_the_order() {
        let plan = pack(&[3, 1, 2]);
        assert_eq!(plan.order, [1, 2, 0]);
        assert_eq!(unsort(&plan.order, vec!["one", "two", "three"]), ["three", "one", "two"]);
        let squares = tokenise_parallel(&(0..100).collect::<Vec<usize>>(), |&n| n * n);
        assert_eq!(squares[7], 49);
        assert_eq!(squares.len(), 100);
        assert!(tokenise_parallel::<usize, usize>(&[], |&n| n).is_empty());
        assert_eq!(LabelOptions::default().threshold().to_bits(), 0.5f32.to_bits());
    }
}

//! The pair-label pipeline: pairs of texts in, one label with class
//! probabilities per pair out, in the shape of the embedding pipeline
//! (`super::embed`): every pair encoded through the tokenizer's pair
//! template in parallel and shortened to the token limit with the flag
//! (the longer text gives first, as the reference library shortens; with
//! `refuse_over_limit` set the first pair over the limit fails the call
//! instead), the pairs sorted and packed, one command buffer per packed batch with the
//! sequence head at its end ([`crate::model::heads`], `# The sequence
//! head`: the `<s>` row pooled, the dense product with `tanh`, the output
//! product), the scores read back as fp32, the softmax and the argmax
//! taken on the CPU, and the pairs put back into the caller's order.
//!
//! On the MLX path (`crate::mlx::encoder_bert_mlx`, `# The heads`, layer
//! plan step 9) the GPU section is one call per packed batch
//! ([`EncoderBertMlx::pair_scores`]) over the same encodings and the same
//! plan, which returns the fp32 scores the Metal path reads back; the
//! softmax, the argmax and the order are this module's on both paths. Stage
//! timers are not implemented for that path, and a timed call on it is
//! refused as the embedding call refuses it.

use std::time::Instant;

use crate::config::Head;
use crate::error::Error;
use crate::gpu::routines::{Operand, Precision};
use crate::mlx::encoder_bert_mlx::{EncoderBertMlx, timers_not_implemented};
use crate::model::encoder_bert::BatchOutput;
use crate::model::heads::{HeadOutput, argmax, softmax};
use crate::model::{Model, ModelPath};
use crate::tokenizer::Encoding;

use super::timers::{CpuStage, Timers};
use super::{
    LabelOptions, LabelPairsResult, LabelledPair, Plan, PlanBuffers, limit_for, over_limit, pack, read_values,
    run_plan, timed, tokenise_parallel, unsort,
};

/// Labels every pair of `pairs` with `model` (module header).
pub fn label_pairs(model: &Model, pairs: &[(&str, &str)], options: &LabelOptions) -> Result<LabelPairsResult, Error> {
    label_pairs_with(model, pairs, options, None)
}

/// [`label_pairs`] with every stage timed into `timers` (`super::timers`).
pub fn label_pairs_timed(
    model: &Model,
    pairs: &[(&str, &str)],
    options: &LabelOptions,
    timers: &mut Timers,
) -> Result<LabelPairsResult, Error> {
    label_pairs_with(model, pairs, options, Some(timers))
}

fn label_pairs_with(
    model: &Model,
    pairs: &[(&str, &str)],
    options: &LabelOptions,
    mut timers: Option<&mut Timers>,
) -> Result<LabelPairsResult, Error> {
    let started = Instant::now();
    let path = model.path();
    // The head the configuration announces, which both backends bind.
    let Head::SequenceLabels(head_names) = &model.config().head else {
        return Err(Error::argument(format!(
            "{} carries no sequence-label head; it takes {}",
            model.config().class,
            if model.modules().is_some() { "embed" } else { "the token-label call" }
        )));
    };
    let labels = head_names.len();
    let names = model.label_names().to_vec();
    let limit = limit_for(model, options.token_limit)?;
    if pairs.is_empty() {
        return Ok(LabelPairsResult { names, pairs: Vec::new() });
    }

    let tokenizer = model.tokenizer();
    let encodings = timed(&mut timers, CpuStage::Tokenise, || {
        tokenise_parallel(pairs, |&(first, second)| tokenizer.encode_pair(first, second, Some(limit)))
    });
    if options.refuse_over_limit
        && let Some(index) = encodings.iter().position(|encoding| encoding.shortened)
    {
        // The count is taken on the error path alone (`super::embed`).
        let (first, second) = pairs[index];
        let tokens = tokenizer.encode_pair(first, second, None).len();
        return Err(over_limit("pairs", index, tokens, limit));
    }
    let plan = timed(&mut timers, CpuStage::Pack, || {
        let lengths: Vec<usize> = encodings.iter().map(Encoding::len).collect();
        pack(&lengths)
    });

    // The scores of every pair, in the plan's order.
    let values = match path {
        ModelPath::EncoderBertMlx(mlx) => {
            if timers.is_some() {
                return Err(timers_not_implemented());
            }
            pair_scores_mlx(mlx, &plan, &encodings)?
        }
        _ => pair_scores_metal(model, path, &plan, &encodings, labels, &mut timers)?,
    };
    let labelled = timed(&mut timers, CpuStage::Reorder, || {
        let sorted: Vec<(u32, Vec<f32>)> = values
            .chunks_exact(labels)
            .map(|row| {
                let mut probabilities = row.to_vec();
                softmax(&mut probabilities);
                (argmax(&probabilities) as u32, probabilities)
            })
            .collect();
        unsort(&plan.order, sorted)
            .into_iter()
            .zip(&encodings)
            .map(|((label, probabilities), encoding)| LabelledPair {
                label,
                probabilities,
                shortened: encoding.shortened,
                tokens: encoding.len(),
            })
            .collect()
    });
    if let Some(timers) = timers {
        timers.add_call(started.elapsed().as_secs_f64());
    }
    Ok(LabelPairsResult { names, pairs: labelled })
}

/// The scores on the Metal path: the ids and extents uploaded, one command
/// buffer per packed batch with the sequence head at its end, the fp32
/// scores read back once every pass has completed, `pairs × labels` in the
/// plan's order.
fn pair_scores_metal(
    model: &Model,
    path: &ModelPath,
    plan: &Plan,
    encodings: &[Encoding],
    labels: usize,
    timers: &mut Option<&mut Timers>,
) -> Result<Vec<f32>, Error> {
    let device = model.device();
    let width = model.width();
    let pairs = encodings.len();
    let (inputs, pooled, dense, scores) = timed(timers, CpuStage::Upload, || {
        Ok::<_, Error>((
            PlanBuffers::new(device, plan, encodings)?,
            device.new_buffer(pairs * width * 4)?,
            device.new_buffer(pairs * width * 4)?,
            device.new_buffer(pairs * labels * 4)?,
        ))
    })?;
    let pipelines = path.pipelines(model.libraries(), None)?;
    run_plan(model, path, &pipelines, plan, &inputs, timers, |batch| {
        Some(BatchOutput::Head(HeadOutput::Sequence {
            pooled: Operand { buffer: &pooled, offset: batch.first * width * 4 },
            dense: Operand { buffer: &dense, offset: batch.first * width * 4 },
            scores: Operand { buffer: &scores, offset: batch.first * labels * 4 },
        }))
    })?;
    // SAFETY: every pass that wrote the scores has completed.
    Ok(timed(timers, CpuStage::Download, || unsafe { read_values(&scores, Precision::F32, pairs * labels) }))
}

/// The scores on the MLX path (module header): per packed batch the ids of
/// its pairs in the plan's order and its extent table, the same the Metal
/// path uploads, handed to `EncoderBertMlx::pair_scores`; the batches'
/// scores back to back are `pairs × labels` in the plan's order.
fn pair_scores_mlx(path: &EncoderBertMlx, plan: &Plan, encodings: &[Encoding]) -> Result<Vec<f32>, Error> {
    let mut values = Vec::new();
    for batch in &plan.batches {
        let ids: Vec<u32> = plan.order[batch.first..batch.first + batch.sequences()]
            .iter()
            .flat_map(|&pair| encodings[pair].ids.iter().copied())
            .collect();
        values.extend(path.pair_scores(&ids, &batch.extents)?);
    }
    Ok(values)
}

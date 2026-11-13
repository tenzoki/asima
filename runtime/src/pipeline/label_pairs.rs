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

use std::time::Instant;

use crate::error::Error;
use crate::gpu::routines::{Operand, Precision};
use crate::model::Model;
use crate::model::encoder_bert::BatchOutput;
use crate::model::heads::{HeadOutput, HeadPath, argmax, softmax};
use crate::tokenizer::Encoding;

use super::timers::{CpuStage, Timers};
use super::{
    LabelOptions, LabelPairsResult, LabelledPair, PlanBuffers, limit_for, over_limit, pack, read_values, run_plan,
    timed, tokenise_parallel, unsort,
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
    let Some(HeadPath::Sequence(_)) = path.head() else {
        return Err(Error::argument(format!(
            "{} carries no sequence-label head; it takes {}",
            model.config().class,
            if model.modules().is_some() { "embed" } else { "the token-label call" }
        )));
    };
    let labels = path.head().map_or(0, HeadPath::labels) as usize;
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

    let device = model.device();
    let width = model.width();
    let (inputs, pooled, dense, scores) = timed(&mut timers, CpuStage::Upload, || {
        Ok::<_, Error>((
            PlanBuffers::new(device, &plan, &encodings)?,
            device.new_buffer(pairs.len() * width * 4)?,
            device.new_buffer(pairs.len() * width * 4)?,
            device.new_buffer(pairs.len() * labels * 4)?,
        ))
    })?;
    let pipelines = path.pipelines(model.libraries(), None)?;
    run_plan(model, path, &pipelines, &plan, &inputs, &mut timers, |batch| {
        Some(BatchOutput::Head(HeadOutput::Sequence {
            pooled: Operand { buffer: &pooled, offset: batch.first * width * 4 },
            dense: Operand { buffer: &dense, offset: batch.first * width * 4 },
            scores: Operand { buffer: &scores, offset: batch.first * labels * 4 },
        }))
    })?;

    // SAFETY: every pass that wrote the scores has completed.
    let values = timed(&mut timers, CpuStage::Download, || unsafe {
        read_values(&scores, Precision::F32, pairs.len() * labels)
    });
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

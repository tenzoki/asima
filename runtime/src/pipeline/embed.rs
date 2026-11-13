//! The embedding pipeline: texts in, one vector per text out.
//!
//! 1. **Tokenisation**, on the CPU, in parallel over the texts
//!    ([`super::tokenise_parallel`]); the prefix of [`EmbedOptions`] goes in
//!    front of every text, and every text is shortened to the token limit
//!    with its flag, or, with `refuse_over_limit` set, the first text over
//!    the limit fails the call as an argument error naming it.
//! 2. **Sorting and packing** ([`super::pack`]): length order, batches of
//!    [`super::BATCH_SEQUENCES`], the ids of every batch in one buffer and
//!    the extents of every batch in one table, so that nothing on the CPU
//!    side is written while a pass runs.
//! 3. **GPU passes** ([`super::run_plan`]): one command buffer per packed
//!    batch, the whole path of the model (`crate::model::ModelPath`) with
//!    the pooling dispatch at its end writing the batch's rows of one
//!    output buffer.
//! 4. **Pooling, cut and unit length** are the `pool_normalise` dispatch of
//!    step 3: the pooling the model's modules prescribe, the first `n`
//!    columns when the caller cut, and the scaling to unit length where a
//!    `Normalize` module follows the pooling.
//! 5. **The result** is read from the output buffer once every pass has
//!    completed, put back into the caller's order, and each text carries
//!    its `shortened` flag and its token count.
//!
//! With [`Timers`] handed in ([`embed_timed`]), every CPU stage is timed
//! and the GPU section runs with a command buffer per dispatch
//! (`super::timers`); without them nothing is timed and the path is the one
//! above.
//!
//! [`hidden_states`] runs the same path over one sequence with a
//! [`Trace`] sink, a command buffer per level, and returns the hidden state
//! after every level: the layer test's input.

use std::time::Instant;

use crate::error::Error;
use crate::gpu::routines::Operand;
use crate::model::Model;
use crate::model::encoder_bert::{BatchInputs, BatchOutput, PoolOutput, Run, Trace};
use crate::tokenizer::Encoding;

use super::timers::{CpuStage, Timers};
use super::{
    EmbedOptions, EmbedResult, Embedding, PlanBuffers, limit_for, over_limit, pack, run_plan, timed, tokenise_parallel,
    unsort, weight_buffers, workspace_for,
};

/// Embeds `texts` with `model` (module header).
pub fn embed(model: &Model, texts: &[&str], options: &EmbedOptions) -> Result<EmbedResult, Error> {
    embed_with(model, texts, options, None)
}

/// [`embed`] with every stage timed into `timers` (module header).
pub fn embed_timed(
    model: &Model,
    texts: &[&str],
    options: &EmbedOptions,
    timers: &mut Timers,
) -> Result<EmbedResult, Error> {
    embed_with(model, texts, options, Some(timers))
}

fn embed_with(
    model: &Model,
    texts: &[&str],
    options: &EmbedOptions,
    mut timers: Option<&mut Timers>,
) -> Result<EmbedResult, Error> {
    let started = Instant::now();
    let Some(modules) = model.modules() else {
        return Err(Error::argument(format!(
            "{} carries a label head and no sentence-transformers modules; it takes the label calls, not embed",
            model.config().class
        )));
    };
    let width = model.width();
    let dimension = match options.dimensions {
        None => width,
        Some(cut) if cut >= 1 && cut <= width => cut,
        Some(cut) => {
            return Err(Error::argument(format!("a cut to {cut} dimensions; the model's vectors have {width}")));
        }
    };
    let limit = limit_for(model, options.token_limit)?;
    if texts.is_empty() {
        return Ok(EmbedResult { dimension, embeddings: Vec::new() });
    }

    let tokenizer = model.tokenizer();
    let prefix = options.prefix.as_deref();
    let with_prefix = |text: &str| match prefix {
        Some(prefix) => format!("{prefix}{text}"),
        None => text.to_owned(),
    };
    let encodings = timed(&mut timers, CpuStage::Tokenise, || {
        tokenise_parallel(texts, |text| tokenizer.encode(&with_prefix(text), Some(limit)))
    });
    if options.refuse_over_limit
        && let Some(index) = encodings.iter().position(|encoding| encoding.shortened)
    {
        // The count is taken on the error path alone: the text is encoded
        // once more without a limit, which costs one text when the call
        // fails and nothing when it succeeds.
        let tokens = tokenizer.encode(&with_prefix(texts[index]), None).len();
        return Err(over_limit("texts", index, tokens, limit));
    }
    let plan = timed(&mut timers, CpuStage::Pack, || {
        let lengths: Vec<usize> = encodings.iter().map(Encoding::len).collect();
        pack(&lengths)
    });

    let path = model.path();
    let device = model.device();
    let (inputs, mut output) = timed(&mut timers, CpuStage::Upload, || {
        Ok::<_, Error>((PlanBuffers::new(device, &plan, &encodings)?, device.new_buffer(texts.len() * dimension * 4)?))
    })?;
    let pipelines = path.pipelines(model.libraries(), Some(modules.pooling()))?;
    run_plan(model, path, &pipelines, &plan, &inputs, &mut timers, |batch| {
        Some(BatchOutput::Pool(PoolOutput {
            rows: Operand { buffer: &output, offset: batch.first * dimension * 4 },
            width: dimension as u32,
        }))
    })?;

    // SAFETY: every pass that wrote the output has completed.
    let pooled = unsafe { output.bytes_mut() };
    let rows: Vec<Vec<f32>> = timed(&mut timers, CpuStage::Download, || {
        pooled
            .chunks_exact(dimension * 4)
            .map(|row| {
                row.chunks_exact(4).map(|chunk| f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])).collect()
            })
            .collect()
    });
    let embeddings = timed(&mut timers, CpuStage::Reorder, || {
        let rows = unsort(&plan.order, rows);
        encodings
            .iter()
            .zip(rows)
            .map(|(encoding, vector)| Embedding { vector, shortened: encoding.shortened, tokens: encoding.len() })
            .collect()
    });
    if let Some(timers) = timers {
        timers.add_call(started.elapsed().as_secs_f64());
    }
    Ok(EmbedResult { dimension, embeddings })
}

/// The hidden state of one sequence after every level (module header).
pub fn hidden_states(model: &Model, ids: &[u32]) -> Result<Vec<Vec<f32>>, Error> {
    if ids.is_empty() || ids.len() > model.positions() {
        return Err(Error::argument(format!(
            "a sequence of {} tokens; the path takes 1 to {}",
            ids.len(),
            model.positions()
        )));
    }
    let path = model.path();
    let device = model.device();
    let encoding = Encoding { ids: ids.to_vec(), type_ids: vec![0; ids.len()], shortened: false };
    let plan = pack(&[ids.len()]);
    let inputs = PlanBuffers::new(device, &plan, std::slice::from_ref(&encoding))?;
    let pipelines = path.pipelines(model.libraries(), None)?;
    let buffers = path.buffers(weight_buffers(model)?);
    let mut guard = model.workspace().lock().map_err(|_| Error::gpu("the workspace lock is poisoned"))?;
    let workspace = workspace_for(&mut guard, device, path, plan.largest_tokens(), 1, plan.largest_max_length())?;
    let run = Run { pipelines: &pipelines, workspace, buffers: &buffers };
    let batch = &plan.batches[0];
    let batch_inputs = BatchInputs {
        tokens: batch.tokens,
        sequences: 1,
        max_length: batch.max_length,
        ids: Operand::whole(&inputs.ids),
        extents: Operand::whole(&inputs.extents),
        output: None,
    };
    let mut trace = Trace::new(device, path.shape().width, path.options().activations);
    path.encode(&run, &batch_inputs, &mut trace)?;
    trace.finish()?;
    Ok(trace.states)
}

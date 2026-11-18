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
//!
//! The MLX path (`crate::mlx::encoder_bert_mlx`,
//! `ModelPath::EncoderBertMlx`) takes stages 3 and 4 as one call per packed
//! batch ([`pooled_rows_mlx`]): the same ids and extents the Metal path
//! uploads, the pooled rows back in float32, nothing of stages 1, 2 and 5
//! changed. Stage timers are not implemented for it; a timed call on that
//! path is refused as an argument error naming the path.
//!
//! The llama.cpp path (`crate::llama::embedder`, `ModelPath::EmbedderLlama`)
//! is fed the same way ([`pooled_rows_llama`]): per packed batch the ids
//! and the extents, one pooled row of `dimension` values per sequence back,
//! scaled to unit length by the path where the model normalises. Stage
//! timers are refused on it as on the MLX path, and so is
//! [`hidden_states`]: the library's graph exposes no per-level state.

use std::time::Instant;

use crate::error::Error;
use crate::gpu::routines::Operand;
use crate::gpu::routines::pool::PoolOptions;
use crate::llama::embedder::EmbedderLlama;
use crate::mlx::encoder_bert_mlx::{EncoderBertMlx, timers_not_implemented};
use crate::model::encoder_bert::{BatchInputs, BatchOutput, PoolOutput, Run, Trace};
use crate::model::{Model, ModelPath};
use crate::tokenizer::Encoding;

use super::timers::{CpuStage, Timers};
use super::{
    EmbedOptions, EmbedResult, Embedding, Plan, PlanBuffers, limit_for, over_limit, pack, run_plan, timed,
    tokenise_parallel, unsort, weight_buffers, workspace_for,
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
    let rows = match path {
        ModelPath::EncoderBertMlx(mlx) => {
            if timers.is_some() {
                return Err(timers_not_implemented());
            }
            pooled_rows_mlx(mlx, &plan, &encodings, modules.pooling(), dimension)?
        }
        ModelPath::EmbedderLlama(llama) => {
            if timers.is_some() {
                return Err(Error::argument(
                    "stage timers are not implemented for the llama.cpp path (ASIRL_BACKEND=llamacpp): the library schedules its own command buffers, so no dispatch can be timed on its own; run the call without timers",
                ));
            }
            pooled_rows_llama(llama, &plan, &encodings, dimension)?
        }
        _ => pooled_rows_metal(model, path, &plan, &encodings, modules.pooling(), dimension, &mut timers)?,
    };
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

/// Stages 3 and 4 on the Metal path (module header): the ids and extents
/// uploaded, one command buffer per packed batch with the pooling dispatch
/// at its end, and the pooled rows read back in the plan's order, one
/// vector of `dimension` per sequence.
fn pooled_rows_metal(
    model: &Model,
    path: &ModelPath,
    plan: &Plan,
    encodings: &[Encoding],
    pooling: PoolOptions,
    dimension: usize,
    timers: &mut Option<&mut Timers>,
) -> Result<Vec<Vec<f32>>, Error> {
    let device = model.device();
    let (inputs, mut output) = timed(timers, CpuStage::Upload, || {
        Ok::<_, Error>((
            PlanBuffers::new(device, plan, encodings)?,
            device.new_buffer(plan.order.len() * dimension * 4)?,
        ))
    })?;
    let pipelines = path.pipelines(model.libraries(), Some(pooling))?;
    run_plan(model, path, &pipelines, plan, &inputs, timers, |batch| {
        Some(BatchOutput::Pool(PoolOutput {
            rows: Operand { buffer: &output, offset: batch.first * dimension * 4 },
            width: dimension as u32,
        }))
    })?;

    // SAFETY: every pass that wrote the output has completed.
    let pooled = unsafe { output.bytes_mut() };
    Ok(timed(timers, CpuStage::Download, || {
        pooled
            .chunks_exact(dimension * 4)
            .map(|row| {
                row.chunks_exact(4).map(|chunk| f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])).collect()
            })
            .collect()
    }))
}

/// Stages 3 and 4 on the MLX path (module header): per packed batch the
/// ids of its sequences in the plan's order and its extent table, handed to
/// `EncoderBertMlx::encode_batch`, whose pooled rows come back in float32;
/// one vector of `dimension` per sequence in the plan's order.
fn pooled_rows_mlx(
    path: &EncoderBertMlx,
    plan: &Plan,
    encodings: &[Encoding],
    pooling: PoolOptions,
    dimension: usize,
) -> Result<Vec<Vec<f32>>, Error> {
    let mut rows = Vec::with_capacity(plan.order.len());
    for batch in &plan.batches {
        let sequences = &plan.order[batch.first..batch.first + batch.sequences()];
        let ids: Vec<u32> = sequences.iter().flat_map(|&original| encodings[original].ids.iter().copied()).collect();
        let pooled = path.encode_batch(&ids, &batch.extents, pooling, dimension)?;
        rows.extend(pooled.chunks_exact(dimension).map(<[f32]>::to_vec));
    }
    Ok(rows)
}

/// Stages 3 and 4 on the llama.cpp path (module header): per packed batch
/// the ids of its sequences in the plan's order and its extent table,
/// handed to `EmbedderLlama::encode_batch`; one vector of `dimension` per
/// sequence in the plan's order.
fn pooled_rows_llama(
    path: &EmbedderLlama,
    plan: &Plan,
    encodings: &[Encoding],
    dimension: usize,
) -> Result<Vec<Vec<f32>>, Error> {
    let mut rows = Vec::with_capacity(plan.order.len());
    for batch in &plan.batches {
        let sequences = &plan.order[batch.first..batch.first + batch.sequences()];
        let ids: Vec<u32> = sequences.iter().flat_map(|&original| encodings[original].ids.iter().copied()).collect();
        let pooled = path.encode_batch(&ids, &batch.extents, dimension)?;
        rows.extend(pooled.chunks_exact(dimension).map(<[f32]>::to_vec));
    }
    Ok(rows)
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
    if let ModelPath::EncoderBertMlx(mlx) = path {
        return mlx.hidden_states(ids);
    }
    if let ModelPath::EmbedderLlama(_) = path {
        return Err(Error::unsupported(
            "the llama.cpp path exposes no hidden state per level; its graph is the library's (crate::llama::embedder)",
        ));
    }
    let device = model.device();
    let encoding = Encoding { ids: ids.to_vec(), type_ids: vec![0; ids.len()], shortened: false };
    let plan = pack(&[ids.len()]);
    let inputs = PlanBuffers::new(device, &plan, std::slice::from_ref(&encoding))?;
    let pipelines = path.pipelines(model.libraries(), None)?;
    let buffers = path.buffers(weight_buffers(model)?);
    let mut guard = model.workspace().lock().map_err(|_| Error::gpu("the workspace lock is poisoned"))?;
    let workspace = workspace_for(&mut guard, device, path, &plan.needs(path))?;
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

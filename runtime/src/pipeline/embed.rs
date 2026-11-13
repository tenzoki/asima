//! The embedding pipeline: texts in, one vector per text out.
//!
//! 1. **Tokenisation**, on the CPU, in parallel over the texts with standard
//!    library threads, as many as the machine has cores and never more than
//!    texts; the prefix of [`EmbedOptions`] goes in front of every text,
//!    and every text is shortened to the token limit with its flag.
//! 2. **Sorting and packing** ([`super::pack`]): length order, batches of
//!    [`super::BATCH_SEQUENCES`], the ids of every batch in one buffer and
//!    the extents of every batch in one table, so that nothing on the CPU
//!    side is written while a pass runs.
//! 3. **GPU passes**: one command buffer per packed batch, the whole path
//!    of [`EncoderBert`] with the pooling dispatch at its end writing the
//!    batch's rows of one output buffer. At most [`IN_FLIGHT`] command
//!    buffers are committed ahead of the GPU; the batches share one
//!    workspace, which is sound because command buffers of one queue run in
//!    the order they are committed.
//! 4. **Pooling, cut and unit length** are the `pool_normalise` dispatch of
//!    step 3: the pooling the model's modules prescribe, the first `n`
//!    columns when the caller cut, and the scaling to unit length where a
//!    `Normalize` module follows the pooling.
//! 5. **The result** is read from the output buffer once every pass has
//!    completed, put back into the caller's order, and each text carries
//!    its `shortened` flag and its token count.
//!
//! With [`Timers`] handed in ([`embed_timed`]), every CPU stage is timed
//! and the GPU section runs through a [`Timed`] sink, one command buffer
//! per dispatch, waited for batch by batch (`super::timers`); without them
//! nothing is timed and the path is the one above.
//!
//! [`hidden_states`] runs the same path over one sequence with a
//! [`Trace`] sink, a command buffer per level, and returns the hidden state
//! after every level: the layer test's input.

use std::thread;
use std::time::Instant;

use crate::error::Error;
use crate::gpu::routines::Operand;
use crate::gpu::routines::pool::PoolOptions;
use crate::gpu::{Buffer, Device, SubmittedPass};
use crate::model::encoder_bert::{BatchInputs, EncoderBert, OnePass, PoolOutput, Run, Timed, Trace, Workspace};
use crate::model::{Model, ModelPath};
use crate::tokenizer::Encoding;

use super::timers::{CpuStage, Timers};
use super::{EmbedOptions, EmbedResult, Embedding, Plan, pack};

/// The command buffers committed ahead of the GPU before the oldest is
/// waited for: the CPU encodes ahead without running away.
pub const IN_FLIGHT: usize = 8;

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

/// Runs `body` as `stage` when timers are on, plainly otherwise.
fn timed<T>(timers: &mut Option<&mut Timers>, stage: CpuStage, body: impl FnOnce() -> T) -> T {
    match timers {
        Some(timers) => timers.time(stage, body),
        None => body(),
    }
}

#[allow(clippy::too_many_lines)]
fn embed_with(
    model: &Model,
    texts: &[&str],
    options: &EmbedOptions,
    mut timers: Option<&mut Timers>,
) -> Result<EmbedResult, Error> {
    let started = Instant::now();
    let width = model.width();
    let dimension = match options.dimensions {
        None => width,
        Some(cut) if cut >= 1 && cut <= width => cut,
        Some(cut) => {
            return Err(Error::argument(format!("a cut to {cut} dimensions; the model's vectors have {width}")));
        }
    };
    let limit = match options.token_limit {
        None => model.token_limit(),
        Some(limit) if limit >= 1 && limit <= model.positions() => limit,
        Some(limit) => {
            return Err(Error::argument(format!(
                "a token limit of {limit}; the model's position table holds {} tokens",
                model.positions()
            )));
        }
    };
    if texts.is_empty() {
        return Ok(EmbedResult { dimension, embeddings: Vec::new() });
    }

    let encodings = timed(&mut timers, CpuStage::Tokenise, || tokenise(model, texts, options.prefix.as_deref(), limit));
    let plan = timed(&mut timers, CpuStage::Pack, || {
        let lengths: Vec<usize> = encodings.iter().map(Encoding::len).collect();
        pack(&lengths)
    });

    let ModelPath::EncoderBert(path) = model.path();
    let device = model.device();
    let (inputs, mut output) = timed(&mut timers, CpuStage::Upload, || {
        Ok::<_, Error>((PlanBuffers::new(device, &plan, &encodings)?, device.new_buffer(texts.len() * dimension * 4)?))
    })?;
    let pooling = PoolOptions { pooling: model.modules().pooling, normalise: model.modules().normalise };
    let pipelines = path.pipelines(model.libraries(), Some(pooling))?;
    let buffers = path.buffers(weight_buffers(model)?);

    let mut guard = model.workspace().lock().map_err(|_| Error::gpu("the workspace lock is poisoned"))?;
    let workspace = workspace_for(&mut guard, device, path, plan.largest_tokens(), plan.largest_sequences())?;
    let run = Run { pipelines: &pipelines, workspace, buffers: &buffers };

    let gpu_started = Instant::now();
    let mut in_flight: Vec<SubmittedPass> = Vec::with_capacity(IN_FLIGHT + 1);
    let mut extent_start = 0usize;
    for batch in &plan.batches {
        let sequences = batch.sequences();
        let inputs = BatchInputs {
            tokens: batch.tokens,
            sequences: sequences as u32,
            max_length: batch.max_length,
            ids: Operand { buffer: &inputs.ids, offset: batch.token_start * 4 },
            extents: Operand { buffer: &inputs.extents, offset: extent_start * 8 },
            output: Some(PoolOutput {
                rows: Operand { buffer: &output, offset: batch.first * dimension * 4 },
                width: dimension as u32,
            }),
        };
        extent_start += sequences;
        if let Some(timers) = timers.as_deref_mut() {
            // One command buffer per dispatch, waited for per batch: the
            // stage shares, not the plain wall time (super::timers).
            let mut sink = Timed::new(device);
            path.encode(&run, &inputs, &mut sink)?;
            sink.finish(timers)?;
        } else {
            let mut sink = OnePass::new(device.begin_pass()?);
            path.encode(&run, &inputs, &mut sink)?;
            in_flight.push(sink.into_pass()?.commit()?);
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
        let mut position = vec![0usize; texts.len()];
        for (sorted, &original) in plan.order.iter().enumerate() {
            position[original] = sorted;
        }
        let mut rows: Vec<Option<Vec<f32>>> = rows.into_iter().map(Some).collect();
        encodings
            .iter()
            .zip(&position)
            .map(|(encoding, &sorted)| Embedding {
                vector: rows[sorted].take().expect("every sorted row is used once"),
                shortened: encoding.shortened,
                tokens: encoding.len(),
            })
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
    let ModelPath::EncoderBert(path) = model.path();
    let device = model.device();
    let encoding = Encoding { ids: ids.to_vec(), type_ids: vec![0; ids.len()], shortened: false };
    let plan = pack(&[ids.len()]);
    let inputs = PlanBuffers::new(device, &plan, std::slice::from_ref(&encoding))?;
    let pipelines = path.pipelines(model.libraries(), None)?;
    let buffers = path.buffers(weight_buffers(model)?);
    let mut guard = model.workspace().lock().map_err(|_| Error::gpu("the workspace lock is poisoned"))?;
    let workspace = workspace_for(&mut guard, device, path, plan.largest_tokens(), 1)?;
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

/// Tokenises `texts` in parallel, in the caller's order.
fn tokenise(model: &Model, texts: &[&str], prefix: Option<&str>, limit: usize) -> Vec<Encoding> {
    let tokenizer = model.tokenizer();
    let encode = |text: &str| match prefix {
        Some(prefix) => tokenizer.encode(&format!("{prefix}{text}"), Some(limit)),
        None => tokenizer.encode(text, Some(limit)),
    };
    let threads = thread::available_parallelism().map_or(1, usize::from).min(texts.len()).max(1);
    if threads == 1 {
        return texts.iter().map(|text| encode(text)).collect();
    }
    let per_thread = texts.len().div_ceil(threads);
    thread::scope(|scope| {
        let handles: Vec<_> = texts
            .chunks(per_thread)
            .map(|chunk| scope.spawn(move || chunk.iter().map(|text| encode(text)).collect::<Vec<_>>()))
            .collect();
        handles.into_iter().flat_map(|handle| handle.join().expect("a tokenising thread does not panic")).collect()
    })
}

/// The ids and extents of a whole plan on the GPU.
struct PlanBuffers {
    ids: Buffer,
    extents: Buffer,
}

impl PlanBuffers {
    fn new(device: &Device, plan: &Plan, encodings: &[Encoding]) -> Result<PlanBuffers, Error> {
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
fn weight_buffers(model: &Model) -> Result<Vec<&Buffer>, Error> {
    model
        .weights()
        .buffers()
        .map(|buffer| buffer.ok_or_else(|| Error::gpu("a weight file is not wrapped as a GPU buffer")))
        .collect()
}

/// The model's workspace, made or grown to take `tokens` rows in `sequences`
/// sequences.
fn workspace_for<'g>(
    guard: &'g mut Option<Workspace>,
    device: &Device,
    path: &EncoderBert,
    tokens: u32,
    sequences: u32,
) -> Result<&'g Workspace, Error> {
    let fits = guard.as_ref().is_some_and(|workspace| workspace.fits(tokens, sequences));
    if !fits {
        *guard = Some(Workspace::new(device, path, tokens, sequences)?);
    }
    Ok(guard.as_ref().expect("a workspace was made"))
}

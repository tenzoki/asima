//! `PART=variants`: the sweep of the kernel variants (plan step 32,
//! `runtime/src/gpu/variants.rs`). Per kernel with tunables, every
//! candidate of its sweep grid and the M2 defaults are compiled through
//! the runtime's own variant compile (`Device::compile_variant`), run over
//! the shapes the own-capable encoders dispatch with random weights and
//! inputs, timed, and compared with the M2 defaults' output of the same
//! run.
//!
//! # The shapes
//!
//! Per model (every encoder of `bench/models.toml` of an architecture the
//! own path serves: bert, xlm-roberta, gte) and per batch of [`BATCHES`]
//! (16 sequences of 128 tokens, which fills the GPU, and one of 64, which
//! does not), the dispatches of one layer at the model's width, heads,
//! head dimension and intermediate size: for `linear` the fused projection,
//! the output projection, the up projection with the activation and the
//! down projection (all with a bias); for `attention` the streaming form
//! the forward ships (without the rotation of the GTE models); for `norm`
//! the post-norm with a residual; for `embed` the embedding with a position
//! and a type table over a word table of at most [`EMBED_VOCAB`] rows (the
//! gather does not depend on the table's length); for `gate` the GTE
//! models' gate over the intermediate width; for `pool` the model's pooling
//! over the batch. The activations take the type the runtime ships for the
//! model (`PathChoice::measured`), the product weights f16.
//!
//! # Timing
//!
//! One command buffer per (candidate, model, batch, pass) holds one
//! dispatch of each shape. The candidates run interleaved and rotated
//! ([`ORDER`]): per (model, batch) every candidate runs once per round, and
//! each round starts at another candidate, so that none, the M2 defaults
//! included, takes whatever a first run costs (issue 261118-1735: the
//! defaults used to run first in every kernel). After the warm-up rounds,
//! the timed rounds give each candidate's median GPU seconds and spread
//! (slowest minus fastest), as `bench/harness/stats.py` defines them. A
//! candidate's figure is the sum of its medians over every model and batch;
//! the record keeps each.
//!
//! # Findings
//!
//! Since each round runs every candidate, a candidate's round totals pair
//! with the defaults'; [`FINDING_RULE`] names the best a finding only when
//! it is faster in every timed round. With `--previous` (the Makefile passes
//! the machine's newest record) each kernel also says whether the previous
//! record's best survives by the same rule, or is not a finding.
//!
//! # Closeness
//!
//! Each candidate's outputs are compared element by element with the M2
//! defaults' outputs of the same inputs, within the tolerance of the
//! kernels' fp16 unit test (`runtime/tests/kernel_f16.rs`): |Δ| ≤ 1e-3 +
//! 1e-3 · |reference|. A candidate that does not compile or that the
//! routine refuses is recorded with its reason and no time.

use asirl::gpu::reference::f16_to_f32;
use asirl::gpu::routines::attention::{Attention, AttentionOperands, AttentionOptions, AttentionShape, Form};
use asirl::gpu::routines::embed::{Embed, EmbedOperands, EmbedOptions, EmbedShape};
use asirl::gpu::routines::gate::{Gate, GateShape};
use asirl::gpu::routines::linear::{Activation, Filling, Linear, LinearShape, WeightDtype};
use asirl::gpu::routines::norm::{Norm, NormKind, NormOperands, NormOptions, NormShape};
use asirl::gpu::routines::pool::{Pool, PoolOptions, PoolShape};
use asirl::gpu::routines::{Operand, Precision};
use asirl::gpu::variants::{Kernel, MacroSet};
use asirl::gpu::{Buffer, Device, Library};

use crate::encoders::{Failure, Kind, ModelShape, PathChoice, Random, bytes_of, median, random_table, spread};
use crate::json::Json;

/// The batches per model: sequences × tokens each.
pub const BATCHES: [(u32, u32); 2] = [(16, 128), (1, 64)];

/// The most rows of the word table the embedding sweep reads.
pub const EMBED_VOCAB: u32 = 4096;

/// The tolerance of `runtime/tests/kernel_f16.rs`.
pub const ABSOLUTE_TOLERANCE: f32 = 1e-3;
/// The relative part of the same tolerance.
pub const RELATIVE_TOLERANCE: f32 = 1e-3;

/// The inputs of one (model, batch): every buffer any kernel reads.
struct Inputs {
    tokens: u32,
    sequences: u32,
    max_length: u32,
    precision: Precision,
    /// `tokens × max(width, intermediate)`, the products' and the norm's x.
    x_wide: Buffer,
    /// `tokens × width`, the norm's residual.
    residual: Buffer,
    /// `tokens × (q + 2 kv)`, the fused projection's output shape: q, k, v.
    qkv: Buffer,
    /// `tokens × 2·intermediate`, the gate's x.
    gate_x: Buffer,
    /// The weights of the four products, f16, each `n × k`, and their biases.
    weights: Vec<(Buffer, Buffer)>,
    gamma: Buffer,
    beta: Buffer,
    extents: Buffer,
    ids: Buffer,
    word: Buffer,
    position: Buffer,
    types: Buffer,
}

fn activation_dtype(precision: Precision) -> WeightDtype {
    match precision {
        Precision::F32 => WeightDtype::F32,
        Precision::F16 => WeightDtype::F16,
    }
}

/// The four products of one layer: (n, k, activation).
fn products(shape: &ModelShape) -> [(u32, u32, Activation); 4] {
    let fused = shape.heads * shape.head_dim + 2 * shape.kv_heads * shape.head_dim;
    [
        (fused, shape.width, Activation::None),
        (shape.width, shape.width, Activation::None),
        (shape.intermediate, shape.width, Activation::Gelu),
        (shape.width, shape.intermediate, Activation::None),
    ]
}

fn embed_rows(shape: &ModelShape) -> (u32, u32, u32) {
    (shape.vocab.min(EMBED_VOCAB), shape.positions, shape.type_rows.max(1))
}

impl Inputs {
    fn new(
        device: &Device,
        shape: &ModelShape,
        path: PathChoice,
        batch: (u32, u32),
        seed: u64,
    ) -> Result<Inputs, Failure> {
        let (sequences, length) = batch;
        let length = length.min(shape.token_limit);
        let tokens = sequences * length;
        let precision = path.precision;
        let dtype = activation_dtype(precision);
        let mut random = Random::new(seed);
        let wide = shape.width.max(shape.intermediate) as usize;
        let rows = tokens as usize;
        let fused = (shape.heads * shape.head_dim + 2 * shape.kv_heads * shape.head_dim) as usize;
        let mut weights = Vec::new();
        for (n, k, _) in products(shape) {
            let w = random_table(device, &mut random, WeightDtype::F16, n as usize * k as usize, 0.05)?;
            let b = random_table(device, &mut random, WeightDtype::F32, n as usize, 0.1)?;
            weights.push((w, b));
        }
        let extents: Vec<u8> =
            (0..sequences).flat_map(|index| [(index * length).to_ne_bytes(), length.to_ne_bytes()].concat()).collect();
        let (vocab, positions, type_rows) = embed_rows(shape);
        let ids: Vec<u8> = (0..tokens).flat_map(|_| random.below(vocab).to_ne_bytes()).collect();
        let width = shape.width as usize;
        Ok(Inputs {
            tokens,
            sequences,
            max_length: length,
            precision,
            x_wide: random_table(device, &mut random, dtype, rows * wide, 1.0)?,
            residual: random_table(device, &mut random, dtype, rows * width, 1.0)?,
            qkv: random_table(device, &mut random, dtype, rows * fused, 1.0)?,
            gate_x: random_table(device, &mut random, dtype, rows * 2 * shape.intermediate as usize, 2.0)?,
            weights,
            gamma: random_table(device, &mut random, WeightDtype::F32, width, 1.0)?,
            beta: random_table(device, &mut random, WeightDtype::F32, width, 0.1)?,
            extents: bytes_of(device, &extents)?,
            ids: bytes_of(device, &ids)?,
            word: random_table(device, &mut random, shape.dtype, vocab as usize * width, 0.5)?,
            position: random_table(device, &mut random, shape.dtype, positions as usize * width, 0.5)?,
            types: random_table(device, &mut random, shape.dtype, type_rows as usize * width, 0.5)?,
        })
    }
}

/// The output buffers of one candidate over one (model, batch), one per
/// shape, and the element type each holds.
struct Outputs {
    buffers: Vec<(Buffer, Precision)>,
}

fn read(buffer: &Buffer, precision: Precision) -> Vec<f32> {
    // SAFETY: read after the pass that wrote the buffer completed.
    let bytes = unsafe { buffer.bytes() };
    match precision {
        Precision::F16 => bytes.chunks_exact(2).map(|c| f16_to_f32(u16::from_ne_bytes([c[0], c[1]]))).collect(),
        Precision::F32 => bytes.chunks_exact(4).map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]])).collect(),
    }
}

/// Encodes every shape `kernel` dispatches for `shape` over `inputs` into
/// `pass`, writing into `outputs` (made on the first call).
#[allow(clippy::too_many_lines)]
fn encode(
    device: &Device,
    library: &Library,
    kernel: Kernel,
    shape: &ModelShape,
    inputs: &Inputs,
    outputs: &mut Option<Outputs>,
    pass: &mut asirl::gpu::Pass,
) -> Result<(), Failure> {
    let precision = inputs.precision;
    let element = precision.size();
    let tokens = inputs.tokens;
    let width = shape.width;
    let make = |count: usize, precision: Precision| -> Result<(Buffer, Precision), Failure> {
        Ok((device.new_buffer((count * precision.size()).max(4))?, precision))
    };
    match kernel {
        Kernel::Linear => {
            let filling = Filling::of(library)?;
            let shapes = products(shape);
            if outputs.is_none() {
                let buffers = shapes
                    .iter()
                    .map(|(n, _, _)| make(tokens as usize * *n as usize, precision))
                    .collect::<Result<Vec<_>, _>>()?;
                *outputs = Some(Outputs { buffers });
            }
            let out = outputs.as_ref().expect("made above");
            for (index, (n, k, activation)) in shapes.into_iter().enumerate() {
                let role = filling.role(tokens, n);
                let linear = Linear::for_role(library, WeightDtype::F16, true, activation, role, precision)?;
                let product = LinearShape { m: tokens, n, k, ldx: k, ldw: k, ldy: n };
                let (w, b) = &inputs.weights[index];
                linear.encode(
                    pass,
                    &product,
                    Operand::whole(&inputs.x_wide),
                    Operand::whole(w),
                    Some(Operand::whole(b)),
                    Operand::whole(&out.buffers[index].0),
                )?;
            }
        }
        Kernel::Attention => {
            let q_width = shape.heads * shape.head_dim;
            let kv_width = shape.kv_heads * shape.head_dim;
            let fused = q_width + 2 * kv_width;
            if outputs.is_none() {
                *outputs = Some(Outputs { buffers: vec![make(tokens as usize * q_width as usize, precision)?] });
            }
            let out = outputs.as_ref().expect("made above");
            let attention = Attention::with_precision(
                library,
                shape.head_dim,
                AttentionOptions { form: Form::Streaming, ..AttentionOptions::default() },
                precision,
            )?;
            let mut dims =
                AttentionShape::packed(tokens, inputs.sequences, inputs.max_length, shape.heads, shape.head_dim);
            dims.kv_heads = shape.kv_heads;
            dims.ldq = fused;
            dims.ldk = fused;
            dims.ldv = fused;
            dims.ldo = q_width;
            let at = |columns: u32| Operand { buffer: &inputs.qkv, offset: columns as usize * element };
            attention.encode(
                pass,
                &dims,
                &AttentionOperands {
                    q: at(0),
                    k: at(q_width),
                    v: at(q_width + kv_width),
                    o: Operand::whole(&out.buffers[0].0),
                    extents: Operand::whole(&inputs.extents),
                    scratch: None,
                },
            )?;
        }
        Kernel::Norm => {
            if outputs.is_none() {
                *outputs = Some(Outputs { buffers: vec![make(tokens as usize * width as usize, precision)?] });
            }
            let out = outputs.as_ref().expect("made above");
            let norm = Norm::with_precision(
                library,
                NormOptions { kind: NormKind::LayerNorm, residual: true, write_sum: false },
                precision,
            )?;
            let dims = NormShape {
                rows: tokens,
                groups: 1,
                width,
                ldx: width,
                ldr: width,
                ldy: width,
                lds: width,
                eps: shape.eps as f32,
            };
            norm.encode(
                pass,
                &dims,
                &NormOperands {
                    x: Operand::whole(&inputs.x_wide),
                    residual: Some(Operand::whole(&inputs.residual)),
                    gamma: Operand::whole(&inputs.gamma),
                    beta: Some(Operand::whole(&inputs.beta)),
                    y: Operand::whole(&out.buffers[0].0),
                    sum: None,
                },
            )?;
        }
        Kernel::Embed => {
            if outputs.is_none() {
                *outputs = Some(Outputs { buffers: vec![make(tokens as usize * width as usize, precision)?] });
            }
            let out = outputs.as_ref().expect("made above");
            let (vocab, positions, types) = embed_rows(shape);
            let embed = Embed::with_precision(
                library,
                EmbedOptions { dtype: shape.dtype, position_table: true, type_table: true, type_ids: false },
                precision,
            )?;
            let dims = EmbedShape {
                tokens,
                sequences: inputs.sequences,
                max_length: inputs.max_length,
                width,
                vocab,
                positions,
                types,
                position_offset: shape.position_offset,
                ldy: width,
                eps: shape.eps as f32,
            };
            embed.encode(
                pass,
                &dims,
                &EmbedOperands {
                    ids: Operand::whole(&inputs.ids),
                    extents: Operand::whole(&inputs.extents),
                    word: Operand::whole(&inputs.word),
                    position: Some(Operand::whole(&inputs.position)),
                    types: Some(Operand::whole(&inputs.types)),
                    type_ids: None,
                    gamma: Operand::whole(&inputs.gamma),
                    beta: Operand::whole(&inputs.beta),
                    y: Operand::whole(&out.buffers[0].0),
                },
            )?;
        }
        Kernel::Gate => {
            let n = shape.intermediate;
            if outputs.is_none() {
                *outputs = Some(Outputs { buffers: vec![make(tokens as usize * n as usize, precision)?] });
            }
            let out = outputs.as_ref().expect("made above");
            let gate = Gate::with_precision(library, Activation::Gelu, precision)?;
            gate.encode(
                pass,
                &GateShape { rows: tokens, n, ldx: 2 * n, ldy: n },
                Operand::whole(&inputs.gate_x),
                Operand::whole(&out.buffers[0].0),
            )?;
        }
        Kernel::Pool => {
            let pooling = shape.pooling.ok_or_else(|| format!("{}: no pooling", shape.name))?;
            let out_width = shape.out_width.min(width);
            if outputs.is_none() {
                *outputs = Some(Outputs {
                    buffers: vec![make(inputs.sequences as usize * out_width as usize, Precision::F32)?],
                });
            }
            let out = outputs.as_ref().expect("made above");
            let pool = Pool::with_precision(
                library,
                PoolOptions { pooling, normalise: shape.kind == Kind::Embed },
                precision,
            )?;
            pool.encode(
                pass,
                &PoolShape { tokens, sequences: inputs.sequences, width, out_width, ldx: width, ldy: out_width },
                Operand::whole(&inputs.x_wide),
                Operand::whole(&inputs.extents),
                Operand::whole(&out.buffers[0].0),
            )?;
        }
    }
    Ok(())
}

/// Whether the model dispatches `kernel` (`Pipelines::kernels` of the
/// runtime): the gate on the GTE models, the pooling where the model pools.
fn dispatches(shape: &ModelShape, kernel: Kernel) -> bool {
    match kernel {
        Kernel::Gate => shape.architecture == "gte",
        Kernel::Pool => shape.pooling.is_some(),
        Kernel::Attention | Kernel::Embed | Kernel::Linear | Kernel::Norm => true,
    }
}

/// One candidate's run over one (model, batch).
struct Point {
    model: String,
    batch: (u32, u32),
    seconds: Vec<f64>,
    worst: f32,
    close: bool,
    outputs: Vec<Vec<f32>>,
}

/// The order the candidates run in, stated in the record: per (model,
/// batch), round after round, each round one command buffer per candidate,
/// the warm-up rounds first; round `r` of the `j`-th (model, batch) of a
/// kernel runs the candidate list rotated by `r + j`.
pub const ORDER: &str = "interleaved and rotated: per (model, batch) the candidates run round after round, one command buffer each per round, the warm-up rounds first and the timed rounds after; round r of the j-th (model, batch) of a kernel runs the candidate list (the M2 defaults are its entry 0, a candidate like any other) rotated left by r + j, so over the rounds every candidate runs in every position of the round, and each candidate's warm-up and timed passes alternate with every other's; every library is compiled before the first round";

/// The candidate indices of one round: `0..count` rotated left by `shift`
/// ([`ORDER`]).
pub fn rotated(count: usize, shift: usize) -> Vec<usize> {
    (0..count).map(|index| (index + shift) % count).collect()
}

/// One command buffer of `kernel`'s shapes for `shape` over `inputs`, its
/// GPU seconds.
fn run_once(
    device: &Device,
    library: &Library,
    kernel: Kernel,
    shape: &ModelShape,
    inputs: &Inputs,
    outputs: &mut Option<Outputs>,
) -> Result<f64, Failure> {
    let mut pass = device.begin_pass()?;
    encode(device, library, kernel, shape, inputs, outputs, &mut pass)?;
    Ok(pass.commit()?.wait()?)
}

/// A candidate while its rounds run: its library (or why it has none), the
/// points finished so far and the timed rounds it ran first in.
struct Running {
    library: Result<Library, String>,
    points: Vec<Point>,
    runs_first: usize,
}

/// Runs every candidate over every (model, batch) of `kernel` in the order
/// of [`ORDER`]; per candidate its points, or the reason it has none.
fn run_interleaved(
    device: &Device,
    kernel: Kernel,
    sets: &[(String, MacroSet)],
    models: &[(ModelShape, Vec<Inputs>)],
    passes: usize,
    warm_up: usize,
) -> Vec<(Result<Vec<Point>, String>, usize)> {
    let mut running: Vec<Running> = sets
        .iter()
        .map(|(label, macros)| Running {
            library: device.compile_variant(kernel, label, macros).map_err(|error| error.to_string()),
            points: Vec::new(),
            runs_first: 0,
        })
        .collect();
    let points = models
        .iter()
        .filter(|(shape, _)| dispatches(shape, kernel))
        .flat_map(|(shape, batches)| batches.iter().map(move |inputs| (shape, inputs)));
    for (index, (shape, inputs)) in points.enumerate() {
        let mut outputs: Vec<Option<Outputs>> = sets.iter().map(|_| None).collect();
        let mut seconds: Vec<Vec<f64>> = sets.iter().map(|_| Vec::new()).collect();
        for round in 0..warm_up + passes {
            let mut first = true;
            for candidate in rotated(sets.len(), round + index) {
                let slot = &mut running[candidate];
                let Ok(library) = &slot.library else { continue };
                match run_once(device, library, kernel, shape, inputs, &mut outputs[candidate]) {
                    Ok(elapsed) if round >= warm_up => {
                        seconds[candidate].push(elapsed);
                        if first {
                            slot.runs_first += 1;
                        }
                    }
                    Ok(_) => {}
                    Err(error) => slot.library = Err(error.to_string()),
                }
                first = false;
            }
        }
        for (candidate, slot) in running.iter_mut().enumerate() {
            if slot.library.is_err() {
                continue;
            }
            let Some(out) = outputs[candidate].take() else {
                slot.library = Err("no dispatch".to_string());
                continue;
            };
            slot.points.push(Point {
                model: shape.name.clone(),
                batch: (inputs.sequences, inputs.max_length),
                seconds: std::mem::take(&mut seconds[candidate]),
                worst: 0.0,
                close: true,
                outputs: out.buffers.iter().map(|(buffer, precision)| read(buffer, *precision)).collect(),
            });
        }
    }
    running.into_iter().map(|slot| (slot.library.map(|_| slot.points), slot.runs_first)).collect()
}

/// The timed rounds in which `candidate`'s command buffers, summed over
/// every (model, batch), took less GPU time than the defaults' of the same
/// round: the paired comparison the interleaved order allows.
fn faster_rounds(candidate: &[Point], defaults: &[Point]) -> usize {
    let rounds = defaults.first().map_or(0, |point| point.seconds.len());
    (0..rounds)
        .filter(|&round| {
            let total = |points: &[Point]| points.iter().map(|point| point.seconds[round]).sum::<f64>();
            total(candidate) < total(defaults)
        })
        .count()
}

/// The rule by which a kernel's best candidate is a finding, stated in the
/// record.
pub const FINDING_RULE: &str = "a candidate other than the M2 defaults is a finding when it is within tolerance and its command buffers, summed over every model and batch of the kernel, took less GPU time than the defaults' in every timed round (the rounds pair the two, since both run in each round); otherwise its ratio is not a finding";

/// The previous record's verdict for one kernel, carried into this one so
/// that the record says whether the previous best survives.
pub struct Previous {
    /// The previous record's path, relative to the project root.
    pub path: String,
    /// Its SHA-256.
    pub sha256: String,
    /// The previous record's `kernels`.
    pub kernels: Vec<Json>,
}

/// Compares `candidate`'s outputs with `reference`'s and records the
/// largest difference and whether every element is within the tolerance.
fn compare(candidate: &mut Point, reference: &Point) {
    let mut worst = 0.0f32;
    let mut close = true;
    for (got, want) in candidate.outputs.iter().zip(&reference.outputs) {
        for (got, want) in got.iter().zip(want) {
            let difference = (got - want).abs();
            if !difference.is_nan() {
                worst = worst.max(difference);
            }
            if difference.is_nan() || difference > ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * want.abs() {
                close = false;
            }
        }
    }
    candidate.worst = worst;
    candidate.close = close;
}

/// The result of one candidate of one kernel.
struct Candidate {
    label: String,
    macros: MacroSet,
    points: Result<Vec<Point>, String>,
    /// The timed rounds it ran first in ([`ORDER`]).
    runs_first: usize,
    /// The timed rounds it was faster than the defaults in
    /// ([`faster_rounds`]); `None` when it or the defaults have no points.
    faster_rounds: Option<usize>,
}

impl Candidate {
    /// Whether it is a finding by [`FINDING_RULE`]; `defaults` is whether it
    /// is the defaults themselves, `rounds` the timed rounds.
    fn is_finding(&self, defaults: bool, rounds: usize) -> bool {
        !defaults && self.close() == Some(true) && self.faster_rounds == Some(rounds)
    }

    fn total(&self) -> Option<f64> {
        self.points.as_ref().ok().map(|points| points.iter().map(|point| median(&point.seconds)).sum())
    }

    fn total_spread(&self) -> Option<f64> {
        self.points.as_ref().ok().map(|points| points.iter().map(|point| spread(&point.seconds)).sum())
    }

    fn close(&self) -> Option<bool> {
        self.points.as_ref().ok().map(|points| points.iter().all(|point| point.close))
    }

    fn worst(&self) -> Option<f64> {
        self.points.as_ref().ok().map(|points| points.iter().map(|point| f64::from(point.worst)).fold(0.0, f64::max))
    }

    fn to_json(&self, defaults: Option<f64>) -> Json {
        let points = match &self.points {
            Ok(points) => Json::from(
                points
                    .iter()
                    .map(|point| {
                        Json::object([
                            ("model", Json::from(point.model.as_str())),
                            ("sequences", Json::from(point.batch.0)),
                            ("tokens_per_sequence", Json::from(point.batch.1)),
                            ("median_seconds", Json::from(median(&point.seconds))),
                            ("spread_seconds", Json::from(spread(&point.seconds))),
                            ("seconds", Json::from(point.seconds.clone())),
                            ("max_abs_difference", Json::from(f64::from(point.worst))),
                            ("within_tolerance", Json::from(point.close)),
                        ])
                    })
                    .collect::<Vec<_>>(),
            ),
            Err(_) => Json::from(Vec::<Json>::new()),
        };
        Json::object([
            ("label", Json::from(self.label.as_str())),
            ("macros", Json::from(self.macros.text())),
            ("failure", Json::from(self.points.as_ref().err().cloned())),
            ("total_median_seconds", Json::from(self.total())),
            ("total_spread_seconds", Json::from(self.total_spread())),
            ("over_defaults", Json::from(self.total().zip(defaults).map(|(total, base)| total / base))),
            ("runs_first_in_timed_rounds", Json::from(self.runs_first)),
            ("faster_than_defaults_in_timed_rounds", Json::from(self.faster_rounds)),
            ("max_abs_difference", Json::from(self.worst())),
            ("within_tolerance", Json::from(self.close())),
            ("points", points),
        ])
    }
}

/// The previous record's best for `kernel` and whether it survives in this
/// run's `candidates` by [`FINDING_RULE`]; `None` when the previous record
/// has no entry for the kernel.
fn previous_verdict(previous: &Previous, kernel: Kernel, candidates: &[Candidate], rounds: usize) -> Option<Json> {
    let entry =
        previous.kernels.iter().find(|entry| entry.get("kernel").and_then(Json::as_str) == Some(kernel.name()))?;
    let best_macros = entry.get("best_macros").and_then(Json::as_str)?;
    let defaults = candidates[0].total();
    let (index, now) = candidates.iter().enumerate().find(|(_, candidate)| candidate.macros.text() == best_macros)?;
    let survives = if index == 0 {
        // The defaults were best: that stands while no candidate is a finding.
        !candidates.iter().enumerate().any(|(index, candidate)| candidate.is_finding(index == 0, rounds))
    } else {
        now.is_finding(false, rounds)
    };
    Some(Json::object([
        ("record", Json::from(previous.path.as_str())),
        ("sha256", Json::from(previous.sha256.as_str())),
        ("best", entry.get("best").cloned().unwrap_or(Json::Null)),
        ("best_macros", Json::from(best_macros)),
        ("best_over_defaults", entry.get("best_over_defaults").cloned().unwrap_or(Json::Null)),
        ("same_macros_over_defaults_now", Json::from(now.total().zip(defaults).map(|(total, base)| total / base))),
        ("same_macros_within_tolerance_now", Json::from(now.close())),
        ("same_macros_faster_than_defaults_in_timed_rounds_now", Json::from(now.faster_rounds)),
        ("survives", Json::from(survives)),
        ("verdict", Json::from(if survives { "survives" } else { "not a finding" })),
    ]))
}

/// The sweep of one kernel over every model that dispatches it, in the
/// order of [`ORDER`].
fn sweep_kernel(
    device: &Device,
    kernel: Kernel,
    models: &[(ModelShape, Vec<Inputs>)],
    passes: usize,
    warm_up: usize,
    previous: Option<&Previous>,
) -> Result<Json, Failure> {
    let mut sets = vec![("m2".to_string(), kernel.m2_defaults())];
    for (index, candidate) in kernel.sweep_grid().into_iter().enumerate() {
        sets.push((format!("sweep{}", index + 1), candidate));
    }
    let runs = run_interleaved(device, kernel, &sets, models, passes, warm_up);
    let mut candidates: Vec<Candidate> = Vec::new();
    for ((label, macros), (mut points, runs_first)) in sets.into_iter().zip(runs) {
        let mut faster = None;
        if let (Ok(points), Some(Ok(reference))) = (&mut points, candidates.first().map(|first| &first.points)) {
            for (point, reference) in points.iter_mut().zip(reference) {
                compare(point, reference);
            }
            faster = Some(faster_rounds(points, reference));
        }
        if let Err(reason) = &points {
            eprintln!("{kernel} {label} ({macros}): {reason}");
        }
        candidates.push(Candidate { label, macros, points, runs_first, faster_rounds: faster });
    }
    if candidates[0].points.is_ok() {
        // The defaults are never faster than themselves.
        candidates[0].faster_rounds = Some(0);
    }
    let defaults = candidates[0].total().ok_or_else(|| {
        format!(
            "{kernel}: the M2 defaults did not run: {}",
            candidates[0].points.as_ref().err().cloned().unwrap_or_default()
        )
    })?;
    let (best_index, best) = candidates
        .iter()
        .enumerate()
        .filter(|(_, candidate)| candidate.close() == Some(true))
        .min_by(|(_, a), (_, b)| a.total().unwrap_or(f64::INFINITY).total_cmp(&b.total().unwrap_or(f64::INFINITY)))
        .expect("the defaults are within tolerance of themselves");
    let best_is_finding = best.is_finding(best_index == 0, passes);
    let previous = previous.and_then(|previous| previous_verdict(previous, kernel, &candidates, passes));
    eprintln!(
        "{kernel}: best {} ({}) {:.6} s against the defaults' {defaults:.6} s, ratio {:.4}, spread {:.6} s, faster in {}/{passes} timed rounds, {}{}",
        best.label,
        best.macros,
        best.total().unwrap_or(f64::NAN),
        best.total().unwrap_or(f64::NAN) / defaults,
        best.total_spread().unwrap_or(f64::NAN),
        best.faster_rounds.unwrap_or(0),
        if best_is_finding { "a finding" } else { "not a finding" },
        previous
            .as_ref()
            .and_then(|verdict| verdict.get("verdict").and_then(Json::as_str))
            .map(|verdict| format!("; the previous best: {verdict}"))
            .unwrap_or_default()
    );
    let tunables: Vec<Json> = kernel.tunables().into_iter().map(Json::from).collect();
    Ok(Json::object([
        ("kernel", Json::from(kernel.name())),
        ("tunables", Json::from(tunables)),
        ("m2_defaults", Json::from(kernel.m2_defaults().text())),
        ("apple9_set", Json::from(kernel.apple9().map(|set| set.macros.text()))),
        ("apple9_measured", Json::from(kernel.apple9().is_some())),
        (
            "models",
            Json::from(
                models
                    .iter()
                    .filter(|(shape, _)| dispatches(shape, kernel))
                    .map(|(shape, _)| Json::from(shape.name.as_str()))
                    .collect::<Vec<_>>(),
            ),
        ),
        ("defaults_total_median_seconds", Json::from(defaults)),
        ("best", Json::from(best.label.as_str())),
        ("best_macros", Json::from(best.macros.text())),
        ("best_total_median_seconds", Json::from(best.total())),
        ("best_over_defaults", Json::from(best.total().map(|total| total / defaults))),
        ("best_total_spread_seconds", Json::from(best.total_spread())),
        ("best_within_tolerance", Json::from(best.close())),
        ("best_faster_than_defaults_in_timed_rounds", Json::from(best.faster_rounds)),
        ("best_is_finding", Json::from(best_is_finding)),
        ("previous", previous.unwrap_or(Json::Null)),
        (
            "candidates",
            Json::from(candidates.iter().map(|candidate| candidate.to_json(Some(defaults))).collect::<Vec<_>>()),
        ),
    ]))
}

/// The sweep over every kernel with tunables and every model of `shapes`:
/// the record's `kernels` entry.
pub fn sweep(
    device: &Device,
    shapes: &[ModelShape],
    passes: usize,
    warm_up: usize,
    previous: Option<&Previous>,
) -> Result<Vec<Json>, Failure> {
    let mut models = Vec::new();
    for (index, shape) in shapes.iter().enumerate() {
        let path = PathChoice::measured(shape);
        let batches = BATCHES
            .iter()
            .enumerate()
            .map(|(batch, &dims)| Inputs::new(device, shape, path, dims, 0x5eed_0000 + (index * 16 + batch) as u64))
            .collect::<Result<Vec<_>, _>>()?;
        models.push((shape.clone(), batches));
    }
    Kernel::ALL.into_iter().map(|kernel| sweep_kernel(device, kernel, &models, passes, warm_up, previous)).collect()
}

#[cfg(test)]
mod tests {
    use super::rotated;

    #[test]
    fn every_candidate_runs_in_every_position_once_over_as_many_rounds_as_candidates() {
        for count in 1..=8 {
            for start in 0..count {
                let rounds: Vec<Vec<usize>> = (start..start + count).map(|round| rotated(count, round)).collect();
                for round in &rounds {
                    let mut sorted = round.clone();
                    sorted.sort_unstable();
                    assert_eq!(sorted, (0..count).collect::<Vec<_>>(), "each round runs every candidate once");
                }
                for position in 0..count {
                    let mut at: Vec<usize> = rounds.iter().map(|round| round[position]).collect();
                    at.sort_unstable();
                    assert_eq!(
                        at,
                        (0..count).collect::<Vec<_>>(),
                        "position {position} of {count} holds every candidate once"
                    );
                }
            }
        }
    }

    #[test]
    fn the_defaults_do_not_run_first_in_every_round() {
        assert_eq!(rotated(3, 0), [0, 1, 2]);
        assert_eq!(rotated(3, 1), [1, 2, 0]);
        assert_eq!(rotated(3, 5), [2, 0, 1]);
    }
}

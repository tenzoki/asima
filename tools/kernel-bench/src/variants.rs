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
//! One command buffer per (candidate, model, batch) holds one dispatch of
//! each shape; after the warm-up passes, the timed passes give the median
//! GPU seconds and the spread (slowest minus fastest), as
//! `bench/harness/stats.py` defines them. A candidate's figure is the sum
//! of its medians over every model and batch; the record keeps each.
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

fn run_point(
    device: &Device,
    library: &Library,
    kernel: Kernel,
    shape: &ModelShape,
    inputs: &Inputs,
    passes: usize,
    warm_up: usize,
) -> Result<Point, Failure> {
    let mut outputs = None;
    let mut seconds = Vec::new();
    for index in 0..warm_up + passes {
        let mut pass = device.begin_pass()?;
        encode(device, library, kernel, shape, inputs, &mut outputs, &mut pass)?;
        let elapsed = pass.commit()?.wait()?;
        if index >= warm_up {
            seconds.push(elapsed);
        }
    }
    let outputs = outputs.ok_or("no dispatch")?;
    let read_back = outputs.buffers.iter().map(|(buffer, precision)| read(buffer, *precision)).collect();
    Ok(Point {
        model: shape.name.clone(),
        batch: (inputs.sequences, inputs.max_length),
        seconds,
        worst: 0.0,
        close: true,
        outputs: read_back,
    })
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
}

impl Candidate {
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
            ("max_abs_difference", Json::from(self.worst())),
            ("within_tolerance", Json::from(self.close())),
            ("points", points),
        ])
    }
}

/// The sweep of one kernel over every model that dispatches it; the M2
/// defaults first.
fn sweep_kernel(
    device: &Device,
    kernel: Kernel,
    models: &[(ModelShape, Vec<Inputs>)],
    passes: usize,
    warm_up: usize,
) -> Result<Json, Failure> {
    let mut sets = vec![("m2".to_string(), kernel.m2_defaults())];
    for (index, candidate) in kernel.sweep_grid().into_iter().enumerate() {
        sets.push((format!("sweep{}", index + 1), candidate));
    }
    let mut candidates: Vec<Candidate> = Vec::new();
    for (label, macros) in sets {
        let run = || -> Result<Vec<Point>, Failure> {
            let library = device.compile_variant(kernel, &label, &macros)?;
            let mut points = Vec::new();
            for (shape, batches) in models.iter().filter(|(shape, _)| dispatches(shape, kernel)) {
                for inputs in batches {
                    points.push(run_point(device, &library, kernel, shape, inputs, passes, warm_up)?);
                }
            }
            Ok(points)
        };
        let mut points = run().map_err(|error| error.to_string());
        if let (Ok(points), Some(Ok(reference))) = (&mut points, candidates.first().map(|first| &first.points)) {
            for (point, reference) in points.iter_mut().zip(reference) {
                compare(point, reference);
            }
        }
        if let Err(reason) = &points {
            eprintln!("{kernel} {label} ({macros}): {reason}");
        }
        candidates.push(Candidate { label, macros, points });
    }
    let defaults = candidates[0].total().ok_or_else(|| {
        format!(
            "{kernel}: the M2 defaults did not run: {}",
            candidates[0].points.as_ref().err().cloned().unwrap_or_default()
        )
    })?;
    let best = candidates
        .iter()
        .filter(|candidate| candidate.close() == Some(true))
        .min_by(|a, b| a.total().unwrap_or(f64::INFINITY).total_cmp(&b.total().unwrap_or(f64::INFINITY)))
        .expect("the defaults are within tolerance of themselves");
    eprintln!(
        "{kernel}: best {} ({}) {:.6} s against the defaults' {defaults:.6} s, ratio {:.4}, spread {:.6} s",
        best.label,
        best.macros,
        best.total().unwrap_or(f64::NAN),
        best.total().unwrap_or(f64::NAN) / defaults,
        best.total_spread().unwrap_or(f64::NAN)
    );
    let tunables: Vec<Json> = kernel.tunables().into_iter().map(Json::from).collect();
    Ok(Json::object([
        ("kernel", Json::from(kernel.name())),
        ("tunables", Json::from(tunables)),
        ("m2_defaults", Json::from(kernel.m2_defaults().text())),
        ("apple9_set", Json::from(kernel.apple9().macros.text())),
        ("apple9_measured", Json::from(kernel.apple9().measured)),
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
        (
            "candidates",
            Json::from(candidates.iter().map(|candidate| candidate.to_json(Some(defaults))).collect::<Vec<_>>()),
        ),
    ]))
}

/// The sweep over every kernel with tunables and every model of `shapes`:
/// the record's `kernels` entry.
pub fn sweep(device: &Device, shapes: &[ModelShape], passes: usize, warm_up: usize) -> Result<Vec<Json>, Failure> {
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
    Kernel::ALL.into_iter().map(|kernel| sweep_kernel(device, kernel, &models, passes, warm_up)).collect()
}

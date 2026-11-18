//! The routine tests of plan step 41 that outlived the own Qwen3 decoder
//! path: the per-head RMS norm as a `norm_residual` dispatch over the head
//! groups of a projection row, and the fused `gated_mlp`, against the f64
//! references of `runtime/src/gpu/reference.rs`. Random inputs and shapes
//! that do not fill a tile, as `kernel_encoder.rs` tests the encoders'
//! routines. The causal mask, the lookup without the norm and the split
//! keys were removed with that path by layer plan step 15.
//!
//! # Tolerance
//!
//! fp32: |Δ| ≤ 1e-4 + 1e-4 · |reference| per element, the tolerance of
//! `kernel_encoder.rs`. fp16: |Δ| ≤ 1e-3 + 1e-3 · |reference| on inputs
//! rounded to half first, the tolerance of `kernel_f16.rs`, for the same
//! reason: the arithmetic inside the kernels is fp32 in both instantiations
//! and only the rounding of what is written differs.
//!
//! The measurement at the end, `measure_gated_mlp`, is ignored and times the
//! fused kernel against the two-product form; its figures stand in
//! `runtime/src/gpu/routines/mlp.rs`.

use std::fmt::Write as _;

use asirl::gpu::reference::{self, f16_to_f32, f32_to_bf16, f32_to_f16};
use asirl::gpu::routines::gate::{Gate, GateShape};
use asirl::gpu::routines::linear::{Activation, Linear, LinearShape, Tile, WeightDtype};
use asirl::gpu::routines::mlp::GatedMlp;
use asirl::gpu::routines::norm::{Norm, NormKind, NormOperands, NormOptions, NormShape};
use asirl::gpu::routines::{Operand, Precision};
use asirl::gpu::{Buffer, Device, GATE_SOURCE, LINEAR_SOURCE, Library, MLP_SOURCE, NORM_SOURCE};

const F32_TOLERANCE: (f32, f32) = (1e-4, 1e-4);
const F16_TOLERANCE: (f32, f32) = (1e-3, 1e-3);

/// xorshift64*, so the inputs are the same on every run.
struct Random(u64);

impl Random {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Uniform in [-scale, scale], rounded to the precision's storage type.
    fn value(&mut self, scale: f32, precision: Precision) -> f32 {
        let unit = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        let value = (2.0 * unit - 1.0) * scale;
        match precision {
            Precision::F32 => value,
            Precision::F16 => f16_to_f32(f32_to_f16(value)),
        }
    }

    fn values(&mut self, count: usize, scale: f32, precision: Precision) -> Vec<f32> {
        (0..count).map(|_| self.value(scale, precision)).collect()
    }
}

fn device() -> Device {
    Device::open().expect("a Metal device of the Apple7 family or later")
}

fn compile(device: &Device, source: &str) -> Library {
    device.compile(source).expect("the source compiles")
}

fn buffer_with(device: &Device, bytes: &[u8]) -> Buffer {
    let mut buffer = device.new_buffer(bytes.len().max(4)).expect("a buffer");
    // SAFETY: no pass uses the fresh buffer.
    unsafe { buffer.bytes_mut()[..bytes.len()].copy_from_slice(bytes) };
    buffer
}

/// A buffer of activations in `precision`; every value is representable, so
/// the round trip is exact.
fn activation_buffer(device: &Device, values: &[f32], precision: Precision) -> Buffer {
    match precision {
        Precision::F32 => buffer_with(device, &values.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<_>>()),
        Precision::F16 => {
            buffer_with(device, &values.iter().flat_map(|v| f32_to_f16(*v).to_ne_bytes()).collect::<Vec<_>>())
        }
    }
}

fn float_buffer(device: &Device, values: &[f32]) -> Buffer {
    activation_buffer(device, values, Precision::F32)
}

fn read_activations(buffer: &Buffer, precision: Precision) -> Vec<f32> {
    // SAFETY: the callers read after the pass that wrote the buffer completed.
    let bytes = unsafe { buffer.bytes() };
    match precision {
        Precision::F32 => bytes.chunks_exact(4).map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]])).collect(),
        Precision::F16 => bytes.chunks_exact(2).map(|c| f16_to_f32(u16::from_ne_bytes([c[0], c[1]]))).collect(),
    }
}

/// The sentinel the outputs start with, representable in half.
const SENTINEL: f32 = -12288.0;

fn tolerance(precision: Precision) -> (f32, f32) {
    match precision {
        Precision::F32 => F32_TOLERANCE,
        Precision::F16 => F16_TOLERANCE,
    }
}

/// Compares `got` with `want` element by element under the precision's
/// tolerance and returns the largest difference; a sentinel in `want` must
/// stand untouched in `got`.
fn compare(label: &str, got: &[f32], want: &[f32], precision: Precision) -> f32 {
    assert!(got.len() >= want.len(), "{label}: lengths");
    let (absolute, relative) = tolerance(precision);
    let mut worst = 0.0f32;
    for (index, (got, want)) in got.iter().zip(want).enumerate() {
        if want.to_bits() == SENTINEL.to_bits() {
            assert_eq!(got.to_bits(), SENTINEL.to_bits(), "{label}: element {index} outside the shape was written");
            continue;
        }
        let difference = (got - want).abs();
        worst = worst.max(difference);
        assert!(
            difference <= absolute + relative * want.abs(),
            "{label}: element {index} is {got}, the reference says {want} (|Δ| = {difference:e})"
        );
    }
    worst
}

/// A random weight table of `rows` × `k` in `dtype`: the bytes the GPU reads
/// and the f32 values the reference reads, the same bits.
/// Under fp16 activations the kernels stage a weight in half, so a weight
/// is rounded to half first there, as `kernel_f16.rs` draws its weights.
fn weight_table(
    random: &mut Random,
    dtype: WeightDtype,
    rows: usize,
    k: usize,
    scale: f32,
    precision: Precision,
) -> (Vec<u8>, Vec<f32>) {
    let mut bytes = Vec::with_capacity(rows * k * dtype.size());
    let mut widened = Vec::with_capacity(rows * k);
    for _ in 0..rows * k {
        let value = random.value(scale, precision);
        match dtype {
            WeightDtype::F32 => {
                bytes.extend_from_slice(&value.to_ne_bytes());
                widened.push(value);
            }
            WeightDtype::F16 => {
                let bits = f32_to_f16(value);
                bytes.extend_from_slice(&bits.to_ne_bytes());
                widened.push(f16_to_f32(bits));
            }
            WeightDtype::Bf16 => {
                let bits = f32_to_bf16(value);
                bytes.extend_from_slice(&bits.to_ne_bytes());
                widened.push(reference::bf16_to_f32(bits));
            }
        }
    }
    (bytes, widened)
}

// --- The per-head norm ---------------------------------------------------------

/// The RMS norm over the head groups of a projection row: the Qwen3
/// embedder's 16 query heads of 128 inside a row of 4 096 (the fused
/// projection's stride) and its 8 key heads at the column offset 2 048, in
/// place and in both precisions; a `LayerNorm` over groups and a residual
/// form with the sum beside them, so the kernel's group arithmetic is seen
/// on every path.
#[test]
fn the_norm_over_head_groups_of_a_projection_row() {
    let device = device();
    let library = compile(&device, NORM_SOURCE);
    for precision in Precision::ALL {
        for (rows, groups, width, ld, offset_groups, kind, residual) in [
            (10u32, 16u32, 128u32, 4096u32, 0u32, NormKind::RmsNorm, false),
            (10, 8, 128, 4096, 16, NormKind::RmsNorm, false),
            (3, 4, 64, 300, 0, NormKind::LayerNorm, false),
            (5, 2, 1024, 2048, 0, NormKind::RmsNorm, true),
            (1, 1, 128, 128, 0, NormKind::RmsNorm, false),
        ] {
            let options = NormOptions { kind, residual, write_sum: residual };
            let shape = NormShape::grouped(rows, groups, width, ld, 1e-6);
            let mut random = Random(0x4ead ^ u64::from(rows) << 8 ^ u64::from(groups));
            let x = random.values((rows * ld) as usize, 1.0, precision);
            let residual_values = residual.then(|| random.values((rows * ld) as usize, 1.0, precision));
            let gamma = random.values(width as usize, 2.0, Precision::F32);
            let beta = (kind == NormKind::LayerNorm).then(|| random.values(width as usize, 1.0, Precision::F32));
            let x_buffer = activation_buffer(&device, &x, precision);
            let residual_buffer = residual_values.as_ref().map(|v| activation_buffer(&device, v, precision));
            let gamma_buffer = float_buffer(&device, &gamma);
            let beta_buffer = beta.as_ref().map(|v| float_buffer(&device, v));
            let sum_init = vec![SENTINEL; (rows * ld) as usize];
            let sum_buffer = residual.then(|| activation_buffer(&device, &sum_init, precision));
            let element = precision.size();
            let offset = (offset_groups * width) as usize * element;
            let norm = Norm::with_precision(&library, options, precision).expect("a norm pipeline");
            let mut pass = device.begin_pass().expect("a pass");
            norm.encode(
                &mut pass,
                &shape,
                &NormOperands {
                    x: Operand { buffer: &x_buffer, offset },
                    residual: residual_buffer.as_ref().map(|b| Operand { buffer: b, offset }),
                    gamma: Operand::whole(&gamma_buffer),
                    beta: beta_buffer.as_ref().map(Operand::whole),
                    y: Operand { buffer: &x_buffer, offset },
                    sum: sum_buffer.as_ref().map(|b| Operand { buffer: b, offset }),
                },
            )
            .expect("the norm encodes");
            pass.commit().expect("commit").wait().expect("the norm completes");
            let skip = (offset_groups * width) as usize;
            let mut expected = x.clone();
            let mut expected_sum = sum_init.clone();
            reference::norm_residual(
                kind,
                &shape,
                &x[skip..],
                residual_values.as_deref().map(|r| &r[skip..]),
                &gamma,
                beta.as_deref(),
                &mut expected[skip..],
                residual.then_some(&mut expected_sum[skip..]),
            );
            let label = format!("norm {kind:?} {} rows {rows} groups {groups} width {width} ld {ld}", precision.name());
            let got = read_activations(&x_buffer, precision);
            let worst = compare(&label, &got, &expected, precision);
            // The columns outside the groups stand as they were.
            for row in 0..rows as usize {
                let row_got = &got[row * ld as usize..(row + 1) * ld as usize];
                let row_x = &x[row * ld as usize..(row + 1) * ld as usize];
                assert_eq!(&row_got[..skip], &row_x[..skip], "{label}: row {row} wrote before its groups");
                let end = skip + (groups * width) as usize;
                assert_eq!(&row_got[end..], &row_x[end..], "{label}: row {row} wrote after its groups");
            }
            if let Some(sum_buffer) = &sum_buffer {
                compare(&format!("{label} sum"), &read_activations(sum_buffer, precision), &expected_sum, precision);
            }
            println!("{label}: largest difference {worst:e}");
        }
    }
    let error = Norm::new(&library, NormOptions { kind: NormKind::RmsNorm, residual: false, write_sum: false })
        .expect("a pipeline")
        .encode(
            &mut device.begin_pass().expect("a pass"),
            &NormShape::grouped(2, 16, 128, 2047, 1e-6),
            &NormOperands {
                x: Operand::whole(&device.new_buffer(2 * 2048 * 4).expect("a buffer")),
                residual: None,
                gamma: Operand::whole(&device.new_buffer(128 * 4).expect("a buffer")),
                beta: None,
                y: Operand::whole(&device.new_buffer(2 * 2048 * 4).expect("a buffer")),
                sum: None,
            },
        )
        .expect_err("a stride below the groups");
    assert!(error.to_string().contains("groups"), "{error}");
}

// --- The fused gated MLP -------------------------------------------------------

/// The gate and up products, the activation and the product in f64, as
/// `gated_mlp` computes them.
fn gated_mlp_reference(
    shape: &LinearShape,
    activation: Activation,
    x: &[f32],
    w_gate: &[f32],
    w_up: &[f32],
) -> Vec<f32> {
    let (rows, cols) = (shape.m as usize, shape.n as usize);
    let plain = LinearShape { ldy: shape.n, ..*shape };
    let mut gate = vec![0.0f32; rows * cols];
    let mut up = vec![0.0f32; rows * cols];
    reference::linear(&plain, x, w_gate, None, Activation::None, &mut gate);
    reference::linear(&plain, x, w_up, None, Activation::None, &mut up);
    let mut y = vec![SENTINEL; (rows - 1) * shape.ldy as usize + cols];
    for row in 0..rows {
        for col in 0..cols {
            let gated = f64::from(reference::activate(activation, gate[row * cols + col]));
            y[row * shape.ldy as usize + col] = (gated * f64::from(up[row * cols + col])) as f32;
        }
    }
    y
}

/// Runs one shape on one tile in one precision and returns the largest
/// difference. `x` carries two spare columns in its stride and `y` three.
fn check_gated_mlp(
    device: &Device,
    library: &Library,
    tile: Tile,
    dtype: WeightDtype,
    activation: Activation,
    (m, n, k): (u32, u32, u32),
    precision: Precision,
) -> f32 {
    let shape = LinearShape { ldx: k + 2, ldy: n + 3, ..LinearShape::packed(m, n, k) };
    let mut random = Random(0x9a7ed ^ u64::from(m) << 24 ^ u64::from(n) << 8 ^ u64::from(k));
    let x = random.values(m as usize * shape.ldx as usize, 1.0, precision);
    let (gate_bytes, w_gate) = weight_table(&mut random, dtype, n as usize, k as usize, 0.5, precision);
    let (up_bytes, w_up) = weight_table(&mut random, dtype, n as usize, k as usize, 0.5, precision);
    let y_init = vec![SENTINEL; m as usize * shape.ldy as usize];
    let x_buffer = activation_buffer(device, &x, precision);
    let gate_buffer = buffer_with(device, &gate_bytes);
    let up_buffer = buffer_with(device, &up_bytes);
    let y_buffer = activation_buffer(device, &y_init, precision);
    let mlp = GatedMlp::with_precision(library, dtype, activation, tile, precision).expect("a gated MLP pipeline");
    assert_eq!(mlp.tile(), tile);
    let mut pass = device.begin_pass().expect("a pass");
    mlp.encode(
        &mut pass,
        &shape,
        Operand::whole(&x_buffer),
        Operand::whole(&gate_buffer),
        Operand::whole(&up_buffer),
        Operand::whole(&y_buffer),
    )
    .expect("the gated MLP encodes");
    pass.commit().expect("commit").wait().expect("the gated MLP completes");
    let expected = gated_mlp_reference(&shape, activation, &x, &w_gate, &w_up);
    let label = format!("gated_mlp {} {dtype:?} {activation:?} m {m} n {n} k {k} {}", tile.suffix(), precision.name());
    compare(&label, &read_activations(&y_buffer, precision), &expected, precision)
}

#[test]
fn the_fused_gated_mlp_on_both_tiles_every_weight_type_and_both_precisions() {
    let device = device();
    let library = compile(&device, MLP_SOURCE);
    let shapes = [(1u32, 1u32, 1u32), (3, 5, 7), (33, 70, 40), (64, 128, 96), (100, 200, 1024), (130, 3072, 1024)];
    for tile in GatedMlp::TILES {
        for dtype in [WeightDtype::F32, WeightDtype::F16, WeightDtype::Bf16] {
            for precision in Precision::ALL {
                for &shape in &shapes {
                    let activation = if shape.1 % 2 == 0 { Activation::Silu } else { Activation::Gelu };
                    let worst = check_gated_mlp(&device, &library, tile, dtype, activation, shape, precision);
                    println!(
                        "gated_mlp {} {dtype:?} {activation:?} {shape:?} {}: largest difference {worst:e}",
                        tile.suffix(),
                        precision.name()
                    );
                }
            }
        }
    }
    let error =
        GatedMlp::new(&library, WeightDtype::F32, Activation::Silu, Tile::T32X64).expect_err("not instantiated");
    assert!(error.to_string().contains("gated_mlp_32x64x32_2x2"), "{error}");
}

#[test]
fn the_gated_mlp_refuses_a_short_weight() {
    let device = device();
    let library = compile(&device, MLP_SOURCE);
    let mlp = GatedMlp::new(&library, WeightDtype::Bf16, Activation::Silu, Tile::T32X32).expect("a pipeline");
    let x = device.new_buffer(8 * 16 * 4).expect("a buffer");
    let w = device.new_buffer(8 * 16 * 2).expect("a buffer");
    let short = device.new_buffer(16).expect("a buffer");
    let y = device.new_buffer(8 * 8 * 4).expect("a buffer");
    let shape = LinearShape::packed(8, 8, 16);
    let mut pass = device.begin_pass().expect("a pass");
    let error = mlp
        .encode(&mut pass, &shape, Operand::whole(&x), Operand::whole(&w), Operand::whole(&short), Operand::whole(&y))
        .expect_err("the up weight is short");
    assert!(error.to_string().contains("w_up"), "{error}");
}

/// The measurement of the module header of `runtime/src/gpu/routines/mlp.rs`:
/// the fused kernel against two `linear` dispatches and the in-place gate at
/// the Qwen3 embedder's shape over the rows of its packed batches, bf16
/// weights, fp32 activations.
#[test]
#[ignore = "a measurement: cargo test --offline --release --test kernel_decoder -- --ignored --nocapture measure_gated_mlp"]
fn measure_gated_mlp() {
    const WARM_UP_PASSES: u32 = 2;
    const TIMED_PASSES: u32 = 5;
    let device = device();
    let mlp_library = compile(&device, MLP_SOURCE);
    let linear_library = compile(&device, LINEAR_SOURCE);
    let gate_library = compile(&device, GATE_SOURCE);
    println!("device: {}, Apple{} family", device.name(), device.gpu_family());
    let (k, n) = (1024u32, 3072u32);
    let dtype = WeightDtype::Bf16;
    let mut random = Random(99);
    let (gate_bytes, _) = weight_table(&mut random, dtype, n as usize, k as usize, 0.5, Precision::F32);
    let (up_bytes, _) = weight_table(&mut random, dtype, n as usize, k as usize, 0.5, Precision::F32);
    let gate_buffer = buffer_with(&device, &gate_bytes);
    let up_buffer = buffer_with(&device, &up_bytes);
    let mut report = String::new();
    for m in [16u32, 64, 128, 256, 512, 1024, 2048, 4096] {
        let x_buffer = float_buffer(&device, &random.values(m as usize * k as usize, 1.0, Precision::F32));
        let fused_out = device.new_buffer(m as usize * n as usize * 4).expect("a buffer");
        let pair_out = device.new_buffer(m as usize * 2 * n as usize * 4).expect("a buffer");
        let tile = Tile::for_shape(m, n);
        let gate_product = Linear::new(&linear_library, dtype, false, Activation::Silu, tile).expect("a pipeline");
        let up_product = Linear::new(&linear_library, dtype, false, Activation::None, tile).expect("a pipeline");
        let gate = Gate::new(&gate_library, Activation::None).expect("a pipeline");
        let shape = LinearShape::packed(m, n, k);
        let fastest_of = |encode: &dyn Fn(&mut asirl::gpu::Pass)| -> f64 {
            let mut seconds = f64::INFINITY;
            for pass_index in 0..WARM_UP_PASSES + TIMED_PASSES {
                let mut pass = device.begin_pass().expect("a pass");
                encode(&mut pass);
                let measured = pass.commit().expect("commit").wait().expect("the pass completes");
                if pass_index >= WARM_UP_PASSES {
                    seconds = seconds.min(measured);
                }
            }
            seconds
        };
        let fused_seconds: Vec<(Tile, f64)> = GatedMlp::TILES
            .into_iter()
            .map(|fused_tile| {
                let fused = GatedMlp::new(&mlp_library, dtype, Activation::Silu, fused_tile).expect("a pipeline");
                let seconds = fastest_of(&|pass| {
                    fused
                        .encode(
                            pass,
                            &shape,
                            Operand::whole(&x_buffer),
                            Operand::whole(&gate_buffer),
                            Operand::whole(&up_buffer),
                            Operand::whole(&fused_out),
                        )
                        .expect("encodes");
                });
                (fused_tile, seconds)
            })
            .collect();
        // The up half in the first n columns, the activated gate in the
        // last n, the gate routine's own layout, then the product in place.
        let pair_shape = LinearShape { ldy: 2 * n, ..shape };
        let separate_seconds = fastest_of(&|pass| {
            up_product
                .encode(
                    pass,
                    &pair_shape,
                    Operand::whole(&x_buffer),
                    Operand::whole(&up_buffer),
                    None,
                    Operand::whole(&pair_out),
                )
                .expect("encodes");
            gate_product
                .encode(
                    pass,
                    &pair_shape,
                    Operand::whole(&x_buffer),
                    Operand::whole(&gate_buffer),
                    None,
                    Operand { buffer: &pair_out, offset: n as usize * 4 },
                )
                .expect("encodes");
            gate.encode(pass, &GateShape::in_place(m, n), Operand::whole(&pair_out), Operand::whole(&pair_out))
                .expect("encodes");
        });
        let fused_report: Vec<String> = fused_seconds
            .iter()
            .map(|(fused_tile, seconds)| {
                format!("fused {} {:.3} ms ({:.2})", fused_tile.suffix(), seconds * 1e3, seconds / separate_seconds)
            })
            .collect();
        writeln!(
            report,
            "rows {m}, k {k}, n {n}: two products on {} and the gate {:.3} ms; {} (fused / separate in brackets)",
            tile.suffix(),
            separate_seconds * 1e3,
            fused_report.join(", ")
        )
        .expect("a string grows");
    }
    print!("{report}");
}

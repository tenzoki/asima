//! The `qlinear` routine against the dequantised product: the scalar f64
//! reference of `asirl::gpu::reference` run on the weights `dequantise`
//! reconstructs from the layout, in the vector form (M = 1) and the matrix
//! form (M > 1), at 8 and 4 bits, with and without a bias, every activation,
//! odd shapes, the decoder widths, strides and offsets; the vector form on
//! dense weights against the plain reference. Needs a GPU of the Apple7
//! family or later and no model.
//!
//! Tolerances. Both sides compute the same f32 weights (`qlinear.metal`,
//! "Dequantisation is exact in float"), so the GPU and the reference differ
//! in the summation order and, in the vector form, in the factoring of the
//! group sum (scale · Σ q·x + offset · Σ x against Σ (scale · q + offset) ·
//! x): the GPU accumulates in f32, the reference in f64. The inputs are
//! uniform in [-1, 1] and the weights uniform with the scale 1/√k before
//! quantisation, so a sum is of order 1 and its f32 rounding error of order
//! √k · 6e-8, below 5e-6 for k = 5 120; the factored group sums add a few
//! ulps of a partial sum of at most 64 terms. The tolerance is the one of
//! `kernel_linear.rs`, |Δ| ≤ 1e-4 + 1e-4 · |reference|, more than ten times
//! the bound.

use std::fmt::Write as _;

use asirl::gpu::reference::{self, Quantised, f32_to_bf16, f32_to_f16};
use asirl::gpu::routines::Operand;
use asirl::gpu::routines::linear::{Activation, LinearShape, Tile, WeightDtype};
use asirl::gpu::routines::qlinear::{
    Form, MATRIX_TILES, QLinear, QLinearOperands, QLinearShape, VectorRows, WeightFormat,
};
use asirl::gpu::{Buffer, Device, Library, QLINEAR_SOURCE};

const ABSOLUTE_TOLERANCE: f32 = 1e-4;
const RELATIVE_TOLERANCE: f32 = 1e-4;

/// xorshift64*, so the inputs are the same on every run.
struct Random(u64);

impl Random {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Uniform in [-scale, scale].
    fn uniform(&mut self, scale: f32) -> f32 {
        let unit = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        (2.0 * unit - 1.0) * scale
    }
}

fn device() -> Device {
    Device::open().expect("a Metal device of the Apple7 family or later")
}

fn library(device: &Device) -> Library {
    device.compile(QLINEAR_SOURCE).expect("the qlinear kernels compile")
}

fn buffer_with(device: &Device, bytes: &[u8]) -> Buffer {
    let mut buffer = device.new_buffer(bytes.len().max(4)).expect("a buffer");
    // SAFETY: no pass uses the fresh buffer.
    unsafe { buffer.bytes_mut()[..bytes.len()].copy_from_slice(bytes) };
    buffer
}

fn floats_as_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_ne_bytes()).collect()
}

fn bytes_as_floats(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|chunk| f32::from_ne_bytes(chunk.try_into().expect("four bytes"))).collect()
}

/// The weights of one product as the GPU reads them and as the reference
/// sees them: for a quantised format the packed codes with their parameters
/// and the dequantised f32 values, for a dense one the table and its
/// widened values.
struct TestWeights {
    bytes: Vec<u8>,
    params: Option<Vec<u8>>,
    values: Vec<f32>,
}

fn weights(random: &mut Random, format: WeightFormat, n: usize, k: usize, scale: f32) -> TestWeights {
    let raw: Vec<f32> = (0..n * k).map(|_| random.uniform(scale)).collect();
    match format {
        WeightFormat::Q8 | WeightFormat::Q4 => {
            let quantised: Quantised = reference::quantise(&raw, n, k, k, format.bits());
            let values = reference::dequantise(&quantised);
            TestWeights { params: Some(quantised.params_bytes()), bytes: quantised.codes, values }
        }
        WeightFormat::Dense(dtype) => {
            let mut bytes = Vec::with_capacity(n * k * dtype.size());
            let mut values = Vec::with_capacity(n * k);
            for value in raw {
                match dtype {
                    WeightDtype::F32 => {
                        bytes.extend_from_slice(&value.to_ne_bytes());
                        values.push(value);
                    }
                    WeightDtype::F16 => {
                        let bits = f32_to_f16(value);
                        bytes.extend_from_slice(&bits.to_ne_bytes());
                        values.push(reference::f16_to_f32(bits));
                    }
                    WeightDtype::Bf16 => {
                        let bits = f32_to_bf16(value);
                        bytes.extend_from_slice(&bits.to_ne_bytes());
                        values.push(reference::bf16_to_f32(bits));
                    }
                }
            }
            TestWeights { bytes, params: None, values }
        }
    }
}

/// One product on the GPU in `form`, compared with the reference on the
/// dequantised weights element by element; returns the largest difference.
fn check(
    device: &Device,
    library: &Library,
    shape: &QLinearShape,
    format: WeightFormat,
    with_bias: bool,
    activation: Activation,
    form: Form,
) -> f32 {
    let mut random =
        Random(0x9e37_79b9_7f4a_7c15 ^ u64::from(shape.m) << 40 ^ u64::from(shape.n) << 20 ^ u64::from(shape.k));
    let (rows, cols, depth) = (shape.m as usize, shape.n as usize, shape.k as usize);
    let x: Vec<f32> = (0..rows * shape.ldx as usize).map(|_| random.uniform(1.0)).collect();
    let w = weights(&mut random, format, cols, depth, 1.0 / (depth as f32).sqrt());
    let bias: Option<Vec<f32>> = with_bias.then(|| (0..cols).map(|_| random.uniform(0.5)).collect());
    let sentinel = -12345.0f32;
    let y_init = vec![sentinel; rows * shape.ldy as usize];

    let x_buffer = buffer_with(device, &floats_as_bytes(&x));
    let w_buffer = buffer_with(device, &w.bytes);
    let params_buffer = w.params.as_ref().map(|params| buffer_with(device, params));
    let bias_buffer = bias.as_ref().map(|bias| buffer_with(device, &floats_as_bytes(bias)));
    let y_buffer = buffer_with(device, &floats_as_bytes(&y_init));

    let qlinear = QLinear::new(library, format, with_bias, activation, form).expect("a qlinear pipeline");
    assert_eq!(qlinear.format(), format);
    assert_eq!(qlinear.form(), form);
    let mut pass = device.begin_pass().expect("a pass");
    qlinear
        .encode(
            &mut pass,
            shape,
            &QLinearOperands {
                x: Operand::whole(&x_buffer),
                w: Operand::whole(&w_buffer),
                params: params_buffer.as_ref().map(Operand::whole),
                bias: bias_buffer.as_ref().map(Operand::whole),
                y: Operand::whole(&y_buffer),
            },
        )
        .expect("the product encodes");
    pass.commit().expect("commit").wait().expect("the product completes");

    // SAFETY: the pass has completed.
    let y = bytes_as_floats(unsafe { y_buffer.bytes() });
    let mut expected = y_init.clone();
    let reference_shape =
        LinearShape { m: shape.m, n: shape.n, k: shape.k, ldx: shape.ldx, ldw: shape.k, ldy: shape.ldy };
    reference::linear(&reference_shape, &x, &w.values, bias.as_deref(), activation, &mut expected);

    let label = format!("{shape:?} {format:?} bias {with_bias} {activation:?} {form:?}");
    let mut worst = 0.0f32;
    for row in 0..rows {
        for col in 0..shape.ldy as usize {
            let index = row * shape.ldy as usize + col;
            if col >= cols {
                assert_eq!(y[index].to_bits(), sentinel.to_bits(), "{label}: y[{row}][{col}] beyond n was written");
                continue;
            }
            let got = y[index];
            let want = expected[index];
            let difference = (got - want).abs();
            worst = worst.max(difference);
            let allowed = ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * want.abs();
            assert!(difference <= allowed, "{label}: y[{row}][{col}] = {got}, the reference says {want}");
        }
    }
    worst
}

#[test]
fn the_qlinear_kernels_compile_and_both_forms_multiply_on_this_gpu() {
    let device = device();
    println!("device: {}, Apple{} family", device.name(), device.gpu_family());
    let library = library(&device);
    for format in WeightFormat::QUANTISED {
        for rows in VectorRows::ALL {
            let vector =
                QLinear::new(&library, format, false, Activation::None, Form::Vector(rows)).expect("a vector pipeline");
            assert_eq!(vector.form(), Form::Vector(rows));
        }
        for tile in MATRIX_TILES {
            QLinear::new(&library, format, false, Activation::None, Form::Matrix(tile)).expect("a matrix pipeline");
        }
        let worst =
            check(&device, &library, &QLinearShape::packed(1, 64, 64), format, false, Activation::None, Form::VECTOR);
        println!("1 x 64 x 64 {format:?} vector: largest difference {worst:e}");
        let worst = check(
            &device,
            &library,
            &QLinearShape::packed(64, 64, 64),
            format,
            false,
            Activation::None,
            Form::Matrix(Tile::DEFAULT),
        );
        println!("64 x 64 x 64 {format:?} matrix: largest difference {worst:e}");
    }
}

#[test]
fn every_format_with_and_without_bias_and_every_activation_in_both_forms() {
    let device = device();
    let library = library(&device);
    for format in WeightFormat::QUANTISED {
        for with_bias in [false, true] {
            for activation in Activation::ALL {
                let worst = check(
                    &device,
                    &library,
                    &QLinearShape::packed(1, 45, 100),
                    format,
                    with_bias,
                    activation,
                    Form::VECTOR,
                );
                println!("{format:?} bias {with_bias} {activation:?} vector: largest difference {worst:e}");
                let worst = check(
                    &device,
                    &library,
                    &QLinearShape::packed(37, 45, 100),
                    format,
                    with_bias,
                    activation,
                    Form::Matrix(Tile::DEFAULT),
                );
                println!("{format:?} bias {with_bias} {activation:?} matrix: largest difference {worst:e}");
            }
        }
    }
}

#[test]
fn odd_shapes_in_every_vector_and_matrix_instantiation() {
    let device = device();
    let library = library(&device);
    // Lengths that are no multiple of the group, of a 16-byte chunk or of a
    // tile, one row and one column, and a partial last group.
    let shapes = [
        (1, 1, 1),
        (1, 7, 3),
        (9, 1, 1),
        (7, 9, 5),
        (33, 65, 36),
        (65, 33, 100),
        (130, 70, 4096),
        (3, 1536, 384),
        (5, 50, 1030),
    ];
    for format in WeightFormat::QUANTISED {
        for (m, n, k) in shapes {
            for rows in VectorRows::ALL {
                check(
                    &device,
                    &library,
                    &QLinearShape::packed(1, n, k),
                    format,
                    true,
                    Activation::Gelu,
                    Form::Vector(rows),
                );
            }
            for tile in MATRIX_TILES {
                check(
                    &device,
                    &library,
                    &QLinearShape::packed(m, n, k),
                    format,
                    true,
                    Activation::Gelu,
                    Form::Matrix(tile),
                );
            }
        }
    }
}

#[test]
fn the_decoder_widths_in_both_forms() {
    let device = device();
    let library = library(&device);
    // The hidden sizes and the feed-forward widths of the two generative
    // models; M = 1 is the decoding step, M = 3 a short prompt. No kernel
    // limit binds here: the vector form walks a row of any K, the matrix
    // form tiles it.
    for format in WeightFormat::QUANTISED {
        for (n, k) in [(4096, 4096), (5120, 5120), (12288, 4096), (4096, 12288), (1024, 5120)] {
            let worst =
                check(&device, &library, &QLinearShape::packed(1, n, k), format, false, Activation::Silu, Form::VECTOR);
            println!("1 x {n} x {k} {format:?} vector: largest difference {worst:e}");
            let worst = check(
                &device,
                &library,
                &QLinearShape::packed(3, n, k),
                format,
                false,
                Activation::Silu,
                Form::matrix_for(3, n),
            );
            println!("3 x {n} x {k} {format:?} matrix: largest difference {worst:e}");
        }
    }
}

#[test]
fn the_vector_form_takes_dense_weights_of_every_type() {
    let device = device();
    let library = library(&device);
    for dtype in [WeightDtype::F32, WeightDtype::F16, WeightDtype::Bf16] {
        let format = WeightFormat::Dense(dtype);
        // k = 100 at 16 bits is a row of 200 bytes, no multiple of 16, so the
        // scalar path; k = 4096 the vector path; k = 3 a lone tail.
        for (n, k) in [(1, 1), (7, 3), (45, 100), (4096, 4096), (37, 4100)] {
            for with_bias in [false, true] {
                let worst = check(
                    &device,
                    &library,
                    &QLinearShape::packed(1, n, k),
                    format,
                    with_bias,
                    Activation::Silu,
                    Form::VECTOR,
                );
                println!("1 x {n} x {k} {dtype:?} bias {with_bias}: largest difference {worst:e}");
            }
        }
    }
}

#[test]
fn strides_and_offsets_are_honoured() {
    let device = device();
    let library = library(&device);
    // Strides that are no multiples of four take the scalar path for x; the
    // row stride of y keeps columns beyond n untouched.
    for shape in [
        QLinearShape { m: 20, n: 17, k: 13, ldx: 15, ldy: 21 },
        QLinearShape { m: 64, n: 64, k: 64, ldx: 65, ldy: 67 },
        QLinearShape { m: 50, n: 40, k: 36, ldx: 40, ldy: 48 },
    ] {
        for format in WeightFormat::QUANTISED {
            check(&device, &library, &shape, format, true, Activation::Silu, Form::Matrix(Tile::DEFAULT));
            check(&device, &library, &QLinearShape { m: 1, ..shape }, format, true, Activation::Silu, Form::VECTOR);
        }
    }

    // Operands at an offset inside a larger buffer, in both forms.
    let (rows, cols, depth) = (40u32, 24u32, 200u32);
    let mut random = Random(7);
    let w = weights(&mut random, WeightFormat::Q4, cols as usize, depth as usize, 0.2);
    let x: Vec<f32> = (0..(rows * depth) as usize).map(|_| random.uniform(1.0)).collect();
    let (x_offset, w_offset, params_offset, y_offset) = (1024usize, 48usize, 12usize, 4096usize);
    let mut x_bytes = vec![0xffu8; x_offset];
    x_bytes.extend(floats_as_bytes(&x));
    let mut w_bytes = vec![0xffu8; w_offset];
    w_bytes.extend(&w.bytes);
    let mut params_bytes = vec![0xffu8; params_offset];
    params_bytes.extend(w.params.as_ref().expect("q4 has parameters"));
    let x_buffer = buffer_with(&device, &x_bytes);
    let w_buffer = buffer_with(&device, &w_bytes);
    let params_buffer = buffer_with(&device, &params_bytes);
    for (m, form) in [(rows, Form::Matrix(Tile::T32X32)), (1, Form::VECTOR)] {
        let shape = QLinearShape::packed(m, cols, depth);
        let y_buffer = device.new_buffer(y_offset + (m * cols) as usize * 4).expect("a buffer");
        let qlinear = QLinear::new(&library, WeightFormat::Q4, false, Activation::None, form).expect("a pipeline");
        let mut pass = device.begin_pass().expect("a pass");
        qlinear
            .encode(
                &mut pass,
                &shape,
                &QLinearOperands {
                    x: Operand { buffer: &x_buffer, offset: x_offset },
                    w: Operand { buffer: &w_buffer, offset: w_offset },
                    params: Some(Operand { buffer: &params_buffer, offset: params_offset }),
                    bias: None,
                    y: Operand { buffer: &y_buffer, offset: y_offset },
                },
            )
            .expect("the product encodes");
        pass.commit().expect("commit").wait().expect("the product completes");
        // SAFETY: the pass has completed.
        let y_all = bytes_as_floats(unsafe { y_buffer.bytes() });
        assert!(y_all[..y_offset / 4].iter().all(|value| *value == 0.0), "nothing is written before the offset");
        let mut expected = vec![0.0f32; (m * cols) as usize];
        let reference_shape = LinearShape::packed(m, cols, depth);
        reference::linear(&reference_shape, &x, &w.values, None, Activation::None, &mut expected);
        for (index, (got, want)) in y_all[y_offset / 4..].iter().zip(&expected).enumerate() {
            assert!(
                (got - want).abs() <= ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * want.abs(),
                "{form:?} at {index}: {got} vs {want}"
            );
        }
    }
}

#[test]
fn encode_refuses_what_the_form_and_the_format_do_not_take() {
    let device = device();
    let library = library(&device);
    let shape = QLinearShape::packed(8, 8, 8);
    let x = device.new_buffer(8 * 8 * 4).expect("a buffer");
    // Sixteen bytes more than the eight rows need, so that an offset of 8
    // fails the alignment check and not the length check.
    let w = device.new_buffer(8 * 64 + 16).expect("a buffer");
    let params = device.new_buffer(8 * 4).expect("a buffer");
    let y = device.new_buffer(8 * 8 * 4).expect("a buffer");
    let short = device.new_buffer(8).expect("a buffer");
    let operands = |params, bias| QLinearOperands {
        x: Operand::whole(&x),
        w: Operand::whole(&w),
        params,
        bias,
        y: Operand::whole(&y),
    };

    let error = QLinear::new(
        &library,
        WeightFormat::Dense(WeightDtype::Bf16),
        false,
        Activation::None,
        Form::Matrix(Tile::DEFAULT),
    )
    .expect_err("the matrix form takes no dense weights");
    assert!(error.to_string().contains("linear"), "{error}");

    let vector = QLinear::new(&library, WeightFormat::Q8, false, Activation::None, Form::VECTOR).expect("a pipeline");
    let mut pass = device.begin_pass().expect("a pass");
    let error = vector.encode(&mut pass, &shape, &operands(Some(Operand::whole(&params)), None)).expect_err("m > 1");
    assert!(error.to_string().contains("one row"), "{error}");
    let error = vector.encode(&mut pass, &QLinearShape::packed(1, 8, 8), &operands(None, None)).expect_err("no params");
    assert!(error.to_string().contains("params"), "{error}");
    let error = vector
        .encode(
            &mut pass,
            &QLinearShape::packed(1, 8, 8),
            &operands(Some(Operand::whole(&params)), Some(Operand::whole(&y))),
        )
        .expect_err("a bias too many");
    assert!(error.to_string().contains("bias"), "{error}");
    let error = vector
        .encode(
            &mut pass,
            &QLinearShape::packed(1, 8, 8),
            &QLinearOperands { w: Operand::whole(&short), ..operands(Some(Operand::whole(&params)), None) },
        )
        .expect_err("w is too short");
    assert!(error.to_string().contains("operand w"), "{error}");
    let error = vector
        .encode(
            &mut pass,
            &QLinearShape::packed(1, 8, 8),
            &QLinearOperands { params: Some(Operand::whole(&short)), ..operands(None, None) },
        )
        .expect_err("params are too short");
    assert!(error.to_string().contains("operand params"), "{error}");
    let error = vector
        .encode(
            &mut pass,
            &QLinearShape::packed(1, 8, 8),
            &QLinearOperands { w: Operand { buffer: &w, offset: 8 }, ..operands(Some(Operand::whole(&params)), None) },
        )
        .expect_err("w is misaligned");
    assert!(error.to_string().contains("multiple of 16"), "{error}");

    let dense = QLinear::new(&library, WeightFormat::Dense(WeightDtype::F32), false, Activation::None, Form::VECTOR)
        .expect("a pipeline");
    let error = dense
        .encode(&mut pass, &QLinearShape::packed(1, 8, 8), &operands(Some(Operand::whole(&params)), None))
        .expect_err("params for a dense format");
    assert!(error.to_string().contains("params"), "{error}");

    let unknown = QLinear::new(&library, WeightFormat::Q4, false, Activation::None, Form::Matrix(Tile::T32X64));
    assert!(unknown.expect_err("not instantiated").to_string().contains("qlinear_32x64x32_2x2"));
    let unknown = QLinear::new(&library, WeightFormat::Q4, false, Activation::None, Form::Vector(VectorRows(16)));
    assert!(unknown.expect_err("not instantiated").to_string().contains("qlinear_vector_r16"));
}

/// Times the vector form per rows-per-threadgroup and format; the figures
/// stand in the header of `runtime/src/gpu/routines/qlinear.rs`.
#[test]
#[ignore = "a measurement, run on demand with --ignored --nocapture"]
fn measure_vector() {
    const REPEATS: u32 = 20;
    const WARM_UP_PASSES: u32 = 2;
    const TIMED_PASSES: u32 = 5;
    let device = device();
    let library = library(&device);
    println!("device: {}, Apple{} family", device.name(), device.gpu_family());
    println!("| Shape | Format | r1 | r2 | r4 |");
    println!("|---|---|---|---|---|");
    for (n, k) in [(4096u32, 4096u32), (248_320, 4096)] {
        for format in [WeightFormat::Dense(WeightDtype::Bf16), WeightFormat::Q8, WeightFormat::Q4] {
            let mut random = Random(42);
            let x: Vec<f32> = (0..k as usize).map(|_| random.uniform(1.0)).collect();
            let w = weights(&mut random, format, n as usize, k as usize, 1.0 / (k as f32).sqrt());
            let x_buffer = buffer_with(&device, &floats_as_bytes(&x));
            let w_buffer = buffer_with(&device, &w.bytes);
            let params_buffer = w.params.as_ref().map(|params| buffer_with(&device, params));
            let y_buffer = device.new_buffer(n as usize * 4).expect("a buffer");
            let bytes = format.map_bytes(n, k) as f64;
            let mut row = format!("| {n} × {k} | {} |", format.name());
            for rows in VectorRows::ALL {
                let qlinear =
                    QLinear::new(&library, format, false, Activation::None, Form::Vector(rows)).expect("a pipeline");
                let mut seconds = f64::INFINITY;
                for pass_index in 0..WARM_UP_PASSES + TIMED_PASSES {
                    let mut pass = device.begin_pass().expect("a pass");
                    for _ in 0..REPEATS {
                        qlinear
                            .encode(
                                &mut pass,
                                &QLinearShape::packed(1, n, k),
                                &QLinearOperands {
                                    x: Operand::whole(&x_buffer),
                                    w: Operand::whole(&w_buffer),
                                    params: params_buffer.as_ref().map(Operand::whole),
                                    bias: None,
                                    y: Operand::whole(&y_buffer),
                                },
                            )
                            .expect("the product encodes");
                    }
                    let measured =
                        pass.commit().expect("commit").wait().expect("the pass completes") / f64::from(REPEATS);
                    if pass_index >= WARM_UP_PASSES {
                        seconds = seconds.min(measured);
                    }
                }
                write!(row, " {:.0} ({:.3} ms) |", bytes / seconds / 1e9, seconds * 1e3).expect("a string grows");
            }
            println!("{row}");
        }
    }
}

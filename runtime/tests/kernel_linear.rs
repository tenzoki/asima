//! The `linear` routine against two CPU references: the scalar f64 reference
//! of `asima::gpu::reference` and Accelerate's `cblas_sgemm`, which this test
//! binary alone links (the shipped library links Foundation and Metal only;
//! `make audit-own-code` holds it to that). Every weight type, with and
//! without a bias, every activation, every instantiated tile, and shapes that
//! do not fill a tile. Needs a GPU of the Apple7 family or later and no model.
//!
//! Tolerances. The weights of all three types are widened to f32 exactly on
//! both sides, so the GPU and the references compute the same f32 products
//! and differ in the summation order alone: the GPU accumulates in f32 over
//! 8-wide fragments, the scalar reference in f64, `cblas_sgemm` in f32 in its
//! own order. The inputs are uniform in [-1, 1] and the weights are scaled by
//! 1/√k, so a sum has magnitude of order 1 and its f32 rounding error is of
//! order k · 2^-24 · (1/√k) ≈ √k · 6e-8, below 4e-6 for k = 4096. The erf
//! approximation of the kernel adds below 1e-7 times |x|, and the fast-math
//! exp and tanh of the shading language a few ulps. The tolerance is
//! |Δ| ≤ 1e-4 + 1e-4 · |reference| for every type: more than ten times the
//! bound above, and the same for fp16 and bf16, because their rounding is
//! applied to the weights before either side computes.

use std::fmt::Write as _;

use asima::gpu::reference::{self, f32_to_bf16, f32_to_f16};
use asima::gpu::routines::Operand;
use asima::gpu::routines::linear::{Activation, Linear, LinearShape, Tile, WeightDtype};
use asima::gpu::{Buffer, Device, LINEAR_SOURCE, Library};

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    // The legacy CBLAS symbol with 32-bit dimensions (cblas.h of the SDK's
    // vecLib; the enums are CblasRowMajor = 101, CblasNoTrans = 111,
    // CblasTrans = 112).
    fn cblas_sgemm(
        order: i32,
        transpose_a: i32,
        transpose_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

const CBLAS_ROW_MAJOR: i32 = 101;
const CBLAS_NO_TRANS: i32 = 111;
const CBLAS_TRANS: i32 = 112;

const ABSOLUTE_TOLERANCE: f32 = 1e-4;
const RELATIVE_TOLERANCE: f32 = 1e-4;

/// y = x · Wᵀ by Accelerate, then bias and activation in f64 as the scalar
/// reference applies them.
fn sgemm_reference(
    shape: &LinearShape,
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    activation: Activation,
) -> Vec<f32> {
    let (rows, cols) = (shape.m as usize, shape.n as usize);
    let mut y = vec![0.0f32; rows * shape.ldy as usize];
    let dimension = |value: u32| i32::try_from(value).expect("a dimension fits i32");
    // SAFETY: the slices cover the shape (the caller built them from it) and
    // y has m rows of ldy.
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            dimension(shape.m),
            dimension(shape.n),
            dimension(shape.k),
            1.0,
            x.as_ptr(),
            dimension(shape.ldx),
            w.as_ptr(),
            dimension(shape.ldw),
            0.0,
            y.as_mut_ptr(),
            dimension(shape.ldy),
        );
    }
    for row in 0..rows {
        for col in 0..cols {
            let value = &mut y[row * shape.ldy as usize + col];
            let biased = bias.map_or(*value, |bias| (f64::from(*value) + f64::from(bias[col])) as f32);
            *value = reference::activate(activation, biased);
        }
    }
    y
}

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

/// The weights as the GPU reads them and as f32 for the references: the
/// random f32 is rounded to the type first, so both sides see the same value.
fn weights(random: &mut Random, dtype: WeightDtype, count: usize, scale: f32) -> (Vec<u8>, Vec<f32>) {
    let mut bytes = Vec::with_capacity(count * dtype.size());
    let mut widened = Vec::with_capacity(count);
    for _ in 0..count {
        let value = random.uniform(scale);
        match dtype {
            WeightDtype::F32 => {
                bytes.extend_from_slice(&value.to_ne_bytes());
                widened.push(value);
            }
            WeightDtype::F16 => {
                let bits = f32_to_f16(value);
                bytes.extend_from_slice(&bits.to_ne_bytes());
                widened.push(reference::f16_to_f32(bits));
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

fn device() -> Device {
    Device::open().expect("a Metal device of the Apple7 family or later")
}

fn library(device: &Device) -> Library {
    device.compile(LINEAR_SOURCE).expect("the linear kernels compile")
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

/// One product on the GPU, compared with both references element by element;
/// returns the largest difference against the scalar reference.
fn check(
    device: &Device,
    library: &Library,
    shape: &LinearShape,
    dtype: WeightDtype,
    with_bias: bool,
    activation: Activation,
    tile: Tile,
) -> f32 {
    let mut random =
        Random(0x9e37_79b9_7f4a_7c15 ^ u64::from(shape.m) << 40 ^ u64::from(shape.n) << 20 ^ u64::from(shape.k));
    let (rows, cols, depth) = (shape.m as usize, shape.n as usize, shape.k as usize);
    let x: Vec<f32> = (0..rows * shape.ldx as usize).map(|_| random.uniform(1.0)).collect();
    let (w_bytes, w) = weights(&mut random, dtype, cols * shape.ldw as usize, 1.0 / (depth as f32).sqrt());
    let bias: Option<Vec<f32>> = with_bias.then(|| (0..cols).map(|_| random.uniform(0.5)).collect());
    let sentinel = -12345.0f32;
    let y_init = vec![sentinel; rows * shape.ldy as usize];

    let x_buffer = buffer_with(device, &floats_as_bytes(&x));
    let w_buffer = buffer_with(device, &w_bytes);
    let bias_buffer = bias.as_ref().map(|bias| buffer_with(device, &floats_as_bytes(bias)));
    let y_buffer = buffer_with(device, &floats_as_bytes(&y_init));

    let linear = Linear::new(library, dtype, with_bias, activation, tile).expect("a linear pipeline");
    let mut pass = device.begin_pass().expect("a pass");
    linear
        .encode(
            &mut pass,
            shape,
            Operand::whole(&x_buffer),
            Operand::whole(&w_buffer),
            bias_buffer.as_ref().map(Operand::whole),
            Operand::whole(&y_buffer),
        )
        .expect("the product encodes");
    pass.commit().expect("commit").wait().expect("the product completes");

    // SAFETY: the pass has completed.
    let y = bytes_as_floats(unsafe { y_buffer.bytes() });
    let mut expected = y_init.clone();
    reference::linear(shape, &x, &w, bias.as_deref(), activation, &mut expected);
    let by_sgemm = sgemm_reference(shape, &x, &w, bias.as_deref(), activation);

    let label = format!("{shape:?} {dtype:?} bias {with_bias} {activation:?} {}", tile.function_name());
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
            assert!(difference <= allowed, "{label}: y[{row}][{col}] = {got}, the scalar reference says {want}");
            let sgemm = by_sgemm[index];
            assert!(
                (got - sgemm).abs() <= allowed,
                "{label}: y[{row}][{col}] = {got}, the cblas_sgemm reference says {sgemm}"
            );
            assert!(
                (want - sgemm).abs() <= allowed,
                "{label}: the two references disagree at [{row}][{col}]: {want} and {sgemm}"
            );
        }
    }
    worst
}

#[test]
fn the_simdgroup_matrix_kernels_compile_and_multiply_on_this_gpu() {
    let device = device();
    println!("device: {}, Apple{} family", device.name(), device.gpu_family());
    let library = library(&device);
    for tile in Tile::ALL {
        let linear =
            Linear::new(&library, WeightDtype::F32, false, Activation::None, tile).expect("a pipeline per tile");
        assert_eq!(linear.tile(), tile);
    }
    let worst = check(
        &device,
        &library,
        &LinearShape::packed(64, 64, 64),
        WeightDtype::F32,
        false,
        Activation::None,
        Tile::DEFAULT,
    );
    println!("64 x 64 x 64 fp32: largest difference {worst:e}");
}

#[test]
fn every_weight_type_with_and_without_bias_and_every_activation() {
    let device = device();
    let library = library(&device);
    let shape = LinearShape::packed(37, 45, 53);
    for dtype in [WeightDtype::F32, WeightDtype::F16, WeightDtype::Bf16] {
        for with_bias in [false, true] {
            for activation in Activation::ALL {
                let worst = check(&device, &library, &shape, dtype, with_bias, activation, Tile::DEFAULT);
                println!("{dtype:?} bias {with_bias} {activation:?}: largest difference {worst:e}");
            }
        }
    }
}

#[test]
fn every_tile_on_shapes_that_do_not_fill_it() {
    let device = device();
    let library = library(&device);
    let shapes = [
        LinearShape::packed(1, 1, 1),
        LinearShape::packed(1, 7, 3),
        LinearShape::packed(9, 1, 1),
        LinearShape::packed(7, 9, 5),
        LinearShape::packed(33, 65, 36),
        LinearShape::packed(65, 33, 100),
        LinearShape::packed(130, 70, 4096),
        LinearShape::packed(3, 1536, 384),
    ];
    for tile in Tile::ALL {
        for shape in &shapes {
            for dtype in [WeightDtype::F32, WeightDtype::F16, WeightDtype::Bf16] {
                check(&device, &library, shape, dtype, true, Activation::Gelu, tile);
            }
        }
    }
}

#[test]
fn strides_and_offsets_are_honoured_and_scalar_loads_cover_unaligned_strides() {
    let device = device();
    let library = library(&device);
    // Strides that are not multiples of four take the scalar path; the row
    // stride of y keeps columns beyond n untouched.
    for shape in [
        LinearShape { m: 20, n: 17, k: 13, ldx: 15, ldw: 14, ldy: 21 },
        LinearShape { m: 64, n: 64, k: 64, ldx: 65, ldw: 66, ldy: 67 },
        LinearShape { m: 50, n: 40, k: 36, ldx: 40, ldw: 44, ldy: 48 },
    ] {
        for dtype in [WeightDtype::F32, WeightDtype::F16, WeightDtype::Bf16] {
            check(&device, &library, &shape, dtype, true, Activation::Silu, Tile::DEFAULT);
        }
    }

    // Operands at an offset inside a larger buffer.
    let shape = LinearShape::packed(40, 24, 32);
    let (rows, cols, depth) = (40usize, 24usize, 32usize);
    let mut random = Random(7);
    let x: Vec<f32> = (0..rows * depth).map(|_| random.uniform(1.0)).collect();
    let (w_bytes, w) = weights(&mut random, WeightDtype::F16, cols * depth, 0.2);
    let x_offset = 1024;
    let w_offset = 48;
    let y_offset = 4096;
    let mut x_bytes = vec![0xffu8; x_offset];
    x_bytes.extend(floats_as_bytes(&x));
    let mut w_padded = vec![0xffu8; w_offset];
    w_padded.extend(&w_bytes);
    let x_buffer = buffer_with(&device, &x_bytes);
    let w_buffer = buffer_with(&device, &w_padded);
    let y_buffer = device.new_buffer(y_offset + rows * cols * 4).expect("a buffer");
    let linear = Linear::new(&library, WeightDtype::F16, false, Activation::None, Tile::T32X32).expect("a pipeline");
    let mut pass = device.begin_pass().expect("a pass");
    linear
        .encode(
            &mut pass,
            &shape,
            Operand { buffer: &x_buffer, offset: x_offset },
            Operand { buffer: &w_buffer, offset: w_offset },
            None,
            Operand { buffer: &y_buffer, offset: y_offset },
        )
        .expect("the product encodes");
    pass.commit().expect("commit").wait().expect("the product completes");
    // SAFETY: the pass has completed.
    let y_all = bytes_as_floats(unsafe { y_buffer.bytes() });
    assert!(y_all[..y_offset / 4].iter().all(|value| *value == 0.0), "nothing is written before the offset");
    let mut expected = vec![0.0f32; rows * cols];
    reference::linear(&shape, &x, &w, None, Activation::None, &mut expected);
    for (index, (got, want)) in y_all[y_offset / 4..].iter().zip(&expected).enumerate() {
        assert!(
            (got - want).abs() <= ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * want.abs(),
            "at {index}: {got} vs {want}"
        );
    }
}

#[test]
fn encode_refuses_a_wrong_bias_a_short_buffer_and_an_unknown_tile() {
    let device = device();
    let library = library(&device);
    let shape = LinearShape::packed(8, 8, 8);
    let x = device.new_buffer(8 * 8 * 4).expect("a buffer");
    let w = device.new_buffer(8 * 8 * 4).expect("a buffer");
    let y = device.new_buffer(8 * 8 * 4).expect("a buffer");
    let short = device.new_buffer(8).expect("a buffer");

    let with_bias = Linear::new(&library, WeightDtype::F32, true, Activation::None, Tile::DEFAULT).expect("a pipeline");
    let mut pass = device.begin_pass().expect("a pass");
    let error = with_bias
        .encode(&mut pass, &shape, Operand::whole(&x), Operand::whole(&w), None, Operand::whole(&y))
        .expect_err("a bias is missing");
    assert!(error.to_string().contains("bias"), "{error}");

    let without = Linear::new(&library, WeightDtype::F32, false, Activation::None, Tile::DEFAULT).expect("a pipeline");
    let error = without
        .encode(&mut pass, &shape, Operand::whole(&x), Operand::whole(&w), Some(Operand::whole(&y)), Operand::whole(&y))
        .expect_err("a bias is given");
    assert!(error.to_string().contains("bias"), "{error}");

    let error = without
        .encode(&mut pass, &shape, Operand::whole(&x), Operand::whole(&short), None, Operand::whole(&y))
        .expect_err("w is too short");
    assert!(error.to_string().contains("operand w"), "{error}");

    let error = without
        .encode(
            &mut pass,
            &LinearShape::packed(0, 8, 8),
            Operand::whole(&x),
            Operand::whole(&w),
            None,
            Operand::whole(&y),
        )
        .expect_err("an empty product");
    assert!(error.to_string().contains("empty"), "{error}");

    let unknown = Tile { m: 16, n: 16, k: 16, simdgroup_rows: 1, simdgroup_cols: 1 };
    let error =
        Linear::new(&library, WeightDtype::F32, false, Activation::None, unknown).expect_err("not instantiated");
    assert!(error.to_string().contains("linear_16x16x16_1x1"), "{error}");
}

/// Times every tile on the encoder shapes; the figures stand in the header
/// of `runtime/src/gpu/routines/linear.rs`.
#[test]
#[ignore = "a measurement, run on demand with --ignored --nocapture"]
fn measure_tiles() {
    const REPEATS: u32 = 20;
    const WARM_UP_PASSES: u32 = 2;
    const TIMED_PASSES: u32 = 5;
    let device = device();
    let started = std::time::Instant::now();
    let library = library(&device);
    println!(
        "device: {}, Apple{} family; the library compiled in {:.2} s",
        device.name(),
        device.gpu_family(),
        started.elapsed().as_secs_f64()
    );
    let shapes: Vec<(u32, u32, u32)> = [128u32, 512]
        .iter()
        .flat_map(|&m| {
            [
                (384, 384),
                (384, 1536),
                (1536, 384),
                (768, 768),
                (768, 3072),
                (3072, 768),
                (1024, 1024),
                (1024, 4096),
                (4096, 1024),
            ]
            .into_iter()
            .map(move |(k, n)| (m, n, k))
        })
        .collect();
    let mut header = String::from("| M | K → N |");
    for tile in Tile::ALL {
        write!(header, " {} |", tile.function_name().trim_start_matches("linear_")).expect("a string grows");
    }
    header.push_str(" best |");
    println!("{header}");
    println!("|{}", "---|".repeat(Tile::ALL.len() + 3));
    let mut wins = vec![0u32; Tile::ALL.len()];
    for (m, n, k) in shapes {
        let shape = LinearShape::packed(m, n, k);
        let mut random = Random(42);
        let x: Vec<f32> = (0..(m * k) as usize).map(|_| random.uniform(1.0)).collect();
        let (w_bytes, _) = weights(&mut random, WeightDtype::F32, (n * k) as usize, 1.0 / (k as f32).sqrt());
        let x_buffer = buffer_with(&device, &floats_as_bytes(&x));
        let w_buffer = buffer_with(&device, &w_bytes);
        let y_buffer = device.new_buffer((m * n * 4) as usize).expect("a buffer");
        let flops = 2.0 * f64::from(m) * f64::from(n) * f64::from(k);
        let mut row = format!("| {m} | {k} → {n} |");
        let mut best = (0usize, 0.0f64, 0.0f64);
        for (index, tile) in Tile::ALL.iter().enumerate() {
            let linear = Linear::new(&library, WeightDtype::F32, false, Activation::None, *tile).expect("a pipeline");
            // Two warm-up passes bring the clock up; the figure is the fastest
            // of the timed passes, each the mean over its dispatches.
            let mut seconds = f64::INFINITY;
            for pass_index in 0..WARM_UP_PASSES + TIMED_PASSES {
                let mut pass = device.begin_pass().expect("a pass");
                for _ in 0..REPEATS {
                    linear
                        .encode(
                            &mut pass,
                            &shape,
                            Operand::whole(&x_buffer),
                            Operand::whole(&w_buffer),
                            None,
                            Operand::whole(&y_buffer),
                        )
                        .expect("the product encodes");
                }
                let measured = pass.commit().expect("commit").wait().expect("the pass completes") / f64::from(REPEATS);
                if pass_index >= WARM_UP_PASSES {
                    seconds = seconds.min(measured);
                }
            }
            let gflops = flops / seconds / 1e9;
            write!(row, " {gflops:.0} |").expect("a string grows");
            if gflops > best.1 {
                best = (index, gflops, seconds);
            }
        }
        wins[best.0] += 1;
        write!(row, " {} ({:.3} ms) |", Tile::ALL[best.0].function_name().trim_start_matches("linear_"), best.2 * 1e3)
            .expect("a string grows");
        println!("{row}");
    }
    for (tile, count) in Tile::ALL.iter().zip(wins) {
        println!("{}: best on {count} shapes", tile.function_name());
    }
}

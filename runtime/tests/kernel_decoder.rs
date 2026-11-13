//! The routine tests of plan step 41, the Qwen3 decoder path as an
//! embedder: the causal mask of `attention_packed` with grouped keys at the
//! decoder's head layout (16 query heads over 8 key heads of 128), in both
//! forms and both activation types; the per-head RMS norm as a
//! `norm_residual` dispatch over the head groups of a projection row; the
//! embedding lookup without the norm; and the fused `gated_mlp` against the
//! f64 references of `runtime/src/gpu/reference.rs`. Random inputs, lengths
//! of one and of partial query and key blocks, and shapes that do not fill
//! a tile, as `kernel_encoder.rs` tests the encoders' routines.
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

use asima::gpu::reference::{self, EmbedTables, f16_to_f32, f32_to_bf16, f32_to_f16};
use asima::gpu::routines::attention::{Attention, AttentionOperands, AttentionOptions, AttentionShape, Form};
use asima::gpu::routines::embed::{Embed, EmbedOperands, EmbedOptions, EmbedShape};
use asima::gpu::routines::gate::{Gate, GateShape};
use asima::gpu::routines::linear::{Activation, Linear, LinearShape, Tile, WeightDtype};
use asima::gpu::routines::mlp::GatedMlp;
use asima::gpu::routines::norm::{Norm, NormKind, NormOperands, NormOptions, NormShape};
use asima::gpu::routines::{Extent, Operand, Precision};
use asima::gpu::{
    ATTENTION_SOURCE, Buffer, Device, EMBED_SOURCE, GATE_SOURCE, LINEAR_SOURCE, Library, MLP_SOURCE, NORM_SOURCE,
};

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

    fn below(&mut self, bound: u32) -> u32 {
        (self.next_u64() % u64::from(bound)) as u32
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

fn extents_buffer(device: &Device, extents: &[Extent]) -> Buffer {
    buffer_with(
        device,
        &extents
            .iter()
            .flat_map(|extent| [extent.start.to_ne_bytes(), extent.length.to_ne_bytes()].concat())
            .collect::<Vec<_>>(),
    )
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

// --- The causal mask -----------------------------------------------------------

/// One attention case at the decoder's layout: the lengths, the heads, the
/// head dimension and the rotary base; q, k and v lie as column ranges of
/// one projection row of `heads · d + 2 · kv_heads · d`, as the Qwen3 path
/// lays them out.
struct CausalCase<'a> {
    lengths: &'a [u32],
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    rotary: Option<f32>,
}

/// Runs one case in `form` and `precision`, with and without the causal
/// mask, and returns the largest difference of each against the reference.
fn check_causal(
    device: &Device,
    library: &Library,
    case: &CausalCase<'_>,
    form: Form,
    precision: Precision,
) -> [f32; 2] {
    let tokens: u32 = case.lengths.iter().sum();
    let max_length = *case.lengths.iter().max().expect("a length");
    let (q_width, kv_width) = (case.heads * case.head_dim, case.kv_heads * case.head_dim);
    let wide = q_width + 2 * kv_width;
    let shape = AttentionShape {
        kv_heads: case.kv_heads,
        ldq: wide,
        ldk: wide,
        ldv: wide,
        ..AttentionShape::packed(tokens, case.lengths.len() as u32, max_length, case.heads, case.head_dim)
    };
    let extents = Extent::packed(case.lengths);
    Extent::check_table(&extents, tokens, max_length).expect("a sound table");
    let mut random = Random(0xca5a1 ^ u64::from(tokens) << 20 ^ u64::from(case.head_dim) << 4 ^ u64::from(case.heads));
    let rows = random.values(tokens as usize * wide as usize, 1.0, precision);
    let qkv = activation_buffer(device, &rows, precision);
    let o_init = vec![SENTINEL; tokens as usize * q_width as usize];
    let extents_buffer = extents_buffer(device, &extents);
    let element = precision.size();
    let mut worst = [0.0f32; 2];
    for (which, causal) in [false, true].into_iter().enumerate() {
        let attention = Attention::with_precision(
            library,
            case.head_dim,
            AttentionOptions { form, rotary: case.rotary, causal },
            precision,
        )
        .expect("an attention pipeline");
        assert_eq!(attention.options().causal, causal);
        let scratch = (attention.scratch_bytes(&shape) > 0)
            .then(|| device.new_buffer(attention.scratch_bytes(&shape)).expect("a scratch"));
        let o_buffer = activation_buffer(device, &o_init, precision);
        let mut pass = device.begin_pass().expect("a pass");
        attention
            .encode(
                &mut pass,
                &shape,
                &AttentionOperands {
                    q: Operand::whole(&qkv),
                    k: Operand { buffer: &qkv, offset: q_width as usize * element },
                    v: Operand { buffer: &qkv, offset: (q_width + kv_width) as usize * element },
                    o: Operand::whole(&o_buffer),
                    extents: Operand::whole(&extents_buffer),
                    scratch: scratch.as_ref().map(Operand::whole),
                },
            )
            .expect("the attention encodes");
        pass.commit().expect("commit").wait().expect("the attention completes");

        let (mut q, mut k) = (rows.clone(), rows.clone());
        if let Some(base) = case.rotary {
            let (d, ld) = (case.head_dim as usize, wide as usize);
            reference::rotary(&extents, case.heads as usize, d, ld, f64::from(base), &mut q);
            reference::rotary(&extents, case.kv_heads as usize, d, ld, f64::from(base), &mut k[q_width as usize..]);
        }
        let mut expected = o_init.clone();
        reference::attention_masked(
            &shape,
            &extents,
            &q,
            &k[q_width as usize..],
            &rows[(q_width + kv_width) as usize..],
            None,
            causal,
            &mut expected,
        );
        let label = format!(
            "attention {form:?} {} lengths {:?} heads {}/{} d {} rotary {:?} causal {causal}",
            precision.name(),
            case.lengths,
            case.heads,
            case.kv_heads,
            case.head_dim,
            case.rotary
        );
        worst[which] = compare(&label, &read_activations(&o_buffer, precision), &expected, precision);
    }
    worst
}

/// The cases: a length of one, mixed lengths with partial query and key
/// blocks at the Qwen3 layout (16 query heads over 8 key heads of 128,
/// base 1 000 000), the other two head dimensions with grouped keys, and
/// a plain run without a rotation.
fn causal_cases() -> Vec<CausalCase<'static>> {
    let qwen = Some(1_000_000.0f32);
    vec![
        CausalCase { lengths: &[1], heads: 16, kv_heads: 8, head_dim: 128, rotary: qwen },
        CausalCase { lengths: &[1, 1, 1], heads: 16, kv_heads: 8, head_dim: 128, rotary: qwen },
        CausalCase { lengths: &[1, 5, 37, 64, 100, 33], heads: 16, kv_heads: 8, head_dim: 128, rotary: qwen },
        CausalCase { lengths: &[31, 32, 33, 17, 65], heads: 16, kv_heads: 8, head_dim: 128, rotary: qwen },
        CausalCase { lengths: &[16, 15, 48, 49], heads: 4, kv_heads: 2, head_dim: 128, rotary: None },
        CausalCase { lengths: &[13, 90, 1], heads: 6, kv_heads: 2, head_dim: 64, rotary: Some(10_000.0) },
        CausalCase { lengths: &[70, 3, 9], heads: 12, kv_heads: 4, head_dim: 32, rotary: None },
    ]
}

#[test]
fn causal_attention_with_grouped_keys_in_both_forms_and_both_precisions() {
    let device = device();
    let library = compile(&device, ATTENTION_SOURCE);
    for case in causal_cases() {
        for form in Form::ALL {
            for precision in Precision::ALL {
                let [plain, causal] = check_causal(&device, &library, &case, form, precision);
                println!(
                    "attention {form:?} {} lengths {:?} heads {}/{} d {}: largest difference plain {plain:e}, causal {causal:e}",
                    precision.name(),
                    case.lengths,
                    case.heads,
                    case.kv_heads,
                    case.head_dim
                );
            }
        }
    }
}

/// The causal mask changes the output: a batch of 64 tokens attends
/// differently with and without it, so the test above compared two
/// different references and not one twice.
#[test]
fn the_mask_makes_a_difference_the_reference_sees() {
    let lengths = [64u32];
    let shape = AttentionShape { kv_heads: 1, ldk: 32, ldv: 32, ..AttentionShape::packed(64, 1, 64, 2, 32) };
    let extents = Extent::packed(&lengths);
    let mut random = Random(7);
    let (q, k, v) = (
        random.values(64 * 64, 1.0, Precision::F32),
        random.values(64 * 32, 1.0, Precision::F32),
        random.values(64 * 32, 1.0, Precision::F32),
    );
    let mut plain = vec![0.0f32; 64 * 64];
    let mut masked = vec![0.0f32; 64 * 64];
    reference::attention_masked(&shape, &extents, &q, &k, &v, None, false, &mut plain);
    reference::attention_masked(&shape, &extents, &q, &k, &v, None, true, &mut masked);
    assert_eq!(&plain[63 * 64..], &masked[63 * 64..], "the last row sees every key either way");
    assert_ne!(&plain[..64], &masked[..64], "the first row sees one key under the mask");
    for col in 0..32 {
        assert!((masked[col] - v[col]).abs() < 1e-6, "the first row is its own value under the mask");
    }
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

// --- The lookup without the norm -----------------------------------------------

/// The Qwen3 embedding: the word table alone, no position or type table,
/// no norm; bf16 as the file holds it, in both precisions, with an id
/// beyond the table marking its row.
#[test]
fn the_embedding_lookup_without_a_norm() {
    let device = device();
    let library = compile(&device, EMBED_SOURCE);
    let lengths = [1u32, 7, 33, 2];
    let tokens: u32 = lengths.iter().sum();
    let extents = Extent::packed(&lengths);
    for (dtype, width, precision) in [
        (WeightDtype::Bf16, 1024u32, Precision::F32),
        (WeightDtype::Bf16, 1024, Precision::F16),
        (WeightDtype::F32, 100, Precision::F32),
    ] {
        let vocab = 70u32;
        let shape = EmbedShape {
            tokens,
            sequences: lengths.len() as u32,
            max_length: 33,
            width,
            vocab,
            positions: 0,
            types: 0,
            position_offset: 0,
            ldy: width + 1,
            eps: 1e-6,
        };
        let mut random = Random(0x3e4 ^ u64::from(width));
        let mut ids: Vec<u32> = (0..tokens).map(|_| random.below(vocab)).collect();
        ids[5] = vocab;
        let (word_bytes, word) = weight_table(&mut random, dtype, vocab as usize, width as usize, 1.0, precision);
        let y_init = vec![SENTINEL; (tokens * (width + 1)) as usize];
        let ids_buffer = buffer_with(&device, &ids.iter().flat_map(|id| id.to_ne_bytes()).collect::<Vec<_>>());
        let extents_buffer = extents_buffer(&device, &extents);
        let word_buffer = buffer_with(&device, &word_bytes);
        let y_buffer = activation_buffer(&device, &y_init, precision);
        let options = EmbedOptions { dtype, position_table: false, type_table: false, type_ids: false, norm: false };
        let embed = Embed::with_precision(&library, options, precision).expect("an embedding pipeline");
        let mut pass = device.begin_pass().expect("a pass");
        embed
            .encode(
                &mut pass,
                &shape,
                &EmbedOperands {
                    ids: Operand::whole(&ids_buffer),
                    extents: Operand::whole(&extents_buffer),
                    word: Operand::whole(&word_buffer),
                    position: None,
                    types: None,
                    type_ids: None,
                    gamma: None,
                    beta: None,
                    y: Operand::whole(&y_buffer),
                },
            )
            .expect("the embedding encodes");
        pass.commit().expect("commit").wait().expect("the embedding completes");
        let mut expected = y_init.clone();
        reference::embed_sum_norm(
            &shape,
            &extents,
            &ids,
            &EmbedTables { word: &word, position: None, types: None, type_ids: None, gamma: None, beta: None },
            &mut expected,
        );
        let got = read_activations(&y_buffer, precision);
        let label = format!("embed without norm {dtype:?} width {width} {}", precision.name());
        let stride = (width + 1) as usize;
        let mut worst = 0.0f32;
        for (row, (got_row, want_row)) in got.chunks(stride).zip(expected.chunks(stride)).enumerate() {
            if want_row[0].is_nan() {
                assert!(got_row[..width as usize].iter().all(|v| v.is_nan()), "{label}: row {row} should be NaN");
            } else {
                worst = worst.max(compare(&format!("{label} row {row}"), got_row, want_row, precision));
            }
        }
        assert!(expected[5 * stride].is_nan(), "{label}: the bad id marks its row");
        println!("{label}: largest difference {worst:e}");
        let error = embed
            .encode(
                &mut device.begin_pass().expect("a pass"),
                &shape,
                &EmbedOperands {
                    ids: Operand::whole(&ids_buffer),
                    extents: Operand::whole(&extents_buffer),
                    word: Operand::whole(&word_buffer),
                    position: None,
                    types: None,
                    type_ids: None,
                    gamma: Some(Operand::whole(&word_buffer)),
                    beta: None,
                    y: Operand::whole(&y_buffer),
                },
            )
            .expect_err("a gamma without the norm");
        assert!(error.to_string().contains("gamma"), "{error}");
    }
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
        let fastest_of = |encode: &dyn Fn(&mut asima::gpu::Pass)| -> f64 {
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

// --- Split keys ----------------------------------------------------------------

/// Runs one causal case in the streaming form with the keys split into
/// chunks of `key_chunk`, in `precision`, and returns the largest
/// difference against the reference; the rows checked are `rows` or every
/// row.
fn check_split(
    device: &Device,
    library: &Library,
    case: &CausalCase<'_>,
    key_chunk: u32,
    causal: bool,
    rows: Option<&[usize]>,
    precision: Precision,
) -> f32 {
    let tokens: u32 = case.lengths.iter().sum();
    let max_length = *case.lengths.iter().max().expect("a length");
    let (q_width, kv_width) = (case.heads * case.head_dim, case.kv_heads * case.head_dim);
    let wide = q_width + 2 * kv_width;
    let shape = AttentionShape {
        kv_heads: case.kv_heads,
        ldq: wide,
        ldk: wide,
        ldv: wide,
        key_chunk,
        ..AttentionShape::packed(tokens, case.lengths.len() as u32, max_length, case.heads, case.head_dim)
    };
    let extents = Extent::packed(case.lengths);
    let mut random = Random(0x5b11 ^ u64::from(tokens) << 20 ^ u64::from(key_chunk));
    let values = random.values(tokens as usize * wide as usize, 1.0, precision);
    let qkv = activation_buffer(device, &values, precision);
    let o_init = vec![SENTINEL; tokens as usize * q_width as usize];
    let o_buffer = activation_buffer(device, &o_init, precision);
    let extents_buffer = extents_buffer(device, &extents);
    let element = precision.size();
    let attention = Attention::with_precision(
        library,
        case.head_dim,
        AttentionOptions { form: Form::Streaming, rotary: case.rotary, causal },
        precision,
    )
    .expect("an attention pipeline");
    let scratch_bytes = attention.scratch_bytes(&shape);
    assert!(scratch_bytes > 0, "the split form takes a scratch");
    let scratch = device.new_buffer(scratch_bytes).expect("a scratch");
    let mut pass = device.begin_pass().expect("a pass");
    attention
        .encode(
            &mut pass,
            &shape,
            &AttentionOperands {
                q: Operand::whole(&qkv),
                k: Operand { buffer: &qkv, offset: q_width as usize * element },
                v: Operand { buffer: &qkv, offset: (q_width + kv_width) as usize * element },
                o: Operand::whole(&o_buffer),
                extents: Operand::whole(&extents_buffer),
                scratch: Some(Operand::whole(&scratch)),
            },
        )
        .expect("the split attention encodes");
    pass.commit().expect("commit").wait().expect("the attention completes");
    let (mut q, mut k) = (values.clone(), values.clone());
    if let Some(base) = case.rotary {
        let (dim, ld) = (case.head_dim as usize, wide as usize);
        reference::rotary(&extents, case.heads as usize, dim, ld, f64::from(base), &mut q);
        reference::rotary(&extents, case.kv_heads as usize, dim, ld, f64::from(base), &mut k[q_width as usize..]);
    }
    let mut expected = o_init.clone();
    reference::attention_masked(
        &shape,
        &extents,
        &q,
        &k[q_width as usize..],
        &values[(q_width + kv_width) as usize..],
        rows,
        causal,
        &mut expected,
    );
    let got = read_activations(&o_buffer, precision);
    let label = format!(
        "split attention {} lengths {:?} heads {}/{} d {} chunk {key_chunk} causal {causal}",
        precision.name(),
        case.lengths,
        case.heads,
        case.kv_heads,
        case.head_dim
    );
    let mut worst = 0.0f32;
    for (row_index, (got_row, want_row)) in
        got.chunks(q_width as usize).zip(expected.chunks(q_width as usize)).enumerate()
    {
        if rows.is_none_or(|rows| rows.contains(&row_index)) {
            worst = worst.max(compare(&format!("{label}, row {row_index}"), got_row, want_row, precision));
        }
    }
    worst
}

/// The split form against the reference: chunks of 16, 32 and 48 keys over
/// the causal cases (a length of one, partial query and key blocks, every
/// chunk count from one up), with and without the mask, in both precisions;
/// a chunk that starts beyond a block's keys, and a row that sees no key in
/// its chunk under the mask, are the cases the merge skips.
#[test]
fn split_keys_in_the_streaming_form_agree_with_the_reference() {
    let device = device();
    let library = compile(&device, ATTENTION_SOURCE);
    for case in causal_cases() {
        for key_chunk in [16u32, 32, 48] {
            for causal in [false, true] {
                for precision in Precision::ALL {
                    let worst = check_split(&device, &library, &case, key_chunk, causal, None, precision);
                    println!(
                        "split {} lengths {:?} chunk {key_chunk} causal {causal}: largest difference {worst:e}",
                        precision.name(),
                        case.lengths
                    );
                }
            }
        }
    }
    let error = Attention::new(&library, 128, AttentionOptions { form: Form::Tiled, rotary: None, causal: false })
        .expect("a pipeline")
        .encode(
            &mut device.begin_pass().expect("a pass"),
            &AttentionShape { key_chunk: 16, ..AttentionShape::packed(8, 1, 8, 1, 128) },
            &AttentionOperands {
                q: Operand::whole(&device.new_buffer(8 * 128 * 4).expect("a buffer")),
                k: Operand::whole(&device.new_buffer(8 * 128 * 4).expect("a buffer")),
                v: Operand::whole(&device.new_buffer(8 * 128 * 4).expect("a buffer")),
                o: Operand::whole(&device.new_buffer(8 * 128 * 4).expect("a buffer")),
                extents: Operand::whole(&extents_buffer(&device, &Extent::packed(&[8]))),
                scratch: Some(Operand::whole(&device.new_buffer(1 << 20).expect("a buffer"))),
            },
        )
        .expect_err("the tiled form does not split");
    assert!(error.to_string().contains("tiled"), "{error}");
}

/// The rows the reference checks of a sequence of `length` tokens, as
/// `kernel_encoder.rs` samples them: the edges of the first and last query
/// blocks and of the blocks around the middle.
fn sampled_rows(length: usize) -> Vec<usize> {
    let block = AttentionShape::QUERY_BLOCK as usize;
    let middle = length / 2 / block * block;
    let mut rows: Vec<usize> =
        [0, 1, block - 1, block, middle - 1, middle, middle + 17, length - block, length - block + 1, length - 1]
            .into_iter()
            .filter(|&row| row < length)
            .collect();
    rows.sort_unstable();
    rows.dedup();
    rows
}

/// The Qwen3 embedder's longest sequence, 32 768 tokens, through the split
/// form in chunks of `LONG_KEY_CHUNK` at sampled rows, causal and rotated,
/// one head with its key head as the path dispatches it.
#[test]
fn split_keys_at_the_longest_length() {
    let device = device();
    let library = compile(&device, ATTENTION_SOURCE);
    let case = CausalCase { lengths: &[32768], heads: 1, kv_heads: 1, head_dim: 128, rotary: Some(1_000_000.0) };
    let rows = sampled_rows(32768);
    let worst =
        check_split(&device, &library, &case, AttentionShape::LONG_KEY_CHUNK, true, Some(&rows), Precision::F32);
    println!("split attention at 32 768 keys: largest difference {worst:e}");
}

/// The GPU time of the dispatches a batch with the check set's longest
/// text (32 768 tokens) makes on the Qwen3 path, one dispatch per command
/// buffer: what the system's watchdog sees (`OnePass` of
/// `runtime/src/model/encoder_bert.rs`), unsplit and split.
#[test]
#[ignore = "a measurement: cargo test --offline --release --test kernel_decoder -- --ignored --nocapture measure_long_sequence"]
fn measure_long_sequence() {
    let device = device();
    let attention_library = compile(&device, ATTENTION_SOURCE);
    let mlp_library = compile(&device, MLP_SOURCE);
    let length = 32768u32;
    let (head_dim, q_width, kv_width) = (128u32, 2048u32, 1024u32);
    let wide = q_width + 2 * kv_width;
    let mut random = Random(5);
    let qkv = float_buffer(&device, &random.values(length as usize * wide as usize, 1.0, Precision::F32));
    let out = device.new_buffer(length as usize * q_width as usize * 4).expect("a buffer");
    let extents = extents_buffer(&device, &Extent::packed(&[length]));
    for (heads, kv_heads, key_chunk) in
        [(16u32, 8u32, 0u32), (2, 1, 0), (1, 1, 0), (1, 1, AttentionShape::LONG_KEY_CHUNK)]
    {
        let shape = AttentionShape {
            kv_heads,
            ldq: wide,
            ldk: wide,
            ldv: wide,
            ldo: q_width,
            key_chunk,
            ..AttentionShape::packed(length, 1, length, heads, head_dim)
        };
        let attention = Attention::new(
            &attention_library,
            head_dim,
            AttentionOptions { form: Form::Streaming, rotary: Some(1_000_000.0), causal: true },
        )
        .expect("a pipeline");
        let scratch = (attention.scratch_bytes(&shape) > 0)
            .then(|| device.new_buffer(attention.scratch_bytes(&shape)).expect("a scratch"));
        let mut pass = device.begin_pass().expect("a pass");
        attention
            .encode(
                &mut pass,
                &shape,
                &AttentionOperands {
                    q: Operand::whole(&qkv),
                    k: Operand { buffer: &qkv, offset: q_width as usize * 4 },
                    v: Operand { buffer: &qkv, offset: (q_width + kv_width) as usize * 4 },
                    o: Operand::whole(&out),
                    extents: Operand::whole(&extents),
                    scratch: scratch.as_ref().map(Operand::whole),
                },
            )
            .expect("encodes");
        let seconds = pass.commit().expect("commit").wait().expect("completes");
        println!(
            "causal attention over {length} keys, {heads}/{kv_heads} heads of {head_dim}, key chunk {key_chunk}: {seconds:.3} s, scratch {} MiB",
            attention.scratch_bytes(&shape) >> 20
        );
    }
    let (k, n) = (1024u32, 3072u32);
    let x = float_buffer(&device, &random.values(length as usize * k as usize, 1.0, Precision::F32));
    let (gate_bytes, _) = weight_table(&mut random, WeightDtype::Bf16, n as usize, k as usize, 0.5, Precision::F32);
    let (up_bytes, _) = weight_table(&mut random, WeightDtype::Bf16, n as usize, k as usize, 0.5, Precision::F32);
    let (gate_buffer, up_buffer) = (buffer_with(&device, &gate_bytes), buffer_with(&device, &up_bytes));
    let y = device.new_buffer(length as usize * n as usize * 4).expect("a buffer");
    let mlp = GatedMlp::new(&mlp_library, WeightDtype::Bf16, Activation::Silu, GatedMlp::MEASURED).expect("a pipeline");
    let mut pass = device.begin_pass().expect("a pass");
    mlp.encode(
        &mut pass,
        &LinearShape::packed(length, n, k),
        Operand::whole(&x),
        Operand::whole(&gate_buffer),
        Operand::whole(&up_buffer),
        Operand::whole(&y),
    )
    .expect("encodes");
    let seconds = pass.commit().expect("commit").wait().expect("completes");
    println!("gated_mlp over {length} rows, k {k}, n {n}: {seconds:.3} s");
}

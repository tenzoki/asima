//! The fp16 instantiations of the encoder routines (plan step 32,
//! `Precision::F16`): every kernel that reads or writes an activation
//! buffer in binary16, checked against the CPU references of
//! `runtime/src/gpu/reference.rs` on random inputs that are rounded to half
//! first, so that both sides read the same values and only the summation
//! order and the final rounding of what the kernel writes differ.
//!
//! # Tolerance
//!
//! |Δ| ≤ 1e-3 + 1e-3 · |reference| per element. A half holds 11 significand
//! bits, so a value the kernel writes in half lies within 2^-11 ≈ 4.9e-4 of
//! the fp32 value it rounded; the absolute term covers the sub-1 range where
//! the relative term alone is below a half's resolution. The arithmetic
//! inside the kernels is fp32 in both instantiations, so the fp32 tests of
//! `kernel_linear.rs` and `kernel_encoder.rs` cover the products, the
//! softmax and the norms themselves; this file checks that the half
//! instantiations read and write their operands right, on shapes that do
//! not fill a tile, with strides, offsets into a wide buffer, and in place.

use asirl::gpu::reference::{self, EmbedTables, f16_to_f32, f32_to_f16};
use asirl::gpu::routines::attention::{Attention, AttentionOperands, AttentionOptions, AttentionShape, Form};
use asirl::gpu::routines::embed::{Embed, EmbedOperands, EmbedOptions, EmbedShape};
use asirl::gpu::routines::gate::{Gate, GateShape};
use asirl::gpu::routines::linear::{Activation, Linear, LinearShape, Tile, WeightDtype};
use asirl::gpu::routines::norm::{Norm, NormKind, NormOperands, NormOptions, NormShape};
use asirl::gpu::routines::pool::{Pool, PoolOptions, PoolShape, Pooling};
use asirl::gpu::routines::{Extent, Operand, Precision};
use asirl::gpu::{
    ATTENTION_SOURCE, Buffer, Device, EMBED_SOURCE, GATE_SOURCE, LINEAR_SOURCE, Library, NORM_SOURCE, POOL_SOURCE,
};

const ABSOLUTE_TOLERANCE: f32 = 1e-3;
const RELATIVE_TOLERANCE: f32 = 1e-3;

/// xorshift64*, so the inputs are the same on every run.
struct Random(u64);

impl Random {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Uniform in [-scale, scale], rounded to the nearest half.
    fn half(&mut self, scale: f32) -> f32 {
        let unit = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        f16_to_f32(f32_to_f16((2.0 * unit - 1.0) * scale))
    }

    fn halves(&mut self, count: usize, scale: f32) -> Vec<f32> {
        (0..count).map(|_| self.half(scale)).collect()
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

/// A buffer of halves; every value is representable, so the round trip is exact.
fn half_buffer(device: &Device, values: &[f32]) -> Buffer {
    buffer_with(device, &values.iter().flat_map(|value| f32_to_f16(*value).to_ne_bytes()).collect::<Vec<_>>())
}

fn float_buffer(device: &Device, values: &[f32]) -> Buffer {
    buffer_with(device, &values.iter().flat_map(|value| value.to_ne_bytes()).collect::<Vec<_>>())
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

fn read_halves(buffer: &Buffer) -> Vec<f32> {
    // SAFETY: the callers read after the pass that wrote the buffer completed.
    unsafe { buffer.bytes() }
        .chunks_exact(2)
        .map(|chunk| f16_to_f32(u16::from_ne_bytes([chunk[0], chunk[1]])))
        .collect()
}

fn read_floats(buffer: &Buffer) -> Vec<f32> {
    // SAFETY: as above.
    unsafe { buffer.bytes() }
        .chunks_exact(4)
        .map(|chunk| f32::from_ne_bytes(chunk.try_into().expect("four bytes")))
        .collect()
}

/// The sentinel the outputs start with: a half the kernels never write.
const SENTINEL: f32 = -12288.0;

/// Compares `got` with `want` element by element and returns the largest difference.
fn compare(label: &str, got: &[f32], want: &[f32]) -> f32 {
    // A buffer is at least four bytes, so one half may come back with a neighbour.
    assert!(got.len() >= want.len(), "{label}: lengths");
    let got = &got[..want.len()];
    let mut worst = 0.0f32;
    for (index, (got, want)) in got.iter().zip(want).enumerate() {
        if want.to_bits() == SENTINEL.to_bits() {
            assert_eq!(got.to_bits(), SENTINEL.to_bits(), "{label}: element {index} outside the shape was written");
            continue;
        }
        let difference = (got - want).abs();
        worst = worst.max(difference);
        assert!(
            difference <= ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * want.abs(),
            "{label}: element {index} is {got}, the reference says {want}"
        );
    }
    worst
}

#[test]
fn linear_in_half_on_every_tile_with_strides_and_offsets() {
    let device = device();
    let library = compile(&device, LINEAR_SOURCE);
    let shapes = [
        LinearShape::packed(1, 1, 1),
        LinearShape::packed(7, 9, 5),
        LinearShape::packed(33, 65, 36),
        LinearShape::packed(130, 70, 1536),
        LinearShape { m: 40, n: 384, k: 384, ldx: 384, ldw: 384, ldy: 3 * 384 },
        LinearShape { m: 5, n: 6, k: 7, ldx: 11, ldw: 9, ldy: 13 },
    ];
    for tile in Tile::ALL {
        for shape in &shapes {
            for dtype in [WeightDtype::F32, WeightDtype::F16] {
                for activation in [Activation::None, Activation::Gelu] {
                    let mut random = Random(0xf16 ^ u64::from(shape.m) << 32 ^ u64::from(shape.k));
                    let (rows, cols, depth) = (shape.m as usize, shape.n as usize, shape.k as usize);
                    let x = random.halves(rows * shape.ldx as usize, 1.0);
                    let w = random.halves(cols * shape.ldw as usize, 1.0 / (depth as f32).sqrt());
                    let bias = random.halves(cols, 0.5);
                    let y_init = vec![SENTINEL; rows * shape.ldy as usize];
                    // y is written at column offset 8 of a wider buffer, so the
                    // offsets of a column range of `qkv` are exercised.
                    let y_offset = 8usize;
                    let x_buffer = half_buffer(&device, &x);
                    let w_buffer = match dtype {
                        WeightDtype::F32 => float_buffer(&device, &w),
                        _ => half_buffer(&device, &w),
                    };
                    let bias_buffer = float_buffer(&device, &bias);
                    let mut y_values = vec![SENTINEL; y_offset / 2];
                    y_values.extend_from_slice(&y_init);
                    let y_buffer = half_buffer(&device, &y_values);
                    let linear = Linear::with_precision(&library, dtype, true, activation, tile, Precision::F16)
                        .expect("a half pipeline");
                    assert_eq!(linear.precision(), Precision::F16);
                    let mut pass = device.begin_pass().expect("a pass");
                    linear
                        .encode(
                            &mut pass,
                            shape,
                            Operand::whole(&x_buffer),
                            Operand::whole(&w_buffer),
                            Some(Operand::whole(&bias_buffer)),
                            Operand { buffer: &y_buffer, offset: y_offset },
                        )
                        .expect("the product encodes");
                    pass.commit().expect("commit").wait().expect("the product completes");
                    let mut expected = y_init.clone();
                    reference::linear(shape, &x, &w, Some(&bias), activation, &mut expected);
                    let got = read_halves(&y_buffer);
                    assert!(got[..y_offset / 2].iter().all(|v| v.to_bits() == SENTINEL.to_bits()), "before the offset");
                    let label =
                        format!("{} {dtype:?} {activation:?} {shape:?}", tile.function_name_for(Precision::F16));
                    let worst = compare(&label, &got[y_offset / 2..], &expected);
                    println!("{label}: largest difference {worst:e}");
                }
            }
        }
    }
}

#[test]
fn linear_in_half_refuses_a_misaligned_operand() {
    let device = device();
    let library = compile(&device, LINEAR_SOURCE);
    let linear =
        Linear::with_precision(&library, WeightDtype::F32, false, Activation::None, Tile::T32X32, Precision::F16)
            .expect("a half pipeline");
    let x = half_buffer(&device, &[0.0; 64]);
    let w = float_buffer(&device, &[0.0; 64]);
    let y = half_buffer(&device, &[0.0; 64]);
    let mut pass = device.begin_pass().expect("a pass");
    let shape = LinearShape::packed(4, 4, 4);
    let error = linear
        .encode(&mut pass, &shape, Operand { buffer: &x, offset: 1 }, Operand::whole(&w), None, Operand::whole(&y))
        .unwrap_err();
    assert!(error.to_string().contains("offset"), "{error}");
    let error = linear
        .encode(&mut pass, &shape, Operand::whole(&x), Operand::whole(&w), None, Operand { buffer: &y, offset: 120 })
        .unwrap_err();
    assert!(error.to_string().contains("operand y"), "{error}");
}

#[test]
fn attention_in_half_over_mixed_batches_as_column_ranges() {
    let device = device();
    let library = compile(&device, ATTENTION_SOURCE);
    for (lengths, heads, head_dim, q_scale, rotary) in [
        (&[1u32][..], 1, 32, 1.0, None),
        (&[1, 5, 37, 64, 100, 33, 256][..], 12, 32, 1.0, None),
        (&[31, 32, 33, 1, 65][..], 12, 64, 2.0, None),
        (&[17, 1, 50][..], 4, 128, 1.0, None),
        // Rotary positions (step 38) at the GTE shape and at the other two
        // head dimensions; the rotated values are staged in half.
        (&[1u32][..], 12, 64, 1.0, Some(160_000.0f32)),
        (&[1, 5, 37, 64, 100, 33, 256][..], 12, 64, 1.0, Some(160_000.0)),
        (&[31, 32, 33, 1, 65][..], 12, 32, 2.0, Some(10_000.0)),
        (&[17, 1, 50][..], 4, 128, 1.0, Some(1_000_000.0)),
    ] {
        let tokens: u32 = lengths.iter().sum();
        let max_length = *lengths.iter().max().expect("a length");
        let width = heads * head_dim;
        let wide = 3 * width;
        let shape = AttentionShape {
            ldq: wide,
            ldk: wide,
            ldv: wide,
            ..AttentionShape::packed(tokens, lengths.len() as u32, max_length, heads, head_dim)
        };
        let extents = Extent::packed(lengths);
        let mut random = Random(0xa77e ^ u64::from(tokens) << 16 ^ u64::from(head_dim));
        let mut rows = random.halves(tokens as usize * wide as usize, 1.0);
        for row in 0..tokens as usize {
            for col in 0..width as usize {
                rows[row * wide as usize + col] = f16_to_f32(f32_to_f16(rows[row * wide as usize + col] * q_scale));
            }
        }
        let qkv = half_buffer(&device, &rows);
        let o_init = vec![SENTINEL; tokens as usize * width as usize];
        let o_buffer = half_buffer(&device, &o_init);
        let extents_buffer = extents_buffer(&device, &extents);
        let element = Precision::F16.size();
        let attention = Attention::with_precision(
            &library,
            head_dim,
            AttentionOptions { form: Form::MEASURED, rotary, causal: false },
            Precision::F16,
        )
        .expect("a half pipeline");
        assert_eq!(attention.precision(), Precision::F16);
        let mut pass = device.begin_pass().expect("a pass");
        attention
            .encode(
                &mut pass,
                &shape,
                &AttentionOperands {
                    q: Operand::whole(&qkv),
                    k: Operand { buffer: &qkv, offset: width as usize * element },
                    v: Operand { buffer: &qkv, offset: 2 * width as usize * element },
                    o: Operand::whole(&o_buffer),
                    extents: Operand::whole(&extents_buffer),
                    scratch: None,
                },
            )
            .expect("the attention encodes");
        pass.commit().expect("commit").wait().expect("the attention completes");
        let mut expected = o_init.clone();
        let (mut q, mut k) = (rows.clone(), rows.clone());
        if let Some(base) = rotary {
            let (heads, d, ld) = (heads as usize, head_dim as usize, wide as usize);
            reference::rotary(&extents, heads, d, ld, f64::from(base), &mut q);
            reference::rotary(&extents, heads, d, ld, f64::from(base), &mut k[width as usize..]);
        }
        reference::attention(
            &shape,
            &extents,
            &q,
            &k[width as usize..],
            &rows[2 * width as usize..],
            None,
            &mut expected,
        );
        let label = format!("attention f16 lengths {lengths:?} heads {heads} d {head_dim} rotary {rotary:?}");
        let worst = compare(&label, &read_halves(&o_buffer), &expected);
        println!("{label}: largest difference {worst:e}");
    }
}

/// `gated_activation` in half, in place over rows of 2n as the GTE path
/// dispatches it (step 38): the inputs are halves, the product rounds once.
#[test]
fn the_gate_in_half_in_place() {
    let device = device();
    let library = compile(&device, GATE_SOURCE);
    let (rows, n) = (21u32, 50u32);
    let mut random = Random(0x6a7e_0f16);
    let x = random.halves(rows as usize * 2 * n as usize, 3.0);
    let buffer = half_buffer(&device, &x);
    let gate = Gate::with_precision(&library, Activation::Gelu, Precision::F16).expect("a half pipeline");
    assert_eq!(gate.precision(), Precision::F16);
    let mut pass = device.begin_pass().expect("a pass");
    gate.encode(&mut pass, &GateShape::in_place(rows, n), Operand::whole(&buffer), Operand::whole(&buffer))
        .expect("the gate encodes");
    pass.commit().expect("commit").wait().expect("the gate completes");
    let mut expected = x.clone();
    reference::gated_activation(
        Activation::Gelu,
        rows as usize,
        n as usize,
        2 * n as usize,
        2 * n as usize,
        &x,
        &mut expected,
    );
    let worst = compare("gate f16 in place", &read_halves(&buffer), &expected);
    println!("gate f16 in place: largest difference {worst:e}");
}

#[test]
fn norm_in_half_with_a_residual_in_place_and_with_a_sum() {
    let device = device();
    let library = compile(&device, NORM_SOURCE);
    for kind in NormKind::ALL {
        for (residual, write_sum, in_place) in [(false, false, false), (true, false, true), (true, true, false)] {
            for (rows, width) in [(1u32, 1u32), (3, 5), (300, 384), (9, 1024)] {
                let options = NormOptions { kind, residual, write_sum };
                let shape = NormShape::packed(rows, width, 1e-5);
                let mut random = Random(0x0b5e ^ u64::from(rows) << 20 ^ u64::from(width));
                let x = random.halves((rows * width) as usize, 1.0);
                let residual_values = residual.then(|| random.halves((rows * width) as usize, 1.0));
                let gamma = random.halves(width as usize, 2.0);
                let beta = (kind == NormKind::LayerNorm).then(|| random.halves(width as usize, 1.0));
                let y_init = vec![SENTINEL; (rows * width) as usize];
                let x_buffer = half_buffer(&device, &x);
                let residual_buffer = residual_values.as_ref().map(|values| half_buffer(&device, values));
                let gamma_buffer = float_buffer(&device, &gamma);
                let beta_buffer = beta.as_ref().map(|values| float_buffer(&device, values));
                let y_buffer = half_buffer(&device, &y_init);
                let sum_buffer = write_sum.then(|| half_buffer(&device, &y_init));
                let norm = Norm::with_precision(&library, options, Precision::F16).expect("a half pipeline");
                assert_eq!(norm.precision(), Precision::F16);
                let mut pass = device.begin_pass().expect("a pass");
                norm.encode(
                    &mut pass,
                    &shape,
                    &NormOperands {
                        x: Operand::whole(&x_buffer),
                        residual: residual_buffer.as_ref().map(Operand::whole),
                        gamma: Operand::whole(&gamma_buffer),
                        beta: beta_buffer.as_ref().map(Operand::whole),
                        y: Operand::whole(if in_place { &x_buffer } else { &y_buffer }),
                        sum: sum_buffer.as_ref().map(Operand::whole),
                    },
                )
                .expect("the norm encodes");
                pass.commit().expect("commit").wait().expect("the norm completes");
                let mut expected = if in_place { x.clone() } else { y_init.clone() };
                let mut expected_sum = y_init.clone();
                reference::norm_residual(
                    kind,
                    &shape,
                    &x,
                    residual_values.as_deref(),
                    &gamma,
                    beta.as_deref(),
                    &mut expected,
                    write_sum.then_some(expected_sum.as_mut_slice()),
                );
                let label = format!("norm f16 {options:?} rows {rows} width {width} in_place {in_place}");
                let got = read_halves(if in_place { &x_buffer } else { &y_buffer });
                let worst = compare(&label, &got, &expected);
                if let Some(sum_buffer) = &sum_buffer {
                    compare(&format!("{label} sum"), &read_halves(sum_buffer), &expected_sum);
                }
                println!("{label}: largest difference {worst:e}");
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn embedding_in_half_from_every_table_type_with_a_bad_id() {
    let device = device();
    let library = compile(&device, EMBED_SOURCE);
    let lengths = [1u32, 7, 64, 3];
    let tokens: u32 = lengths.iter().sum();
    let extents = Extent::packed(&lengths);
    for (dtype, width) in [(WeightDtype::F32, 384u32), (WeightDtype::F16, 1024), (WeightDtype::Bf16, 100)] {
        let (vocab, positions, types) = (90u32, 512u32, 2u32);
        let shape = EmbedShape {
            tokens,
            sequences: lengths.len() as u32,
            max_length: 64,
            width,
            vocab,
            positions,
            types,
            position_offset: 2,
            ldy: width,
            eps: 1e-12,
        };
        let mut random = Random(0xe4be ^ u64::from(width));
        let mut ids: Vec<u32> = (0..tokens).map(|_| random.below(vocab)).collect();
        ids[9] = vocab;
        let table = |random: &mut Random, rows: u32, scale: f32| -> (Vec<u8>, Vec<f32>) {
            let values = random.halves((rows * width) as usize, scale);
            let bytes = match dtype {
                WeightDtype::F32 => values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
                WeightDtype::F16 => values.iter().flat_map(|v| f32_to_f16(*v).to_ne_bytes()).collect(),
                WeightDtype::Bf16 => values.iter().flat_map(|v| reference::f32_to_bf16(*v).to_ne_bytes()).collect(),
            };
            // A half with 11 significand bits is a bf16 only when its low three
            // bits are zero, so the bf16 table is read back as the reference sees it.
            let widened = match dtype {
                WeightDtype::Bf16 => {
                    values.iter().map(|v| reference::bf16_to_f32(reference::f32_to_bf16(*v))).collect()
                }
                _ => values,
            };
            (bytes, widened)
        };
        let (word_bytes, word) = table(&mut random, vocab, 1.0);
        let (position_bytes, position) = table(&mut random, positions, 0.5);
        let (type_bytes, type_values) = table(&mut random, types, 0.5);
        let gamma = random.halves(width as usize, 2.0);
        let beta = random.halves(width as usize, 1.0);
        let y_init = vec![SENTINEL; (tokens * width) as usize];
        let ids_buffer = buffer_with(&device, &ids.iter().flat_map(|id| id.to_ne_bytes()).collect::<Vec<_>>());
        let extents_buffer = extents_buffer(&device, &extents);
        let word_buffer = buffer_with(&device, &word_bytes);
        let position_buffer = buffer_with(&device, &position_bytes);
        let type_buffer = buffer_with(&device, &type_bytes);
        let gamma_buffer = float_buffer(&device, &gamma);
        let beta_buffer = float_buffer(&device, &beta);
        let y_buffer = half_buffer(&device, &y_init);
        let options = EmbedOptions { dtype, position_table: true, type_table: true, type_ids: false, norm: true };
        let embed = Embed::with_precision(&library, options, Precision::F16).expect("a half pipeline");
        assert_eq!(embed.precision(), Precision::F16);
        let mut pass = device.begin_pass().expect("a pass");
        embed
            .encode(
                &mut pass,
                &shape,
                &EmbedOperands {
                    ids: Operand::whole(&ids_buffer),
                    extents: Operand::whole(&extents_buffer),
                    word: Operand::whole(&word_buffer),
                    position: Some(Operand::whole(&position_buffer)),
                    types: Some(Operand::whole(&type_buffer)),
                    type_ids: None,
                    gamma: Some(Operand::whole(&gamma_buffer)),
                    beta: Some(Operand::whole(&beta_buffer)),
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
            &EmbedTables {
                word: &word,
                position: Some(&position),
                types: Some(&type_values),
                type_ids: None,
                gamma: Some(&gamma),
                beta: Some(&beta),
            },
            &mut expected,
        );
        let got = read_halves(&y_buffer);
        let label = format!("embed f16 {dtype:?} width {width}");
        let mut worst = 0.0f32;
        for (row, (got_row, want_row)) in got.chunks(width as usize).zip(expected.chunks(width as usize)).enumerate() {
            if want_row[0].is_nan() {
                assert!(got_row.iter().all(|v| v.is_nan()), "{label}: row {row} should be NaN");
            } else {
                worst = worst.max(compare(&format!("{label} row {row}"), got_row, want_row));
            }
        }
        assert!(expected[9 * width as usize].is_nan(), "{label}: the bad id marks its row");
        println!("{label}: largest difference {worst:e}");
    }
}

#[test]
fn pooling_in_half_writes_unit_vectors_in_float() {
    let device = device();
    let library = compile(&device, POOL_SOURCE);
    for pooling in Pooling::ALL {
        // The last row is the half pool at width 1 024, the one half
        // instantiation of bge-m3's fp16 path no kernel test exercised
        // before plan step 44 (discussion 261113-1110, C16 and C19).
        for (lengths, width, out_width) in [
            (&[1u32][..], 384u32, 384u32),
            (&[1, 5, 37, 64, 100][..], 384, 384),
            (&[7, 300][..], 768, 256),
            (&[1, 5, 127][..], 1024, 1024),
        ] {
            let options = PoolOptions { pooling, normalise: true };
            let tokens: u32 = lengths.iter().sum();
            let extents = Extent::packed(lengths);
            let shape =
                PoolShape { tokens, sequences: lengths.len() as u32, width, out_width, ldx: width, ldy: out_width };
            let mut random = Random(0x9001 ^ u64::from(tokens) << 16 ^ u64::from(width));
            let x = random.halves((tokens * width) as usize, 1.0);
            let y_init = vec![SENTINEL; lengths.len() * out_width as usize];
            let x_buffer = half_buffer(&device, &x);
            let extents_buffer = extents_buffer(&device, &extents);
            let y_buffer = float_buffer(&device, &y_init);
            let pool = Pool::with_precision(&library, options, Precision::F16).expect("a half pipeline");
            assert_eq!(pool.precision(), Precision::F16);
            let mut pass = device.begin_pass().expect("a pass");
            pool.encode(
                &mut pass,
                &shape,
                Operand::whole(&x_buffer),
                Operand::whole(&extents_buffer),
                Operand::whole(&y_buffer),
            )
            .expect("the pooling encodes");
            pass.commit().expect("commit").wait().expect("the pooling completes");
            let mut expected = y_init.clone();
            reference::pool_normalise(pooling, true, &shape, &extents, &x, &mut expected);
            let got = read_floats(&y_buffer);
            let label = format!("pool f16 {pooling:?} lengths {lengths:?} width {width} out {out_width}");
            let worst = compare(&label, &got, &expected);
            for (row, got_row) in got.chunks(out_width as usize).enumerate() {
                let norm: f32 = got_row.iter().map(|v| v * v).sum::<f32>().sqrt();
                assert!((norm - 1.0).abs() < 1e-5, "{label}: row {row} has norm {norm}");
            }
            println!("{label}: largest difference {worst:e}");
        }
    }
}

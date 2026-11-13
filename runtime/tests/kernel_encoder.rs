//! The encoder routines of step 22, `attention_packed`, `norm_residual`,
//! `embed_sum_norm` and `pool_normalise`, against the scalar f64 references
//! of `asima::gpu::reference`: sequences of length one, mixed lengths in one
//! batch, the longest length each model of `bench/models.toml` allows (256,
//! 512, 8 192, 32 768), both attention forms with and without rotary
//! positions (step 38), every pooling and every norm; and `gated_activation`
//! of step 38 over every activation. Needs a GPU of the Apple7 family or
//! later and no model.
//!
//! With the environment variable `ASIMA_REPORT_ALL` set, a deviating element
//! is printed as a `DIFF` line instead of ending the test, so that a run
//! shows every deviating row and head at once (that is how the barrier race
//! named in the header of `attention.metal` was mapped).
//!
//! Tolerances, |Δ| ≤ 1e-4 + 1e-4 · |reference| throughout, as in
//! `kernel_linear.rs`, with this reasoning per routine:
//!
//! - Attention. The inputs are uniform in [-1, 1], the scores `q · k / √d`
//!   have a spread of about 1/3 (and about 1.3 in the case that scales q by
//!   4), so the softmax weights are moderate and the output is a weighted
//!   mean of values of magnitude below 1. The GPU accumulates the scores and
//!   the products in f32 over 8-wide fragments and the softmax sums in f32,
//!   the reference does everything in f64: the f32 rounding of a sum of L
//!   terms of magnitude 1/L is of order √L · 2^-24, that is 1e-5 for
//!   L = 32 768, and the shading language's `exp` adds a few ulps per
//!   weight. 1e-4 is ten times that bound. The two forms differ from each
//!   other in the order of the exponentials alone (the streaming form
//!   rescales by `exp(m_old − m_new)`, the tiled form subtracts the final
//!   maximum once) and are held to the same tolerance against the reference.
//! - Norms. Mean and variance over at most 1 024 values in f32 carry an
//!   error of order √1024 · 2^-24 ≈ 2e-6 relative; the normalised value is
//!   of magnitude a few units. The reference forms the sum x + residual in
//!   f32 as the kernel does, so `sum` is compared exactly.
//! - Embedding. The three table rows are widened exactly on both sides (the
//!   same bits), the sum of three values is formed in f32 on both sides,
//!   and the `LayerNorm` is the norm above.
//! - Pooling. A mean over up to 32 768 rows in f32: the accumulated error of
//!   the sum is of order √L · 2^-24 · √L ≈ 2e-3 on a sum of magnitude √L,
//!   so 1e-5 relative on the mean; the unit scaling is one sqrt and one
//!   division.

use std::fmt::Write as _;

use asima::gpu::reference::{self, EmbedTables, f32_to_bf16, f32_to_f16};
use asima::gpu::routines::attention::{Attention, AttentionOperands, AttentionOptions, AttentionShape, Form};
use asima::gpu::routines::embed::{Embed, EmbedOperands, EmbedOptions, EmbedShape};
use asima::gpu::routines::gate::{Gate, GateShape};
use asima::gpu::routines::linear::{Activation, WeightDtype};
use asima::gpu::routines::norm::{Norm, NormKind, NormOperands, NormOptions, NormShape};
use asima::gpu::routines::pool::{Pool, PoolOptions, PoolShape, Pooling};
use asima::gpu::routines::{Extent, Operand};
use asima::gpu::{
    ATTENTION_SOURCE, Buffer, Device, EMBED_SOURCE, GATE_SOURCE, Library, NORM_SOURCE, POOL_SOURCE, ROUTINE_SOURCES,
};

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

    fn uniforms(&mut self, count: usize, scale: f32) -> Vec<f32> {
        (0..count).map(|_| self.uniform(scale)).collect()
    }

    fn below(&mut self, bound: u32) -> u32 {
        (self.next_u64() % u64::from(bound)) as u32
    }
}

fn device() -> Device {
    Device::open().expect("a Metal device of the Apple7 family or later")
}

fn compile(device: &Device, source: &str) -> Library {
    device.compile(source).expect("the kernels compile")
}

fn buffer_with(device: &Device, bytes: &[u8]) -> Buffer {
    let mut buffer = device.new_buffer(bytes.len().max(4)).expect("a buffer");
    // SAFETY: no pass uses the fresh buffer.
    unsafe { buffer.bytes_mut()[..bytes.len()].copy_from_slice(bytes) };
    buffer
}

fn float_buffer(device: &Device, values: &[f32]) -> Buffer {
    buffer_with(device, &floats_as_bytes(values))
}

fn floats_as_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_ne_bytes()).collect()
}

fn words_as_bytes(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_ne_bytes()).collect()
}

fn extents_as_bytes(extents: &[Extent]) -> Vec<u8> {
    extents.iter().flat_map(|extent| [extent.start.to_ne_bytes(), extent.length.to_ne_bytes()].concat()).collect()
}

/// The floats of a buffer after its pass completed.
fn read_floats(buffer: &Buffer) -> Vec<f32> {
    // SAFETY: the caller waited for the pass that wrote the buffer.
    unsafe { buffer.bytes() }
        .chunks_exact(4)
        .map(|chunk| f32::from_ne_bytes(chunk.try_into().expect("four bytes")))
        .collect()
}

/// Asserts `got` against `want` within the tolerance and returns the largest
/// difference; `label` names the case and `index` the element.
fn compare(label: &str, got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "{label}: lengths differ");
    let mut worst = 0.0f32;
    let report_all = std::env::var_os("ASIMA_REPORT_ALL").is_some();
    for (index, (got, want)) in got.iter().zip(want).enumerate() {
        let difference = (got - want).abs();
        if report_all && difference > ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * want.abs() {
            println!("DIFF {label}: element {index} is {got}, the reference says {want}");
            continue;
        }
        assert!(
            difference <= ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * want.abs(),
            "{label}: element {index} is {got}, the reference says {want}"
        );
        worst = worst.max(difference);
    }
    worst
}

fn total_tokens(lengths: &[u32]) -> u32 {
    lengths.iter().sum()
}

fn max_length(lengths: &[u32]) -> u32 {
    *lengths.iter().max().expect("a length")
}

// --- Attention -----------------------------------------------------------------

/// One attention case: the batch, the head layout, which rows the reference
/// checks and how large the queries are.
struct AttentionCase<'a> {
    lengths: &'a [u32],
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    /// Rows the reference checks; `None` for every row.
    rows: Option<Vec<usize>>,
    /// The scale of the random queries; 1 for a mild softmax, 4 for a peaky one.
    q_scale: f32,
    /// Whether q, k and v lie as column ranges of one wide buffer.
    strided: bool,
    /// The base of the rotary positions, when the queries and keys are rotated.
    rotary: Option<f32>,
}

impl AttentionCase<'_> {
    fn label(&self, form: Form) -> String {
        format!(
            "attention {form:?} lengths {:?} heads {} kv {} d {} q_scale {} strided {} rotary {:?}",
            self.lengths, self.heads, self.kv_heads, self.head_dim, self.q_scale, self.strided, self.rotary
        )
    }

    fn shape(&self) -> AttentionShape {
        let tokens = total_tokens(self.lengths);
        let q_width = self.heads * self.head_dim;
        let kv_width = self.kv_heads * self.head_dim;
        let mut shape = AttentionShape::packed(
            tokens,
            self.lengths.len() as u32,
            max_length(self.lengths),
            self.heads,
            self.head_dim,
        );
        shape.kv_heads = self.kv_heads;
        if self.strided {
            let wide = q_width + 2 * kv_width + 3;
            shape.ldq = wide;
            shape.ldk = wide;
            shape.ldv = wide;
            shape.ldo = q_width + 5;
        } else {
            shape.ldk = kv_width;
            shape.ldv = kv_width;
        }
        shape
    }
}

/// Rotates the queries and the keys of a case in f64, each over its own
/// heads and stride, as the kernel rotates them in f32.
fn rotate_reference(shape: &AttentionShape, extents: &[Extent], base: f32, q: &mut [f32], k: &mut [f32]) {
    let (heads, kv_heads, dim) = (shape.heads as usize, shape.kv_heads as usize, shape.head_dim as usize);
    reference::rotary(extents, heads, dim, shape.ldq as usize, f64::from(base), q);
    reference::rotary(extents, kv_heads, dim, shape.ldk as usize, f64::from(base), k);
}

/// Runs one case in one form and returns the largest difference against the
/// reference and the GPU seconds of the pass.
fn check_attention(device: &Device, library: &Library, case: &AttentionCase<'_>, form: Form) -> (f32, f64) {
    let shape = case.shape();
    let extents = Extent::packed(case.lengths);
    Extent::check_table(&extents, shape.tokens, shape.max_length).expect("a sound table");
    let tokens = shape.tokens as usize;
    let q_width = (shape.heads * shape.head_dim) as usize;
    let kv_width = (shape.kv_heads * shape.head_dim) as usize;
    let mut random =
        Random(0x5eed_0000 ^ u64::from(shape.tokens) << 32 ^ u64::from(shape.heads) << 8 ^ u64::from(shape.head_dim));

    // In the strided case the three operands are column ranges of one wide
    // row: q at column 0, k after it, v after that, with three spare columns.
    let (q, k, v, q_offset, k_offset, v_offset, qkv_buffer);
    if case.strided {
        let wide = shape.ldq as usize;
        let mut rows = random.uniforms(tokens * wide, 1.0);
        for row in 0..tokens {
            for col in 0..q_width {
                rows[row * wide + col] *= case.q_scale;
            }
        }
        q = rows.clone();
        k = rows.clone();
        v = rows.clone();
        q_offset = 0;
        k_offset = q_width * 4;
        v_offset = (q_width + kv_width) * 4;
        qkv_buffer = float_buffer(device, &rows);
    } else {
        q = random.uniforms(tokens * q_width, case.q_scale);
        k = random.uniforms(tokens * kv_width, 1.0);
        v = random.uniforms(tokens * kv_width, 1.0);
        q_offset = 0;
        k_offset = 0;
        v_offset = 0;
        qkv_buffer = device.new_buffer(4).expect("a buffer");
    }
    let (q_buffer, k_buffer, v_buffer);
    let (qb, kb, vb) = if case.strided {
        (&qkv_buffer, &qkv_buffer, &qkv_buffer)
    } else {
        q_buffer = float_buffer(device, &q);
        k_buffer = float_buffer(device, &k);
        v_buffer = float_buffer(device, &v);
        (&q_buffer, &k_buffer, &v_buffer)
    };
    let sentinel = -12345.0f32;
    let o_init = vec![sentinel; tokens * shape.ldo as usize];
    let o_buffer = float_buffer(device, &o_init);
    let extents_buffer = buffer_with(device, &extents_as_bytes(&extents));

    let attention =
        Attention::new(library, shape.head_dim, AttentionOptions { form, rotary: case.rotary, causal: false })
            .expect("an attention pipeline");
    let scratch = (attention.scratch_bytes(&shape) > 0)
        .then(|| device.new_buffer(attention.scratch_bytes(&shape)).expect("a scratch"));
    let mut pass = device.begin_pass().expect("a pass");
    attention
        .encode(
            &mut pass,
            &shape,
            &AttentionOperands {
                q: Operand { buffer: qb, offset: q_offset },
                k: Operand { buffer: kb, offset: k_offset },
                v: Operand { buffer: vb, offset: v_offset },
                o: Operand::whole(&o_buffer),
                extents: Operand::whole(&extents_buffer),
                scratch: scratch.as_ref().map(Operand::whole),
            },
        )
        .expect("the attention encodes");
    let seconds = pass.commit().expect("commit").wait().expect("the attention completes");

    let o = read_floats(&o_buffer);
    let mut expected = o_init.clone();
    // The reference reads q, k and v at their column offsets inside the row,
    // the queries and keys rotated in f64 first where the case rotates.
    let (mut q, mut k) = (q, k);
    if let Some(base) = case.rotary {
        rotate_reference(&shape, &extents, base, &mut q[q_offset / 4..], &mut k[k_offset / 4..]);
    }
    reference::attention(
        &shape,
        &extents,
        &q[q_offset / 4..],
        &k[k_offset / 4..],
        &v[v_offset / 4..],
        case.rows.as_deref(),
        &mut expected,
    );
    let label = case.label(form);
    let mut worst = 0.0f32;
    for (row_index, (got_row, want_row)) in
        o.chunks(shape.ldo as usize).zip(expected.chunks(shape.ldo as usize)).enumerate()
    {
        let checked = case.rows.as_ref().is_none_or(|rows| rows.contains(&row_index));
        if checked {
            worst = worst.max(compare(&format!("{label}, row {row_index}"), &got_row[..q_width], &want_row[..q_width]));
        }
        for (col, value) in got_row.iter().enumerate().skip(q_width) {
            assert_eq!(
                value.to_bits(),
                sentinel.to_bits(),
                "{label}: column {col} beyond the heads of row {row_index} was written"
            );
        }
    }
    (worst, seconds)
}

#[test]
fn every_source_compiles_on_this_gpu() {
    let device = device();
    println!("device: {}, Apple{} family", device.name(), device.gpu_family());
    for source in ROUTINE_SOURCES {
        let started = std::time::Instant::now();
        compile(&device, source);
        println!("a source of {} bytes compiled in {:.2} s", source.len(), started.elapsed().as_secs_f64());
    }
}

#[test]
fn attention_in_both_forms_over_short_and_mixed_batches() {
    let device = device();
    let library = compile(&device, ATTENTION_SOURCE);
    let cases = [
        AttentionCase {
            lengths: &[1],
            heads: 1,
            kv_heads: 1,
            head_dim: 32,
            rows: None,
            q_scale: 1.0,
            strided: false,
            rotary: None,
        },
        AttentionCase {
            lengths: &[1, 1, 1],
            heads: 12,
            kv_heads: 12,
            head_dim: 32,
            rows: None,
            q_scale: 1.0,
            strided: false,
            rotary: None,
        },
        AttentionCase {
            lengths: &[1, 5, 37, 64, 100, 33, 256],
            heads: 12,
            kv_heads: 12,
            head_dim: 32,
            rows: None,
            q_scale: 1.0,
            strided: false,
            rotary: None,
        },
        AttentionCase {
            lengths: &[31, 32, 33, 1, 65],
            heads: 12,
            kv_heads: 12,
            head_dim: 64,
            rows: None,
            q_scale: 1.0,
            strided: false,
            rotary: None,
        },
        AttentionCase {
            lengths: &[17, 1, 50],
            heads: 4,
            kv_heads: 2,
            head_dim: 128,
            rows: None,
            q_scale: 1.0,
            strided: false,
            rotary: None,
        },
        AttentionCase {
            lengths: &[40, 200],
            heads: 4,
            kv_heads: 4,
            head_dim: 64,
            rows: None,
            q_scale: 4.0,
            strided: false,
            rotary: None,
        },
        AttentionCase {
            lengths: &[9, 70, 3],
            heads: 3,
            kv_heads: 3,
            head_dim: 64,
            rows: None,
            q_scale: 1.0,
            strided: true,
            rotary: None,
        },
        AttentionCase {
            lengths: &[13, 90],
            heads: 6,
            kv_heads: 2,
            head_dim: 128,
            rows: None,
            q_scale: 2.0,
            strided: true,
            rotary: None,
        },
    ];
    for case in &cases {
        for form in Form::ALL {
            let (worst, _) = check_attention(&device, &library, case, form);
            println!("{}: largest difference {worst:e}", case.label(form));
        }
    }
}

/// Rotary positions (plan step 38): the GTE shape of snowflake-arctic-embed-m-v2.0
/// (12 heads of 64, base 160 000, the projections as column ranges of one
/// wide row) over a length of one, mixed lengths with partial query and
/// key blocks, the other two head dimensions with grouped keys, and one
/// sequence of 512 at sampled rows; both forms. The reference rotates in
/// f64 and the kernel in f32 (the angle `p · f_i` rounds to a float, as the
/// publisher's code rounds it), so the deviation grows with the position:
/// about 3e-5 relative at p = 512, inside the tolerance.
#[test]
fn attention_with_rotary_positions_in_both_forms() {
    let device = device();
    let library = compile(&device, ATTENTION_SOURCE);
    let gte = Some(160_000.0f32);
    let cases = [
        AttentionCase {
            lengths: &[1],
            heads: 12,
            kv_heads: 12,
            head_dim: 64,
            rows: None,
            q_scale: 1.0,
            strided: true,
            rotary: gte,
        },
        AttentionCase {
            lengths: &[1, 5, 37, 64, 100, 33, 256],
            heads: 12,
            kv_heads: 12,
            head_dim: 64,
            rows: None,
            q_scale: 1.0,
            strided: true,
            rotary: gte,
        },
        AttentionCase {
            lengths: &[31, 32, 33, 1, 65],
            heads: 12,
            kv_heads: 12,
            head_dim: 32,
            rows: None,
            q_scale: 2.0,
            strided: false,
            rotary: Some(10_000.0),
        },
        AttentionCase {
            lengths: &[17, 1, 50],
            heads: 4,
            kv_heads: 2,
            head_dim: 128,
            rows: None,
            q_scale: 1.0,
            strided: false,
            rotary: Some(1_000_000.0),
        },
        AttentionCase {
            lengths: &[512],
            heads: 12,
            kv_heads: 12,
            head_dim: 64,
            rows: Some(sampled_rows(512)),
            q_scale: 1.0,
            strided: true,
            rotary: gte,
        },
    ];
    for case in &cases {
        for form in Form::ALL {
            let (worst, _) = check_attention(&device, &library, case, form);
            println!("{}: largest difference {worst:e}", case.label(form));
        }
    }
    let error =
        Attention::new(&library, 64, AttentionOptions { form: Form::Streaming, rotary: Some(0.0), causal: false })
            .expect_err("a base of zero");
    assert!(error.to_string().contains("rotary base"), "{error}");
}

/// The rows the reference checks of a sequence of `length` tokens: the
/// first and last rows of the first and last query blocks and the blocks
/// around the middle, so that every edge of the block arithmetic is seen.
fn sampled_rows(length: usize) -> Vec<usize> {
    let block = AttentionShape::QUERY_BLOCK as usize;
    let middle = length / 2 / block * block;
    let mut rows: Vec<usize> = [
        0,
        1,
        block - 1,
        block,
        middle - 1,
        middle,
        middle + 17,
        length - block,
        length - block + 1,
        length - 2,
        length - 1,
    ]
    .into_iter()
    .filter(|&row| row < length)
    .collect();
    rows.sort_unstable();
    rows.dedup();
    rows
}

/// A model's longest sequence: length, heads, key heads, head dimension,
/// the forms to run and the model's name.
type LongCase = (u32, u32, u32, u32, &'static [Form], &'static str);

#[test]
fn attention_at_the_longest_length_of_each_model() {
    let device = device();
    let library = compile(&device, ATTENTION_SOURCE);
    // (length, heads, kv_heads, head_dim, forms, model): all-MiniLM-L6-v2
    // at its 256-token limit, bge-small-en-v1.5 and the XLM-RoBERTa base
    // models at 512, bge-m3 at 8 192, Qwen3-Embedding-0.6B at 32 768. The
    // tiled form's scratch is heads × L² × 4 bytes: 4 GiB at 8 192 tokens
    // with 16 heads and 64 GiB at 32 768, so it runs at 8 192 with two heads
    // (0.5 GiB) and not at 32 768.
    let cases: [LongCase; 6] = [
        (256, 12, 12, 32, &Form::ALL, "all-MiniLM-L6-v2"),
        (512, 12, 12, 32, &Form::ALL, "bge-small-en-v1.5"),
        (512, 12, 12, 64, &Form::ALL, "multilingual-e5-base"),
        (8192, 16, 16, 64, &[Form::Streaming], "bge-m3"),
        (8192, 2, 2, 64, &[Form::Tiled], "bge-m3, two heads"),
        (32768, 16, 8, 128, &[Form::Streaming], "Qwen3-Embedding-0.6B"),
    ];
    for (length, heads, kv_heads, head_dim, forms, model) in cases {
        let case = AttentionCase {
            lengths: &[length],
            heads,
            kv_heads,
            head_dim,
            rows: Some(sampled_rows(length as usize)),
            q_scale: 1.0,
            strided: false,
            rotary: None,
        };
        for &form in forms {
            let (worst, seconds) = check_attention(&device, &library, &case, form);
            println!("{model}, {}: largest difference {worst:e}, one pass {:.2} ms", case.label(form), seconds * 1e3);
        }
    }
}

#[test]
fn attention_refuses_a_wrong_scratch_a_short_operand_and_an_unknown_head_dimension() {
    let device = device();
    let library = compile(&device, ATTENTION_SOURCE);
    let shape = AttentionShape::packed(8, 1, 8, 2, 32);
    let rows = device.new_buffer(8 * 64 * 4).expect("a buffer");
    let extents = buffer_with(&device, &extents_as_bytes(&Extent::packed(&[8])));
    let operands = |scratch| AttentionOperands {
        q: Operand::whole(&rows),
        k: Operand::whole(&rows),
        v: Operand::whole(&rows),
        o: Operand::whole(&rows),
        extents: Operand::whole(&extents),
        scratch,
    };
    let streaming = Attention::new(&library, 32, AttentionOptions::default()).expect("a pipeline");
    let tiled = Attention::new(&library, 32, AttentionOptions { form: Form::Tiled, rotary: None, causal: false })
        .expect("a pipeline");
    let mut pass = device.begin_pass().expect("a pass");

    let error = tiled.encode(&mut pass, &shape, &operands(None)).expect_err("no scratch");
    assert!(error.to_string().contains("scratch"), "{error}");
    let error =
        streaming.encode(&mut pass, &shape, &operands(Some(Operand::whole(&rows)))).expect_err("a scratch too many");
    assert!(error.to_string().contains("scratch"), "{error}");
    let small = device.new_buffer(16).expect("a buffer");
    let error = tiled.encode(&mut pass, &shape, &operands(Some(Operand::whole(&small)))).expect_err("a short scratch");
    assert!(error.to_string().contains("operand scratch"), "{error}");
    let error =
        streaming.encode(&mut pass, &AttentionShape::packed(9, 1, 9, 2, 32), &operands(None)).expect_err("q is short");
    assert!(error.to_string().contains("operand q"), "{error}");
    let error = streaming
        .encode(&mut pass, &AttentionShape::packed(8, 1, 8, 1, 64), &operands(None))
        .expect_err("wrong head dim");
    assert!(error.to_string().contains("head dimension"), "{error}");
    let error = Attention::new(&library, 48, AttentionOptions::default()).expect_err("not instantiated");
    assert!(error.to_string().contains("attention_packed_d48"), "{error}");
}

// --- Norms ---------------------------------------------------------------------

/// Runs one norm configuration on one shape, with `y` aliasing `x` when
/// `in_place`, through the wide instantiation when `wide`, and returns the
/// largest difference.
fn check_norm(
    device: &Device,
    library: &Library,
    options: NormOptions,
    shape: &NormShape,
    in_place: bool,
    wide: bool,
) -> f32 {
    let (rows, width) = (shape.rows as usize, shape.width as usize);
    let mut random = Random(0x0b5e_55ed ^ u64::from(shape.rows) << 20 ^ u64::from(shape.width));
    let x = random.uniforms(rows * shape.ldx as usize, 1.0);
    let residual = options.residual.then(|| random.uniforms(rows * shape.ldr as usize, 1.0));
    let gamma = random.uniforms(width, 2.0);
    let beta = (options.kind == NormKind::LayerNorm).then(|| random.uniforms(width, 1.0));
    let sentinel = -12345.0f32;
    let y_init = vec![sentinel; rows * shape.ldy as usize];
    let sum_init = vec![sentinel; rows * shape.lds as usize];

    let x_buffer = float_buffer(device, &x);
    let residual_buffer = residual.as_ref().map(|values| float_buffer(device, values));
    let gamma_buffer = float_buffer(device, &gamma);
    let beta_buffer = beta.as_ref().map(|values| float_buffer(device, values));
    let y_buffer = float_buffer(device, &y_init);
    let sum_buffer = options.write_sum.then(|| float_buffer(device, &sum_init));
    let shape = if in_place { NormShape { ldy: shape.ldx, ..*shape } } else { *shape };

    let norm = if wide { Norm::wide(library, options) } else { Norm::new(library, options) }.expect("a norm pipeline");
    assert_eq!(norm.max_width(), if wide { Norm::WIDE_WIDTH } else { Norm::MAX_WIDTH });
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
    let mut expected_sum = sum_init.clone();
    reference::norm_residual(
        options.kind,
        &shape,
        &x,
        residual.as_deref(),
        &gamma,
        beta.as_deref(),
        &mut expected,
        options.write_sum.then_some(expected_sum.as_mut_slice()),
    );
    let label = format!("{options:?} {shape:?} in_place {in_place} wide {wide}");
    let got = read_floats(if in_place { &x_buffer } else { &y_buffer });
    let worst = compare(&label, &got, &expected);
    if let Some(sum_buffer) = &sum_buffer {
        let got_sum = read_floats(sum_buffer);
        for (index, (got, want)) in got_sum.iter().zip(&expected_sum).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{label}: sum element {index} is {got}, the reference says {want}"
            );
        }
    }
    worst
}

#[test]
fn every_norm_kind_with_and_without_residual_and_sum_on_the_encoder_widths() {
    let device = device();
    let library = compile(&device, NORM_SOURCE);
    for kind in NormKind::ALL {
        for residual in [false, true] {
            for write_sum in [false, true] {
                let options = NormOptions { kind, residual, write_sum };
                for (rows, width, eps) in [
                    (1, 1, 1e-12),
                    (3, 5, 1e-5),
                    (7, 100, 1e-5),
                    (300, 384, 1e-12),
                    (65, 768, 1e-5),
                    (33, 1000, 1e-6),
                    (9, 1024, 1e-5),
                ] {
                    let shape = NormShape::packed(rows, width, eps);
                    let worst = check_norm(&device, &library, options, &shape, false, false);
                    println!("{options:?} rows {rows} width {width}: largest difference {worst:e}");
                }
            }
        }
    }
}

#[test]
fn the_wide_norm_takes_the_decoder_widths() {
    let device = device();
    let library = compile(&device, NORM_SOURCE);
    for kind in NormKind::ALL {
        for (residual, write_sum) in [(false, false), (true, true)] {
            let options = NormOptions { kind, residual, write_sum };
            for (rows, width, eps) in [(1, 1, 1e-6), (5, 1000, 1e-6), (3, 4096, 1e-6), (2, 5120, 1e-5), (1, 8192, 1e-5)]
            {
                let shape = NormShape::packed(rows, width, eps);
                let worst = check_norm(&device, &library, options, &shape, false, true);
                println!("wide {options:?} rows {rows} width {width}: largest difference {worst:e}");
            }
        }
    }
    let error = Norm::wide(&library, NormOptions { kind: NormKind::RmsNorm, residual: false, write_sum: false })
        .expect("a pipeline")
        .encode(
            &mut device.begin_pass().expect("a pass"),
            &NormShape::packed(1, 8193, 1e-5),
            &NormOperands {
                x: Operand::whole(&device.new_buffer(8193 * 4).expect("a buffer")),
                residual: None,
                gamma: Operand::whole(&device.new_buffer(8193 * 4).expect("a buffer")),
                beta: None,
                y: Operand::whole(&device.new_buffer(8193 * 4).expect("a buffer")),
                sum: None,
            },
        )
        .expect_err("too wide for the wide instantiation");
    assert!(error.to_string().contains("8192"), "{error}");
}

#[test]
fn norms_honour_strides_and_run_in_place() {
    let device = device();
    let library = compile(&device, NORM_SOURCE);
    let options = NormOptions { kind: NormKind::LayerNorm, residual: true, write_sum: true };
    let shape = NormShape { rows: 20, groups: 1, width: 384, ldx: 390, ldr: 400, ldy: 385, lds: 386, eps: 1e-12 };
    let worst = check_norm(&device, &library, options, &shape, false, false);
    println!("strided LayerNorm: largest difference {worst:e}");
    let shape = NormShape { rows: 50, groups: 1, width: 768, ldx: 800, ldr: 768, ldy: 768, lds: 768, eps: 1e-5 };
    let worst = check_norm(&device, &library, options, &shape, true, false);
    println!("in-place LayerNorm: largest difference {worst:e}");
    let options = NormOptions { kind: NormKind::RmsNorm, residual: false, write_sum: false };
    let worst = check_norm(&device, &library, options, &NormShape::packed(4, 1024, 1e-6), true, false);
    println!("in-place RMS norm: largest difference {worst:e}");
}

#[test]
fn norm_refuses_a_missing_beta_a_wide_row_and_a_residual_too_many() {
    let device = device();
    let library = compile(&device, NORM_SOURCE);
    let rows = device.new_buffer(4 * 1024 * 4).expect("a buffer");
    let operands = |residual, beta| NormOperands {
        x: Operand::whole(&rows),
        residual,
        gamma: Operand::whole(&rows),
        beta,
        y: Operand::whole(&rows),
        sum: None,
    };
    let layer = Norm::new(&library, NormOptions { kind: NormKind::LayerNorm, residual: false, write_sum: false })
        .expect("a pipeline");
    let mut pass = device.begin_pass().expect("a pass");
    let error = layer.encode(&mut pass, &NormShape::packed(4, 8, 1e-5), &operands(None, None)).expect_err("no beta");
    assert!(error.to_string().contains("beta"), "{error}");
    let error = layer
        .encode(
            &mut pass,
            &NormShape::packed(4, 8, 1e-5),
            &operands(Some(Operand::whole(&rows)), Some(Operand::whole(&rows))),
        )
        .expect_err("a residual too many");
    assert!(error.to_string().contains("residual"), "{error}");
    let error = layer
        .encode(&mut pass, &NormShape::packed(4, 1025, 1e-5), &operands(None, Some(Operand::whole(&rows))))
        .expect_err("too wide");
    assert!(error.to_string().contains("1025"), "{error}");
}

// --- Embedding -----------------------------------------------------------------

/// A table of `rows` × `width` in `dtype`: the bytes the GPU reads and the
/// f32 values the reference reads, the same bits.
fn table(random: &mut Random, dtype: WeightDtype, rows: usize, width: usize, scale: f32) -> (Vec<u8>, Vec<f32>) {
    let count = rows * width;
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

struct EmbedCase<'a> {
    lengths: &'a [u32],
    width: u32,
    vocab: u32,
    positions: u32,
    position_offset: u32,
    /// Token ids the random draw would never make: index and id, to see the NaN row.
    bad_ids: &'a [(usize, u32)],
}

/// Runs one embedding configuration on one case and returns the largest
/// difference over the rows the reference computes (a NaN row is compared
/// as NaN against NaN).
fn check_embed(device: &Device, library: &Library, options: EmbedOptions, case: &EmbedCase<'_>) -> f32 {
    let extents = Extent::packed(case.lengths);
    let tokens = total_tokens(case.lengths);
    let width = case.width as usize;
    let types = if options.type_table { 2 } else { 0 };
    let shape = EmbedShape {
        tokens,
        sequences: case.lengths.len() as u32,
        max_length: max_length(case.lengths),
        width: case.width,
        vocab: case.vocab,
        positions: case.positions,
        types,
        position_offset: case.position_offset,
        ldy: case.width + 3,
        eps: 1e-12,
    };
    let mut random = Random(0xe4be_d000 ^ u64::from(tokens) << 24 ^ u64::from(case.width));
    let mut ids: Vec<u32> = (0..tokens).map(|_| random.below(case.vocab)).collect();
    for &(index, id) in case.bad_ids {
        ids[index] = id;
    }
    let type_ids: Option<Vec<u32>> = options.type_ids.then(|| (0..tokens).map(|_| random.below(types)).collect());
    let (word_bytes, word) = table(&mut random, options.dtype, case.vocab as usize, width, 1.0);
    let position_table =
        options.position_table.then(|| table(&mut random, options.dtype, case.positions as usize, width, 0.5));
    let type_table = options.type_table.then(|| table(&mut random, options.dtype, types as usize, width, 0.5));
    let gamma = random.uniforms(width, 2.0);
    let beta = random.uniforms(width, 1.0);
    let sentinel = -12345.0f32;
    let y_init = vec![sentinel; tokens as usize * shape.ldy as usize];

    let ids_buffer = buffer_with(device, &words_as_bytes(&ids));
    let extents_buffer = buffer_with(device, &extents_as_bytes(&extents));
    let word_buffer = buffer_with(device, &word_bytes);
    let position_buffer = position_table.as_ref().map(|(bytes, _)| buffer_with(device, bytes));
    let type_buffer = type_table.as_ref().map(|(bytes, _)| buffer_with(device, bytes));
    let type_ids_buffer = type_ids.as_ref().map(|ids| buffer_with(device, &words_as_bytes(ids)));
    let gamma_buffer = float_buffer(device, &gamma);
    let beta_buffer = float_buffer(device, &beta);
    let y_buffer = float_buffer(device, &y_init);

    let embed = Embed::new(library, options).expect("an embedding pipeline");
    let mut pass = device.begin_pass().expect("a pass");
    embed
        .encode(
            &mut pass,
            &shape,
            &EmbedOperands {
                ids: Operand::whole(&ids_buffer),
                extents: Operand::whole(&extents_buffer),
                word: Operand::whole(&word_buffer),
                position: position_buffer.as_ref().map(Operand::whole),
                types: type_buffer.as_ref().map(Operand::whole),
                type_ids: type_ids_buffer.as_ref().map(Operand::whole),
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
            position: position_table.as_ref().map(|(_, values)| values.as_slice()),
            types: type_table.as_ref().map(|(_, values)| values.as_slice()),
            type_ids: type_ids.as_deref(),
            gamma: Some(&gamma),
            beta: Some(&beta),
        },
        &mut expected,
    );
    let got = read_floats(&y_buffer);
    let label = format!("{options:?} lengths {:?} width {} offset {}", case.lengths, case.width, case.position_offset);
    let mut worst = 0.0f32;
    for (row, (got_row, want_row)) in
        got.chunks(shape.ldy as usize).zip(expected.chunks(shape.ldy as usize)).enumerate()
    {
        if want_row[0].is_nan() {
            assert!(got_row[..width].iter().all(|value| value.is_nan()), "{label}: row {row} should be NaN");
        } else {
            worst = worst.max(compare(&format!("{label}, row {row}"), &got_row[..width], &want_row[..width]));
        }
        assert!(
            got_row[width..].iter().all(|value| value.to_bits() == sentinel.to_bits()),
            "{label}: row {row} wrote beyond the width"
        );
    }
    worst
}

#[test]
fn embeddings_of_every_table_type_with_and_without_types_over_mixed_batches() {
    let device = device();
    let library = compile(&device, EMBED_SOURCE);
    let cases = [
        EmbedCase { lengths: &[1], width: 384, vocab: 50, positions: 512, position_offset: 0, bad_ids: &[] },
        EmbedCase {
            lengths: &[1, 7, 64, 3, 128, 1],
            width: 384,
            vocab: 1000,
            positions: 512,
            position_offset: 0,
            bad_ids: &[],
        },
        EmbedCase { lengths: &[5, 512, 1], width: 768, vocab: 300, positions: 514, position_offset: 2, bad_ids: &[] },
        EmbedCase { lengths: &[100, 33], width: 1000, vocab: 70, positions: 200, position_offset: 2, bad_ids: &[] },
        EmbedCase {
            lengths: &[9, 4],
            width: 1024,
            vocab: 40,
            positions: 20,
            position_offset: 2,
            bad_ids: &[(2, 40), (11, 1_000_000)],
        },
    ];
    for dtype in [WeightDtype::F32, WeightDtype::F16, WeightDtype::Bf16] {
        // The fourth row is the GTE embedding (step 38): no position table,
        // the type table's row 0 for every token.
        for (position_table, type_table, type_ids) in
            [(true, false, false), (true, true, false), (true, true, true), (false, true, false)]
        {
            let options = EmbedOptions { dtype, position_table, type_table, type_ids, norm: true };
            for case in &cases {
                let worst = check_embed(&device, &library, options, case);
                println!("{options:?} lengths {:?} width {}: largest difference {worst:e}", case.lengths, case.width);
            }
        }
    }
}

#[test]
fn embeddings_at_the_longest_lengths_and_a_position_beyond_the_table() {
    let device = device();
    let library = compile(&device, EMBED_SOURCE);
    let options =
        EmbedOptions { dtype: WeightDtype::F32, position_table: true, type_table: true, type_ids: false, norm: true };
    // bge-m3: 8 194 positions, offset 2, so 8 192 tokens fill the table.
    let worst = check_embed(
        &device,
        &library,
        options,
        &EmbedCase { lengths: &[8192, 1], width: 1024, vocab: 500, positions: 8194, position_offset: 2, bad_ids: &[] },
    );
    println!("8192 tokens at offset 2: largest difference {worst:e}");
    // One token more than the positions allow: the row is NaN.
    let worst = check_embed(
        &device,
        &library,
        options,
        &EmbedCase { lengths: &[8193], width: 384, vocab: 500, positions: 8194, position_offset: 2, bad_ids: &[] },
    );
    println!("8193 tokens at offset 2: largest difference {worst:e}");
    // Qwen3's limit, over a small table of positions (its positions are
    // rotary and enter in step 29; here the lookup alone is exercised).
    let worst = check_embed(
        &device,
        &library,
        EmbedOptions { dtype: WeightDtype::Bf16, position_table: true, type_table: false, type_ids: false, norm: true },
        &EmbedCase { lengths: &[32768], width: 1024, vocab: 500, positions: 32768, position_offset: 0, bad_ids: &[] },
    );
    println!("32768 tokens: largest difference {worst:e}");
}

#[test]
fn embed_refuses_type_ids_without_a_table_and_a_short_table() {
    let device = device();
    let library = compile(&device, EMBED_SOURCE);
    let error = Embed::new(
        &library,
        EmbedOptions { dtype: WeightDtype::F32, position_table: true, type_table: false, type_ids: true, norm: true },
    )
    .expect_err("ids without a table");
    assert!(error.to_string().contains("type"), "{error}");
    let embed = Embed::new(
        &library,
        EmbedOptions { dtype: WeightDtype::F32, position_table: true, type_table: false, type_ids: false, norm: true },
    )
    .expect("a pipeline");
    let shape = EmbedShape {
        tokens: 4,
        sequences: 1,
        max_length: 4,
        width: 8,
        vocab: 10,
        positions: 10,
        types: 0,
        position_offset: 0,
        ldy: 8,
        eps: 1e-12,
    };
    let big = device.new_buffer(10 * 8 * 4).expect("a buffer");
    let small = device.new_buffer(16).expect("a buffer");
    let mut pass = device.begin_pass().expect("a pass");
    let error = embed
        .encode(
            &mut pass,
            &shape,
            &EmbedOperands {
                ids: Operand::whole(&small),
                extents: Operand::whole(&small),
                word: Operand::whole(&small),
                position: Some(Operand::whole(&big)),
                types: None,
                type_ids: None,
                gamma: Some(Operand::whole(&big)),
                beta: Some(Operand::whole(&big)),
                y: Operand::whole(&big),
            },
        )
        .expect_err("the word table is short");
    assert!(error.to_string().contains("operand word"), "{error}");
}

// --- The gate ------------------------------------------------------------------

/// `gated_activation` (plan step 38) over every activation: rows of 2n
/// with strides on both sides and a sentinel beyond the shape, and the
/// in-place form the GTE path dispatches, where y is x at the stride 2n.
#[test]
fn the_gate_over_every_activation_with_strides_and_in_place() {
    let device = device();
    let library = compile(&device, GATE_SOURCE);
    let mut random = Random(0x6a7e);
    for activation in Activation::ALL {
        let gate = Gate::new(&library, activation).expect("a gate pipeline");
        assert_eq!(gate.activation(), activation);
        let (rows, n) = (37u32, 100u32);
        let shape = GateShape { rows, n, ldx: 2 * n + 3, ldy: n + 2 };
        let x = random.uniforms(rows as usize * shape.ldx as usize, 3.0);
        let sentinel = -12345.0f32;
        let y_init = vec![sentinel; rows as usize * shape.ldy as usize];
        let x_buffer = float_buffer(&device, &x);
        let y_buffer = float_buffer(&device, &y_init);
        let mut pass = device.begin_pass().expect("a pass");
        gate.encode(&mut pass, &shape, Operand::whole(&x_buffer), Operand::whole(&y_buffer)).expect("the gate encodes");
        pass.commit().expect("commit").wait().expect("the gate completes");
        let mut expected = y_init.clone();
        reference::gated_activation(
            activation,
            rows as usize,
            n as usize,
            shape.ldx as usize,
            shape.ldy as usize,
            &x,
            &mut expected,
        );
        let got = read_floats(&y_buffer);
        let label = format!("gate {activation:?}");
        let mut worst = 0.0f32;
        for (row, (got_row, want_row)) in
            got.chunks(shape.ldy as usize).zip(expected.chunks(shape.ldy as usize)).enumerate()
        {
            worst = worst.max(compare(&format!("{label}, row {row}"), &got_row[..n as usize], &want_row[..n as usize]));
            assert!(
                got_row[n as usize..].iter().all(|value| value.to_bits() == sentinel.to_bits()),
                "{label}: row {row} wrote beyond n"
            );
        }
        println!("{label}: largest difference {worst:e}");

        // In place: the first n columns of every row of 2n become the gate.
        let in_place = GateShape::in_place(rows, n);
        let x = random.uniforms(rows as usize * 2 * n as usize, 3.0);
        let buffer = float_buffer(&device, &x);
        let mut pass = device.begin_pass().expect("a pass");
        gate.encode(&mut pass, &in_place, Operand::whole(&buffer), Operand::whole(&buffer)).expect("the gate encodes");
        pass.commit().expect("commit").wait().expect("the gate completes");
        let mut expected = x.clone();
        let source = x.clone();
        reference::gated_activation(
            activation,
            rows as usize,
            n as usize,
            2 * n as usize,
            2 * n as usize,
            &source,
            &mut expected,
        );
        let got = read_floats(&buffer);
        let worst = compare(&format!("{label} in place"), &got, &expected);
        assert!(
            got.chunks(2 * n as usize)
                .zip(x.chunks(2 * n as usize))
                .all(|(got, x)| got[n as usize..] == x[n as usize..]),
            "{label}: the gate half is untouched"
        );
        println!("{label} in place: largest difference {worst:e}");
    }
    let gate = Gate::new(&library, Activation::Gelu).expect("a gate pipeline");
    let small = device.new_buffer(16).expect("a buffer");
    let mut pass = device.begin_pass().expect("a pass");
    let error = gate
        .encode(&mut pass, &GateShape { rows: 2, n: 4, ldx: 7, ldy: 4 }, Operand::whole(&small), Operand::whole(&small))
        .expect_err("a narrow x stride");
    assert!(error.to_string().contains("ldx"), "{error}");
    let error = gate
        .encode(&mut pass, &GateShape::in_place(4, 4), Operand::whole(&small), Operand::whole(&small))
        .expect_err("a short operand");
    assert!(error.to_string().contains("operand x"), "{error}");
}

// --- Pooling -------------------------------------------------------------------

/// Runs one pooling configuration on one batch and returns the largest
/// difference.
fn check_pool(
    device: &Device,
    library: &Library,
    options: PoolOptions,
    lengths: &[u32],
    width: u32,
    out_width: u32,
) -> f32 {
    let extents = Extent::packed(lengths);
    let tokens = total_tokens(lengths);
    let shape =
        PoolShape { tokens, sequences: lengths.len() as u32, width, out_width, ldx: width + 1, ldy: out_width + 2 };
    let mut random = Random(0x9001 ^ u64::from(tokens) << 16 ^ u64::from(width));
    let x = random.uniforms(tokens as usize * shape.ldx as usize, 1.0);
    let sentinel = -12345.0f32;
    let y_init = vec![sentinel; lengths.len() * shape.ldy as usize];
    let x_buffer = float_buffer(device, &x);
    let extents_buffer = buffer_with(device, &extents_as_bytes(&extents));
    let y_buffer = float_buffer(device, &y_init);

    let pool = Pool::new(library, options).expect("a pooling pipeline");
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
    reference::pool_normalise(options.pooling, options.normalise, &shape, &extents, &x, &mut expected);
    let got = read_floats(&y_buffer);
    let label = format!("{options:?} lengths {lengths:?} width {width} out {out_width}");
    let worst = compare(&label, &got, &expected);
    for (row, got_row) in got.chunks(shape.ldy as usize).enumerate() {
        assert!(
            got_row[out_width as usize..].iter().all(|value| value.to_bits() == sentinel.to_bits()),
            "{label}: row {row} wrote beyond out_width"
        );
    }
    if options.normalise {
        for (row, got_row) in got.chunks(shape.ldy as usize).enumerate() {
            let norm: f32 = got_row[..out_width as usize].iter().map(|value| value * value).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-5, "{label}: row {row} has norm {norm}");
        }
    }
    worst
}

#[test]
fn every_pooling_with_and_without_normalisation_over_mixed_batches_and_a_cut() {
    let device = device();
    let library = compile(&device, POOL_SOURCE);
    for pooling in Pooling::ALL {
        for normalise in [false, true] {
            let options = PoolOptions { pooling, normalise };
            for (lengths, width, out_width) in [
                (&[1u32][..], 384, 384),
                (&[1, 1, 1][..], 384, 384),
                (&[1, 5, 37, 64, 100, 33, 256][..], 384, 384),
                (&[3, 512, 1][..], 768, 768),
                (&[7, 300][..], 768, 256),
                (&[40, 2, 9][..], 1024, 1024),
                (&[4, 11][..], 1000, 1000),
            ] {
                let worst = check_pool(&device, &library, options, lengths, width, out_width);
                println!("{options:?} lengths {lengths:?} width {width} out {out_width}: largest difference {worst:e}");
            }
        }
    }
}

#[test]
fn pooling_at_the_longest_lengths() {
    let device = device();
    let library = compile(&device, POOL_SOURCE);
    for pooling in Pooling::ALL {
        let options = PoolOptions { pooling, normalise: true };
        let worst = check_pool(&device, &library, options, &[8192, 1], 1024, 1024);
        println!("{options:?} 8192 tokens: largest difference {worst:e}");
        let worst = check_pool(&device, &library, options, &[32768], 1024, 1024);
        println!("{options:?} 32768 tokens: largest difference {worst:e}");
    }
}

#[test]
fn pool_refuses_a_cut_beyond_the_width_and_a_short_output() {
    let device = device();
    let library = compile(&device, POOL_SOURCE);
    let pool = Pool::new(&library, PoolOptions { pooling: Pooling::Mean, normalise: true }).expect("a pipeline");
    let x = device.new_buffer(4 * 16 * 4).expect("a buffer");
    let extents = buffer_with(&device, &extents_as_bytes(&Extent::packed(&[4])));
    let y = device.new_buffer(8).expect("a buffer");
    let mut pass = device.begin_pass().expect("a pass");
    let shape = PoolShape { out_width: 17, ..PoolShape::packed(4, 1, 16) };
    let error = pool
        .encode(&mut pass, &shape, Operand::whole(&x), Operand::whole(&extents), Operand::whole(&y))
        .expect_err("cut too wide");
    assert!(error.to_string().contains("out_width"), "{error}");
    let error = pool
        .encode(
            &mut pass,
            &PoolShape::packed(4, 1, 16),
            Operand::whole(&x),
            Operand::whole(&extents),
            Operand::whole(&y),
        )
        .expect_err("y is short");
    assert!(error.to_string().contains("operand y"), "{error}");
}

// --- Measurement ---------------------------------------------------------------

/// Times both attention forms at 512 tokens (12 heads of 64) and 8 192
/// tokens (16 heads of 64, the tiled form with two heads because its
/// scratch at 16 heads is 4 GiB); the figures stand in the header of
/// `runtime/src/gpu/routines/attention.rs`. Step 23 measures properly.
#[test]
#[ignore = "a measurement, run on demand with --ignored --nocapture"]
fn measure_attention() {
    const WARM_UP_PASSES: u32 = 2;
    const TIMED_PASSES: u32 = 5;
    let device = device();
    let library = compile(&device, ATTENTION_SOURCE);
    println!("device: {}, Apple{} family", device.name(), device.gpu_family());
    let mut report = String::new();
    for (length, heads, form) in [
        (512u32, 12u32, Form::Streaming),
        (512, 12, Form::Tiled),
        (8192, 16, Form::Streaming),
        (8192, 2, Form::Streaming),
        (8192, 2, Form::Tiled),
    ] {
        let shape = AttentionShape::packed(length, 1, length, heads, 64);
        let mut random = Random(42);
        let width = (heads * 64) as usize;
        let q_buffer = float_buffer(&device, &random.uniforms(length as usize * width, 1.0));
        let k_buffer = float_buffer(&device, &random.uniforms(length as usize * width, 1.0));
        let v_buffer = float_buffer(&device, &random.uniforms(length as usize * width, 1.0));
        let o_buffer = device.new_buffer(length as usize * width * 4).expect("a buffer");
        let extents_buffer = buffer_with(&device, &extents_as_bytes(&Extent::packed(&[length])));
        let attention =
            Attention::new(&library, 64, AttentionOptions { form, rotary: None, causal: false }).expect("a pipeline");
        let scratch = (attention.scratch_bytes(&shape) > 0)
            .then(|| device.new_buffer(attention.scratch_bytes(&shape)).expect("a scratch"));
        let mut seconds = f64::INFINITY;
        for pass_index in 0..WARM_UP_PASSES + TIMED_PASSES {
            let mut pass = device.begin_pass().expect("a pass");
            attention
                .encode(
                    &mut pass,
                    &shape,
                    &AttentionOperands {
                        q: Operand::whole(&q_buffer),
                        k: Operand::whole(&k_buffer),
                        v: Operand::whole(&v_buffer),
                        o: Operand::whole(&o_buffer),
                        extents: Operand::whole(&extents_buffer),
                        scratch: scratch.as_ref().map(Operand::whole),
                    },
                )
                .expect("the attention encodes");
            let measured = pass.commit().expect("commit").wait().expect("the pass completes");
            if pass_index >= WARM_UP_PASSES {
                seconds = seconds.min(measured);
            }
        }
        let flops = 4.0 * f64::from(length) * f64::from(length) * 64.0 * f64::from(heads);
        writeln!(
            report,
            "{length} tokens, {heads} heads of 64, {form:?}: {:.3} ms, {:.0} GFLOP/s, scratch {} MiB",
            seconds * 1e3,
            flops / seconds / 1e9,
            attention.scratch_bytes(&shape) >> 20
        )
        .expect("a string grows");
    }
    print!("{report}");
}

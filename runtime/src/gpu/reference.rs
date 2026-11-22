//! CPU references for the GPU routines, written for the tests and not for
//! speed: a scalar form of each routine with the arithmetic in f64, and the
//! conversions between f32 and the 16-bit weight formats. The runtime's own
//! paths never call the routine references; the conversions are exact and
//! may be used anywhere.
//!
//! The nvfp4 reference is the exception to the f64 rule: the quantiser's
//! output is specified bit for bit, so its reference is the kernel's float32
//! arithmetic written in Rust, operation for operation (`nvfp4_quantize`).
//!
//! The attention reference takes an optional list of rows, because a full
//! reference at 8 192 tokens would cost minutes in scalar f64 while
//! every row of the kernel runs the same code: the test checks every row of
//! a short batch and a sample of the rows of a long one.

#![allow(clippy::too_many_arguments, reason = "a reference mirrors its routine's operands one to one")]

use super::routines::Extent;
use super::routines::attention::AttentionShape;
use super::routines::embed::EmbedShape;
use super::routines::linear::{Activation, LinearShape};
use super::routines::norm::{NormKind, NormShape};
use super::routines::nvfp4::{self, Nvfp4Amaxes, Nvfp4Shape, Nvfp4Tensor};
use super::routines::pool::{PoolShape, Pooling};

unsafe extern "C" {
    // The C library's erf (libm, part of libSystem, which every program links).
    fn erf(x: f64) -> f64;
}

/// The error function, from the C library.
#[must_use]
pub fn erf_f64(x: f64) -> f64 {
    // SAFETY: a pure function of its argument.
    unsafe { erf(x) }
}

/// `activation` applied to `v`, computed in f64.
#[must_use]
pub fn activate(activation: Activation, v: f32) -> f32 {
    let v = f64::from(v);
    let out = match activation {
        Activation::None => v,
        Activation::Gelu => 0.5 * v * (1.0 + erf_f64(v / std::f64::consts::SQRT_2)),
        Activation::GeluTanh => {
            0.5 * v * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (v + 0.044_715 * v * v * v)).tanh())
        }
        Activation::Relu => v.max(0.0),
        Activation::Silu => v / (1.0 + (-v).exp()),
        Activation::Tanh => v.tanh(),
    };
    out as f32
}

/// y = x · Wᵀ + b with `activation`, every sum in f64. `x` is `m` rows of `k`
/// at stride `ldx`, `w` is `n` rows of `k` at stride `ldw`, `y` is `m` rows of
/// `n` at stride `ldy`; a 16-bit weight is converted first.
///
/// # Panics
/// When a slice is shorter than the shape needs.
pub fn linear(shape: &LinearShape, x: &[f32], w: &[f32], bias: Option<&[f32]>, activation: Activation, y: &mut [f32]) {
    let (rows, cols, depth) = (shape.m as usize, shape.n as usize, shape.k as usize);
    let (ldx, ldw, ldy) = (shape.ldx as usize, shape.ldw as usize, shape.ldy as usize);
    assert!(x.len() >= (rows - 1) * ldx + depth, "x is too short for the shape");
    assert!(w.len() >= (cols - 1) * ldw + depth, "w is too short for the shape");
    assert!(y.len() >= (rows - 1) * ldy + cols, "y is too short for the shape");
    if let Some(bias) = bias {
        assert!(bias.len() >= cols, "the bias is too short for the shape");
    }
    for row in 0..rows {
        let x_row = &x[row * ldx..row * ldx + depth];
        for col in 0..cols {
            let w_row = &w[col * ldw..col * ldw + depth];
            let mut sum = 0.0f64;
            for (left, right) in x_row.iter().zip(w_row) {
                sum += f64::from(*left) * f64::from(*right);
            }
            if let Some(bias) = bias {
                sum += f64::from(bias[col]);
            }
            y[row * ldy + col] = activate(activation, sum as f32);
        }
    }
}

// --- The encoder routines ------------------------------------------------------

/// The rotary position rotation of `attention_packed` (the kernel header
/// of `attention.metal`, "Rotary positions"), applied in place to `x`,
/// `heads` heads of `head_dim` per row at the row stride `ld`, in f64: for
/// every sequence of `extents`, every row at position `p` counted from the
/// sequence's first row, every head and every column pair `(i, i + d/2)`
/// with the inverse frequency `base^(−2i/d)`, the pair is rotated by the
/// angle `p · f_i`. The queries and the keys of a dispatch are rotated with
/// two calls, each over its own heads and stride.
///
/// # Panics
/// When the slice is shorter than the extents and the layout need.
pub fn rotary(extents: &[Extent], heads: usize, head_dim: usize, ld: usize, base: f64, x: &mut [f32]) {
    let half = head_dim / 2;
    assert!(half * 2 == head_dim, "the head dimension is even");
    let inv_freq: Vec<f64> = (0..half).map(|i| base.powf(-(2.0 * i as f64) / head_dim as f64)).collect();
    for extent in extents {
        for index in 0..extent.length as usize {
            let row = extent.start as usize + index;
            let angles: Vec<(f64, f64)> = inv_freq
                .iter()
                .map(|f| (index as f64 * f).cos())
                .zip(inv_freq.iter().map(|f| (index as f64 * f).sin()))
                .collect();
            for head in 0..heads {
                let at = row * ld + head * head_dim;
                assert!(x.len() >= at + head_dim, "x is too short for the layout");
                for (i, &(cos, sin)) in angles.iter().enumerate() {
                    let (a, b) = (f64::from(x[at + i]), f64::from(x[at + i + half]));
                    x[at + i] = (a * cos - b * sin) as f32;
                    x[at + i + half] = (b * cos + a * sin) as f32;
                }
            }
        }
    }
}

/// The gate of a gated feed-forward block (`gate.metal`), in f64:
/// `y[r, j] = activation(x[r, n + j]) · x[r, j]` over `rows` rows, `x` at the
/// row stride `ldx` holding `2n` columns and `y` at `ldy` holding `n`.
///
/// # Panics
/// When a slice is shorter than the shape needs.
pub fn gated_activation(
    activation: Activation,
    rows: usize,
    n: usize,
    ldx: usize,
    ldy: usize,
    x: &[f32],
    y: &mut [f32],
) {
    assert!(x.len() >= (rows - 1) * ldx + 2 * n, "x is too short for the shape");
    assert!(y.len() >= (rows - 1) * ldy + n, "y is too short for the shape");
    for row in 0..rows {
        for col in 0..n {
            let up = f64::from(x[row * ldx + col]);
            let gate = f64::from(activate(activation, x[row * ldx + n + col]));
            y[row * ldy + col] = (gate * up) as f32;
        }
    }
}

/// Self-attention over a packed batch, every sum and every exponential in
/// f64: for each sequence of `extents`, each head and each query row of
/// `rows` (every row of the batch when `None`), `o = softmax(q · kᵀ / √d) · v`
/// over the keys of the same sequence, head `h` of `k` and `v` being head
/// `h / (heads / kv_heads)`. Rows not in `rows` are left as they are.
///
/// # Panics
/// When a slice is shorter than the shape needs, or a row of `rows` lies in
/// no sequence.
pub fn attention(
    shape: &AttentionShape,
    extents: &[Extent],
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    rows: Option<&[usize]>,
    out: &mut [f32],
) {
    let (heads, kv_heads, d) = (shape.heads as usize, shape.kv_heads as usize, shape.head_dim as usize);
    let (ldq, ldk, ldv, ldo) = (shape.ldq as usize, shape.ldk as usize, shape.ldv as usize, shape.ldo as usize);
    let tokens = shape.tokens as usize;
    assert!(queries.len() >= (tokens - 1) * ldq + heads * d, "q is too short for the shape");
    assert!(keys.len() >= (tokens - 1) * ldk + kv_heads * d, "k is too short for the shape");
    assert!(values.len() >= (tokens - 1) * ldv + kv_heads * d, "v is too short for the shape");
    assert!(out.len() >= (tokens - 1) * ldo + heads * d, "o is too short for the shape");
    let scale = 1.0 / (d as f64).sqrt();
    let group = heads / kv_heads;
    let mut scores = Vec::new();
    let mut acc = vec![0.0f64; d];
    for extent in extents {
        let (start, length) = (extent.start as usize, extent.length as usize);
        for row in start..start + length {
            if let Some(rows) = rows
                && !rows.contains(&row)
            {
                continue;
            }
            let last_key = start + length;
            for head in 0..heads {
                let kv_head = head / group;
                let q_row = &queries[row * ldq + head * d..row * ldq + head * d + d];
                scores.clear();
                let mut max = f64::NEG_INFINITY;
                for key in start..last_key {
                    let k_row = &keys[key * ldk + kv_head * d..key * ldk + kv_head * d + d];
                    let mut dot = 0.0f64;
                    for (left, right) in q_row.iter().zip(k_row) {
                        dot += f64::from(*left) * f64::from(*right);
                    }
                    let score = dot * scale;
                    max = max.max(score);
                    scores.push(score);
                }
                let mut sum = 0.0f64;
                acc.fill(0.0);
                for (key, score) in (start..last_key).zip(&scores) {
                    let p = (score - max).exp();
                    sum += p;
                    let v_row = &values[key * ldv + kv_head * d..key * ldv + kv_head * d + d];
                    for (value, weight) in acc.iter_mut().zip(v_row) {
                        *value += p * f64::from(*weight);
                    }
                }
                let out_row = &mut out[row * ldo + head * d..row * ldo + head * d + d];
                for (slot, value) in out_row.iter_mut().zip(&acc) {
                    *slot = (value / sum) as f32;
                }
            }
        }
    }
    if let Some(rows) = rows {
        for row in rows {
            assert!(
                extents
                    .iter()
                    .any(|extent| (extent.start as usize..(extent.start + extent.length) as usize).contains(row)),
                "row {row} lies in no sequence"
            );
        }
    }
}

/// y = Norm(x + residual) over `shape.rows` rows of `shape.groups` groups
/// each (the kernel header of `norm.metal`, "Groups"), in f64: `LayerNorm`
/// as `(x − mean) / √(var + eps) · gamma + beta` with the variance the mean
/// of the squared deviations, RMS norm as `x / √(mean(x²) + eps) · gamma`
/// (`beta` is ignored). `sum` receives x + residual before the norm.
///
/// # Panics
/// When a slice is shorter than the shape needs.
pub fn norm_residual(
    kind: NormKind,
    shape: &NormShape,
    x: &[f32],
    residual: Option<&[f32]>,
    gamma: &[f32],
    beta: Option<&[f32]>,
    y: &mut [f32],
    sum: Option<&mut [f32]>,
) {
    let (rows, groups, width) = (shape.rows as usize, shape.groups as usize, shape.width as usize);
    let (ldx, ldr, ldy, lds) = (shape.ldx as usize, shape.ldr as usize, shape.ldy as usize, shape.lds as usize);
    let span = groups * width;
    assert!(x.len() >= (rows - 1) * ldx + span, "x is too short for the shape");
    assert!(y.len() >= (rows - 1) * ldy + span, "y is too short for the shape");
    assert!(gamma.len() >= width, "gamma is too short for the shape");
    let mut sum = sum;
    let mut row_values = vec![0.0f64; width];
    for row in 0..rows {
        for group in 0..groups {
            let at = |ld: usize| row * ld + group * width;
            for (col, value) in row_values.iter_mut().enumerate() {
                let mut t = f64::from(x[at(ldx) + col]);
                if let Some(residual) = residual {
                    t += f64::from(residual[at(ldr) + col]);
                }
                // The kernel adds in f32 and writes that sum; the reference does
                // the same so that `sum` agrees exactly.
                *value = f64::from(t as f32);
                if let Some(sum) = sum.as_deref_mut() {
                    sum[at(lds) + col] = t as f32;
                }
            }
            let eps = f64::from(shape.eps);
            let out = &mut y[at(ldy)..at(ldy) + width];
            match kind {
                NormKind::LayerNorm => {
                    let beta = beta.expect("LayerNorm takes a beta");
                    let mean = row_values.iter().sum::<f64>() / width as f64;
                    let var =
                        row_values.iter().map(|value| (value - mean) * (value - mean)).sum::<f64>() / width as f64;
                    let inv = 1.0 / (var + eps).sqrt();
                    for (col, value) in row_values.iter().enumerate() {
                        out[col] = ((value - mean) * inv * f64::from(gamma[col]) + f64::from(beta[col])) as f32;
                    }
                }
                NormKind::RmsNorm => {
                    let mean_square = row_values.iter().map(|value| value * value).sum::<f64>() / width as f64;
                    let inv = 1.0 / (mean_square + eps).sqrt();
                    for (col, value) in row_values.iter().enumerate() {
                        out[col] = (value * inv * f64::from(gamma[col])) as f32;
                    }
                }
            }
        }
    }
}

/// The tables of [`embed_sum_norm`], each as f32 rows of the shape's width.
#[derive(Debug, Clone, Copy)]
pub struct EmbedTables<'a> {
    /// The word table, `vocab` rows.
    pub word: &'a [f32],
    /// The position table, `positions` rows, when the model has one.
    pub position: Option<&'a [f32]>,
    /// The type table, `types` rows, when the model has one.
    pub types: Option<&'a [f32]>,
    /// The type id per token; every token is type 0 without them.
    pub type_ids: Option<&'a [u32]>,
    /// The `LayerNorm` scale.
    pub gamma: &'a [f32],
    /// The `LayerNorm` shift.
    pub beta: &'a [f32],
}

/// The input embedding over a packed batch, in f64:
/// `y = LayerNorm(word[id] + position[index + offset] + type[t])` for every
/// token, the sum formed in f32 as the kernel forms it, and the position
/// term left out when the model has no position table. An id beyond its
/// table marks the row NaN, as the kernel does.
///
/// # Panics
/// When a slice is shorter than the shape needs.
pub fn embed_sum_norm(shape: &EmbedShape, extents: &[Extent], ids: &[u32], tables: &EmbedTables<'_>, y: &mut [f32]) {
    let (width, ldy) = (shape.width as usize, shape.ldy as usize);
    assert!(ids.len() >= shape.tokens as usize, "ids are too short for the shape");
    assert!(y.len() >= (shape.tokens as usize - 1) * ldy + width, "y is too short for the shape");
    let norm_shape = NormShape {
        rows: 1,
        groups: 1,
        width: shape.width,
        ldx: width as u32,
        ldr: 0,
        ldy: width as u32,
        lds: 0,
        eps: shape.eps,
    };
    let mut row = vec![0.0f32; width];
    for extent in extents {
        for index in 0..extent.length as usize {
            let token = extent.start as usize + index;
            let id = ids[token] as usize;
            let pos = index + shape.position_offset as usize;
            let type_id = tables.type_ids.map_or(0, |type_ids| type_ids[token] as usize);
            let out = &mut y[token * ldy..token * ldy + width];
            let in_range = id < shape.vocab as usize
                && tables.position.is_none_or(|_| pos < shape.positions as usize)
                && tables.types.is_none_or(|_| type_id < shape.types as usize);
            if !in_range {
                out.fill(f32::NAN);
                continue;
            }
            for (col, value) in row.iter_mut().enumerate() {
                let mut t = tables.word[id * width + col];
                if let Some(position) = tables.position {
                    t += position[pos * width + col];
                }
                if let Some(types) = tables.types {
                    t += types[type_id * width + col];
                }
                *value = t;
            }
            norm_residual(NormKind::LayerNorm, &norm_shape, &row, None, tables.gamma, Some(tables.beta), out, None);
        }
    }
}

/// One vector per sequence of a packed batch, in f64: the mean over the
/// rows, the first row or the last row, cut to `out_width` columns and, with
/// `normalise`, divided by `max(‖y‖, 1e-12)`.
///
/// # Panics
/// When a slice is shorter than the shape needs.
pub fn pool_normalise(
    pooling: Pooling,
    normalise: bool,
    shape: &PoolShape,
    extents: &[Extent],
    x: &[f32],
    y: &mut [f32],
) {
    let (out_width, ldx, ldy) = (shape.out_width as usize, shape.ldx as usize, shape.ldy as usize);
    assert!(x.len() >= (shape.tokens as usize - 1) * ldx + shape.width as usize, "x is too short for the shape");
    assert!(y.len() >= (shape.sequences as usize - 1) * ldy + out_width, "y is too short for the shape");
    let mut acc = vec![0.0f64; out_width];
    for (sequence, extent) in extents.iter().enumerate() {
        let (start, length) = (extent.start as usize, extent.length as usize);
        match pooling {
            Pooling::Mean => {
                acc.fill(0.0);
                for row in start..start + length {
                    for (value, element) in acc.iter_mut().zip(&x[row * ldx..row * ldx + out_width]) {
                        *value += f64::from(*element);
                    }
                }
                for value in &mut acc {
                    *value /= length as f64;
                }
            }
            Pooling::First | Pooling::Last => {
                let row = if pooling == Pooling::First { start } else { start + length - 1 };
                for (value, element) in acc.iter_mut().zip(&x[row * ldx..row * ldx + out_width]) {
                    *value = f64::from(*element);
                }
            }
        }
        let scale =
            if normalise { 1.0 / acc.iter().map(|value| value * value).sum::<f64>().sqrt().max(1e-12) } else { 1.0 };
        for (col, value) in acc.iter().enumerate() {
            y[sequence * ldy + col] = (value * scale) as f32;
        }
    }
}

// --- nvfp4 ----------------------------------------------------------------------
//
// The CPU form of `runtime/gpu/kernels/nvfp4.metal`, which is `gen.py`'s
// `nvfp4_modelopt` at `de439e7`. Every float32 operation is the kernel's and
// `gen.py`'s, in their order: the block scale `e4m3(c) · gs`, the quotient
// `w / bs`, the error `Σ (q · bs − w)²` summed from 0 element by element (the
// per-thread loop of MLX's row reduction, `thread_reduce` in
// `reduction/reduce_row.h` of MLX 0.32.4), the recast
// `((G_sweep · (e4m3(c) / 448)) / 6 · 448) / (G_export / 6)`. Rust rounds
// every f32 operation once and never contracts a product and a sum.

/// The largest positive finite e4m3 code (448).
pub const E4M3_LARGEST_CODE: u8 = 0x7e;

/// The smallest positive e4m3 value, 2^-9, the lower clamp of the recast.
pub const E4M3_SMALLEST: f32 = 0.001_953_125;

/// The largest finite e4m3 value.
pub const E4M3_LARGEST: f32 = 448.0;

/// The fp4 (e2m1) magnitudes by code.
pub const FP4_MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// The rounding bounds of MLX's `fp4_e2m1` (`fp4.h`) as (bound, inclusive):
/// a magnitude above a bound, or at an inclusive one, takes the next code.
pub const FP4_BOUNDS: [(f32, bool); 7] =
    [(0.25, false), (0.75, true), (1.25, false), (1.75, true), (2.5, false), (3.5, true), (5.0, false)];

/// The value of a non-negative e4m3 code, 0 to 126; exact.
///
/// # Panics
/// For a code above 126, which is no finite non-negative value.
#[must_use]
pub fn e4m3_value(code: u8) -> f32 {
    assert!(code <= E4M3_LARGEST_CODE, "e4m3 code {code:#04x} is no finite non-negative value");
    let exponent = u32::from(code >> 3);
    let mantissa = u32::from(code & 7);
    if exponent == 0 {
        return mantissa as f32 * E4M3_SMALLEST;
    }
    f32::from_bits(((exponent + 120) << 23) | (mantissa << 20))
}

/// The fp4 code of `scaled` with the bounds of MLX's `fp4_e2m1` (the sign in
/// bit 3, set for every value below zero) and the code's value.
#[must_use]
pub fn fp4_code(scaled: f32) -> (u8, f32) {
    let magnitude = scaled.abs();
    let code = FP4_BOUNDS
        .iter()
        .filter(|&&(bound, inclusive)| if inclusive { magnitude >= bound } else { magnitude > bound })
        .count();
    let value = FP4_MAGNITUDES[code];
    if scaled < 0.0 { (code as u8 + 8, -value) } else { (code as u8, value) }
}

/// The squared error of a block at the block scale `block_scale`:
/// `Σ (q · bs − w)²` with q the fp4 value of `w / bs`, summed from 0 in
/// element order.
#[must_use]
pub fn nvfp4_block_error(block: &[f32; 16], block_scale: f32) -> f32 {
    let mut error = 0.0f32;
    for &w in block {
        let (_, value) = fp4_code(w / block_scale);
        let difference = value * block_scale - w;
        error += difference * difference;
    }
    error
}

/// The searched block scale: of the e4m3 codes 1 to 126, the one whose block
/// scale `e4m3(c) · sweep_scale` gives the smallest error, the lowest on an
/// exact tie.
#[must_use]
pub fn nvfp4_search(block: &[f32; 16], sweep_scale: f32) -> u8 {
    let mut best_error = f32::INFINITY;
    let mut best = 0u8;
    for candidate in 1..=E4M3_LARGEST_CODE {
        let error = nvfp4_block_error(block, e4m3_value(candidate) * sweep_scale);
        if error < best_error {
            best_error = error;
            best = candidate;
        }
    }
    best
}

/// The export recast of a searched code before its rounding:
/// `clamp(((G_sweep · (e4m3(c) / 448)) / 6 · 448) / (G_export / 6), 2^-9, 448)`.
#[must_use]
pub fn nvfp4_recast(searched: u8, amaxes: Nvfp4Amaxes) -> f32 {
    let block_amax = amaxes.sweep * (e4m3_value(searched) / E4M3_LARGEST);
    let recast = ((block_amax / 6.0) * E4M3_LARGEST) / (amaxes.export / 6.0);
    let recast = if recast < E4M3_SMALLEST { E4M3_SMALLEST } else { recast };
    if recast > E4M3_LARGEST { E4M3_LARGEST } else { recast }
}

/// The e4m3 code of the value nearest `x`, the upper on an exact midpoint,
/// for 2^-9 ≤ x ≤ 448: the number of midpoints of neighbouring codes at or
/// below `x`, each exact in float32.
#[must_use]
#[allow(clippy::manual_midpoint, reason = "the kernel's and gen.py's operations: a sum, then a halving")]
pub fn e4m3_round_half_up(x: f32) -> u8 {
    (0..E4M3_LARGEST_CODE).filter(|&k| x >= (e4m3_value(k) + e4m3_value(k + 1)) / 2.0).count() as u8
}

/// max |w| over bf16 values as float32, by the bits of |w| (the kernel's
/// reduction): exact for finite values, and a NaN's bits for a NaN.
#[must_use]
pub fn nvfp4_amax(weight: &[u16]) -> f32 {
    f32::from_bits(weight.iter().map(|&bits| (u32::from(bits) << 16) & 0x7fff_ffff).max().unwrap_or(0))
}

/// The nvfp4 quantisation of a bf16 matrix under `ModelOpt`'s rule, the
/// kernel's function (`runtime/gpu/kernels/nvfp4.metal`): the search at
/// `amaxes.sweep`'s global scale, the recast against `amaxes.export`, the
/// codes at the exported scale, packed in `mx.quantize`'s layout.
///
/// # Panics
/// When the shape holds no whole blocks or `weight` is shorter than it.
#[must_use]
pub fn nvfp4_quantize(shape: &Nvfp4Shape, weight: &[u16], amaxes: Nvfp4Amaxes) -> Nvfp4Tensor {
    let group = nvfp4::GROUP as usize;
    assert!((shape.columns as usize).is_multiple_of(group), "the columns hold whole blocks");
    assert!(weight.len() >= shape.elements(), "the weight is shorter than its shape");
    let sweep_scale = nvfp4::global_scale(amaxes.sweep);
    let export_scale = nvfp4::global_scale(amaxes.export);
    let mut codes = Vec::with_capacity(shape.code_words());
    let mut scales = Vec::with_capacity(shape.blocks());
    for chunk in weight[..shape.elements()].chunks_exact(group) {
        let mut block = [0.0f32; 16];
        for (value, &bits) in block.iter_mut().zip(chunk) {
            *value = bf16_to_f32(bits);
        }
        let scale = e4m3_round_half_up(nvfp4_recast(nvfp4_search(&block, sweep_scale), amaxes));
        let block_scale = e4m3_value(scale) * export_scale;
        let mut packed = [0u32; 2];
        for (i, &w) in block.iter().enumerate() {
            let (code, _) = fp4_code(w / block_scale);
            packed[i / 8] |= u32::from(code) << (4 * (i % 8));
        }
        codes.extend_from_slice(&packed);
        scales.push(scale);
    }
    Nvfp4Tensor { codes, scales, global_scale: export_scale }
}

// --- 16-bit formats ------------------------------------------------------------

/// `value >> shift`, rounded to nearest with ties to even.
fn round_shift(value: u32, shift: u32) -> u32 {
    let kept = value >> shift;
    let remainder = value & ((1u32 << shift) - 1);
    let half = 1u32 << (shift - 1);
    if remainder > half || (remainder == half && kept & 1 == 1) { kept + 1 } else { kept }
}

/// The f32 an IEEE 754 binary16 holds; exact.
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = (u32::from(bits) & 0x8000) << 16;
    let exponent = u32::from(bits >> 10) & 0x1f;
    let mantissa = u32::from(bits & 0x3ff);
    let magnitude = match exponent {
        0 => (mantissa as f32) * 2f32.powi(-24),
        31 => {
            if mantissa == 0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => f32::from_bits(((exponent + 112) << 23) | (mantissa << 13)),
    };
    f32::from_bits(sign | magnitude.to_bits())
}

/// The nearest binary16 to `value`, ties to even; overflow gives an infinity.
#[must_use]
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff).cast_signed();
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0xff {
        // An infinity, or a NaN that keeps a quiet bit.
        return sign | 0x7c00 | if mantissa != 0 { 0x0200 } else { 0 };
    }
    let half_exponent = exponent - 127 + 15;
    if half_exponent >= 31 {
        return sign | 0x7c00;
    }
    if half_exponent <= 0 {
        // Below the normal range: the significand becomes a multiple of 2^-24,
        // and a carry out of the rounding is the smallest normal.
        if half_exponent < -10 {
            return sign;
        }
        let significand = mantissa | 0x0080_0000;
        return sign | round_shift(significand, (14 - half_exponent).cast_unsigned()) as u16;
    }
    // A carry out of the mantissa raises the exponent; at 30 it gives the infinity.
    sign | ((half_exponent.cast_unsigned() << 10) + round_shift(mantissa, 13)) as u16
}

/// The f32 a bfloat16 holds: its bits are the upper half; exact.
#[must_use]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// The nearest bfloat16 to `value`, ties to even; overflow gives an infinity.
#[must_use]
pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return ((bits >> 16) | 0x0040) as u16;
    }
    round_shift(bits, 16) as u16
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "the nvfp4 values are exact and compared exactly")]
mod tests {
    use super::*;

    #[test]
    fn f16_round_trips_and_rounds_to_nearest_even() {
        for (value, bits) in [
            (0.0f32, 0x0000u16),
            (-0.0, 0x8000),
            (1.0, 0x3c00),
            (-2.0, 0xc000),
            (65504.0, 0x7bff),
            (65520.0, 0x7c00),
            (2f32.powi(-24), 0x0001),
            (2f32.powi(-25), 0x0000),
            (3.0 * 2f32.powi(-25), 0x0002),
            (2f32.powi(-14), 0x0400),
            (f32::INFINITY, 0x7c00),
            (1.0 + 2f32.powi(-11), 0x3c00),
            (1.0 + 3.0 * 2f32.powi(-11), 0x3c02),
        ] {
            assert_eq!(f32_to_f16(value), bits, "{value}");
        }
        assert!(f16_to_f32(0x7e00).is_nan());
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
        for bits in 0..=u16::MAX {
            let value = f16_to_f32(bits);
            if value.is_nan() {
                continue;
            }
            assert_eq!(f32_to_f16(value), bits, "bits {bits:#06x} round trip through {value}");
        }
        assert_eq!(f16_to_f32(0x0001).to_bits(), 2f32.powi(-24).to_bits());
        assert_eq!(f16_to_f32(0x3555).to_bits(), 0.333_251_95f32.to_bits());
    }

    #[test]
    fn bf16_round_trips_and_rounds_to_nearest_even() {
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f80_8000)), 0x3f80, "a tie rounds to the even mantissa");
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f81_8000)), 0x3f82, "a tie rounds to the even mantissa");
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f80_8001)), 0x3f81, "above the tie rounds up");
        assert_eq!(f32_to_bf16(f32::MAX), 0x7f80, "overflow is the infinity");
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
        for bits in 0..=u16::MAX {
            let value = bf16_to_f32(bits);
            if value.is_nan() {
                continue;
            }
            assert_eq!(f32_to_bf16(value), bits, "bits {bits:#06x} round trip");
        }
    }

    #[test]
    fn the_e4m3_values_run_from_two_to_the_minus_nine_to_448() {
        assert_eq!(e4m3_value(0).to_bits(), 0.0f32.to_bits());
        assert_eq!(e4m3_value(1), 2f32.powi(-9));
        assert_eq!(e4m3_value(7), 7.0 * 2f32.powi(-9), "the largest subnormal");
        assert_eq!(e4m3_value(8), 2f32.powi(-6), "the smallest normal");
        assert_eq!(e4m3_value(0x38), 1.0);
        assert_eq!(e4m3_value(0x3c), 1.5);
        assert_eq!(e4m3_value(E4M3_LARGEST_CODE), 448.0);
        for code in 1..=E4M3_LARGEST_CODE {
            assert!(e4m3_value(code) > e4m3_value(code - 1), "code {code} raises the value");
            assert_eq!(e4m3_round_half_up(e4m3_value(code)), code, "a value rounds to its own code");
        }
        // 42 lies halfway between 40 and 44 and takes the upper.
        assert_eq!(e4m3_value(e4m3_round_half_up(42.0)), 44.0);
        assert_eq!(e4m3_value(e4m3_round_half_up(41.999_996)), 40.0);
        assert_eq!(e4m3_round_half_up(E4M3_SMALLEST), 1);
    }

    #[test]
    fn fp4_rounds_at_mlx_bounds_with_the_sign_in_bit_three() {
        for (scaled, code, value) in [
            (0.0f32, 0u8, 0.0f32),
            (0.25, 0, 0.0),
            (0.250_000_03, 1, 0.5),
            (0.75, 2, 1.0),
            (0.749_999_94, 1, 0.5),
            (1.25, 2, 1.0),
            (1.75, 4, 2.0),
            (2.5, 4, 2.0),
            (3.5, 6, 4.0),
            (5.0, 6, 4.0),
            (5.000_000_5, 7, 6.0),
            (100.0, 7, 6.0),
            (-0.1, 8, -0.0),
            (-5.0, 14, -4.0),
        ] {
            let (got_code, got_value) = fp4_code(scaled);
            assert_eq!((got_code, got_value.to_bits()), (code, value.to_bits()), "{scaled}");
        }
        assert_eq!(fp4_code(-0.0).0, 0, "negative zero is not below zero");
    }

    #[test]
    fn equal_amaxes_return_the_searched_scale_and_a_zero_block_takes_the_lowest() {
        let amaxes = Nvfp4Amaxes::own(0.328_125);
        for code in 1..=E4M3_LARGEST_CODE {
            assert_eq!(e4m3_round_half_up(nvfp4_recast(code, amaxes)), code, "code {code}");
        }
        assert_eq!(nvfp4_search(&[0.0; 16], nvfp4::global_scale(1.0)), 1, "every candidate ties at zero error");
        // One row of two blocks: zeros, then sixteen copies of the amax, which
        // the largest scale represents exactly as the fp4 value 6.
        let one = f32_to_bf16(0.328_125);
        let mut weight = vec![0u16; 32];
        weight[16..].fill(one);
        let tensor = nvfp4_quantize(&Nvfp4Shape { rows: 1, columns: 32 }, &weight, amaxes);
        assert_eq!(tensor.scales, [1, E4M3_LARGEST_CODE]);
        assert_eq!(tensor.codes, [0, 0, 0x7777_7777, 0x7777_7777]);
        assert_eq!(tensor.global_scale, 0.328_125 * nvfp4::GLOBAL_SCALE_FACTOR);
        assert_eq!(nvfp4_amax(&[f32_to_bf16(-2.5), one]), 2.5);
    }

    #[test]
    fn erf_matches_known_values() {
        assert!((erf_f64(0.0)).abs() < 1e-16);
        assert!((erf_f64(0.5) - 0.520_499_877_813_046_5).abs() < 1e-15);
        assert!((erf_f64(-1.0) + 0.842_700_792_949_714_9).abs() < 1e-15);
        assert!((erf_f64(6.0) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn activations_take_their_known_values() {
        assert_eq!(activate(Activation::None, -1.5).to_bits(), (-1.5f32).to_bits());
        assert_eq!(activate(Activation::Relu, -1.5).to_bits(), 0.0f32.to_bits());
        assert_eq!(activate(Activation::Relu, 1.5).to_bits(), 1.5f32.to_bits());
        assert!((activate(Activation::Gelu, 1.0) - 0.841_344_8).abs() < 1e-6);
        assert!((activate(Activation::GeluTanh, 1.0) - 0.841_192).abs() < 1e-6);
        assert!((activate(Activation::Silu, 1.0) - 0.731_058_6).abs() < 1e-6);
        assert!((activate(Activation::Tanh, 1.0) - 0.761_594_2).abs() < 1e-6);
    }

    #[test]
    fn the_rotation_turns_each_pair_by_its_position_and_frequency() {
        // Two sequences of lengths 2 and 1, one head of 4 at stride 5.
        let extents = Extent::packed(&[2, 1]);
        let mut x = vec![0.0f32; 3 * 5];
        for (i, value) in x.iter_mut().enumerate() {
            *value = i as f32;
        }
        let before = x.clone();
        rotary(&extents, 1, 4, 5, 100.0, &mut x);
        // Position 0 rotates by nothing; the stride column is untouched.
        assert_eq!(x[..4], before[..4]);
        assert_eq!(x[4].to_bits(), before[4].to_bits());
        assert_eq!(x[10..14], before[10..14], "the second sequence starts at position 0 again");
        // Position 1: pair (0, 2) by angle 1, pair (1, 3) by angle 100^(-1/2) = 0.1.
        let (a, b) = (f64::from(before[5]), f64::from(before[7]));
        assert!((f64::from(x[5]) - (a * 1f64.cos() - b * 1f64.sin())).abs() < 1e-5);
        assert!((f64::from(x[7]) - (b * 1f64.cos() + a * 1f64.sin())).abs() < 1e-5);
        let (a, b) = (f64::from(before[6]), f64::from(before[8]));
        assert!((f64::from(x[6]) - (a * 0.1f64.cos() - b * 0.1f64.sin())).abs() < 1e-5);
        assert!((f64::from(x[8]) - (b * 0.1f64.cos() + a * 0.1f64.sin())).abs() < 1e-5);
    }

    #[test]
    fn the_gate_multiplies_the_activated_second_half_into_the_first() {
        let x = [1.0f32, 2.0, 1.0, -1.0, 9.0, 0.5, 0.5, 0.0, 2.0, 9.0];
        let mut y = [7.0f32; 5];
        gated_activation(Activation::Relu, 2, 2, 5, 2, &x, &mut y);
        assert_eq!(y[..4], [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(y[4].to_bits(), 7.0f32.to_bits(), "beyond the shape is untouched");
        let mut y = [0.0f32; 2];
        gated_activation(Activation::Gelu, 1, 2, 5, 2, &x, &mut y);
        assert!((y[0] - activate(Activation::Gelu, 1.0)).abs() < 1e-7);
        assert!((y[1] - 2.0 * activate(Activation::Gelu, -1.0)).abs() < 1e-7);
    }

    #[test]
    fn the_reference_product_takes_strides_and_a_bias() {
        // x = [[1, 2, 3], [4, 5, 6]] at stride 4; W = [[1, 0, 0], [0, 1, 0], [1, 1, 1]] at stride 3.
        let x = [1.0, 2.0, 3.0, 9.0, 4.0, 5.0, 6.0, 9.0];
        let w = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0];
        let bias = [10.0, 20.0, 30.0];
        let shape = LinearShape { m: 2, n: 3, k: 3, ldx: 4, ldw: 3, ldy: 5 };
        let mut y = [0.0; 10];
        linear(&shape, &x, &w, Some(&bias), Activation::None, &mut y);
        assert_eq!(y[..3], [11.0, 22.0, 36.0]);
        assert_eq!(y[5..8], [14.0, 25.0, 45.0]);
        assert_eq!(y[3].to_bits(), 0.0f32.to_bits(), "a column beyond n is untouched");
    }
}

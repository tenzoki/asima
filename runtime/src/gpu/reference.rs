//! CPU references for the GPU routines, written for the tests and not for
//! speed: a scalar form of each routine with the arithmetic in f64, and the
//! conversions between f32 and the 16-bit weight formats. The runtime's own
//! paths never call the routine references; the conversions are exact and
//! may be used anywhere.

use super::routines::linear::{Activation, LinearShape};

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

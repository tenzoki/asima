// The nvfp4 quantiser of the cache build (runtime/src/gpu/routines/nvfp4.rs):
// NVIDIA ModelOpt's rule at fbcdc16c2 as bench/mlx/gen.py's `nvfp4_modelopt`
// at de439e7 realises it, the measured reference implementation (analysis
// 261115-1928-modelopt-nvfp4-global-scale-of-fused-groups.md).
//
// Two kernels:
//
//   nvfp4_amax       max |w| over a bf16 tensor, as the float32 bits of the
//                    value (|w| has no sign bit, so the bit order of finite
//                    values is their numeric order and the maximum is exact
//                    in any order); a NaN element yields bits above the
//                    infinity's, which the routine refuses.
//   nvfp4_quantize   one thread per block of 16 of a bf16 matrix of whole
//                    blocks, the threadgroups running along a block row:
//                      1. every positive finite e4m3 code c, 1 to 126, in
//                         turn: the block scale bs = e4m3(c) * gs_sweep, the
//                         fp4 codes of w / bs with the bounds of MLX's
//                         fp4_e2m1, and the error sum((q * bs - w)^2), summed
//                         from 0 element by element; the code of the smallest
//                         error wins, the lowest on an exact tie (a later
//                         code replaces it only by a strictly smaller error);
//                      2. the export recast s' = e4m3, rounded half up, of
//                         clamp(((G_sweep * (e4m3(c) / 448)) / 6 * 448) /
//                         (G_export / 6), 2^-9, 448), which returns c where
//                         the two amaxes are equal;
//                      3. the codes requantised as fp4 of w / (e4m3(s') *
//                         gs_export), packed as two uint32 of eight nibbles
//                         each, the first element in the lowest nibble, and
//                         s' written as the block's e4m3 byte: the layout
//                         mx.quantize writes.
//                    gs_sweep and gs_export are G * float32(1 / 2688),
//                    computed by the host and passed in with the two amaxes.
//
// The order of every float32 operation is gen.py's, because the
// algebraically equal forms flip elements on a rounding bound; the library
// is compiled with safe math (Device::compile_safe) and the pragmas below
// switch fast math and floating-point contraction off, so that every
// division, product and sum is one IEEE 754 operation rounded to nearest,
// the CPU reference's (runtime/src/gpu/reference.rs, `nvfp4_quantize`).

#include <metal_stdlib>
using namespace metal;

#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

// The arguments of nvfp4_quantize (`QuantizeArguments` of nvfp4.rs).
struct Nvfp4Arguments {
    uint rows;
    uint blocks;         // blocks of 16 per row; a row holds blocks * 16 elements
    float sweep_amax;    // G_sweep
    float export_amax;   // G_export
    float sweep_scale;   // gs_sweep = G_sweep * float32(1 / 2688)
    float export_scale;  // gs_export = G_export * float32(1 / 2688)
};

constant uint NVFP4_GROUP = 16;
constant uint E4M3_LARGEST_CODE = 126;
constant float E4M3_LARGEST = 448.0f;
constant float E4M3_SMALLEST = 0.001953125f;  // 2^-9
constant float FP4_MAGNITUDE[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
constant uint FP4_SIGN = 8;

// The float32 a bf16's bits hold; exact.
static inline float bf16_value(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

// The value of a non-negative e4m3 code, 0 to 126; exact.
static inline float e4m3_value(uint code) {
    uint exponent = code >> 3;
    uint mantissa = code & 7u;
    if (exponent == 0) {
        return float(mantissa) * E4M3_SMALLEST;
    }
    return as_type<float>(((exponent + 120u) << 23) | (mantissa << 20));
}

// The fp4 (e2m1) code of `scaled`, rounded to nearest with the bounds of
// MLX's fp4_e2m1 (the sign in bit 3, set for every value below zero), and
// the value of that code in `value`.
static inline uint fp4_code(float scaled, thread float &value) {
    float magnitude = fabs(scaled);
    uint code = uint(magnitude > 0.25f) + uint(magnitude >= 0.75f) + uint(magnitude > 1.25f) +
                uint(magnitude >= 1.75f) + uint(magnitude > 2.5f) + uint(magnitude >= 3.5f) + uint(magnitude > 5.0f);
    float magnitude_value = FP4_MAGNITUDE[code];
    bool negative = scaled < 0.0f;
    value = negative ? -magnitude_value : magnitude_value;
    return negative ? code + FP4_SIGN : code;
}

// The e4m3 code of the value nearest x, the upper on an exact midpoint, for
// 2^-9 <= x <= 448: the number of midpoints of neighbouring codes at or
// below x. The midpoints are exact in float32, so the comparison is exact.
static inline uint e4m3_round_half_up(float x) {
    uint index = 0;
    for (uint k = 0; k < E4M3_LARGEST_CODE; k++) {
        float midpoint = (e4m3_value(k) + e4m3_value(k + 1)) / 2.0f;
        index += uint(x >= midpoint);
    }
    return index;
}

kernel void nvfp4_amax(device const ushort *w [[buffer(0)]],
                       device atomic_uint *amax_bits [[buffer(1)]],
                       constant ulong &count [[buffer(2)]],
                       uint thread_index [[thread_position_in_grid]],
                       uint threads [[threads_per_grid]]) {
    uint largest = 0;
    for (ulong i = thread_index; i < count; i += threads) {
        largest = max(largest, (uint(w[i]) << 16) & 0x7fffffffu);
    }
    largest = simd_max(largest);
    if (simd_is_first()) {
        atomic_fetch_max_explicit(amax_bits, largest, memory_order_relaxed);
    }
}

kernel void nvfp4_quantize(device const ushort *w [[buffer(0)]],
                           device uint *codes [[buffer(1)]],
                           device uchar *scales [[buffer(2)]],
                           constant Nvfp4Arguments &arguments [[buffer(3)]],
                           uint2 position [[thread_position_in_grid]]) {
    if (position.x >= arguments.blocks || position.y >= arguments.rows) {
        return;
    }
    ulong block = ulong(position.y) * arguments.blocks + position.x;
    device const ushort *source = w + block * NVFP4_GROUP;
    float x[NVFP4_GROUP];
    for (uint i = 0; i < NVFP4_GROUP; i++) {
        x[i] = bf16_value(source[i]);
    }

    // 1. The search at the sweep global scale.
    float best_error = INFINITY;
    uint best = 0;
    for (uint candidate = 1; candidate <= E4M3_LARGEST_CODE; candidate++) {
        float block_scale = e4m3_value(candidate) * arguments.sweep_scale;
        float error = 0.0f;
        for (uint i = 0; i < NVFP4_GROUP; i++) {
            float value;
            fp4_code(x[i] / block_scale, value);
            float difference = value * block_scale - x[i];
            error = error + difference * difference;
        }
        if (error < best_error) {
            best_error = error;
            best = candidate;
        }
    }

    // 2. The export recast against the export global amax.
    float block_amax = arguments.sweep_amax * (e4m3_value(best) / E4M3_LARGEST);
    float recast = ((block_amax / 6.0f) * E4M3_LARGEST) / (arguments.export_amax / 6.0f);
    recast = recast < E4M3_SMALLEST ? E4M3_SMALLEST : recast;
    recast = recast > E4M3_LARGEST ? E4M3_LARGEST : recast;
    uint scale = e4m3_round_half_up(recast);

    // 3. The codes at the exported scale, packed.
    float block_scale = e4m3_value(scale) * arguments.export_scale;
    uint packed[2] = {0, 0};
    for (uint i = 0; i < NVFP4_GROUP; i++) {
        float value;
        packed[i / 8] |= fp4_code(x[i] / block_scale, value) << (4 * (i % 8));
    }
    codes[block * 2] = packed[0];
    codes[block * 2 + 1] = packed[1];
    scales[block] = uchar(scale);
}

// Helpers shared by the kernel sources. The host side (runtime/src/gpu/mod.rs)
// puts this file in front of every kernel source before it compiles the
// source on the device, because a library compiled from a string at run time
// has no file to include. Nothing here is a kernel.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// The element type of a weight table, as the function constant of a kernel
// names it (linear.metal: weight_dtype; embed.metal: table_dtype).
constant uint DTYPE_F32 = 0;
constant uint DTYPE_F16 = 1;
constant uint DTYPE_BF16 = 2;

// One sequence of a packed batch: the row of its first token and its length
// in tokens (`Extent` of runtime/src/gpu/routines/mod.rs).
struct Extent {
    uint start;
    uint length;
};

// Element `index` of a table of `dtype`, widened to float. A fp16 value is
// widened exactly; a bf16 value is widened by placing its bits in the upper
// half of a float, which is exact as well. The pointer arithmetic is in bytes
// because the element size depends on the type.
static inline float load_element(device const uchar *table, uint index, uint dtype) {
    if (dtype == DTYPE_F32) {
        return ((device const float *)table)[index];
    }
    if (dtype == DTYPE_F16) {
        return float(((device const half *)table)[index]);
    }
    return as_type<float>(uint(((device const ushort *)table)[index]) << 16);
}

// The activations a product's epilogue or the gate routine applies, as the
// activation function constant of linear_common.metal and gate.metal names
// them (`Activation::constant` of runtime/src/gpu/routines/linear.rs).
constant uint ACT_NONE = 0;
constant uint ACT_GELU = 1;
constant uint ACT_GELU_TANH = 2;
constant uint ACT_RELU = 3;
constant uint ACT_SILU = 4;
constant uint ACT_TANH = 5;

// erf by Abramowitz and Stegun 7.1.26, absolute error below 1.5e-7, which is
// at the resolution of a float; the standard library of the shading language
// has no erf. The CPU reference uses the C library's erf instead, so the two
// do not share a formula.
static inline float erf_approx(float v) {
    float a = fabs(v);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float r = 1.0f - poly * exp(-a * a);
    return v < 0.0f ? -r : r;
}

// `v` under the activation `kind` (ACT_*); the callers pass a function
// constant, so the branches fold at pipeline creation.
static inline float activate(uint kind, float v) {
    if (kind == ACT_GELU) {
        return 0.5f * v * (1.0f + erf_approx(v * 0.70710678118654752f));
    }
    if (kind == ACT_GELU_TANH) {
        return 0.5f * v * (1.0f + tanh(0.79788456080286536f * (v + 0.044715f * v * v * v)));
    }
    if (kind == ACT_RELU) {
        return max(v, 0.0f);
    }
    if (kind == ACT_SILU) {
        return v / (1.0f + exp(-v));
    }
    if (kind == ACT_TANH) {
        return tanh(v);
    }
    return v;
}

// The activation type of a kernel. Every kernel that reads or writes an
// activation buffer is templated over AT, float or half, and instantiated
// for both; the host name of the half instantiation carries the suffix
// `_f16` (`Precision` of runtime/src/gpu/routines/mod.rs). The arithmetic
// inside a kernel stays float whatever AT is: a half activation is widened
// when it is read and rounded once when it is written, so the two
// instantiations differ in storage and in nothing else (plan step 32, fp16
// activations where the closeness test still passes).

// The staging type of a kernel over activations of AT: the type its slices
// take in threadgroup memory. A float kernel stages float; a half kernel
// stages half, which halves the threadgroup memory its loops read and write
// (the fragments are widened to float before they multiply, `widen` below),
// the measure of step 32 that the GPU rewarded where fp16 activations in
// device memory alone did not. The products of linear_common.metal and the
// attention of attention.metal stage this way.
template <typename AT>
struct staging {
    typedef float type;
};
template <>
struct staging<half> {
    typedef half type;
};

// A fragment widened to float: the identity for float, a conversion of the
// two elements a lane holds for half. `thread_elements` exposes the
// fragment's storage as a vector of the shape's elements, of which a lane
// holds the first two; the layout over the lanes is the hardware's and the
// same for both element types of one shape, and the tests of
// runtime/tests/kernel_f16.rs check the products that rest on it. (A
// conversion of the whole storage vector in one expression crashed the
// compiler service of macOS 27.2; the two indexed conversions compile.)
static inline simdgroup_float8x8 widen(simdgroup_float8x8 m) {
    return m;
}
static inline simdgroup_float8x8 widen(simdgroup_half8x8 m) {
    simdgroup_float8x8 r;
    r.thread_elements()[0] = float(m.thread_elements()[0]);
    r.thread_elements()[1] = float(m.thread_elements()[1]);
    return r;
}


// A float fragment narrowed to the staging type ST: the identity for float,
// the two conversions of `widen` the other way for half.
template <typename ST>
static inline simdgroup_matrix<ST, 8, 8> narrow(simdgroup_float8x8 m);
template <>
inline simdgroup_matrix<float, 8, 8> narrow<float>(simdgroup_float8x8 m) {
    return m;
}
template <>
inline simdgroup_matrix<half, 8, 8> narrow<half>(simdgroup_float8x8 m) {
    simdgroup_half8x8 r;
    r.thread_elements()[0] = half(m.thread_elements()[0]);
    r.thread_elements()[1] = half(m.thread_elements()[1]);
    return r;
}

// LayerNorm over one row that a SIMD-group holds in registers: lane `lane`
// holds the columns lane + 32 i in v[i], zero beyond `width`. Mean and
// variance are two passes over the registers, the variance as the mean of the
// squared deviations (the form of torch.nn.LayerNorm), the normalised value
// scaled by gamma and shifted by beta. Writes the row to `out`.
template <uint PER_LANE, typename AT>
static inline void simdgroup_layer_norm(thread const float *v, uint width, uint lane, device const float *gamma,
                                        device const float *beta, float eps, device AT *out) {
    float total = 0.0f;
#pragma clang loop unroll(full)
    for (uint i = 0; i < PER_LANE; i++) {
        total += v[i];
    }
    const float mean = simd_sum(total) / float(width);
    float squares = 0.0f;
#pragma clang loop unroll(full)
    for (uint i = 0; i < PER_LANE; i++) {
        uint c = lane + 32 * i;
        if (c < width) {
            float d = v[i] - mean;
            squares += d * d;
        }
    }
    const float inv = 1.0f / sqrt(simd_sum(squares) / float(width) + eps);
#pragma clang loop unroll(full)
    for (uint i = 0; i < PER_LANE; i++) {
        uint c = lane + 32 * i;
        if (c < width) {
            out[c] = AT((v[i] - mean) * inv * gamma[c] + beta[c]);
        }
    }
}

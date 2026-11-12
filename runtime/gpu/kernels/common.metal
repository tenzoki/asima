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

// LayerNorm over one row that a SIMD-group holds in registers: lane `lane`
// holds the columns lane + 32 i in v[i], zero beyond `width`. Mean and
// variance are two passes over the registers, the variance as the mean of the
// squared deviations (the form of torch.nn.LayerNorm), the normalised value
// scaled by gamma and shifted by beta. Writes the row to `out`.
template <uint PER_LANE>
static inline void simdgroup_layer_norm(thread const float *v, uint width, uint lane, device const float *gamma,
                                        device const float *beta, float eps, device float *out) {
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
            out[c] = (v[i] - mean) * inv * gamma[c] + beta[c];
        }
    }
}

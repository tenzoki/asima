// The norm_residual routine: y = Norm(x + residual) with LayerNorm (gamma,
// beta, eps) or RMS norm (gamma, eps), in fp32. The runtime embeds this file
// behind common.metal and compiles it on the device
// (runtime/src/gpu/routines/norm.rs is the host side).
//
// Operands, all row-major with a row stride in elements:
//   x         rows × width   fp32   buffer 0
//   residual  rows × width   fp32   buffer 1  (bound when has_residual)
//   gamma     width          fp32   buffer 2
//   beta      width          fp32   buffer 3  (bound for LayerNorm)
//   y         rows × width   fp32   buffer 4
//   sum       rows × width   fp32   buffer 5  (bound when write_sum: x + residual before the norm)
//   shape                           buffer 6  (NormShape, set inline)
// y may be the x operand: a row is read in full before it is written. `sum`
// serves the pre-norm decoders, whose residual stream carries the sum while
// the normalised value feeds the next block; the post-norm encoders leave it
// unbound.
//
// Function constants:
//   0  norm_kind     0 LayerNorm, 1 RMS norm
//   1  has_residual  whether buffer 1 is bound and added
//   2  write_sum     whether buffer 5 is bound and written
//
// One SIMD-group per row, eight rows per threadgroup of 256 threads: lane l
// holds the columns l + 32 i of its row in registers, the two reductions are
// SIMD-group sums, and no threadgroup memory and no barrier are needed. The
// register array is sized by the template width MAXW; a row wider than that
// takes another instantiation. The widths of the encoder models, 384, 768 and
// 1 024, fit the one instantiated, MAXW = 1024 (32 floats per lane).

constant uint norm_kind [[function_constant(0)]];
constant bool has_residual [[function_constant(1)]];
constant bool write_sum [[function_constant(2)]];

constant uint NORM_LAYER = 0;
constant uint NORM_RMS = 1;
constant bool has_beta = norm_kind == NORM_LAYER;

struct NormShape {
    uint rows;
    uint width;
    uint ldx;
    uint ldr;
    uint ldy;
    uint lds;
    float eps;
};

template <uint MAXW>
[[kernel]] void norm_residual_kernel(device const float *x [[buffer(0)]],
                                     device const float *residual [[buffer(1), function_constant(has_residual)]],
                                     device const float *gamma [[buffer(2)]],
                                     device const float *beta [[buffer(3), function_constant(has_beta)]],
                                     device float *y [[buffer(4)]],
                                     device float *sum [[buffer(5), function_constant(write_sum)]],
                                     constant NormShape &shape [[buffer(6)]],
                                     uint gid [[thread_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint PER_LANE = MAXW / 32;
    const uint row = gid / 32;
    if (row >= shape.rows) {
        return;
    }
    const uint width = shape.width;
    float v[PER_LANE];
#pragma clang loop unroll(full)
    for (uint i = 0; i < PER_LANE; i++) {
        uint c = lane + 32 * i;
        float t = 0.0f;
        if (c < width) {
            t = x[row * shape.ldx + c];
            if (has_residual) {
                t += residual[row * shape.ldr + c];
            }
            if (write_sum) {
                sum[row * shape.lds + c] = t;
            }
        }
        v[i] = t;
    }
    device float *out = y + row * shape.ldy;
    if (norm_kind == NORM_LAYER) {
        simdgroup_layer_norm<PER_LANE>(v, width, lane, gamma, beta, shape.eps, out);
        return;
    }
    // RMS norm: x · rsqrt(mean(x²) + eps) · gamma, the form of the Qwen3 and
    // Mistral models (torch: hidden_states * torch.rsqrt(variance + eps)).
    float squares = 0.0f;
#pragma clang loop unroll(full)
    for (uint i = 0; i < PER_LANE; i++) {
        squares += v[i] * v[i];
    }
    const float inv = 1.0f / sqrt(simd_sum(squares) / float(width) + shape.eps);
#pragma clang loop unroll(full)
    for (uint i = 0; i < PER_LANE; i++) {
        uint c = lane + 32 * i;
        if (c < width) {
            out[c] = v[i] * inv * gamma[c];
        }
    }
}

template [[host_name("norm_residual_w1024")]] [[kernel]] void norm_residual_kernel<1024>(
    device const float *x [[buffer(0)]], device const float *residual [[buffer(1), function_constant(has_residual)]],
    device const float *gamma [[buffer(2)]], device const float *beta [[buffer(3), function_constant(has_beta)]],
    device float *y [[buffer(4)]], device float *sum [[buffer(5), function_constant(write_sum)]],
    constant NormShape &shape [[buffer(6)]], uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]);

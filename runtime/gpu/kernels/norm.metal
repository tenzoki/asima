// The norm_residual routine: y = Norm(x + residual) with LayerNorm (gamma,
// beta, eps) or RMS norm (gamma, eps), in fp32. The runtime embeds this file
// behind common.metal and compiles it on the device
// (runtime/src/gpu/routines/norm.rs is the host side).
//
// Operands, all row-major with a row stride in elements:
//   x         rows × width   AT     buffer 0
//   residual  rows × width   AT     buffer 1  (bound when has_residual)
//   gamma     width          fp32   buffer 2
//   beta      width          fp32   buffer 3  (bound for LayerNorm)
//   y         rows × width   AT     buffer 4
//   sum       rows × width   AT     buffer 5  (bound when write_sum: x + residual before the norm)
//   shape                           buffer 6  (NormShape, set inline)
// y may be the x operand: a row is read in full before it is written. `sum`
// serves the pre-norm decoders, whose residual stream carries the sum while
// the normalised value feeds the next block; the post-norm encoders leave it
// unbound. The activation type AT is float or half (common.metal; the half
// instantiation carries the host-name suffix `_f16`); the row is widened into
// registers and every reduction runs in fp32.
//
// Function constants:
//   0  norm_kind     0 LayerNorm, 1 RMS norm
//   1  has_residual  whether buffer 1 is bound and added
//   2  write_sum     whether buffer 5 is bound and written
//
// Two geometries, one kernel body each. `norm_residual_w1024`: one SIMD-group
// per row, eight rows per threadgroup of 256 threads: lane l holds the
// columns l + 32 i of its row in registers, the two reductions are
// SIMD-group sums, and no threadgroup memory and no barrier are needed. The
// register array is sized by the template width MAXW; the widths of the
// encoder models, 384, 768 and 1 024, fit MAXW = 1024 (32 floats per lane).
// `norm_residual_wide_w8192`: one threadgroup of 256 threads per row for the
// decoders' widths, 4 096 (qwen3.5-9b) and 5 120 (ministral-3-14b): thread t
// holds the columns t + 256 i, again 32 floats at most, and each reduction
// is a SIMD-group sum followed by a sum of the eight partials through
// threadgroup memory. A one-SIMD-group instantiation at 8 192 was tried
// first (step 24): 256 floats per lane spilled, and a single row took 170 µs
// on the M2 Max, 18 ms of a decoding step's 33; the wide form takes a row in
// the time of a dispatch.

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

template <uint MAXW, typename AT>
[[kernel]] void norm_residual_kernel(device const AT *x [[buffer(0)]],
                                     device const AT *residual [[buffer(1), function_constant(has_residual)]],
                                     device const float *gamma [[buffer(2)]],
                                     device const float *beta [[buffer(3), function_constant(has_beta)]],
                                     device AT *y [[buffer(4)]],
                                     device AT *sum [[buffer(5), function_constant(write_sum)]],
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
            t = float(x[row * shape.ldx + c]);
            if (has_residual) {
                t += float(residual[row * shape.ldr + c]);
            }
            if (write_sum) {
                sum[row * shape.lds + c] = AT(t);
            }
        }
        v[i] = t;
    }
    device AT *out = y + row * shape.ldy;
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
            out[c] = AT(v[i] * inv * gamma[c]);
        }
    }
}

#define NORM_W1024_AT(AT, SUFFIX)                                                                                    \
    template [[host_name("norm_residual_w1024" SUFFIX)]] [[kernel]] void norm_residual_kernel<1024, AT>(             \
        device const AT *x [[buffer(0)]], device const AT *residual [[buffer(1), function_constant(has_residual)]],   \
        device const float *gamma [[buffer(2)]], device const float *beta [[buffer(3), function_constant(has_beta)]], \
        device AT *y [[buffer(4)]], device AT *sum [[buffer(5), function_constant(write_sum)]],                       \
        constant NormShape &shape [[buffer(6)]], uint gid [[thread_position_in_grid]],                               \
        uint lane [[thread_index_in_simdgroup]]);

NORM_W1024_AT(float, "")
NORM_W1024_AT(half, "_f16")

// The sum of `value` over the threadgroup's WIDE_THREADS threads: a
// SIMD-group sum, the eight partials through threadgroup memory. Every
// thread of the threadgroup calls it, and `partial` is free again on return.
constant uint WIDE_THREADS = 256;
constant uint WIDE_SIMDGROUPS = WIDE_THREADS / 32;

static inline float threadgroup_sum(float value, threadgroup float *partial, uint sg, uint lane) {
    value = simd_sum(value);
    if (lane == 0) {
        partial[sg] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
#pragma clang loop unroll(full)
    for (uint g = 0; g < WIDE_SIMDGROUPS; g++) {
        total += partial[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// One threadgroup of WIDE_THREADS per row (the header). The operands and the
// function constants are those of norm_residual_kernel.
template <uint MAXW, typename AT>
[[kernel]] void norm_residual_wide_kernel(device const AT *x [[buffer(0)]],
                                          device const AT *residual [[buffer(1), function_constant(has_residual)]],
                                          device const float *gamma [[buffer(2)]],
                                          device const float *beta [[buffer(3), function_constant(has_beta)]],
                                          device AT *y [[buffer(4)]],
                                          device AT *sum [[buffer(5), function_constant(write_sum)]],
                                          constant NormShape &shape [[buffer(6)]],
                                          uint row [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint sg [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint PER_THREAD = MAXW / WIDE_THREADS;
    threadgroup float partial[WIDE_SIMDGROUPS];
    // The row is the threadgroup's, so the return is uniform and the
    // barriers below are reached by every thread or by none.
    if (row >= shape.rows) {
        return;
    }
    const uint width = shape.width;
    float v[PER_THREAD];
#pragma clang loop unroll(full)
    for (uint i = 0; i < PER_THREAD; i++) {
        uint c = tid + WIDE_THREADS * i;
        float t = 0.0f;
        if (c < width) {
            t = float(x[row * shape.ldx + c]);
            if (has_residual) {
                t += float(residual[row * shape.ldr + c]);
            }
            if (write_sum) {
                sum[row * shape.lds + c] = AT(t);
            }
        }
        v[i] = t;
    }
    device AT *out = y + row * shape.ldy;
    if (norm_kind == NORM_LAYER) {
        float total = 0.0f;
#pragma clang loop unroll(full)
        for (uint i = 0; i < PER_THREAD; i++) {
            total += v[i];
        }
        const float mean = threadgroup_sum(total, partial, sg, lane) / float(width);
        float squares = 0.0f;
#pragma clang loop unroll(full)
        for (uint i = 0; i < PER_THREAD; i++) {
            uint c = tid + WIDE_THREADS * i;
            if (c < width) {
                float d = v[i] - mean;
                squares += d * d;
            }
        }
        const float inv = 1.0f / sqrt(threadgroup_sum(squares, partial, sg, lane) / float(width) + shape.eps);
#pragma clang loop unroll(full)
        for (uint i = 0; i < PER_THREAD; i++) {
            uint c = tid + WIDE_THREADS * i;
            if (c < width) {
                out[c] = AT((v[i] - mean) * inv * gamma[c] + beta[c]);
            }
        }
        return;
    }
    float squares = 0.0f;
#pragma clang loop unroll(full)
    for (uint i = 0; i < PER_THREAD; i++) {
        squares += v[i] * v[i];
    }
    const float inv = 1.0f / sqrt(threadgroup_sum(squares, partial, sg, lane) / float(width) + shape.eps);
#pragma clang loop unroll(full)
    for (uint i = 0; i < PER_THREAD; i++) {
        uint c = tid + WIDE_THREADS * i;
        if (c < width) {
            out[c] = AT(v[i] * inv * gamma[c]);
        }
    }
}

// `Norm::WIDE_WIDTH` of runtime/src/gpu/routines/norm.rs names the same width.
#define NORM_WIDE_AT(AT, SUFFIX)                                                                                     \
    template [[host_name("norm_residual_wide_w8192" SUFFIX)]] [[kernel]] void norm_residual_wide_kernel<8192, AT>(   \
        device const AT *x [[buffer(0)]], device const AT *residual [[buffer(1), function_constant(has_residual)]],   \
        device const float *gamma [[buffer(2)]], device const float *beta [[buffer(3), function_constant(has_beta)]], \
        device AT *y [[buffer(4)]], device AT *sum [[buffer(5), function_constant(write_sum)]],                       \
        constant NormShape &shape [[buffer(6)]], uint row [[threadgroup_position_in_grid]],                          \
        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],                        \
        uint lane [[thread_index_in_simdgroup]]);

NORM_WIDE_AT(float, "")
NORM_WIDE_AT(half, "_f16")

// The pool_normalise routine: one vector per sequence of a packed batch, by
// mean, first-token (CLS) or last-token pooling over the sequence's rows, cut
// to the first `out_width` columns and, when asked, scaled to unit length;
// fp32. The runtime embeds this file behind common.metal and compiles it on
// the device (runtime/src/gpu/routines/pool.rs is the host side).
//
// Operands:
//   x        T × width             AT      buffer 0  (row stride ldx)
//   extents  sequences             Extent  buffer 1
//   y        sequences × out_width fp32    buffer 2  (row stride ldy)
//   shape                                  buffer 3  (PoolShape, set inline)
// The input's activation type AT is float or half (common.metal; the half
// instantiation carries the host-name suffix `_f16`); the output is always
// fp32, because it is what the caller reads back, and every sum runs in fp32.
// The mean is the sum over the rows divided by the length, the form of
// sentence-transformers' Pooling with mean tokens (its mask sum is the length
// here, because a packed batch has no padding). The cut precedes the
// normalisation, so a shortened vector is a unit vector as the publisher of
// the shortening prescribes (snowflake-arctic-embed-m-v2.0, model card). The
// normalisation is x / max(‖x‖, 1e-12), the form of torch's F.normalize, so
// a zero vector stays zero.
//
// Function constants:
//   0  pooling    0 mean, 1 first token, 2 last token
//   1  normalise  whether the output is scaled to unit length
//
// One threadgroup of 256 threads per sequence; thread t owns the columns
// t + 256 i in registers, sized by MAXW = 1024; the squared norm is reduced
// over the SIMD-groups through threadgroup memory.

constant uint pooling [[function_constant(0)]];
constant bool normalise [[function_constant(1)]];

constant uint POOL_MEAN = 0;
constant uint POOL_FIRST = 1;
constant uint POOL_LAST = 2;

struct PoolShape {
    uint sequences;
    uint width;
    uint out_width;
    uint ldx;
    uint ldy;
};

// The threads of one threadgroup, a kernel variant's tunable
// (runtime/src/gpu/variants.rs, whose M2 default this is); the host reads
// the same value from the library it compiled (`Pool::threads`).
#ifndef POOL_THREADS
#define POOL_THREADS 256
#endif

template <uint MAXW, typename AT>
[[kernel]] void pool_normalise_kernel(device const AT *x [[buffer(0)]],
                                      device const Extent *extents [[buffer(1)]],
                                      device float *y [[buffer(2)]],
                                      constant PoolShape &shape [[buffer(3)]],
                                      uint group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint THREADS = POOL_THREADS;
    constexpr uint PER_THREAD = MAXW / THREADS;
    constexpr uint SGS = THREADS / 32;
    threadgroup float partial[SGS];

    const Extent extent = extents[group];
    const uint out_width = shape.out_width;
    float acc[PER_THREAD];
#pragma clang loop unroll(full)
    for (uint i = 0; i < PER_THREAD; i++) {
        acc[i] = 0.0f;
    }
    if (pooling == POOL_MEAN) {
        for (uint r = 0; r < extent.length; r++) {
            device const AT *row = x + (extent.start + r) * shape.ldx;
#pragma clang loop unroll(full)
            for (uint i = 0; i < PER_THREAD; i++) {
                uint c = tid + THREADS * i;
                if (c < out_width) {
                    acc[i] += float(row[c]);
                }
            }
        }
        const float inv_length = 1.0f / float(extent.length);
#pragma clang loop unroll(full)
        for (uint i = 0; i < PER_THREAD; i++) {
            acc[i] *= inv_length;
        }
    } else {
        const uint index = (pooling == POOL_FIRST) ? 0 : extent.length - 1;
        device const AT *row = x + (extent.start + index) * shape.ldx;
#pragma clang loop unroll(full)
        for (uint i = 0; i < PER_THREAD; i++) {
            uint c = tid + THREADS * i;
            if (c < out_width) {
                acc[i] = float(row[c]);
            }
        }
    }

    float scale = 1.0f;
    if (normalise) {
        float squares = 0.0f;
#pragma clang loop unroll(full)
        for (uint i = 0; i < PER_THREAD; i++) {
            squares += acc[i] * acc[i];
        }
        squares = simd_sum(squares);
        if (lane == 0) {
            partial[sg] = squares;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
#pragma clang loop unroll(full)
        for (uint s = 0; s < SGS; s++) {
            total += partial[s];
        }
        scale = 1.0f / max(sqrt(total), 1e-12f);
    }
    device float *out = y + group * shape.ldy;
#pragma clang loop unroll(full)
    for (uint i = 0; i < PER_THREAD; i++) {
        uint c = tid + THREADS * i;
        if (c < out_width) {
            out[c] = acc[i] * scale;
        }
    }
}

// One instantiation per activation type; `Precision::suffix` of
// runtime/src/gpu/routines/mod.rs names the same suffixes.
#define POOL_W1024_AT(AT, SUFFIX)                                                                                    \
    template [[host_name("pool_normalise_w1024" SUFFIX)]] [[kernel]] void pool_normalise_kernel<1024, AT>(           \
        device const AT *x [[buffer(0)]], device const Extent *extents [[buffer(1)]], device float *y [[buffer(2)]],  \
        constant PoolShape &shape [[buffer(3)]], uint group [[threadgroup_position_in_grid]],                        \
        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],                        \
        uint lane [[thread_index_in_simdgroup]]);

POOL_W1024_AT(float, "")
POOL_W1024_AT(half, "_f16")

// The linear routine: y = x · Wᵀ + b with an optional fused activation, on
// SIMD-group matrix functions. The runtime embeds this file and compiles it on
// the device at run time (runtime/src/gpu/routines/linear.rs is the host side).
//
// Operands, all row-major with a row stride in elements:
//   x  M × K  fp32                 buffer 0
//   W  N × K  fp32, fp16 or bf16   buffer 1  (PyTorch's Linear layout: one row per output)
//   b  N      fp32                 buffer 2  (bound when has_bias)
//   y  M × N  fp32                 buffer 3
//   shape                          buffer 4  (LinearShape below, set inline)
// Activations are fp32 in this step: the plan starts every model in fp32 and
// switches fp16 on per model only where the closeness test still passes
// (step 32), so x and y are float and the products accumulate in float. A
// fp16 weight is widened to float on the way into threadgroup memory, which
// is exact; a bf16 weight is widened by placing its bits in the upper half of
// a float, which is exact as well. So every weight type computes the same
// float product and the CPU reference that widens the same bits sees only the
// summation order differ.
//
// Function constants, set when a pipeline is made:
//   0  weight_dtype   0 fp32, 1 fp16, 2 bf16
//   1  has_bias       whether buffer 2 is bound and added
//   2  activation     0 none, 1 GELU (erf form), 2 GELU (tanh form), 3 ReLU, 4 SiLU
//
// Tiles. A threadgroup computes one TM × TN tile of y, walking K in steps of
// TK: every thread helps stage a TM × TK slice of x and a TN × TK slice of W
// into threadgroup memory (zero beyond the edges of M, N and K, so an odd
// shape needs no padding of the operands), then each of the SGR × SGC
// SIMD-groups multiplies its (TM / SGR) × (TN / SGC) part out of 8 × 8
// fragments. A tile shape is a template instantiation with its own host name,
// `linear_<TM>x<TN>x<TK>_<SGR>x<SGC>`, because a function constant cannot
// size an array in the Metal Shading Language ("array size is not a constant
// expression", probed on 2026-11-12 with the compiler of macOS 27.2) and the
// staging and the fragment arrays are sized by the tile. The instantiated
// shapes stand at the end of this file; the host side measured them and
// records the figures (runtime/src/gpu/routines/linear.rs).
//
// Availability of the SIMD-group matrix functions on the M1's GPU family.
// The runtime admits the Apple7 family and later (metal_host.m). The
// functions used here, simdgroup_matrix, simdgroup_load, simdgroup_store and
// simdgroup_multiply_accumulate, are declared in the compiler's header
// metal_simdgroup_matrix under `#if defined(__HAVE_SIMDGROUP_MATRIX__)`, and
// metal_config defines that macro from `__METAL_VERSION__ == 230` on, in the
// macOS block of the file as well (Metal Shading Language 2.3, the version of
// macOS 11, which is the release that introduced the Apple7 family with the
// M1): /System/Library/PrivateFrameworks/GPUCompiler.framework/Versions/32023/
// Libraries/lib/clang/32023/include/metal/metal_simdgroup_matrix (line 10) and
// metal_config (the `__METAL_VERSION__ == 230` block under `__METAL_MACOS__`),
// read on 2026-11-12 on the compiler that Xcode 27.2 and macOS 27.2 install.
// The Metal Shading Language Specification states the same in its section
// "SIMD-Group Matrix Functions" (section 6.7 in versions 3.x), which lists the
// functions as available in Metal 2.3 and later on macOS and iOS for Apple
// GPUs; the feature's family floor is Apple7 in Apple's "Metal feature set
// tables" (the row "SIMD-group matrix multiply"). The SDK's MTLDevice.h on this
// machine declares MTLGPUFamilyApple7 (line 239). The first test of
// runtime/tests/kernel_linear.rs is the executable check: the pipeline
// compiles and the product agrees with the CPU references on this machine.
// The reference machine is an M2 Max (Apple8); an M1 was not available for
// this step, so the Apple7 floor rests on the headers and the specification.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint weight_dtype [[function_constant(0)]];
constant bool has_bias [[function_constant(1)]];
constant uint activation [[function_constant(2)]];

constant uint DTYPE_F32 = 0;
constant uint DTYPE_F16 = 1;
constant uint DTYPE_BF16 = 2;

constant uint ACT_NONE = 0;
constant uint ACT_GELU = 1;
constant uint ACT_GELU_TANH = 2;
constant uint ACT_RELU = 3;
constant uint ACT_SILU = 4;

// The shape and the strides of one product. `vector_loads` is 1 when the host
// side has checked that x and W may be read four elements at a time: their
// row strides are multiples of four and their buffer offsets of 16 bytes.
struct LinearShape {
    uint m;
    uint n;
    uint k;
    uint ldx;
    uint ldw;
    uint ldy;
    uint vector_loads;
};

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

static inline float apply_activation(float v) {
    if (activation == ACT_GELU) {
        return 0.5f * v * (1.0f + erf_approx(v * 0.70710678118654752f));
    }
    if (activation == ACT_GELU_TANH) {
        return 0.5f * v * (1.0f + tanh(0.79788456080286536f * (v + 0.044715f * v * v * v)));
    }
    if (activation == ACT_RELU) {
        return max(v, 0.0f);
    }
    if (activation == ACT_SILU) {
        return v / (1.0f + exp(-v));
    }
    return v;
}

// Four consecutive weights from element `index` on, widened to float. The
// pointer arithmetic is in bytes because the element size depends on the
// function constant.
static inline float4 load_weights4(device const uchar *w, uint index) {
    if (weight_dtype == DTYPE_F32) {
        return *(device const float4 *)(w + index * 4);
    }
    if (weight_dtype == DTYPE_F16) {
        return float4(*(device const half4 *)(w + index * 2));
    }
    ushort4 bits = *(device const ushort4 *)(w + index * 2);
    return as_type<float4>(uint4(bits) << 16);
}

static inline float load_weight(device const uchar *w, uint index) {
    if (weight_dtype == DTYPE_F32) {
        return ((device const float *)w)[index];
    }
    if (weight_dtype == DTYPE_F16) {
        return float(((device const half *)w)[index]);
    }
    return as_type<float>(uint(((device const ushort *)w)[index]) << 16);
}

// Stages ROWS × TK floats of x, rows `row0` on and columns `k0` on, into
// `dst` with a row stride of TK; zero where the source ends.
template <uint ROWS, uint TK, uint THREADS>
static inline void stage_x(threadgroup float *dst, device const float *x, uint row0, uint k0, uint rows, uint k,
                           uint ld, bool vector_loads, uint tid) {
    constexpr uint chunks_per_row = TK / 4;
    for (uint c = tid; c < ROWS * chunks_per_row; c += THREADS) {
        uint r = c / chunks_per_row;
        uint col = (c % chunks_per_row) * 4;
        uint gr = row0 + r;
        uint gk = k0 + col;
        float4 v = float4(0.0f);
        if (gr < rows) {
            if (vector_loads && gk + 4 <= k) {
                v = *(device const float4 *)(x + gr * ld + gk);
            } else {
                for (uint i = 0; i < 4; i++) {
                    if (gk + i < k) {
                        v[i] = x[gr * ld + gk + i];
                    }
                }
            }
        }
        threadgroup float *out = dst + r * TK + col;
        out[0] = v.x;
        out[1] = v.y;
        out[2] = v.z;
        out[3] = v.w;
    }
}

// The same for ROWS × TK weights, widened to float.
template <uint ROWS, uint TK, uint THREADS>
static inline void stage_w(threadgroup float *dst, device const uchar *w, uint row0, uint k0, uint rows, uint k,
                           uint ld, bool vector_loads, uint tid) {
    constexpr uint chunks_per_row = TK / 4;
    for (uint c = tid; c < ROWS * chunks_per_row; c += THREADS) {
        uint r = c / chunks_per_row;
        uint col = (c % chunks_per_row) * 4;
        uint gr = row0 + r;
        uint gk = k0 + col;
        float4 v = float4(0.0f);
        if (gr < rows) {
            if (vector_loads && gk + 4 <= k) {
                v = load_weights4(w, gr * ld + gk);
            } else {
                for (uint i = 0; i < 4; i++) {
                    if (gk + i < k) {
                        v[i] = load_weight(w, gr * ld + gk + i);
                    }
                }
            }
        }
        threadgroup float *out = dst + r * TK + col;
        out[0] = v.x;
        out[1] = v.y;
        out[2] = v.z;
        out[3] = v.w;
    }
}

// One threadgroup per TM × TN tile of y. The grid is tiles along N times the
// threadgroup size in x and tiles along M in y, so every threadgroup is full
// and the barriers hold.
template <uint TM, uint TN, uint TK, uint SGR, uint SGC>
[[kernel]] void linear_kernel(device const float *x [[buffer(0)]],
                              device const uchar *w [[buffer(1)]],
                              device const float *bias [[buffer(2), function_constant(has_bias)]],
                              device float *y [[buffer(3)]],
                              constant LinearShape &shape [[buffer(4)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint THREADS = 32 * SGR * SGC;
    constexpr uint FM = TM / SGR;
    constexpr uint FN = TN / SGC;
    constexpr uint FM8 = FM / 8;
    constexpr uint FN8 = FN / 8;
    constexpr uint STAGING = (TM + TN) * TK;
    constexpr uint SMEM = STAGING > TM * TN ? STAGING : TM * TN;
    static_assert(FM % 8 == 0 && FN % 8 == 0, "a SIMD-group's part of the tile is made of 8 x 8 fragments");
    static_assert(TK % 8 == 0, "the K step is a whole number of fragments");

    // The staging slices of x and W during the K loop; the finished tile of y
    // afterwards, when the slices are no longer read.
    threadgroup float smem[SMEM];
    threadgroup float *xs = smem;
    threadgroup float *ws = smem + TM * TK;

    const uint m0 = group.y * TM;
    const uint n0 = group.x * TN;
    const uint sg_row = (sg / SGC) * FM;
    const uint sg_col = (sg % SGC) * FN;
    const bool vector_loads = shape.vector_loads != 0;

    // Every loop over the fragments is unrolled in full, so that the fragment
    // arrays are indexed by constants and stay in registers; without the
    // pragma the 4 x 4 accumulators of a 32 x 32 part spilled and the tile ran
    // at a fifth of the speed.
    simdgroup_float8x8 acc[FM8][FN8];
#pragma clang loop unroll(full)
    for (uint i = 0; i < FM8; i++) {
#pragma clang loop unroll(full)
        for (uint j = 0; j < FN8; j++) {
            acc[i][j] = simdgroup_float8x8(0.0f);
        }
    }

    for (uint k0 = 0; k0 < shape.k; k0 += TK) {
        // The previous step's fragments are loaded before the slices change.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        stage_x<TM, TK, THREADS>(xs, x, m0, k0, shape.m, shape.k, shape.ldx, vector_loads, tid);
        stage_w<TN, TK, THREADS>(ws, w, n0, k0, shape.n, shape.k, shape.ldw, vector_loads, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (uint kk = 0; kk < TK; kk += 8) {
            simdgroup_float8x8 a[FM8];
            simdgroup_float8x8 b[FN8];
#pragma clang loop unroll(full)
            for (uint i = 0; i < FM8; i++) {
                simdgroup_load(a[i], xs, TK, ulong2(kk, sg_row + i * 8), false);
            }
            // W is staged as N rows of K; the transposed load yields the K × N fragment of Wᵀ.
#pragma clang loop unroll(full)
            for (uint j = 0; j < FN8; j++) {
                simdgroup_load(b[j], ws, TK, ulong2(kk, sg_col + j * 8), true);
            }
#pragma clang loop unroll(full)
            for (uint i = 0; i < FM8; i++) {
#pragma clang loop unroll(full)
                for (uint j = 0; j < FN8; j++) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
            }
        }
    }

    // The tile of y goes through threadgroup memory, because the layout of a
    // fragment over the threads of a SIMD-group is not specified.
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (uint i = 0; i < FM8; i++) {
#pragma clang loop unroll(full)
        for (uint j = 0; j < FN8; j++) {
            simdgroup_store(acc[i][j], smem, TN, ulong2(sg_col + j * 8, sg_row + i * 8), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < TM * TN; e += THREADS) {
        uint r = e / TN;
        uint c = e % TN;
        uint gm = m0 + r;
        uint gn = n0 + c;
        if (gm < shape.m && gn < shape.n) {
            float v = smem[r * TN + c];
            if (has_bias) {
                v += bias[gn];
            }
            y[gm * shape.ldy + gn] = apply_activation(v);
        }
    }
}

// The instantiated tiles. The host side names them by this pattern and
// `Tile::ALL` of runtime/src/gpu/routines/linear.rs lists the same shapes.
#define LINEAR_TILE(TM, TN, TK, SGR, SGC)                                                                            \
    template [[host_name("linear_" #TM "x" #TN "x" #TK "_" #SGR "x" #SGC)]] [[kernel]] void                           \
    linear_kernel<TM, TN, TK, SGR, SGC>(device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],     \
                                        device const float *bias [[buffer(2), function_constant(has_bias)]],         \
                                        device float *y [[buffer(3)]], constant LinearShape &shape [[buffer(4)]],     \
                                        uint2 group [[threadgroup_position_in_grid]],                                 \
                                        uint tid [[thread_index_in_threadgroup]],                                     \
                                        uint sg [[simdgroup_index_in_threadgroup]]);

LINEAR_TILE(32, 32, 32, 2, 2)
LINEAR_TILE(32, 64, 32, 2, 2)
LINEAR_TILE(64, 32, 32, 2, 2)
LINEAR_TILE(64, 64, 16, 2, 2)
LINEAR_TILE(64, 64, 32, 2, 2)
LINEAR_TILE(64, 64, 32, 4, 2)

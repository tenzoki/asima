// The gated_mlp routine: y = act(x · Wgᵀ) · (x · Wuᵀ), the gate and up
// products of a decoder's gated feed-forward block with the activation on
// the gate and the element-wise product, in one dispatch (plan step 41; the
// Qwen3, Mistral and Qwen3.5 decoders all have this block, `SiLU` on the
// gate). The down product that follows stays a `linear` dispatch: fusing it
// in would need the whole row of the intermediate before any output column
// can start, which at an intermediate width of 3 072 (Qwen3) or 12 288
// (Qwen3.5) is either a recomputation of the gate and up products per output
// tile or an accumulator of rows × width floats per threadgroup, and neither
// fits the 32 KiB of threadgroup memory or the registers. The runtime embeds
// this file behind common.metal and linear_common.metal and compiles it on
// the device (runtime/src/gpu/routines/mlp.rs is the host side).
//
// Operands, all row-major with a row stride in elements:
//   x   M × K  AT                     buffer 0
//   Wg  N × K  fp32, fp16 or bf16     buffer 1  (the gate weight, PyTorch's Linear layout)
//   Wu  N × K  the same type          buffer 2  (the up weight, the same layout and stride)
//   y   M × N  AT                     buffer 3
//   shape                             buffer 4  (GatedMlpShape below, set inline)
// The activation type AT is float or half (common.metal; the half
// instantiation carries the host-name suffix `_f16`). Neither product has a
// bias: none of the three decoders' gate or up projections carries one.
//
// Function constants (declared in linear_common.metal):
//   0  weight_format  0 fp32, 1 fp16, 2 bf16, the type of both weights
//   1  has_bias       not read; the host side sets it false
//   2  activation     the ACT_* of common.metal applied to the gate product
//
// The tile scheme is linear.metal's: a threadgroup computes one TM × TN tile
// of y, walking K in steps of TK, and stages the x slice once for both
// weights, so x is read once where two `linear` dispatches read it twice and
// the gate output is never written and read back. Each SIMD-group keeps two
// sets of accumulators, one per product; after the K loop the two are
// combined fragment by fragment through `thread_elements`, which exposes the
// two elements a lane holds of a fragment in a layout that is the same for
// every fragment of one shape (the `widen` helper of common.metal rests on
// the same fact), so the element-wise product needs no trip through
// threadgroup memory. The result tile then goes through threadgroup memory
// as in `tile_product`. The staging region holds (TM + 2 TN) × TK values of
// the staging type, 24 KiB on the 64 × 64 × 32 tile in float; the two
// instantiated tiles are the two `Tile::for_shape` of the host side picks,
// `gated_mlp_32x32x32_2x2` and `gated_mlp_64x64x32_4x2`.
//
// The measurement that keeps this kernel over two `linear` dispatches and
// the in-place `gated_activation` stands in runtime/src/gpu/routines/mlp.rs.

struct GatedMlpShape {
    uint m;
    uint n;
    uint k;
    uint ldx;
    uint ldw;
    uint ldy;
    uint vector_loads;
};

// The floats of threadgroup memory one gated tile needs: the x slice and the
// two weight slices during the K loop, the finished tile of y afterwards.
template <uint TM, uint TN, uint TK, typename ST>
constexpr uint gated_tile_smem_floats() {
    constexpr uint staging = (TM + 2 * TN) * TK * sizeof(ST) / sizeof(float);
    return staging > TM * TN ? staging : TM * TN;
}

template <uint TM, uint TN, uint TK, uint SGR, uint SGC, typename ST = float, typename AT>
static inline void gated_tile_product(device const AT *x, const thread DenseWeights &gate,
                                      const thread DenseWeights &up, device AT *y, uint m, uint n, uint k, uint ldx,
                                      uint ldy, bool x_vector_loads, threadgroup float *smem, uint2 group, uint tid,
                                      uint sg) {
    constexpr uint THREADS = 32 * SGR * SGC;
    constexpr uint FM = TM / SGR;
    constexpr uint FN = TN / SGC;
    constexpr uint FM8 = FM / 8;
    constexpr uint FN8 = FN / 8;
    static_assert(FM % 8 == 0 && FN % 8 == 0, "a SIMD-group's part of the tile is made of 8 x 8 fragments");
    static_assert(TK % 8 == 0, "the K step is a whole number of fragments");

    threadgroup ST *xs = (threadgroup ST *)smem;
    threadgroup ST *gs = xs + TM * TK;
    threadgroup ST *us = gs + TN * TK;

    const uint m0 = group.y * TM;
    const uint n0 = group.x * TN;
    const uint sg_row = (sg / SGC) * FM;
    const uint sg_col = (sg % SGC) * FN;

    simdgroup_float8x8 acc_g[FM8][FN8];
    simdgroup_float8x8 acc_u[FM8][FN8];
#pragma clang loop unroll(full)
    for (uint i = 0; i < FM8; i++) {
#pragma clang loop unroll(full)
        for (uint j = 0; j < FN8; j++) {
            acc_g[i][j] = simdgroup_float8x8(0.0f);
            acc_u[i][j] = simdgroup_float8x8(0.0f);
        }
    }

    for (uint k0 = 0; k0 < k; k0 += TK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        stage_x<TM, TK, THREADS>(xs, x, m0, k0, m, k, ldx, x_vector_loads, tid);
        gate.template stage<TN, TK, THREADS>(gs, n0, k0, n, k, tid);
        up.template stage<TN, TK, THREADS>(us, n0, k0, n, k, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (uint kk = 0; kk < TK; kk += 8) {
            simdgroup_float8x8 a[FM8];
#pragma clang loop unroll(full)
            for (uint i = 0; i < FM8; i++) {
                simdgroup_matrix<ST, 8, 8> staged;
                simdgroup_load(staged, xs, TK, ulong2(kk, sg_row + i * 8), false);
                a[i] = widen(staged);
            }
#pragma clang loop unroll(full)
            for (uint j = 0; j < FN8; j++) {
                simdgroup_matrix<ST, 8, 8> staged;
                simdgroup_load(staged, gs, TK, ulong2(kk, sg_col + j * 8), true);
                simdgroup_float8x8 bg = widen(staged);
                simdgroup_load(staged, us, TK, ulong2(kk, sg_col + j * 8), true);
                simdgroup_float8x8 bu = widen(staged);
#pragma clang loop unroll(full)
                for (uint i = 0; i < FM8; i++) {
                    simdgroup_multiply_accumulate(acc_g[i][j], a[i], bg, acc_g[i][j]);
                    simdgroup_multiply_accumulate(acc_u[i][j], a[i], bu, acc_u[i][j]);
                }
            }
        }
    }

    // act(gate) · up, lane by lane over the two elements a lane holds of
    // each fragment (header), then the tile through threadgroup memory.
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (uint i = 0; i < FM8; i++) {
#pragma clang loop unroll(full)
        for (uint j = 0; j < FN8; j++) {
            simdgroup_float8x8 r;
            r.thread_elements()[0] =
                apply_activation(acc_g[i][j].thread_elements()[0]) * acc_u[i][j].thread_elements()[0];
            r.thread_elements()[1] =
                apply_activation(acc_g[i][j].thread_elements()[1]) * acc_u[i][j].thread_elements()[1];
            simdgroup_store(r, smem, TN, ulong2(sg_col + j * 8, sg_row + i * 8), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < TM * TN; e += THREADS) {
        uint r = e / TN;
        uint c = e % TN;
        uint gm = m0 + r;
        uint gn = n0 + c;
        if (gm < m && gn < n) {
            y[gm * ldy + gn] = AT(smem[r * TN + c]);
        }
    }
}

// One threadgroup per TM × TN tile of y.
template <uint TM, uint TN, uint TK, uint SGR, uint SGC, typename AT>
[[kernel]] void gated_mlp_kernel(device const AT *x [[buffer(0)]],
                                 device const uchar *w_gate [[buffer(1)]],
                                 device const uchar *w_up [[buffer(2)]],
                                 device AT *y [[buffer(3)]],
                                 constant GatedMlpShape &shape [[buffer(4)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
    typedef typename staging<AT>::type ST;
    threadgroup float smem[gated_tile_smem_floats<TM, TN, TK, ST>()];
    const bool vector_loads = shape.vector_loads != 0;
    const DenseWeights gate = {w_gate, shape.ldw, vector_loads};
    const DenseWeights up = {w_up, shape.ldw, vector_loads};
    gated_tile_product<TM, TN, TK, SGR, SGC, ST>(x, gate, up, y, shape.m, shape.n, shape.k, shape.ldx, shape.ldy,
                                                 vector_loads, smem, group, tid, sg);
}

// The instantiated tiles, each for float and for half activations;
// `GatedMlp::TILES` of runtime/src/gpu/routines/mlp.rs lists the same shapes
// and `Precision::suffix` the same suffixes.
#define GATED_MLP_TILE_AT(TM, TN, TK, SGR, SGC, AT, SUFFIX)                                                          \
    template [[host_name("gated_mlp_" #TM "x" #TN "x" #TK "_" #SGR "x" #SGC SUFFIX)]] [[kernel]] void                 \
    gated_mlp_kernel<TM, TN, TK, SGR, SGC, AT>(device const AT *x [[buffer(0)]],                                     \
                                               device const uchar *w_gate [[buffer(1)]],                             \
                                               device const uchar *w_up [[buffer(2)]], device AT *y [[buffer(3)]],   \
                                               constant GatedMlpShape &shape [[buffer(4)]],                          \
                                               uint2 group [[threadgroup_position_in_grid]],                         \
                                               uint tid [[thread_index_in_threadgroup]],                             \
                                               uint sg [[simdgroup_index_in_threadgroup]]);
#define GATED_MLP_TILE(TM, TN, TK, SGR, SGC)                                                                         \
    GATED_MLP_TILE_AT(TM, TN, TK, SGR, SGC, float, "")                                                               \
    GATED_MLP_TILE_AT(TM, TN, TK, SGR, SGC, half, "_f16")

GATED_MLP_TILE(32, 32, 32, 2, 2)
GATED_MLP_TILE(32, 32, 16, 2, 2)
GATED_MLP_TILE(64, 64, 32, 4, 2)
GATED_MLP_TILE(64, 64, 16, 4, 2)

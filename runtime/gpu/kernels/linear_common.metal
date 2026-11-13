// Helpers shared by the two product routines, linear.metal (dense weights)
// and qlinear.metal (group-quantised weights, and the vector form for every
// weight format). The host side puts this file behind common.metal and in
// front of either kernel source; nothing here is a kernel.
//
// What is shared: the three function constants of a product pipeline, the
// fused activation, the staging of the x slice, the dense weight loads, and
// the whole tile body of the matrix form (`tile_product`), which is
// templated over the weight stager so that the dense and the dequantising
// kernels differ in the staging of W and in nothing else. The tile scheme
// itself (TM × TN tiles, a K step of TK, SGR × SGC SIMD-groups of 8 × 8
// fragments) is described in the header of linear.metal, which measured it.
//
// Function constants, set when a pipeline is made:
//   0  weight_format  0 fp32, 1 fp16, 2 bf16 (the DTYPE_* of common.metal);
//                     qlinear.metal adds 4 and 8 for its code widths
//   1  has_bias       whether the bias buffer is bound and added
//   2  activation     0 none, 1 GELU (erf form), 2 GELU (tanh form), 3 ReLU, 4 SiLU,
//                     5 tanh (the dense stage of a sequence-classification head)

constant uint weight_format [[function_constant(0)]];
constant bool has_bias [[function_constant(1)]];
constant uint activation [[function_constant(2)]];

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
    if (activation == ACT_TANH) {
        return tanh(v);
    }
    return v;
}

// Four consecutive dense weights from element `index` on, widened to float.
// The pointer arithmetic is in bytes because the element size depends on the
// function constant.
static inline float4 load_weights4(device const uchar *w, uint index) {
    if (weight_format == DTYPE_F32) {
        return *(device const float4 *)(w + index * 4);
    }
    if (weight_format == DTYPE_F16) {
        return float4(*(device const half4 *)(w + index * 2));
    }
    ushort4 bits = *(device const ushort4 *)(w + index * 2);
    return as_type<float4>(uint4(bits) << 16);
}

static inline float load_weight(device const uchar *w, uint index) {
    return load_element(w, index, weight_format);
}

// Stages ROWS × TK values of x (float or half), rows `row0` on and columns
// `k0` on, into `dst` of the staging type ST with a row stride of TK; zero
// where the source ends.
template <uint ROWS, uint TK, uint THREADS, typename ST, typename AT>
static inline void stage_x(threadgroup ST *dst, device const AT *x, uint row0, uint k0, uint rows, uint k, uint ld,
                           bool vector_loads, uint tid) {
    constexpr uint chunks_per_row = TK / 4;
    for (uint c = tid; c < ROWS * chunks_per_row; c += THREADS) {
        uint r = c / chunks_per_row;
        uint col = (c % chunks_per_row) * 4;
        uint gr = row0 + r;
        uint gk = k0 + col;
        float4 v = float4(0.0f);
        if (gr < rows) {
            if (vector_loads && gk + 4 <= k) {
                v = float4(*(device const vec<AT, 4> *)(x + gr * ld + gk));
            } else {
                for (uint i = 0; i < 4; i++) {
                    if (gk + i < k) {
                        v[i] = float(x[gr * ld + gk + i]);
                    }
                }
            }
        }
        threadgroup ST *out = dst + r * TK + col;
        out[0] = ST(v.x);
        out[1] = ST(v.y);
        out[2] = ST(v.z);
        out[3] = ST(v.w);
    }
}

// Dense weights, N rows of K at a row stride of `ld` elements: the stager of
// linear.metal's kernel.
struct DenseWeights {
    device const uchar *w;
    uint ld;
    bool vector_loads;

    // Stages ROWS × TK weights, rows `row0` on and columns `k0` on, in the
    // staging type ST (a fp16 weight staged as half is exact), zero where
    // the source ends.
    template <uint ROWS, uint TK, uint THREADS, typename ST>
    void stage(threadgroup ST *dst, uint row0, uint k0, uint rows, uint k, uint tid) const thread {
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
            threadgroup ST *out = dst + r * TK + col;
            out[0] = ST(v.x);
            out[1] = ST(v.y);
            out[2] = ST(v.z);
            out[3] = ST(v.w);
        }
    }
};

// The floats of threadgroup memory one tile needs: the staging slices of x
// and W during the K loop (in the staging type ST, so half as many floats
// when ST is half), the finished tile of y afterwards in float, when the
// slices are no longer read. The kernel declares the array (the shading
// language allows a threadgroup variable in a kernel alone) and hands it in.
template <uint TM, uint TN, uint TK, typename ST>
constexpr uint tile_smem_floats() {
    constexpr uint staging = (TM + TN) * TK * sizeof(ST) / sizeof(float);
    return staging > TM * TN ? staging : TM * TN;
}

// One TM × TN tile of y = x · Wᵀ + b for the threadgroup `group`, with the
// weights staged by `weights` into `smem` of `tile_smem_floats` floats. The
// grid is tiles along N times the threadgroup size in x and tiles along M
// in y, so every threadgroup is full and the barriers hold. x and y share
// the activation type AT (float or half, common.metal); the slices are
// staged in ST (`staging<AT>::type`; float unless the caller says
// otherwise, which the dequantising form does not) and the products
// accumulate in float either way.
template <uint TM, uint TN, uint TK, uint SGR, uint SGC, typename ST = float, typename W, typename AT>
static inline void tile_product(device const AT *x, const thread W &weights, device const float *bias, device AT *y,
                                uint m, uint n, uint k, uint ldx, uint ldy, bool x_vector_loads,
                                threadgroup float *smem, uint2 group, uint tid, uint sg) {
    constexpr uint THREADS = 32 * SGR * SGC;
    constexpr uint FM = TM / SGR;
    constexpr uint FN = TN / SGC;
    constexpr uint FM8 = FM / 8;
    constexpr uint FN8 = FN / 8;
    static_assert(FM % 8 == 0 && FN % 8 == 0, "a SIMD-group's part of the tile is made of 8 x 8 fragments");
    static_assert(TK % 8 == 0, "the K step is a whole number of fragments");

    // The staging slices alias the front of the float array; the y tile
    // takes the whole of it after the K loop.
    threadgroup ST *xs = (threadgroup ST *)smem;
    threadgroup ST *ws = xs + TM * TK;

    const uint m0 = group.y * TM;
    const uint n0 = group.x * TN;
    const uint sg_row = (sg / SGC) * FM;
    const uint sg_col = (sg % SGC) * FN;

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

    for (uint k0 = 0; k0 < k; k0 += TK) {
        // The previous step's fragments are loaded before the slices change.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        stage_x<TM, TK, THREADS>(xs, x, m0, k0, m, k, ldx, x_vector_loads, tid);
        weights.template stage<TN, TK, THREADS>(ws, n0, k0, n, k, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (uint kk = 0; kk < TK; kk += 8) {
            simdgroup_float8x8 a[FM8];
            simdgroup_float8x8 b[FN8];
#pragma clang loop unroll(full)
            for (uint i = 0; i < FM8; i++) {
                simdgroup_matrix<ST, 8, 8> staged;
                simdgroup_load(staged, xs, TK, ulong2(kk, sg_row + i * 8), false);
                a[i] = widen(staged);
            }
            // W is staged as N rows of K; the transposed load yields the K × N fragment of Wᵀ.
#pragma clang loop unroll(full)
            for (uint j = 0; j < FN8; j++) {
                simdgroup_matrix<ST, 8, 8> staged;
                simdgroup_load(staged, ws, TK, ulong2(kk, sg_col + j * 8), true);
                b[j] = widen(staged);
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
        if (gm < m && gn < n) {
            float v = smem[r * TN + c];
            if (has_bias) {
                v += bias[gn];
            }
            y[gm * ldy + gn] = AT(apply_activation(v));
        }
    }
}

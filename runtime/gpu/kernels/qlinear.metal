// The qlinear routine: y = x · Wᵀ + b with an optional fused activation on
// group-quantised weights, in a vector form (M = 1, the decoding step) and a
// matrix form (M > 1, the prompt pass). The runtime embeds this file behind
// common.metal and linear_common.metal and compiles it on the device
// (runtime/src/gpu/routines/qlinear.rs is the host side).
//
// Weight layout (the plan's `## Data Structures`, "Compressed weights",
// with the details the plan leaves open settled here). A weight matrix W of
// N rows (one per output) and K columns (the input dimension) is cut along
// K into groups of 64 consecutive values. Per group one fp16 scale s and one
// fp16 offset o, and per weight an unsigned code q of 4 or 8 bits, such that
//   w = s · q + o.
// The codes of a row are packed little-endian along K: at 8 bits one byte
// per code; at 4 bits code 2j in the low nibble of byte j and code 2j + 1 in
// the high nibble, so that code i of a 32-bit word read from the row lies at
// bits 4 i (8 i at 8 bits). A row holds ceil(K / 64) whole groups; the codes
// of a last, partial group beyond K are zero and are never multiplied. The
// group parameters are one 32-bit word per (row, group), row-major with
// ceil(K / 64) words per row: the scale in the low 16 bits, the offset in
// the high 16 bits, so that one load yields the pair as a half2.
//   codes   N × ceil(K / 64) × 64 × bits / 8 bytes   buffer 1
//   params  N × ceil(K / 64) words                    buffer 2
// Why this form and not a symmetric one with a zero point: it is the affine
// form MLX's `mx.quantize` writes (w = scale · q + bias, group size 64, 4 or
// 8 bits), the one the baseline's q4_g64 and q8_g64 rungs were measured
// with, so the closeness figures of those rungs (steps 15 and 17) predict
// what asirl's own conversion of step 54 will reach at the same bits; a
// symmetric form at 4 bits wastes one of sixteen levels on the sign. Why
// fp16 and not bf16 for the parameters: the groups' scales and offsets of a
// bf16 model lie inside fp16's range (|w| < 65 504, and a scale below
// 2^-24 is a group of equal values, whose scale is zero), and fp16's ten
// mantissa bits resolve a scale to one part in 1 024 where bf16's seven
// would resolve it to one in 128, so the rounding of the parameters stays
// well below the rounding of the codes (half a step: one part in 30 of the
// group's range at 4 bits). 4.5 bits per weight at 4 bits, 8.5 at 8.
//
// Dequantisation is exact in float: s · q is a product of an 11-bit
// significand and an integer below 256, at most 19 bits, so the fused or the
// separate multiply-add gives the same float. The CPU reference
// (runtime/src/gpu/reference.rs, `dequantise`) computes the same weights, and
// a test against it sees only the summation order differ.
//
// Operands beside the weights, row-major with a row stride in elements:
//   x       M × K   fp32   buffer 0
//   bias    N       fp32   buffer 3  (bound when has_bias)
//   y       M × N   fp32   buffer 4
//   shape                  buffer 5  (QLinearShape below, set inline)
// Activations are fp32, as in linear.metal.
//
// Function constants (linear_common.metal): 0 weight_format, which here is
// 4 or 8 for the code width, or 0, 1, 2 for dense fp32, fp16 or bf16 weights
// in the vector form (one row-major N × K table, the layout of linear.metal),
// so that the decoding step of a model at every weight size runs the same
// kernel; 1 has_bias; 2 activation.
//
// The vector form, `qlinear_vector_r<R>`. M = 1: one row of x against every
// row of W, memory-bound, each weight read once. A SIMD-group takes R rows
// of W at once and four SIMD-groups make a threadgroup; lane l reads 16
// bytes of each of its rows per step (32 codes at 4 bits, 16 at 8 bits, 8
// dense 16-bit weights, 4 fp32), so the 32 lanes read 512 consecutive bytes
// of a row per step and walk the rows in steps of that size. The lane loads
// the matching chunk of x once per step and uses it for all R rows, which
// is what R is for: at 4 bits a lane's 16 bytes of codes need 32 values of
// x, eight 16-byte loads against one, and with one row per SIMD-group the
// kernel issued loads of x faster than the memory system delivered codes
// (R = 1 below). A lane's 16 bytes lie inside one group, so per row and
// step it loads the group's (scale, offset) once and accumulates Σ q·x, then
// adds scale · Σ q·x + offset · Σ x, Σ x being the same for every row: two
// multiply-adds per row and step instead of one per weight. The lanes'
// partial sums are reduced with simd_sum, and lane 0 adds the bias and
// applies the activation. The tail of a row whose K is no multiple of the
// step is taken with masked scalar loads. The host side measured R on the
// reference machine and records the figures (runtime/src/gpu/routines/qlinear.rs).
//
// The matrix form, `qlinear_<TM>x<TN>x<TK>_<SGR>x<SGC>`, is the tile body
// of linear_common.metal (`tile_product`) with the dequantising stager
// `QuantWeights` in place of the dense one: every thread dequantises four
// consecutive codes of one row into the staged TN × TK slice, from which the
// SIMD-group matrix functions multiply as linear.metal does. The weights
// are read once per M tile, as in linear; the dequantisation costs a
// 16-bit or 32-bit load, a parameter load (cached: the same word serves 16
// chunks) and four multiply-adds per chunk. Two tiles are instantiated, the
// two `Tile::for_shape` of linear.rs picks between.

constant uint QFORMAT_Q4 = 4;
constant uint QFORMAT_Q8 = 8;
constant uint GROUP = 64;
constant bool is_quantised = weight_format == QFORMAT_Q4 || weight_format == QFORMAT_Q8;

// The SIMD-groups of one threadgroup of the vector form.
constant uint VECTOR_SIMDGROUPS = 4;

// The shape of one product. `groups` is ceil(k / 64), the groups per row of
// the codes and the words per row of the parameters (unused for dense
// weights). `x_vector_loads` is 1 when x may be read four elements at a
// time, `w_vector_loads` when a dense W may be read sixteen bytes at a time
// (a quantised row always may: its stride is a multiple of 32 bytes).
struct QLinearShape {
    uint m;
    uint n;
    uint k;
    uint groups;
    uint ldx;
    uint ldy;
    uint x_vector_loads;
    uint w_vector_loads;
};

// The bytes of one row of codes.
static inline ulong code_row_bytes(uint groups) {
    return ulong(groups) * (GROUP * weight_format / 8);
}

// The scale and the offset of a group, as the word packs them.
static inline float2 group_params(device const uint *params, uint index) {
    half2 pair = as_type<half2>(params[index]);
    return float2(pair);
}

// Group-quantised weights, N rows of `groups` groups: the stager of the
// matrix form.
struct QuantWeights {
    device const uchar *codes;
    device const uint *params;
    uint groups;

    // Stages ROWS × TK dequantised weights, rows `row0` on and columns `k0`
    // on, zero where the row ends. A chunk of four codes never crosses a
    // group (64 is a multiple of 4) and k0 is a multiple of TK.
    template <uint ROWS, uint TK, uint THREADS>
    void stage(threadgroup float *dst, uint row0, uint k0, uint rows, uint k, uint tid) const thread {
        constexpr uint chunks_per_row = TK / 4;
        for (uint c = tid; c < ROWS * chunks_per_row; c += THREADS) {
            uint r = c / chunks_per_row;
            uint col = (c % chunks_per_row) * 4;
            uint gr = row0 + r;
            uint gk = k0 + col;
            float4 v = float4(0.0f);
            if (gr < rows && gk < k) {
                float2 p = group_params(params, gr * groups + gk / GROUP);
                device const uchar *row = codes + ulong(gr) * code_row_bytes(groups);
                uint4 q;
                if (weight_format == QFORMAT_Q4) {
                    uint bits = *(device const ushort *)(row + gk / 2);
                    q = uint4(bits & 15u, (bits >> 4) & 15u, (bits >> 8) & 15u, (bits >> 12) & 15u);
                } else {
                    uint bits = *(device const uint *)(row + gk);
                    q = uint4(bits & 255u, (bits >> 8) & 255u, (bits >> 16) & 255u, (bits >> 24) & 255u);
                }
                v = float4(q) * p.x + p.y;
                for (uint i = 0; i < 4; i++) {
                    if (gk + i >= k) {
                        v[i] = 0.0f;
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
};

// CHUNK consecutive values of x from `index` on into `out`, zero beyond k:
// vector loads when the host side allowed them and the chunk lies inside
// k, scalar loads otherwise.
template <uint CHUNK>
static inline void load_x_chunk(thread float *out, device const float *x, uint index, uint k, bool vector_loads) {
    if (vector_loads && index + CHUNK <= k) {
#pragma clang loop unroll(full)
        for (uint j = 0; j < CHUNK / 4; j++) {
            float4 v = *(device const float4 *)(x + index + 4 * j);
            out[4 * j] = v.x;
            out[4 * j + 1] = v.y;
            out[4 * j + 2] = v.z;
            out[4 * j + 3] = v.w;
        }
        return;
    }
#pragma clang loop unroll(full)
    for (uint i = 0; i < CHUNK; i++) {
        out[i] = (index + i < k) ? x[index + i] : 0.0f;
    }
}

// Code i of a 16-byte chunk of codes, CHUNK = 32 at 4 bits, 16 at 8.
template <uint CHUNK>
static inline float code_at(uint4 packed, uint i) {
    if (CHUNK == 32) {
        return float((packed[i / 8] >> (4 * (i % 8))) & 15u);
    }
    return float((packed[i / 4] >> (8 * (i % 4))) & 255u);
}

// The R rows `row0` on of the vector form on quantised weights, CHUNK codes
// per lane and step (the header).
template <uint R, uint CHUNK>
static inline void vector_rows_quantised(device const float *x, device const uchar *w, device const uint *params,
                                         constant QLinearShape &shape, uint row0, uint lane, thread float *acc) {
    constexpr uint STEP = 32 * CHUNK;
    const uint k = shape.k;
    const bool x_vector = shape.x_vector_loads != 0;
    // A row beyond n reads row0's bytes, which exist, and is never written.
    device const uchar *crow[R];
    device const uint *prow[R];
#pragma clang loop unroll(full)
    for (uint r = 0; r < R; r++) {
        uint row = min(row0 + r, shape.n - 1);
        crow[r] = w + ulong(row) * code_row_bytes(shape.groups);
        prow[r] = params + row * shape.groups;
    }
    float xv[CHUNK];
    for (uint k0 = lane * CHUNK; k0 < k; k0 += STEP) {
        load_x_chunk<CHUNK>(xv, x, k0, k, x_vector);
        float sx = 0.0f;
#pragma clang loop unroll(full)
        for (uint i = 0; i < CHUNK; i++) {
            sx += xv[i];
        }
        const uint g = k0 / GROUP;
        const ulong byte = ulong(k0) * (CHUNK == 32 ? 4 : 8) / 8;
#pragma clang loop unroll(full)
        for (uint r = 0; r < R; r++) {
            float2 p = group_params(prow[r], g);
            uint4 packed = *(device const uint4 *)(crow[r] + byte);
            float sq = 0.0f;
#pragma clang loop unroll(full)
            for (uint i = 0; i < CHUNK; i++) {
                // Codes beyond k are zero in the layout and x beyond k was
                // loaded as zero, so the tail needs no mask here.
                sq += code_at<CHUNK>(packed, i) * xv[i];
            }
            acc[r] += p.x * sq + p.y * sx;
        }
    }
}

// The R rows `row0` on of the vector form on dense weights, CHUNK weights
// per lane and step: 8 at 16 bits, 4 at fp32.
template <uint R, uint CHUNK>
static inline void vector_rows_dense(device const float *x, device const uchar *w, constant QLinearShape &shape,
                                     uint row0, uint lane, thread float *acc) {
    constexpr uint STEP = 32 * CHUNK;
    const uint k = shape.k;
    const bool x_vector = shape.x_vector_loads != 0;
    const bool w_vector = shape.w_vector_loads != 0;
    uint row_start[R];
#pragma clang loop unroll(full)
    for (uint r = 0; r < R; r++) {
        row_start[r] = min(row0 + r, shape.n - 1) * k;
    }
    float xv[CHUNK];
    for (uint k0 = lane * CHUNK; k0 < k; k0 += STEP) {
        load_x_chunk<CHUNK>(xv, x, k0, k, x_vector);
        const bool full = w_vector && k0 + CHUNK <= k;
#pragma clang loop unroll(full)
        for (uint r = 0; r < R; r++) {
            float sum = 0.0f;
            if (full) {
#pragma clang loop unroll(full)
                for (uint j = 0; j < CHUNK / 4; j++) {
                    float4 wv = load_weights4(w, row_start[r] + k0 + 4 * j);
                    sum += wv.x * xv[4 * j] + wv.y * xv[4 * j + 1] + wv.z * xv[4 * j + 2] + wv.w * xv[4 * j + 3];
                }
            } else {
#pragma clang loop unroll(full)
                for (uint i = 0; i < CHUNK; i++) {
                    if (k0 + i < k) {
                        sum += load_weight(w, row_start[r] + k0 + i) * xv[i];
                    }
                }
            }
            acc[r] += sum;
        }
    }
}

// R rows of W per SIMD-group, VECTOR_SIMDGROUPS SIMD-groups per threadgroup;
// see the header.
template <uint R>
[[kernel]] void qlinear_vector_kernel(device const float *x [[buffer(0)]],
                                      device const uchar *w [[buffer(1)]],
                                      device const uint *params [[buffer(2), function_constant(is_quantised)]],
                                      device const float *bias [[buffer(3), function_constant(has_bias)]],
                                      device float *y [[buffer(4)]],
                                      constant QLinearShape &shape [[buffer(5)]],
                                      uint group [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (group * VECTOR_SIMDGROUPS + sg) * R;
    if (row0 >= shape.n) {
        return;
    }
    float acc[R];
#pragma clang loop unroll(full)
    for (uint r = 0; r < R; r++) {
        acc[r] = 0.0f;
    }
    // The function constant folds every branch but one away.
    if (weight_format == QFORMAT_Q4) {
        vector_rows_quantised<R, 32>(x, w, params, shape, row0, lane, acc);
    } else if (weight_format == QFORMAT_Q8) {
        vector_rows_quantised<R, 16>(x, w, params, shape, row0, lane, acc);
    } else if (weight_format == DTYPE_F32) {
        vector_rows_dense<R, 4>(x, w, shape, row0, lane, acc);
    } else {
        vector_rows_dense<R, 8>(x, w, shape, row0, lane, acc);
    }
#pragma clang loop unroll(full)
    for (uint r = 0; r < R; r++) {
        float total = simd_sum(acc[r]);
        uint row = row0 + r;
        if (lane == 0 && row < shape.n) {
            if (has_bias) {
                total += bias[row];
            }
            y[row] = apply_activation(total);
        }
    }
}

// One threadgroup per TM × TN tile of y (`tile_product` of linear_common.metal).
template <uint TM, uint TN, uint TK, uint SGR, uint SGC>
[[kernel]] void qlinear_kernel(device const float *x [[buffer(0)]],
                               device const uchar *w [[buffer(1)]],
                               device const uint *params [[buffer(2)]],
                               device const float *bias [[buffer(3), function_constant(has_bias)]],
                               device float *y [[buffer(4)]],
                               constant QLinearShape &shape [[buffer(5)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float smem[tile_smem_floats<TM, TN, TK, float>()];
    const QuantWeights weights = {w, params, shape.groups};
    tile_product<TM, TN, TK, SGR, SGC>(x, weights, bias, y, shape.m, shape.n, shape.k, shape.ldx, shape.ldy,
                                       shape.x_vector_loads != 0, smem, group, tid, sg);
}

// The instantiated vector forms, by rows per SIMD-group; the host side
// names them `qlinear_vector_r<R>` and `VectorRows::ALL` of
// runtime/src/gpu/routines/qlinear.rs lists the same set.
#define QLINEAR_VECTOR(R)                                                                                            \
    template [[host_name("qlinear_vector_r" #R)]] [[kernel]] void qlinear_vector_kernel<R>(                         \
        device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],                                    \
        device const uint *params [[buffer(2), function_constant(is_quantised)]],                                   \
        device const float *bias [[buffer(3), function_constant(has_bias)]], device float *y [[buffer(4)]],         \
        constant QLinearShape &shape [[buffer(5)]], uint group [[threadgroup_position_in_grid]],                    \
        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]);

QLINEAR_VECTOR(1)
QLINEAR_VECTOR(2)
QLINEAR_VECTOR(4)

// The instantiated tiles of the matrix form, named as linear.metal names
// its tiles with the prefix `qlinear_`; `MATRIX_TILES` of the host side
// lists the same shapes.
#define QLINEAR_TILE(TM, TN, TK, SGR, SGC)                                                                           \
    template [[host_name("qlinear_" #TM "x" #TN "x" #TK "_" #SGR "x" #SGC)]] [[kernel]] void                          \
    qlinear_kernel<TM, TN, TK, SGR, SGC>(device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],    \
                                         device const uint *params [[buffer(2)]],                                    \
                                         device const float *bias [[buffer(3), function_constant(has_bias)]],        \
                                         device float *y [[buffer(4)]], constant QLinearShape &shape [[buffer(5)]],   \
                                         uint2 group [[threadgroup_position_in_grid]],                                \
                                         uint tid [[thread_index_in_threadgroup]],                                    \
                                         uint sg [[simdgroup_index_in_threadgroup]]);

QLINEAR_TILE(32, 32, 32, 2, 2)
QLINEAR_TILE(64, 64, 32, 4, 2)

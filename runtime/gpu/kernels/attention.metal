// The attention_packed routine: multi-head self-attention over a packed
// batch, o = softmax(q · kᵀ / √d) · v within every sequence. The runtime
// embeds this file behind common.metal and compiles it on the device
// (runtime/src/gpu/routines/attention.rs is the host side).
//
// The packed batch. The sequences of a request lie back to back in one row
// range of T tokens, and the extent table names each sequence's first row and
// its length. A query attends to the keys of its own sequence and to nothing
// else; since the batch holds no padding, there is no padding mask, and the
// extent table is the whole of the mask.
//
// The causal mask (function constant 1, plan step 41). With `causal` set, a
// query at position p inside its sequence attends to the keys at positions
// 0 to p of that sequence and to nothing after it, the mask of a decoder;
// the Qwen3 embedder runs its decoder this way and pools the last token. The
// keys a query block needs end at the block's last row, so the key loop of
// a block at q0 runs to min(length, q0 + BQ) and the scores of keys after a
// row's own position are masked to −∞ before the softmax, exactly as keys
// beyond the sequence are; every row keeps at least key 0, so no row
// normalises an empty sum. The tiled form masks the same scores in its
// softmax pass. Without the mask nothing changes.
//
// Rotary positions (function constants 2 and 3, plan step 38). With `rotary`
// set, every query and key row is rotated as it is staged, in the rotate-half
// form of the GTE encoder's `apply_rotary_pos_emb` and of the decoders of
// the model set: for a row at position p inside its sequence (0 for the
// first token, the extent's row index: a packed batch numbers every sequence
// from 0, as the publisher's code numbers unpadded inputs), the pair of
// columns (i, i + D/2) with the inverse frequency f_i = base^(−2i/D) becomes
// (x_i cos(p f_i) − x_{i+D/2} sin(p f_i), x_{i+D/2} cos(p f_i) + x_i sin(p f_i)).
// The angle is the float product p · f_i, as the reference computes it, and
// the sine and cosine are the precise forms of the shading language, because
// the fast forms lose accuracy on angles of thousands of radians (8 192
// positions at f_0 = 1). The scale 1/√D is applied to the scores afterwards,
// as without the rotation.
//
// Split keys (function constant 4, plan step 41). A threadgroup of the
// streaming form loops over every key of its sequence, and at 32 768 keys
// (Qwen3-Embedding's longest text) that loop runs about 20 ms, longer than a
// display frame: the system then ends the command buffer with
// kIOGPUCommandBufferCallbackErrorImpactingInteractivity, whatever the
// buffer's length, which the closeness run of 2026-11-13 met in two of three
// runs with one command buffer per dispatch. With `split`, the grid's z
// extent is heads × chunks and each threadgroup takes the keys of one chunk
// of `key_chunk` keys alone, writing its unnormalised output and its row
// maximum and row sum to the scratch as a partial; attention_merge then
// combines the partials of a query block with the usual rescaling by
// exp(m_c − M) and writes o. A chunk that starts beyond a block's keys
// writes nothing and the merge skips it by the same arithmetic; a row that
// saw no key in its chunk (the causal mask) carries m = −∞ and is skipped
// too. The tiled form does not split.
//
// Operands, all row-major with a row stride in elements, one row per token:
//   q        T × (heads × D)      AT     buffer 0
//   k        T × (kv_heads × D)   AT     buffer 1
//   v        T × (kv_heads × D)   AT     buffer 2
//   o        T × (heads × D)      AT     buffer 3
//   extents  sequences            Extent buffer 4
//   shape                                buffer 5  (AttentionShape, set inline)
//   scratch                       fp32   buffer 6  (the tiled form, and the split streaming form's partials)
// Head h of q and o lies in the columns h·D to h·D + D of a row, and head h
// reads the key and value head h / (heads / kv_heads), so a q, k or v
// operand may be a column range of a wider projection output. The
// activation type AT is float or half (common.metal; the half instantiation
// carries the host-name suffix `_f16`): the operands are widened as they are
// staged, and the scores, the softmax and the output are accumulated in
// fp32 in both instantiations.
//
// Function constants:
//   0  tiled        false: the streaming form; true: the tiled form (below)
//   1  causal       whether a query attends to the keys at its own position and before it alone (above)
//   2  rotary       whether the queries and keys are rotated by their positions (above)
//   3  rotary_base  the base of the inverse frequencies, read when rotary is set
//   4  split        whether the keys are split over threadgroups into partials (above); streaming form only
//
// The grid. One threadgroup per (query block of BQ = 32 rows, sequence,
// head), 128 threads in four SIMD-groups, each SIMD-group owning eight query
// rows. The grid's x extent is the query blocks of the longest sequence; a
// block beyond its sequence's length returns at once, so a batch of mixed
// lengths wastes empty threadgroups and nothing else. The queries of the
// block are staged once and held as SIMD-group matrix fragments, and the
// scale 1/√D is applied to the scores; the keys and values are staged BK
// rows at a time (zero beyond the sequence's end) and multiplied as
// fragments, so a sequence length that
// is no multiple of the block sizes needs no padding of the operands.
//
// The streaming form keeps a running maximum m and a running sum l per
// query row and, for every key block, computes the scores S = Q · Kᵀ into a
// SIMD-group's own region of threadgroup memory, takes the block's row
// maxima, rescales the accumulated output by exp(m_old − m_new) through a
// diagonal fragment (skipped when no row's maximum moved, a decision taken
// over the whole threadgroup so that the branch is uniform), writes the
// exponentials back as P and accumulates O += P · V. It never stores the
// score matrix: its memory is the threadgroup memory below, whatever the
// sequence length, which is what lets 8 192 tokens (bge-m3) and 32 768
// (Qwen3-Embedding) run.
//
// Staging type. The staging region is in the staging type of AT
// (common.metal): float for the float instantiation, half for the half one,
// which halves the threadgroup memory the key loop reads and writes; the
// fragments are widened to float before they multiply, and the scores, the
// softmax and the output accumulate in float in both (step 32).
//
// Barriers. Every hazard between a lane's own store to threadgroup memory
// and a SIMD-group matrix load (and the reverse) is fenced with a
// threadgroup barrier, including those inside one SIMD-group's own region.
// simdgroup_barrier was tried there first and left a race: single rows of
// single heads came out wrong, differently from run to run, in both forms,
// on the reference machine on 2026-11-12 (runtime/tests/kernel_encoder.rs
// with ASIRL_REPORT_ALL set lists every deviating element); with threadgroup
// barriers the same runs are clean.
//
// The tiled form writes every score block of the query block into the
// scratch buffer, so that after the key loop the whole score rows stand
// there: it then takes the softmax over each row in one pass (four threads
// per row) and runs a second key loop that multiplies the normalised P
// blocks, loaded as fragments straight from the scratch, with the staged V.
// Its scratch holds BQ × scratch_stride floats per threadgroup, that is
// heads × sequences × query blocks × BQ × scratch_stride floats, about
// heads × T × max_length × 4 bytes, which rules it out for long sequences
// and is the price of two matrix loops with no rescaling in between. The
// benchmark of step 23 decides which form serves which length.
//
// Head dimension and key block. D is a template parameter because the
// fragment arrays are sized by it; BK follows from D so that the staged K
// and V rows fit the 32 KiB of threadgroup memory: 32 keys for D ≤ 64, 16
// for D = 128. The instantiated head dimensions, 32 (hidden size 384 over 12
// heads), 64 (768 over 12, 1 024 over 16) and 128 (Qwen3), stand at the end
// of this file; the host side names the same set.

constant bool tiled [[function_constant(0)]];
constant bool causal [[function_constant(1)]];
constant bool rotary [[function_constant(2)]];
constant float rotary_base [[function_constant(3)]];
constant bool split [[function_constant(4)]];
constant bool scratch_bound = tiled || split;

// Element `c` of a row of D at position `pos`, rotated by its position with
// the inverse frequency `inv_freq` of its column pair (header): `partner` is
// the row's element c ± D/2.
static inline float rotate_element(float value, float partner, bool lower, uint pos, float inv_freq) {
    const float angle = float(pos) * inv_freq;
    const float c = precise::cos(angle);
    const float s = precise::sin(angle);
    return lower ? value * c - partner * s : value * c + partner * s;
}

// The shape of one dispatch. `q_blocks` is the number of query blocks of the
// longest sequence (the grid's x extent); `scratch_stride` is the row stride
// of a score block in the scratch, max_length rounded up to the key block,
// and is read by the tiled form only; `key_chunk` and `chunks` are the keys
// per threadgroup and the chunks of the longest sequence under `split`, and
// 0 and 1 otherwise.
struct AttentionShape {
    uint tokens;
    uint sequences;
    uint heads;
    uint kv_heads;
    uint ldq;
    uint ldk;
    uint ldv;
    uint ldo;
    uint q_blocks;
    uint scratch_stride;
    uint key_chunk;
    uint chunks;
    float scale;
};

// The floats one partial of the split form holds: BQ rows of D, then BQ row
// maxima, then BQ row sums.
template <uint D>
constexpr uint partial_floats() {
    return 32 * (D + 2);
}

// The partial of (head, sequence, query block, chunk) in the scratch.
template <uint D>
static inline device float *partial_at(device float *scratch, constant AttentionShape &shape, uint head, uint seq,
                                       uint q_block, uint chunk) {
    return scratch + (((head * shape.sequences + seq) * shape.q_blocks + q_block) * shape.chunks + chunk) *
                         partial_floats<D>();
}

template <uint D, typename AT>
[[kernel]] void attention_kernel(device const AT *q [[buffer(0)]],
                                 device const AT *k [[buffer(1)]],
                                 device const AT *v [[buffer(2)]],
                                 device AT *o [[buffer(3)]],
                                 device const Extent *extents [[buffer(4)]],
                                 constant AttentionShape &shape [[buffer(5)]],
                                 device float *scratch [[buffer(6), function_constant(scratch_bound)]],
                                 uint3 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint BQ = 32;
    constexpr uint SGS = BQ / 8;
    constexpr uint THREADS = 32 * SGS;
    constexpr uint BK = D >= 128 ? 16 : 32;
    constexpr uint PER_LANE = BK / 4;
    constexpr uint D8 = D / 8;
    constexpr uint BK8 = BK / 8;
    constexpr uint KV_FLOATS = 2 * BK * D;
    constexpr uint Q_FLOATS = BQ * D;
    constexpr uint STAGE_FLOATS = KV_FLOATS > Q_FLOATS ? KV_FLOATS : Q_FLOATS;
    constexpr uint S_FLOATS = SGS * 8 * BK;
    constexpr uint DIAG_FLOATS = SGS * 64;
    static_assert(D % 8 == 0 && BK % 8 == 0, "fragments are 8 x 8");
    static_assert(PER_LANE * 4 == BK, "a SIMD-group's score block is spread over 4 lanes per row");
    static_assert(THREADS % D == 0, "every element a thread stages lies in one column, so its rotation is fixed");

    // The rotation of the column a thread stages (header): its partner
    // column and the inverse frequency of the pair, computed once.
    const uint rot_col = tid % D;
    const bool rot_lower = rot_col < D / 2;
    const uint rot_partner = rot_lower ? rot_col + D / 2 : rot_col - D / 2;
    const float inv_freq =
        rotary ? 1.0f / precise::pow(rotary_base, float(2 * (rot_col % (D / 2))) / float(D)) : 0.0f;

    // The staging region, in the staging type of AT (common.metal), holds
    // the queries first, then the keys and values of a block, then the
    // finished output; the score block and the diagonal are float and per
    // SIMD-group.
    typedef typename staging<AT>::type ST;
    threadgroup ST stage[STAGE_FLOATS];
    threadgroup float smem[S_FLOATS + DIAG_FLOATS];
    threadgroup ST *ks = stage;
    threadgroup ST *vs = stage + BK * D;
    threadgroup float *sblk = smem + sg * 8 * BK;
    threadgroup float *dg = smem + S_FLOATS + sg * 64;
    // Whether a SIMD-group's rows need the rescaling of this block; read by
    // every thread, so that the decision is uniform over the threadgroup.
    threadgroup uint rescale[SGS];

    const uint seq = group.y;
    const uint head = split ? group.z / shape.chunks : group.z;
    const uint chunk = split ? group.z % shape.chunks : 0;
    const Extent extent = extents[seq];
    const uint length = extent.length;
    const uint q0 = group.x * BQ;
    if (q0 >= length) {
        return;
    }
    // The keys the block reads: every key of the sequence, or under the
    // causal mask those up to the block's last row (header), and under
    // `split` the chunk's share of them.
    const uint keys = causal ? min(length, q0 + BQ) : length;
    const uint k_begin = split ? chunk * shape.key_chunk : 0;
    const uint k_end = split ? min(keys, k_begin + shape.key_chunk) : keys;
    if (k_begin >= k_end) {
        return;
    }
    const uint kv_head = head / (shape.heads / shape.kv_heads);
    device const AT *qb = q + extent.start * shape.ldq + head * D;
    device const AT *kb_rows = k + extent.start * shape.ldk + kv_head * D;
    device const AT *vb_rows = v + extent.start * shape.ldv + kv_head * D;
    device AT *ob = o + extent.start * shape.ldo + head * D;

    // The queries of the block, as they are or rotated by their positions
    // (the scale 1/√D is applied to the scores, so an unrotated half query
    // is staged exactly); zero beyond the sequence.
    for (uint e = tid; e < BQ * D; e += THREADS) {
        uint r = e / D;
        uint c = e % D;
        float v = 0.0f;
        if (q0 + r < length) {
            device const AT *qrow = qb + (q0 + r) * shape.ldq;
            v = float(qrow[c]);
            if (rotary) {
                v = rotate_element(v, float(qrow[rot_partner]), rot_lower, q0 + r, inv_freq);
            }
        }
        stage[e] = ST(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 qf[D8];
#pragma clang loop unroll(full)
    for (uint i = 0; i < D8; i++) {
        simdgroup_matrix<ST, 8, 8> staged;
        simdgroup_load(staged, stage, D, ulong2(i * 8, sg * 8), false);
        qf[i] = widen(staged);
    }

    simdgroup_float8x8 of[D8];
#pragma clang loop unroll(full)
    for (uint j = 0; j < D8; j++) {
        of[j] = simdgroup_float8x8(0.0f);
    }

    // Lane `lane` of a SIMD-group holds PER_LANE consecutive scores of row
    // `row` of the 8 × BK score block; the four lanes of a row reduce with
    // xor shuffles over 1 and 2. `q_row` is the row's position in its
    // sequence, the last key it may see under the causal mask.
    const uint row = lane / 4;
    const uint col0 = (lane % 4) * PER_LANE;
    const uint q_row = q0 + sg * 8 + row;
    float m_i = -INFINITY;
    float l_i = 0.0f;
    device float *sblock = scratch;
    if (tiled) {
        sblock += ((head * shape.sequences + seq) * shape.q_blocks + group.x) * (BQ * shape.scratch_stride);
    }

    for (uint kb = k_begin; kb < k_end; kb += BK) {
        // The previous block's fragments are loaded before the rows change.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < BK * D; e += THREADS) {
            uint r = e / D;
            uint c = e % D;
            bool valid = kb + r < k_end;
            float key = 0.0f;
            if (valid) {
                device const AT *krow = kb_rows + (kb + r) * shape.ldk;
                key = float(krow[c]);
                if (rotary) {
                    key = rotate_element(key, float(krow[rot_partner]), rot_lower, kb + r, inv_freq);
                }
            }
            ks[e] = ST(key);
            vs[e] = valid ? ST(vb_rows[(kb + r) * shape.ldv + c]) : ST(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S = Q · Kᵀ for the SIMD-group's eight rows; K is staged as keys ×
        // D, the transposed load yields the D × keys fragment.
        simdgroup_float8x8 sf[BK8];
#pragma clang loop unroll(full)
        for (uint j = 0; j < BK8; j++) {
            sf[j] = simdgroup_float8x8(0.0f);
        }
#pragma clang loop unroll(full)
        for (uint i = 0; i < D8; i++) {
#pragma clang loop unroll(full)
            for (uint j = 0; j < BK8; j++) {
                simdgroup_matrix<ST, 8, 8> staged;
                simdgroup_load(staged, ks, D, ulong2(i * 8, j * 8), true);
                simdgroup_multiply_accumulate(sf[j], qf[i], widen(staged), sf[j]);
            }
        }
#pragma clang loop unroll(full)
        for (uint j = 0; j < BK8; j++) {
            simdgroup_store(sf[j], sblk, BK, ulong2(j * 8, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiled) {
            // The raw scores go to the scratch; the softmax pass below masks
            // the keys beyond the sequence.
            device float *srow = sblock + (sg * 8 + row) * shape.scratch_stride + kb + col0;
#pragma clang loop unroll(full)
            for (uint t = 0; t < PER_LANE; t++) {
                srow[t] = sblk[row * BK + col0 + t] * shape.scale;
            }
            continue;
        }

        // The online softmax: the block's row maximum, the rescaling of what
        // is accumulated, the exponentials as P.
        float s[PER_LANE];
        float block_max = -INFINITY;
#pragma clang loop unroll(full)
        for (uint t = 0; t < PER_LANE; t++) {
            uint key = kb + col0 + t;
            bool seen = key < k_end && (!causal || key <= q_row);
            s[t] = seen ? sblk[row * BK + col0 + t] * shape.scale : -INFINITY;
            block_max = max(block_max, s[t]);
        }
        block_max = max(block_max, simd_shuffle_xor(block_max, 1));
        block_max = max(block_max, simd_shuffle_xor(block_max, 2));
        const float m_new = max(m_i, block_max);
        const float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        float row_sum = 0.0f;
#pragma clang loop unroll(full)
        for (uint t = 0; t < PER_LANE; t++) {
            float p = (s[t] == -INFINITY) ? 0.0f : exp(s[t] - m_new);
            sblk[row * BK + col0 + t] = p;
            row_sum += p;
        }
        row_sum += simd_shuffle_xor(row_sum, 1);
        row_sum += simd_shuffle_xor(row_sum, 2);
        l_i = alpha * l_i + row_sum;
        m_i = m_new;
        const bool maxima_stood = simd_all(alpha == 1.0f);
        if (lane == 0) {
            rescale[sg] = maxima_stood ? 0 : 1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint any_rescale = 0;
#pragma clang loop unroll(full)
        for (uint g = 0; g < SGS; g++) {
            any_rescale |= rescale[g];
        }
        if (any_rescale != 0) {
            // O = diag(alpha) · O through an 8 × 8 fragment, because the
            // layout of a fragment over the lanes is not specified. A
            // SIMD-group whose maxima stood multiplies by the identity.
#pragma clang loop unroll(full)
            for (uint t = 0; t < 2; t++) {
                uint e = lane * 2 + t;
                uint r = e / 8;
                uint c = e % 8;
                dg[e] = (r == c) ? simd_shuffle(alpha, r * 4) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 df;
            simdgroup_load(df, dg, 8, ulong2(0, 0), false);
#pragma clang loop unroll(full)
            for (uint j = 0; j < D8; j++) {
                simdgroup_float8x8 scaled;
                simdgroup_multiply(scaled, df, of[j]);
                of[j] = scaled;
            }
        }

        // O += P · V.
#pragma clang loop unroll(full)
        for (uint i = 0; i < BK8; i++) {
            simdgroup_float8x8 pf;
            simdgroup_load(pf, sblk, BK, ulong2(i * 8, 0), false);
#pragma clang loop unroll(full)
            for (uint j = 0; j < D8; j++) {
                simdgroup_matrix<ST, 8, 8> staged;
                simdgroup_load(staged, vs, D, ulong2(j * 8, i * 8), false);
                simdgroup_multiply_accumulate(of[j], pf, widen(staged), of[j]);
            }
        }
    }

    if (tiled) {
        // The softmax over the stored rows: thread `tid` takes every fourth
        // column of row tid / 4, the four threads of a row reduce by shuffle
        // (they lie in one SIMD-group). Columns beyond the sequence, and
        // under the causal mask beyond the row's own position, become zero,
        // so the P fragments of the last block multiply nothing.
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        const uint r = tid / 4;
        const uint part = tid % 4;
        // The row's position in its sequence; a row beyond the sequence
        // computes garbage that is never written.
        const uint row_keys = causal ? min(keys, q0 + r + 1) : keys;
        device float *srow = sblock + r * shape.scratch_stride;
        float row_max = -INFINITY;
        for (uint c = part; c < row_keys; c += 4) {
            row_max = max(row_max, srow[c]);
        }
        row_max = max(row_max, simd_shuffle_xor(row_max, 1));
        row_max = max(row_max, simd_shuffle_xor(row_max, 2));
        float row_sum = 0.0f;
        for (uint c = part; c < row_keys; c += 4) {
            float p = exp(srow[c] - row_max);
            srow[c] = p;
            row_sum += p;
        }
        row_sum += simd_shuffle_xor(row_sum, 1);
        row_sum += simd_shuffle_xor(row_sum, 2);
        const float inv = 1.0f / row_sum;
        for (uint c = part; c < shape.scratch_stride; c += 4) {
            srow[c] = (c < row_keys) ? srow[c] * inv : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        // O = P · V, the P fragments straight from the scratch.
        device const float *prow = sblock + sg * 8 * shape.scratch_stride;
        for (uint kb = 0; kb < keys; kb += BK) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = tid; e < BK * D; e += THREADS) {
                uint vr = e / D;
                uint c = e % D;
                vs[e] = (kb + vr < keys) ? ST(vb_rows[(kb + vr) * shape.ldv + c]) : ST(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (uint i = 0; i < BK8; i++) {
                simdgroup_float8x8 pf;
                simdgroup_load(pf, prow, shape.scratch_stride, ulong2(kb + i * 8, 0), false);
#pragma clang loop unroll(full)
                for (uint j = 0; j < D8; j++) {
                    simdgroup_matrix<ST, 8, 8> staged;
                    simdgroup_load(staged, vs, D, ulong2(j * 8, i * 8), false);
                    simdgroup_multiply_accumulate(of[j], pf, widen(staged), of[j]);
                }
            }
        }
    } else if (split) {
        // The partial: the unnormalised output fragments stored straight
        // to the scratch, then the row maximum and sum by one lane of each
        // row's four.
        device float *partial = partial_at<D>(scratch, shape, head, seq, group.x, chunk);
#pragma clang loop unroll(full)
        for (uint j = 0; j < D8; j++) {
            simdgroup_store(of[j], partial, D, ulong2(j * 8, sg * 8), false);
        }
        if (lane % 4 == 0) {
            partial[BQ * D + sg * 8 + row] = m_i;
            partial[BQ * D + BQ + sg * 8 + row] = l_i;
        }
        return;
    } else {
        // O = diag(1 / l) · O; every row of the block saw at least one key.
        const float inv = 1.0f / l_i;
#pragma clang loop unroll(full)
        for (uint t = 0; t < 2; t++) {
            uint e = lane * 2 + t;
            uint r = e / 8;
            uint c = e % 8;
            dg[e] = (r == c) ? simd_shuffle(inv, r * 4) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 df;
        simdgroup_load(df, dg, 8, ulong2(0, 0), false);
#pragma clang loop unroll(full)
        for (uint j = 0; j < D8; j++) {
            simdgroup_float8x8 scaled;
            simdgroup_multiply(scaled, df, of[j]);
            of[j] = scaled;
        }
    }

    // The output goes through the staging region, so that only the rows of
    // the sequence are written; a half output is rounded there, once.
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (uint j = 0; j < D8; j++) {
        simdgroup_store(narrow<ST>(of[j]), stage, D, ulong2(j * 8, sg * 8), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < BQ * D; e += THREADS) {
        uint r = e / D;
        uint c = e % D;
        if (q0 + r < length) {
            ob[(q0 + r) * shape.ldo + c] = AT(stage[r * D + c]);
        }
    }
}

// The merge of the split form (header, "Split keys"): one threadgroup per
// (query block, sequence, head), 128 threads over the BQ × D elements of
// the block; for its element's row a thread takes the maximum M over the
// chunks' row maxima, the sum L of exp(m_c − M) · l_c and the same weights
// over the partial outputs, and writes o = O / L. The chunks of a block are
// those that start before the block's keys, the arithmetic of the attention
// kernel; a chunk whose row maximum is −∞ (a row that saw no key in it under
// the causal mask) weighs nothing.
template <uint D, typename AT>
[[kernel]] void attention_merge_kernel(device AT *o [[buffer(3)]],
                                       device const Extent *extents [[buffer(4)]],
                                       constant AttentionShape &shape [[buffer(5)]],
                                       device const float *scratch [[buffer(6)]],
                                       uint3 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint BQ = 32;
    constexpr uint THREADS = 128;
    const uint seq = group.y;
    const uint head = group.z;
    const Extent extent = extents[seq];
    const uint length = extent.length;
    const uint q0 = group.x * BQ;
    if (q0 >= length) {
        return;
    }
    const uint keys = causal ? min(length, q0 + BQ) : length;
    const uint chunks = min(shape.chunks, (keys + shape.key_chunk - 1) / shape.key_chunk);
    device const float *block =
        scratch + (((head * shape.sequences + seq) * shape.q_blocks + group.x) * shape.chunks) * partial_floats<D>();
    device AT *ob = o + extent.start * shape.ldo + head * D;
    for (uint e = tid; e < BQ * D; e += THREADS) {
        uint r = e / D;
        uint c = e % D;
        if (q0 + r >= length) {
            continue;
        }
        float m_max = -INFINITY;
        for (uint ch = 0; ch < chunks; ch++) {
            m_max = max(m_max, block[ch * partial_floats<D>() + BQ * D + r]);
        }
        float l_total = 0.0f;
        float acc = 0.0f;
        for (uint ch = 0; ch < chunks; ch++) {
            device const float *partial = block + ch * partial_floats<D>();
            float m_c = partial[BQ * D + r];
            if (m_c == -INFINITY) {
                continue;
            }
            float weight = exp(m_c - m_max);
            l_total += weight * partial[BQ * D + BQ + r];
            acc += weight * partial[r * D + c];
        }
        ob[(q0 + r) * shape.ldo + c] = AT(acc / l_total);
    }
}

// The instantiated head dimensions, each for float and for half activations;
// `Attention::HEAD_DIMS` of runtime/src/gpu/routines/attention.rs lists the
// same set and `Precision::suffix` the same suffixes.
#define ATTENTION_HEAD_DIM_AT(D, AT, SUFFIX)                                                                         \
    template [[host_name("attention_packed_d" #D SUFFIX)]] [[kernel]] void attention_kernel<D, AT>(                  \
        device const AT *q [[buffer(0)]], device const AT *k [[buffer(1)]], device const AT *v [[buffer(2)]],         \
        device AT *o [[buffer(3)]], device const Extent *extents [[buffer(4)]],                                       \
        constant AttentionShape &shape [[buffer(5)]],                                                                \
        device float *scratch [[buffer(6), function_constant(scratch_bound)]],                                       \
        uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                      \
        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]);                        \
    template [[host_name("attention_merge_d" #D SUFFIX)]] [[kernel]] void attention_merge_kernel<D, AT>(             \
        device AT *o [[buffer(3)]], device const Extent *extents [[buffer(4)]],                                       \
        constant AttentionShape &shape [[buffer(5)]], device const float *scratch [[buffer(6)]],                      \
        uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]);
#define ATTENTION_HEAD_DIM(D)                                                                                        \
    ATTENTION_HEAD_DIM_AT(D, float, "")                                                                              \
    ATTENTION_HEAD_DIM_AT(D, half, "_f16")

ATTENTION_HEAD_DIM(32)
ATTENTION_HEAD_DIM(64)
ATTENTION_HEAD_DIM(128)

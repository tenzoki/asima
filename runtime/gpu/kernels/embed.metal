// The embed_sum_norm routine: the input embedding of an encoder over a
// packed batch, y = LayerNorm(word[id] + position[p] + type[t]), in fp32,
// or the plain sum where the model's path takes the lookup unnormalised.
// The runtime embeds this file behind common.metal and compiles it on the
// device (runtime/src/gpu/routines/embed.rs is the host side).
//
// Operands:
//   ids       T              uint                 buffer 0
//   extents   sequences      Extent               buffer 1
//   word      vocab × width  fp32, fp16 or bf16   buffer 2
//   position  positions × width, same type        buffer 3  (bound when has_position_table)
//   type      types × width, same type            buffer 4  (bound when has_type_table)
//   type_ids  T              uint                 buffer 5  (bound when has_type_ids; else every token is type 0)
//   gamma     width          fp32                 buffer 6  (bound when has_norm)
//   beta      width          fp32                 buffer 7  (bound when has_norm)
//   y         T × width      AT                   buffer 8
//   shape                                         buffer 9  (EmbedShape, set inline)
// The three tables share one element type, the type of the model's weight
// file; they are read where they lie, as the linear routine reads its
// weights. The output's activation type AT is float or half (common.metal;
// the half instantiation carries the host-name suffix `_f16`); the sum and
// the norm run in fp32. The position of a token is its index inside its sequence plus
// `position_offset`: 0 for BERT, and pad_token_id + 1 = 2 for XLM-RoBERTa,
// whose reference implementation numbers the positions of the non-padding
// tokens from padding_idx + 1 on (transformers,
// create_position_ids_from_input_ids); a packed batch has no padding, so the
// offset is all that remains of that rule. The width is the hidden size. A
// model whose positions enter the attention as rotations (the GTE encoder,
// step 38) has no position table: without has_position_table nothing is
// added for the position and no position is checked.
//
// An id beyond its table (a token id ≥ vocab, a position ≥ positions, a type
// id ≥ types) would read outside the buffer; the kernel writes NaN into that
// token's row instead, so the fault is loud downstream and never silent. The
// pipeline rules it out by construction (the tokenizer's ids, the model's
// token limit).
//
// Function constants:
//   0  table_dtype         0 fp32, 1 fp16, 2 bf16
//   1  has_type_table      whether buffer 4 is bound and added
//   2  has_type_ids        whether buffer 5 is bound; without it, type 0 is added
//   3  has_position_table  whether buffer 3 is bound and added
//   4  has_norm            whether buffers 6 and 7 are bound and the LayerNorm is applied; without it
//                          the sum is written as it is (the Qwen3 decoder's lookup, whose residual
//                          stream starts at the raw embedding and whose first norm is a layer's own;
//                          plan step 41)
//
// One SIMD-group per token, eight tokens per threadgroup of 256 threads, the
// grid's x extent covering the longest sequence's tokens in blocks of eight
// and its y extent the sequences, as the attention routine lays its grid; a
// block beyond its sequence returns. The row is held in registers like a row
// of norm.metal, sized by MAXW = 1024.

constant uint table_dtype [[function_constant(0)]];
constant bool has_type_table [[function_constant(1)]];
constant bool has_type_ids [[function_constant(2)]];
constant bool has_position_table [[function_constant(3)]];
constant bool has_norm [[function_constant(4)]];

struct EmbedShape {
    uint tokens;
    uint sequences;
    uint width;
    uint vocab;
    uint positions;
    uint types;
    uint position_offset;
    uint ldy;
    float eps;
};

template <uint MAXW, typename AT>
[[kernel]] void embed_sum_norm_kernel(device const uint *ids [[buffer(0)]],
                                      device const Extent *extents [[buffer(1)]],
                                      device const uchar *word [[buffer(2)]],
                                      device const uchar *position [[buffer(3), function_constant(has_position_table)]],
                                      device const uchar *type_table [[buffer(4), function_constant(has_type_table)]],
                                      device const uint *type_ids [[buffer(5), function_constant(has_type_ids)]],
                                      device const float *gamma [[buffer(6), function_constant(has_norm)]],
                                      device const float *beta [[buffer(7), function_constant(has_norm)]],
                                      device AT *y [[buffer(8)]],
                                      constant EmbedShape &shape [[buffer(9)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint PER_LANE = MAXW / 32;
    constexpr uint ROWS_PER_GROUP = 8;
    const Extent extent = extents[group.y];
    const uint index = group.x * ROWS_PER_GROUP + sg;
    if (index >= extent.length) {
        return;
    }
    const uint token = extent.start + index;
    const uint width = shape.width;
    device AT *out = y + token * shape.ldy;

    const uint id = ids[token];
    const uint pos = index + shape.position_offset;
    uint type_id = 0;
    if (has_type_table && has_type_ids) {
        type_id = type_ids[token];
    }
    bool in_range = id < shape.vocab;
    if (has_position_table) {
        in_range = in_range && pos < shape.positions;
    }
    if (has_type_table) {
        in_range = in_range && type_id < shape.types;
    }
    if (!in_range) {
        for (uint c = lane; c < width; c += 32) {
            out[c] = AT(NAN);
        }
        return;
    }

    float v[PER_LANE];
#pragma clang loop unroll(full)
    for (uint i = 0; i < PER_LANE; i++) {
        uint c = lane + 32 * i;
        float t = 0.0f;
        if (c < width) {
            t = load_element(word, id * width + c, table_dtype);
            if (has_position_table) {
                t += load_element(position, pos * width + c, table_dtype);
            }
            if (has_type_table) {
                t += load_element(type_table, type_id * width + c, table_dtype);
            }
        }
        v[i] = t;
    }
    if (!has_norm) {
        // The raw sum, rounded once where AT is half.
#pragma clang loop unroll(full)
        for (uint i = 0; i < PER_LANE; i++) {
            uint c = lane + 32 * i;
            if (c < width) {
                out[c] = AT(v[i]);
            }
        }
        return;
    }
    simdgroup_layer_norm<PER_LANE>(v, width, lane, gamma, beta, shape.eps, out);
}

// One instantiation per activation type; `Precision::suffix` of
// runtime/src/gpu/routines/mod.rs names the same suffixes.
#define EMBED_W1024_AT(AT, SUFFIX)                                                                                   \
    template [[host_name("embed_sum_norm_w1024" SUFFIX)]] [[kernel]] void embed_sum_norm_kernel<1024, AT>(           \
        device const uint *ids [[buffer(0)]], device const Extent *extents [[buffer(1)]],                            \
        device const uchar *word [[buffer(2)]],                                                                      \
        device const uchar *position [[buffer(3), function_constant(has_position_table)]],                           \
        device const uchar *type_table [[buffer(4), function_constant(has_type_table)]],                             \
        device const uint *type_ids [[buffer(5), function_constant(has_type_ids)]],                                  \
        device const float *gamma [[buffer(6), function_constant(has_norm)]],                                        \
        device const float *beta [[buffer(7), function_constant(has_norm)]], device AT *y [[buffer(8)]],              \
        constant EmbedShape &shape [[buffer(9)]], uint2 group [[threadgroup_position_in_grid]],                      \
        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]);

EMBED_W1024_AT(float, "")
EMBED_W1024_AT(half, "_f16")

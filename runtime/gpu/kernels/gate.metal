// The gated_activation routine: y[r, j] = act(x[r, n + j]) · x[r, j], the
// gate of a gated feed-forward block over the output of one product that
// holds the up half and the gate half of every row side by side (the GTE
// encoder's `up_gate_proj`, whose `2n × k` weight yields `up` in the first n
// columns and `gate` in the last n, then `gelu(gate) * up`; plan step 38).
// The runtime embeds this file behind common.metal and compiles it on the
// device (runtime/src/gpu/routines/gate.rs is the host side).
//
// Operands, row-major with a row stride in elements:
//   x      rows × 2n   AT   buffer 0
//   y      rows × n    AT   buffer 1
//   shape              buffer 2  (GateShape, set inline)
// y may be the x operand with the same row stride: element (r, j) of y reads
// x[r, j] and x[r, n + j] and writes x[r, j], which no other element reads,
// so the gate runs in place over the first half of every row and the down
// product then reads the first n columns at the row stride 2n. The
// activation type AT is float or half (common.metal; the half instantiation
// carries the host-name suffix `_f16`); the activation and the product run
// in float and the result is rounded once.
//
// Function constants:
//   0  activation  the ACT_* of common.metal
//
// One thread per element of y, in threadgroups of 256 along the elements of
// a row-major y; a thread beyond the last element returns.

constant uint gate_activation [[function_constant(0)]];

struct GateShape {
    uint rows;
    uint n;
    uint ldx;
    uint ldy;
};

// The threads of one threadgroup: a kernel variant's tunable
// (runtime/src/gpu/variants.rs, whose M2 default this is). The kernel reads
// no group size, so only the host's dispatch takes it (`Gate::threads`).
#ifndef GATE_THREADS
#define GATE_THREADS 256
#endif

template <typename AT>
[[kernel]] void gated_activation_kernel(device const AT *x [[buffer(0)]],
                                        device AT *y [[buffer(1)]],
                                        constant GateShape &shape [[buffer(2)]],
                                        uint gid [[thread_position_in_grid]]) {
    const uint row = gid / shape.n;
    const uint col = gid % shape.n;
    if (row >= shape.rows) {
        return;
    }
    device const AT *in = x + row * shape.ldx;
    const float up = float(in[col]);
    const float gate = activate(gate_activation, float(in[shape.n + col]));
    y[row * shape.ldy + col] = AT(gate * up);
}

// One instantiation per activation type; `Precision::suffix` of
// runtime/src/gpu/routines/mod.rs names the same suffixes.
#define GATE_AT(AT, SUFFIX)                                                                                          \
    template [[host_name("gated_activation" SUFFIX)]] [[kernel]] void gated_activation_kernel<AT>(                    \
        device const AT *x [[buffer(0)]], device AT *y [[buffer(1)]], constant GateShape &shape [[buffer(2)]],         \
        uint gid [[thread_position_in_grid]]);

GATE_AT(float, "")
GATE_AT(half, "_f16")

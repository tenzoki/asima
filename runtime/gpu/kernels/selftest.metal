// Kernels of the GPU self-test and of the mapped-buffer probe. The runtime
// embeds this file and compiles it on the device at run time.
//
// Function constants, set when a pipeline is made:
//   0  fill_stride        fill_u32: the difference between neighbouring words
//   1  words_per_thread   sum_u32: how many words each thread adds up

#include <metal_stdlib>
using namespace metal;

constant uint fill_stride [[function_constant(0)]];
constant uint words_per_thread [[function_constant(1)]];

// out[i] = base + i * fill_stride for every i below count, wrapping.
kernel void fill_u32(device uint *out [[buffer(0)]],
                     constant uint &base [[buffer(1)]],
                     constant uint &count [[buffer(2)]],
                     uint id [[thread_position_in_grid]]) {
    if (id < count) {
        out[id] = base + id * fill_stride;
    }
}

// partial[t] = the wrapping sum of data[t + k * grid] for k below
// words_per_thread, so that the threads of a threadgroup read neighbouring
// words and the whole grid covers count words.
kernel void sum_u32(device const uint *data [[buffer(0)]],
                    device uint *partial [[buffer(1)]],
                    constant uint &count [[buffer(2)]],
                    uint id [[thread_position_in_grid]],
                    uint grid [[threads_per_grid]]) {
    uint sum = 0;
    for (uint k = 0; k < words_per_thread; k++) {
        uint i = id + k * grid;
        if (i < count) {
            sum += data[i];
        }
    }
    partial[id] = sum;
}

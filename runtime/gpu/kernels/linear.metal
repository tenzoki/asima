// The linear routine: y = x · Wᵀ + b with an optional fused activation, on
// SIMD-group matrix functions. The runtime embeds this file and compiles it on
// the device at run time (runtime/src/gpu/routines/linear.rs is the host side).
//
// Operands, all row-major with a row stride in elements:
//   x  M × K  fp32 or fp16          buffer 0  (the activation type AT)
//   W  N × K  fp32, fp16 or bf16   buffer 1  (PyTorch's Linear layout: one row per output)
//   b  N      fp32                 buffer 2  (bound when has_bias)
//   y  M × N  fp32 or fp16          buffer 3  (the activation type AT)
//   shape                          buffer 4  (LinearShape below, set inline)
// The activation type is a template parameter (common.metal, AT): the plan
// starts every model in fp32 and switches fp16 on per model where the
// closeness test still passes (step 32), so the kernel is instantiated for
// both, `linear_<tile>` with float activations and `linear_<tile>_f16` with
// half. In both the products accumulate in float. The float kernel stages
// its slices of x and W in float: a fp16 weight is widened on the way, which
// is exact, and a bf16 weight is widened by placing its bits in the upper
// half of a float, which is exact as well. The half kernel stages them in
// half (`staging` of linear_common.metal): a half activation and a fp16
// weight are staged as they are, a fp32 or bf16 weight is rounded to half
// once on the way in; the fragments are widened to float before they
// multiply. So the CPU reference that reads the same half values sees only
// the summation order and the final rounding of y differ.
//
// Function constants, set when a pipeline is made (declared in
// linear_common.metal, which the host side puts in front of this file):
//   0  weight_format  0 fp32, 1 fp16, 2 bf16
//   1  has_bias       whether buffer 2 is bound and added
//   2  activation     0 none, 1 GELU (erf form), 2 GELU (tanh form), 3 ReLU, 4 SiLU, 5 tanh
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
// records the figures (runtime/src/gpu/routines/linear.rs). Since step 24 the
// tile body is `tile_product` of linear_common.metal; this kernel supplies
// the dense stager `DenseWeights` and nothing else.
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

// The host side puts common.metal and linear_common.metal in front of this
// file: the DTYPE constants and `load_element` come from the first, the
// function constants, the activation, the stagers and the tile body from the
// second.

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

// One threadgroup per TM × TN tile of y (`tile_product`).
template <uint TM, uint TN, uint TK, uint SGR, uint SGC, typename AT>
[[kernel]] void linear_kernel(device const AT *x [[buffer(0)]],
                              device const uchar *w [[buffer(1)]],
                              device const float *bias [[buffer(2), function_constant(has_bias)]],
                              device AT *y [[buffer(3)]],
                              constant LinearShape &shape [[buffer(4)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    typedef typename staging<AT>::type ST;
    threadgroup float smem[tile_smem_floats<TM, TN, TK, ST>()];
    const bool vector_loads = shape.vector_loads != 0;
    const DenseWeights weights = {w, shape.ldw, vector_loads};
    tile_product<TM, TN, TK, SGR, SGC, ST>(x, weights, bias, y, shape.m, shape.n, shape.k, shape.ldx, shape.ldy,
                                           vector_loads, smem, group, tid, sg);
}

// The instantiated tiles, each for float and for half activations. The host
// side names them by this pattern: `Tile::ALL` of
// runtime/src/gpu/routines/linear.rs lists the same shapes and
// `Precision::suffix` the same suffixes.
#define LINEAR_TILE_AT(TM, TN, TK, SGR, SGC, AT, SUFFIX)                                                             \
    template [[host_name("linear_" #TM "x" #TN "x" #TK "_" #SGR "x" #SGC SUFFIX)]] [[kernel]] void                    \
    linear_kernel<TM, TN, TK, SGR, SGC, AT>(device const AT *x [[buffer(0)]], device const uchar *w [[buffer(1)]],    \
                                            device const float *bias [[buffer(2), function_constant(has_bias)]],     \
                                            device AT *y [[buffer(3)]], constant LinearShape &shape [[buffer(4)]],    \
                                            uint2 group [[threadgroup_position_in_grid]],                             \
                                            uint tid [[thread_index_in_threadgroup]],                                 \
                                            uint sg [[simdgroup_index_in_threadgroup]]);
#define LINEAR_TILE(TM, TN, TK, SGR, SGC)                                                                            \
    LINEAR_TILE_AT(TM, TN, TK, SGR, SGC, float, "")                                                                  \
    LINEAR_TILE_AT(TM, TN, TK, SGR, SGC, half, "_f16")

LINEAR_TILE(32, 32, 32, 2, 2)
LINEAR_TILE(32, 64, 32, 2, 2)
LINEAR_TILE(64, 32, 32, 2, 2)
LINEAR_TILE(64, 64, 16, 2, 2)
LINEAR_TILE(64, 64, 32, 2, 2)
LINEAR_TILE(64, 64, 32, 4, 2)

// The two tiles a model's forward takes, `linear_small` below the filling
// threshold and `linear_large` from it on (`Tile::for_role` and
// `Linear::filling` of runtime/src/gpu/routines/linear.rs). Their shapes are
// preprocessor macros: a kernel variant (runtime/src/gpu/variants.rs) sets
// them when it compiles the library, and the defaults here are that file's
// M2 defaults, the tiles the forward took before the variants. The filling
// threshold is read by the host only; it stands here so that every tunable
// of the kernel has its default in one place beside the others. The role
// parameter keeps these instantiations apart from the fixed ones above when
// a variant's shape equals one of them.
#ifndef LINEAR_SMALL_TM
#define LINEAR_SMALL_TM 32
#endif
#ifndef LINEAR_SMALL_TN
#define LINEAR_SMALL_TN 32
#endif
#ifndef LINEAR_SMALL_TK
#define LINEAR_SMALL_TK 32
#endif
#ifndef LINEAR_SMALL_SGR
#define LINEAR_SMALL_SGR 2
#endif
#ifndef LINEAR_SMALL_SGC
#define LINEAR_SMALL_SGC 2
#endif
#ifndef LINEAR_LARGE_TM
#define LINEAR_LARGE_TM 64
#endif
#ifndef LINEAR_LARGE_TN
#define LINEAR_LARGE_TN 64
#endif
#ifndef LINEAR_LARGE_TK
#define LINEAR_LARGE_TK 32
#endif
#ifndef LINEAR_LARGE_SGR
#define LINEAR_LARGE_SGR 4
#endif
#ifndef LINEAR_LARGE_SGC
#define LINEAR_LARGE_SGC 2
#endif
#ifndef LINEAR_FILLING_TILES
#define LINEAR_FILLING_TILES 96
#endif

template <uint TM, uint TN, uint TK, uint SGR, uint SGC, typename AT, uint ROLE>
[[kernel]] void linear_role_kernel(device const AT *x [[buffer(0)]],
                                   device const uchar *w [[buffer(1)]],
                                   device const float *bias [[buffer(2), function_constant(has_bias)]],
                                   device AT *y [[buffer(3)]],
                                   constant LinearShape &shape [[buffer(4)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
    typedef typename staging<AT>::type ST;
    threadgroup float smem[tile_smem_floats<TM, TN, TK, ST>()];
    const bool vector_loads = shape.vector_loads != 0;
    const DenseWeights weights = {w, shape.ldw, vector_loads};
    tile_product<TM, TN, TK, SGR, SGC, ST>(x, weights, bias, y, shape.m, shape.n, shape.k, shape.ldx, shape.ldy,
                                           vector_loads, smem, group, tid, sg);
}

#define LINEAR_ROLE_AT(ROLE, NAME, TM, TN, TK, SGR, SGC, AT, SUFFIX)                                                  \
    template [[host_name(NAME SUFFIX)]] [[kernel]] void linear_role_kernel<TM, TN, TK, SGR, SGC, AT, ROLE>(          \
        device const AT *x [[buffer(0)]], device const uchar *w [[buffer(1)]],                                       \
        device const float *bias [[buffer(2), function_constant(has_bias)]], device AT *y [[buffer(3)]],             \
        constant LinearShape &shape [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],                     \
        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]);
#define LINEAR_ROLE(ROLE, NAME, TM, TN, TK, SGR, SGC)                                                                \
    LINEAR_ROLE_AT(ROLE, NAME, TM, TN, TK, SGR, SGC, float, "")                                                      \
    LINEAR_ROLE_AT(ROLE, NAME, TM, TN, TK, SGR, SGC, half, "_f16")

LINEAR_ROLE(0, "linear_small", LINEAR_SMALL_TM, LINEAR_SMALL_TN, LINEAR_SMALL_TK, LINEAR_SMALL_SGR, LINEAR_SMALL_SGC)
LINEAR_ROLE(1, "linear_large", LINEAR_LARGE_TM, LINEAR_LARGE_TN, LINEAR_LARGE_TK, LINEAR_LARGE_SGR, LINEAR_LARGE_SGC)

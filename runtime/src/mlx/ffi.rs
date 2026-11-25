//! Hand-written declarations of mlx-c, read from the headers of the checkout
//! `bench/vendor/mlx-c/mlx/c/` at the tag `v0.8.0` (MLX `v0.32.4`). The
//! headers are the contract; this file mirrors them declaration for
//! declaration, and `runtime/tests/mlx_layout.rs` holds every function here to
//! its header by name, parameter count and type spelling, since no compiler
//! checks the two against each other. No binding generator stands between the
//! headers and this file.
//!
//! The set is what the XLM-RoBERTa forward of the experiment needs and the
//! handful of calls around it (the stream, the error handler, the memory
//! limits, the metallib check): the plan's list of step 2, with the names the
//! headers give them. Two shapes occur in the headers, and the module's safe
//! wrappers (`super`) read them apart:
//!
//! - a function that computes returns `int`, 0 on success, and writes its
//!   result through the pointer it takes first (`mlx_addmm(mlx_array* res,
//!   ...)`); a result handle whose `ctx` is null is allocated by the call;
//! - a constructor or an accessor returns its value directly
//!   (`mlx_array_new_data` returns the handle, `mlx_array_data_float32` the
//!   pointer, `mlx_array_ndim` the count) and reports a failure as a null
//!   handle, a null pointer or by the error handler alone.
//!
//! On either shape a failure first reaches the handler set through
//! `mlx_set_error_handler`, on the thread that made the call; mlx-c's own
//! default handler prints and exits the process, which the runtime never
//! allows, so `super` installs its own before the first call.
//!
//! A handle (`mlx_array`, `mlx_stream`, ...) is a C struct around one opaque
//! pointer, `typedef struct mlx_array_ { void* ctx; } mlx_array;`, passed by
//! value; the `#[repr(C)]` structs below repeat that layout. A C enum is an
//! `int` on the arm64 ABI, so `mlx_dtype` and `mlx_device_type` are integer
//! aliases with the enumerators the forward uses as constants, at the
//! positions the headers list them.

#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_int, c_void};

/// `mlx_array` of `array.h`: an N-dimensional array, lazily evaluated.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_array {
    /// The opaque pointer; null is the empty array.
    pub ctx: *mut c_void,
}

/// `mlx_stream` of `stream.h`: where an operation is scheduled.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_stream {
    /// The opaque pointer; null is no stream.
    pub ctx: *mut c_void,
}

/// `mlx_device` of `device.h`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_device {
    /// The opaque pointer; null is no device.
    pub ctx: *mut c_void,
}

/// `mlx_vector_array` of `vector.h`: what `mlx_eval` takes.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_vector_array {
    /// The opaque pointer; null is no vector.
    pub ctx: *mut c_void,
}

/// `mlx_string` of `string.h`: a string MLX owns.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_string {
    /// The opaque pointer; null is no string.
    pub ctx: *mut c_void,
}

/// `mlx_dtype` of `array.h`, a C enum; the constants below are its
/// enumerators at their positions.
pub type mlx_dtype = c_int;
/// `MLX_BOOL`, the first enumerator.
pub const MLX_BOOL: mlx_dtype = 0;
/// `MLX_UINT8`: the scales `mlx_quantize` writes in the modes `mxfp8` and
/// `nvfp4` (e8m0 and e4m3 bit patterns).
pub const MLX_UINT8: mlx_dtype = 1;
/// `MLX_UINT32`: the packed codes `mlx_quantize` writes.
pub const MLX_UINT32: mlx_dtype = 3;
/// `MLX_INT32`.
pub const MLX_INT32: mlx_dtype = 7;
/// `MLX_FLOAT16`.
pub const MLX_FLOAT16: mlx_dtype = 9;
/// `MLX_FLOAT32`.
pub const MLX_FLOAT32: mlx_dtype = 10;
/// `MLX_BFLOAT16`: the published weights of the generative models, and the
/// affine mode's scales and biases.
pub const MLX_BFLOAT16: mlx_dtype = 12;

/// `mlx_optional_int` of `optional.h`: an `int` that may be absent. A value
/// struct, not a handle.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_optional_int {
    /// The value, read where `has_value` is set.
    pub value: c_int,
    /// Whether `value` is given.
    pub has_value: bool,
}

/// `mlx_optional_float` of `optional.h`: a `float` that may be absent, as
/// `mlx_fast_rope`'s base.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_optional_float {
    /// The value, read where `has_value` is set.
    pub value: f32,
    /// Whether `value` is given.
    pub has_value: bool,
}

/// `mlx_optional_dtype` of `optional.h`: a type that may be absent, as
/// `mlx_dequantize`'s output type.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_optional_dtype {
    /// The value, read where `has_value` is set.
    pub value: mlx_dtype,
    /// Whether `value` is given.
    pub has_value: bool,
}

/// `mlx_device_type` of `device.h`, a C enum.
pub type mlx_device_type = c_int;
/// `MLX_CPU`.
pub const MLX_CPU: mlx_device_type = 0;
/// `MLX_GPU`.
pub const MLX_GPU: mlx_device_type = 1;

/// `float16_t` of `half.h`: `__fp16`, the bits of an IEEE 754 binary16. The
/// header defines it behind `HAS_FLOAT16`, which `half.h` sets on aarch64;
/// Rust reads the bits and converts with `crate::gpu::reference::f16_to_f32`.
pub type float16_t = u16;

/// `mlx_error_handler_func` of `error.h`: called with the message and the
/// data pointer of `mlx_set_error_handler` when an MLX call fails.
pub type mlx_error_handler_func = Option<unsafe extern "C" fn(msg: *const c_char, data: *mut c_void)>;

unsafe extern "C" {
    // --- error.h ---------------------------------------------------------------

    /// Sets the error handler; `dtor` frees `data` when the handler is replaced.
    pub fn mlx_set_error_handler(
        handler: mlx_error_handler_func,
        data: *mut c_void,
        dtor: Option<unsafe extern "C" fn(*mut c_void)>,
    );

    // --- array.h ---------------------------------------------------------------

    /// A new array copying `dim` dimensions of `shape` from `data`.
    pub fn mlx_array_new_data(data: *const c_void, shape: *const c_int, dim: c_int, dtype: mlx_dtype) -> mlx_array;
    /// Frees an array.
    pub fn mlx_array_free(arr: mlx_array) -> c_int;
    /// The number of dimensions.
    pub fn mlx_array_ndim(arr: mlx_array) -> usize;
    /// The shape, `mlx_array_ndim` entries.
    pub fn mlx_array_shape(arr: mlx_array) -> *const c_int;
    /// The extent of one dimension.
    pub fn mlx_array_dim(arr: mlx_array, dim: c_int) -> c_int;
    /// The number of elements.
    pub fn mlx_array_size(arr: mlx_array) -> usize;
    /// The element type.
    pub fn mlx_array_dtype(arr: mlx_array) -> mlx_dtype;
    /// Evaluates one array.
    pub fn mlx_array_eval(arr: mlx_array) -> c_int;
    /// The data of an evaluated float32 array, null otherwise.
    pub fn mlx_array_data_float32(arr: mlx_array) -> *const f32;
    /// The data of an evaluated float16 array, null otherwise.
    pub fn mlx_array_data_float16(arr: mlx_array) -> *const float16_t;
    /// The data of an evaluated array as bytes, null otherwise. MLX's
    /// `array::data<T>` casts the pointer without looking at the dtype, so
    /// this reads an array of any type.
    pub fn mlx_array_data_uint8(arr: mlx_array) -> *const u8;
    /// The bytes of the array's elements, `size` times the item size.
    pub fn mlx_array_nbytes(arr: mlx_array) -> usize;

    // --- vector.h --------------------------------------------------------------

    /// A vector of `size` arrays copied from `data`.
    pub fn mlx_vector_array_new_data(data: *const mlx_array, size: usize) -> mlx_vector_array;
    /// Frees a vector of arrays.
    pub fn mlx_vector_array_free(vec: mlx_vector_array) -> c_int;
    /// The number of arrays in the vector.
    pub fn mlx_vector_array_size(vec: mlx_vector_array) -> usize;
    /// The array at `idx`; a result handle whose `ctx` is null is allocated.
    pub fn mlx_vector_array_get(res: *mut mlx_array, vec: mlx_vector_array, idx: usize) -> c_int;

    // --- string.h --------------------------------------------------------------

    /// The contents of a string, valid while the string lives.
    pub fn mlx_string_data(str: mlx_string) -> *const c_char;
    /// Frees a string.
    pub fn mlx_string_free(str: mlx_string) -> c_int;

    // --- version.h -------------------------------------------------------------

    /// MLX's version string.
    pub fn mlx_version(str_: *mut mlx_string) -> c_int;

    // --- device.h --------------------------------------------------------------

    /// A device of `type` at `index`.
    pub fn mlx_device_new_type(r#type: mlx_device_type, index: c_int) -> mlx_device;
    /// Frees a device.
    pub fn mlx_device_free(dev: mlx_device) -> c_int;

    // --- stream.h --------------------------------------------------------------

    /// The calling thread's default GPU stream (MLX 0.32.4 keeps one per
    /// thread), whose command encoder is registered for that thread alone.
    pub fn mlx_default_gpu_stream_new() -> mlx_stream;
    /// A new stream on `dev` whose command encoder is registered globally, so
    /// that any thread may evaluate on it; MLX synchronises nothing on it,
    /// and the caller serialises its use. The model path's stream.
    pub fn mlx_stream_new_thread_unsafe(dev: mlx_device) -> mlx_stream;
    /// Frees a stream handle.
    pub fn mlx_stream_free(stream: mlx_stream) -> c_int;
    /// Waits until everything scheduled on the stream is done.
    pub fn mlx_synchronize(stream: mlx_stream) -> c_int;

    // --- metal.h ---------------------------------------------------------------

    /// Whether the Metal backend is built in and a device is present.
    pub fn mlx_metal_is_available(res: *mut bool) -> c_int;
    /// Sets the path MLX loads its shader library from, the first place its
    /// lookup tries; a set path that fails to load is an error and never
    /// falls through to the later places. Read once, when MLX first opens
    /// the device.
    pub fn mlx_metal_set_metallib_path(path: *const c_char) -> c_int;

    // --- memory.h --------------------------------------------------------------

    /// Frees the buffer cache.
    pub fn mlx_clear_cache() -> c_int;
    /// The peak of the active memory since the start or the last reset.
    pub fn mlx_get_peak_memory(res: *mut usize) -> c_int;
    /// Sets the cache limit in bytes; `res` receives the previous limit.
    pub fn mlx_set_cache_limit(res: *mut usize, limit: usize) -> c_int;
    /// Sets the memory limit in bytes; `res` receives the previous limit.
    pub fn mlx_set_memory_limit(res: *mut usize, limit: usize) -> c_int;

    // --- transforms.h ----------------------------------------------------------

    /// Evaluates the arrays and waits for them.
    pub fn mlx_eval(outputs: mlx_vector_array) -> c_int;
    /// Schedules the arrays' evaluation without waiting.
    pub fn mlx_async_eval(outputs: mlx_vector_array) -> c_int;

    // --- fast.h ----------------------------------------------------------------

    /// Layer normalisation over the last axis; `weight` and `bias` may be null.
    pub fn mlx_fast_layer_norm(
        res: *mut mlx_array,
        x: mlx_array,
        weight: mlx_array,
        bias: mlx_array,
        eps: f32,
        s: mlx_stream,
    ) -> c_int;
    /// Fused attention over `[batch, heads, tokens, head width]`; `mask_mode`
    /// is `""`, `"causal"` or `"array"` with `mask_arr`; `sinks` may be null.
    pub fn mlx_fast_scaled_dot_product_attention(
        res: *mut mlx_array,
        queries: mlx_array,
        keys: mlx_array,
        values: mlx_array,
        scale: f32,
        mask_mode: *const c_char,
        mask_arr: mlx_array,
        sinks: mlx_array,
        force_fused: bool,
        s: mlx_stream,
    ) -> c_int;

    // --- ops.h -----------------------------------------------------------------

    /// Elements of `a` at `indices`, over the flattened array.
    pub fn mlx_take(res: *mut mlx_array, a: mlx_array, indices: mlx_array, s: mlx_stream) -> c_int;
    /// Slices of `a` at `indices` along `axis`: the rows of a table for axis 0,
    /// the embedding gather. (Finding 2 named `mlx_take` for the gather;
    /// in the headers `mlx_take` flattens and this is the row form.)
    pub fn mlx_take_axis(res: *mut mlx_array, a: mlx_array, indices: mlx_array, axis: c_int, s: mlx_stream) -> c_int;
    /// Elements of `a` at `indices` along `axis`, index for index.
    pub fn mlx_take_along_axis(
        res: *mut mlx_array,
        a: mlx_array,
        indices: mlx_array,
        axis: c_int,
        s: mlx_stream,
    ) -> c_int;
    /// `a @ b`.
    pub fn mlx_matmul(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    /// `alpha * (a @ b) + beta * c`, the bias as `c`.
    pub fn mlx_addmm(
        res: *mut mlx_array,
        c: mlx_array,
        a: mlx_array,
        b: mlx_array,
        alpha: f32,
        beta: f32,
        s: mlx_stream,
    ) -> c_int;
    /// The cast.
    pub fn mlx_astype(res: *mut mlx_array, a: mlx_array, dtype: mlx_dtype, s: mlx_stream) -> c_int;
    /// The error function, element by element.
    pub fn mlx_erf(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    /// The hyperbolic tangent, element by element: the activation of the
    /// pair head's dense stage (layer plan step 9).
    pub fn mlx_tanh(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    /// `a + b` with broadcasting.
    pub fn mlx_add(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    /// `a - b` with broadcasting.
    pub fn mlx_subtract(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    /// `a * b` with broadcasting.
    pub fn mlx_multiply(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    /// `a / b` with broadcasting.
    pub fn mlx_divide(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    /// The sum over one axis.
    pub fn mlx_sum_axis(res: *mut mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) -> c_int;
    /// The sum over `axes_num` axes.
    pub fn mlx_sum_axes(
        res: *mut mlx_array,
        a: mlx_array,
        axes: *const c_int,
        axes_num: usize,
        keepdims: bool,
        s: mlx_stream,
    ) -> c_int;
    /// The mean over one axis.
    pub fn mlx_mean_axis(res: *mut mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) -> c_int;
    /// The array in a new shape of `shape_num` extents.
    pub fn mlx_reshape(
        res: *mut mlx_array,
        a: mlx_array,
        shape: *const c_int,
        shape_num: usize,
        s: mlx_stream,
    ) -> c_int;
    /// The slice `start..stop` by `strides` in every dimension.
    pub fn mlx_slice(
        res: *mut mlx_array,
        a: mlx_array,
        start: *const c_int,
        start_num: usize,
        stop: *const c_int,
        stop_num: usize,
        strides: *const c_int,
        strides_num: usize,
        s: mlx_stream,
    ) -> c_int;
    /// The axes permuted.
    pub fn mlx_transpose_axes(
        res: *mut mlx_array,
        a: mlx_array,
        axes: *const c_int,
        axes_num: usize,
        s: mlx_stream,
    ) -> c_int;
    /// A dimension of extent one inserted at `axis`.
    pub fn mlx_expand_dims(res: *mut mlx_array, a: mlx_array, axis: c_int, s: mlx_stream) -> c_int;
    /// The dimensions `axes` of extent one removed.
    pub fn mlx_squeeze_axes(
        res: *mut mlx_array,
        a: mlx_array,
        axes: *const c_int,
        axes_num: usize,
        s: mlx_stream,
    ) -> c_int;
    /// The arrays joined along `axis`.
    pub fn mlx_concatenate_axis(res: *mut mlx_array, arrays: mlx_vector_array, axis: c_int, s: mlx_stream) -> c_int;
    /// `x` where `condition`, else `y`.
    pub fn mlx_where(res: *mut mlx_array, condition: mlx_array, x: mlx_array, y: mlx_array, s: mlx_stream) -> c_int;
    /// `a == b` element by element with broadcasting, a boolean array: the
    /// block-diagonal attention mask of a packed batch is the equality of a
    /// row's sequence index with a column's (step 3 of the plan).
    pub fn mlx_equal(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    /// `1 / sqrt(a)`, element by element.
    pub fn mlx_rsqrt(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    /// `a * a`, element by element.
    pub fn mlx_square(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    /// An array of `shape` filled with the scalar `vals`.
    pub fn mlx_full(
        res: *mut mlx_array,
        shape: *const c_int,
        shape_num: usize,
        vals: mlx_array,
        dtype: mlx_dtype,
        s: mlx_stream,
    ) -> c_int;
    /// `mx.quantize`: `w` quantised along its last axis in groups of
    /// `group_size` at `bits` bits in `mode` (`"affine"`, `"mxfp8"`,
    /// `"nvfp4"`, ...), the result the packed codes and the scales, and for
    /// `affine` the biases; a result vector whose `ctx` is null is
    /// allocated. The cache build's quantiser of the mxfp8 and affine
    /// tensors (layer plan, `### The quantisation ruling and the cache`).
    pub fn mlx_quantize(
        res: *mut mlx_vector_array,
        w: mlx_array,
        group_size: mlx_optional_int,
        bits: mlx_optional_int,
        mode: *const c_char,
        global_scale: mlx_array,
        s: mlx_stream,
    ) -> c_int;
    /// An array of `shape` filled with zero.
    pub fn mlx_zeros(
        res: *mut mlx_array,
        shape: *const c_int,
        shape_num: usize,
        dtype: mlx_dtype,
        s: mlx_stream,
    ) -> c_int;

    // The decoders of the generative models (layer plan step 21).

    /// `x @ dequantize(w)ᵀ` with `transpose` set: the quantised layer
    /// (`crate::mlx::quantized_linear`), in `mode` with its group size and
    /// bits; `biases` is null outside the mode `affine`.
    pub fn mlx_quantized_matmul(
        res: *mut mlx_array,
        x: mlx_array,
        w: mlx_array,
        scales: mlx_array,
        biases: mlx_array,
        transpose: bool,
        group_size: mlx_optional_int,
        bits: mlx_optional_int,
        mode: *const c_char,
        s: mlx_stream,
    ) -> c_int;
    /// The float values of packed codes: the rows of a quantised embedding
    /// table a gather took. `biases` and `global_scale` may be null; an
    /// absent `dtype` is the scales' type.
    pub fn mlx_dequantize(
        res: *mut mlx_array,
        w: mlx_array,
        scales: mlx_array,
        biases: mlx_array,
        group_size: mlx_optional_int,
        bits: mlx_optional_int,
        mode: *const c_char,
        global_scale: mlx_array,
        dtype: mlx_optional_dtype,
        s: mlx_stream,
    ) -> c_int;
    /// RMS normalisation over the last axis, times `weight` where not null.
    pub fn mlx_fast_rms_norm(res: *mut mlx_array, x: mlx_array, weight: mlx_array, eps: f32, s: mlx_stream) -> c_int;
    /// Rotary positions over the first `dims` features of the last axis,
    /// starting at position `offset`; `freqs` (the periods), where not null,
    /// in place of `base`.
    pub fn mlx_fast_rope(
        res: *mut mlx_array,
        x: mlx_array,
        dims: c_int,
        traditional: bool,
        base: mlx_optional_float,
        scale: f32,
        offset: c_int,
        freqs: mlx_array,
        s: mlx_stream,
    ) -> c_int;
    /// The gated delta rule over a sequence: the output and the final
    /// state, in that order. `initial_state` and `mask` may be null.
    pub fn mlx_fast_gated_delta_update(
        res: *mut mlx_vector_array,
        queries: mlx_array,
        keys: mlx_array,
        values: mlx_array,
        gates: mlx_array,
        beta_: mlx_array,
        initial_state: mlx_array,
        mask: mlx_array,
        s: mlx_stream,
    ) -> c_int;
    /// A one-dimensional convolution over `[batch, length, channels]`, the
    /// weight `[out, kernel, in / groups]`.
    pub fn mlx_conv1d(
        res: *mut mlx_array,
        input: mlx_array,
        weight: mlx_array,
        stride: c_int,
        padding: c_int,
        dilation: c_int,
        groups: c_int,
        s: mlx_stream,
    ) -> c_int;
    /// `1 / (1 + exp(-a))`.
    pub fn mlx_sigmoid(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    /// `exp(a)`.
    pub fn mlx_exp(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    /// `log(exp(a) + exp(b))`, stable; with `b` zero the softplus.
    pub fn mlx_logaddexp(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    /// `-a`.
    pub fn mlx_negative(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    /// The index of the largest element along `axis`, the first on a tie.
    pub fn mlx_argmax_axis(res: *mut mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) -> c_int;
    /// The key of MLX's random generator for `seed` (`random.h`).
    pub fn mlx_random_key(res: *mut mlx_array, seed: u64) -> c_int;
    /// One draw along `axis` from the softmax of `logits`, under `key`
    /// (`random.h`): MLX's categorical sampling, which the generation loop
    /// never calls; `runtime/tests/sampler_cost.rs` measures asirl's own
    /// sampler against it (plan step 53).
    pub fn mlx_random_categorical(
        res: *mut mlx_array,
        logits: mlx_array,
        axis: c_int,
        key: mlx_array,
        s: mlx_stream,
    ) -> c_int;
}

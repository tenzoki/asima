/* The Metal host module: every Metal object the runtime touches lives behind
 * this flat C interface, and the Rust side (runtime/src/gpu/host.rs) declares
 * these functions by hand. The two must agree line for line; the GPU self-test
 * (runtime/tests/gpu_selftest.rs) exercises every function.
 *
 * Conventions
 *   - A function that can fail returns mh_status: MH_OK, or MH_FAILED with
 *     *error set to a string the caller frees with mh_string_free. An error
 *     out-parameter may be NULL when the caller does not want the text.
 *   - Objective-C exceptions never leave the module: each entry point catches
 *     them and reports them as an error string.
 *   - Handles are opaque. Device, buffer and library handles are released by
 *     their release function; a pipeline belongs to its library and lives as
 *     long as the library does; a pass is released by mh_pass_release after
 *     mh_pass_wait or when it is abandoned.
 *   - Device, buffer, library and pipeline handles may be used from any
 *     thread. A pass is used from one thread at a time.
 */

#ifndef ASIRL_METAL_HOST_H
#define ASIRL_METAL_HOST_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mh_device mh_device;
typedef struct mh_buffer mh_buffer;
typedef struct mh_library mh_library;
typedef struct mh_pipeline mh_pipeline;
typedef struct mh_pass mh_pass;

typedef int32_t mh_status;
enum { MH_OK = 0, MH_FAILED = 1 };

/* A function constant for a pipeline: the index of its [[function_constant(n)]]
 * declaration in the shader, its type, and its value as 32 bits. A float is
 * passed as the bits of an IEEE 754 single, a bool as 0 or 1. */
typedef uint32_t mh_constant_kind;
enum { MH_CONSTANT_UINT32 = 0, MH_CONSTANT_BOOL = 1, MH_CONSTANT_FLOAT = 2 };

typedef struct mh_constant {
    uint32_t index;
    mh_constant_kind kind;
    uint32_t bits;
} mh_constant;

/* Frees a string the module returned: an error text or a device name. */
void mh_string_free(char *string);

/* The page size of the machine. A wrapped buffer starts on a page boundary
 * and covers whole pages. */
size_t mh_page_size(void);

/* --- Device ---------------------------------------------------------------- */

/* The highest Apple GPU family of the system's default GPU, as its number
 * (7 for Apple7 and so on; 0 when it supports none), and the GPU's name,
 * which the caller frees with mh_string_free. Opens no device and creates
 * no command queue: the floor check of runtime/src/device.rs runs on it
 * before any device is opened. Fails without a GPU. */
mh_status mh_device_family(uint32_t *family, char **name, char **error);
/* Opens the system's default GPU and its command queue. Fails without a GPU
 * and on a GPU below the Apple8 family (the family of the M2), the floor of
 * the runtime; runtime/src/device.rs refuses such a device first, naming
 * the chip, so this refusal is the second line. */
mh_status mh_device_open(mh_device **out, char **error);
void mh_device_release(mh_device *device);
/* The device's name, freed by the caller with mh_string_free. */
char *mh_device_name(const mh_device *device);
/* The highest Apple GPU family the device supports, as its number: 7 for
 * Apple7 and so on; 0 when it supports none. */
uint32_t mh_device_gpu_family(const mh_device *device);

/* --- Buffers ---------------------------------------------------------------- */

/* A buffer in shared storage, readable and writable by the CPU and the GPU. */
mh_status mh_buffer_create(mh_device *device, size_t length, mh_buffer **out, char **error);
/* Wraps memory the caller owns as a buffer in shared storage without a copy.
 * The pointer lies on a page boundary and the length is a whole number of
 * pages, else Metal refuses and the call fails. The memory stays the
 * caller's: it must outlive the buffer and the caller frees it. */
mh_status mh_buffer_wrap(mh_device *device, void *memory, size_t length, mh_buffer **out, char **error);
void *mh_buffer_contents(const mh_buffer *buffer);
size_t mh_buffer_length(const mh_buffer *buffer);
void mh_buffer_release(mh_buffer *buffer);

/* --- Libraries and pipelines ---------------------------------------------- */

/* Compiles a library from Metal Shading Language source. */
mh_status mh_library_compile(mh_device *device, const char *source, mh_library **out, char **error);
/* Compiles a library with safe math (MTLMathModeSafe: no fast-math
 * rewrites, IEEE 754 division) and the precise math functions, for a kernel
 * whose float32 results are specified bit for bit against a CPU reference
 * (runtime/gpu/kernels/nvfp4.metal). Floating-point contraction is the
 * source's to switch off, with its own pragma; this call does not cache.
 * runtime/tests/kernel_nvfp4.rs exercises it, not the GPU self-test. */
mh_status mh_library_compile_safe(mh_device *device, const char *source, mh_library **out, char **error);
void mh_library_release(mh_library *library);
/* Compiles a library with the given preprocessor macros
 * (MTLCompileOptions.preprocessorMacros, each an unsigned integer), or
 * returns the one an earlier call compiled on the same device under the
 * same key. The key names the source and the macro set (the kernel
 * variants of runtime/src/gpu/variants.rs); the cache lives as long as the
 * process, and each returned handle is released with mh_library_release. */
mh_status mh_library_compile_cached(mh_device *device, const char *key, const char *source,
                                    const char *const *macro_names, const uint32_t *macro_values, size_t count,
                                    mh_library **out, char **error);
/* The keys of the cache, "<device registry id>|<key>", sorted and joined by
 * newlines; freed by the caller with mh_string_free. */
char *mh_library_cache_keys(void);

/* The compute pipeline of a function of the library, specialised with the
 * given function constants. The library caches it: a second call with the
 * same name and constants returns the same pipeline without compiling. The
 * pipeline is owned by the library. */
mh_status mh_library_pipeline(mh_library *library, const char *function_name, const mh_constant *constants,
                              size_t constant_count, mh_pipeline **out, char **error);
uint32_t mh_pipeline_max_threads_per_threadgroup(const mh_pipeline *pipeline);
uint32_t mh_pipeline_thread_execution_width(const mh_pipeline *pipeline);

/* --- Passes ---------------------------------------------------------------- */

/* Begins a compute pass: one command buffer with one compute encoder. */
mh_status mh_pass_begin(mh_device *device, mh_pass **out, char **error);
mh_status mh_pass_set_pipeline(mh_pass *pass, const mh_pipeline *pipeline, char **error);
mh_status mh_pass_set_buffer(mh_pass *pass, uint32_t index, const mh_buffer *buffer, size_t offset, char **error);
/* Binds up to 4 KiB of bytes the encoder copies at once. */
mh_status mh_pass_set_bytes(mh_pass *pass, uint32_t index, const void *bytes, size_t length, char **error);
/* Dispatches a grid of threads; Metal rounds the grid up to whole threadgroups
 * and masks the threads beyond it. */
mh_status mh_pass_dispatch_threads(mh_pass *pass, uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                   uint32_t group_x, uint32_t group_y, uint32_t group_z, char **error);
/* Ends the encoding and hands the command buffer to the GPU. */
mh_status mh_pass_commit(mh_pass *pass, char **error);
/* Waits until the GPU has run the pass; fails when the command buffer reports
 * an error. Returns the time the GPU spent on the pass in seconds. */
mh_status mh_pass_wait(mh_pass *pass, double *gpu_seconds, char **error);
void mh_pass_release(mh_pass *pass);

#ifdef __cplusplus
}
#endif

#endif /* ASIRL_METAL_HOST_H */

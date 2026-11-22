/* The Metal host module. See metal_host.h for the interface and its rules.
 *
 * Compiled by runtime/build.rs with ARC and Objective-C exceptions on. The
 * opaque handles of the interface are bridged Objective-C objects: a handle is
 * created with CFBridgingRetain and released with CFBridgingRelease, so ARC
 * keeps the object alive exactly as long as the caller holds the handle.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <string.h>
#include <unistd.h>

#include "metal_host.h"

/* --- Errors ------------------------------------------------------------------ */

static void set_error(char **error, NSString *message) {
    if (error == NULL) {
        return;
    }
    const char *text = message.UTF8String;
    *error = strdup(text != NULL ? text : "unknown error");
}

static mh_status fail(char **error, NSString *message) {
    set_error(error, message);
    return MH_FAILED;
}

static mh_status fail_with(char **error, NSString *what, NSError *reason) {
    NSString *detail = reason != nil ? reason.localizedDescription : @"no reason given";
    return fail(error, [NSString stringWithFormat:@"%@: %@", what, detail]);
}

static mh_status fail_exception(char **error, NSException *exception) {
    return fail(error, [NSString stringWithFormat:@"Objective-C exception %@: %@", exception.name, exception.reason]);
}

/* Every entry point that can fail runs its body inside this pair, so that no
 * exception leaves the module. */
#define MH_TRY @try {
#define MH_CATCH(error)                                                                                                \
    }                                                                                                                  \
    @catch (NSException * exception) {                                                                                 \
        return fail_exception((error), exception);                                                                     \
    }

void mh_string_free(char *string) {
    free(string);
}

size_t mh_page_size(void) {
    return (size_t)getpagesize();
}

/* --- Handle classes ------------------------------------------------------------- */

@interface MHDevice : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@end
@implementation MHDevice
@end

@interface MHBuffer : NSObject
@property(nonatomic, strong) id<MTLBuffer> buffer;
@end
@implementation MHBuffer
@end

@interface MHPipeline : NSObject
@property(nonatomic, strong) id<MTLComputePipelineState> state;
@end
@implementation MHPipeline
@end

@interface MHLibrary : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLLibrary> library;
/* Pipelines by function name and constants; guarded by @synchronized(self). */
@property(nonatomic, strong) NSMutableDictionary<NSString *, MHPipeline *> *pipelines;
@end
@implementation MHLibrary
@end

@interface MHPass : NSObject
@property(nonatomic, strong) id<MTLCommandBuffer> commands;
@property(nonatomic, strong) id<MTLComputeCommandEncoder> encoder;
@end
@implementation MHPass
@end

#define HANDLE(type, handle) ((__bridge type *)(handle))

/* --- Device ------------------------------------------------------------------ */

/* The Apple GPU families, highest first, with their numbers: every Apple
 * family the SDK declares, so that the number reported is the device's own
 * highest and not a ceiling of this table. */
static const struct {
    MTLGPUFamily family;
    uint32_t number;
} apple_families[] = {
    {MTLGPUFamilyApple11, 11}, {MTLGPUFamilyApple10, 10}, {MTLGPUFamilyApple9, 9}, {MTLGPUFamilyApple8, 8},
    {MTLGPUFamilyApple7, 7},   {MTLGPUFamilyApple6, 6},   {MTLGPUFamilyApple5, 5}, {MTLGPUFamilyApple4, 4},
    {MTLGPUFamilyApple3, 3},   {MTLGPUFamilyApple2, 2},   {MTLGPUFamilyApple1, 1},
};

/* The floor of the runtime: the Apple8 family, the family of the M2
 * (runtime/src/device.rs, which refuses a device below it naming the chip
 * before any device is opened). */
static const uint32_t floor_family = 8;

static uint32_t highest_apple_family(id<MTLDevice> device) {
    for (size_t i = 0; i < sizeof(apple_families) / sizeof(apple_families[0]); i++) {
        if ([device supportsFamily:apple_families[i].family]) {
            return apple_families[i].number;
        }
    }
    return 0;
}

mh_status mh_device_open(mh_device **out, char **error) {
    MH_TRY
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
        return fail(error, @"no Metal device");
    }
    uint32_t family = highest_apple_family(device);
    if (family < floor_family) {
        return fail(error, [NSString stringWithFormat:@"the GPU %@ (GPU family Apple%u) is below the Apple%u family, the M2's",
                                                      device.name, family, floor_family]);
    }
    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (queue == nil) {
        return fail(error, @"no command queue");
    }
    MHDevice *handle = [MHDevice new];
    handle.device = device;
    handle.queue = queue;
    *out = (mh_device *)CFBridgingRetain(handle);
    return MH_OK;
    MH_CATCH(error)
}

void mh_device_release(mh_device *device) {
    if (device != NULL) {
        CFBridgingRelease(device);
    }
}

char *mh_device_name(const mh_device *device) {
    const char *name = HANDLE(MHDevice, device).device.name.UTF8String;
    return strdup(name != NULL ? name : "");
}

uint32_t mh_device_gpu_family(const mh_device *device) {
    return highest_apple_family(HANDLE(MHDevice, device).device);
}

mh_status mh_device_family(uint32_t *family, char **name, char **error) {
    MH_TRY
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
        return fail(error, @"no Metal device");
    }
    const char *text = device.name.UTF8String;
    *family = highest_apple_family(device);
    *name = strdup(text != NULL ? text : "");
    return MH_OK;
    MH_CATCH(error)
}

/* --- Buffers ------------------------------------------------------------------ */

static mh_status buffer_handle(id<MTLBuffer> buffer, mh_buffer **out) {
    MHBuffer *handle = [MHBuffer new];
    handle.buffer = buffer;
    *out = (mh_buffer *)CFBridgingRetain(handle);
    return MH_OK;
}

mh_status mh_buffer_create(mh_device *device, size_t length, mh_buffer **out, char **error) {
    MH_TRY
    id<MTLBuffer> buffer = [HANDLE(MHDevice, device).device newBufferWithLength:length
                                                                       options:MTLResourceStorageModeShared];
    if (buffer == nil) {
        return fail(error, [NSString stringWithFormat:@"Metal did not create a buffer of %zu bytes", length]);
    }
    return buffer_handle(buffer, out);
    MH_CATCH(error)
}

mh_status mh_buffer_wrap(mh_device *device, void *memory, size_t length, mh_buffer **out, char **error) {
    MH_TRY
    size_t page = mh_page_size();
    if ((uintptr_t)memory % page != 0 || length % page != 0) {
        return fail(error, [NSString stringWithFormat:@"memory at %p with %zu bytes is not page aligned (page size %zu)",
                                                      memory, length, page]);
    }
    id<MTLBuffer> buffer = [HANDLE(MHDevice, device).device newBufferWithBytesNoCopy:memory
                                                                             length:length
                                                                            options:MTLResourceStorageModeShared
                                                                        deallocator:nil];
    if (buffer == nil) {
        return fail(error, [NSString stringWithFormat:@"Metal did not wrap %zu bytes at %p", length, memory]);
    }
    return buffer_handle(buffer, out);
    MH_CATCH(error)
}

void *mh_buffer_contents(const mh_buffer *buffer) {
    return HANDLE(MHBuffer, buffer).buffer.contents;
}

size_t mh_buffer_length(const mh_buffer *buffer) {
    return (size_t)HANDLE(MHBuffer, buffer).buffer.length;
}

void mh_buffer_release(mh_buffer *buffer) {
    if (buffer != NULL) {
        CFBridgingRelease(buffer);
    }
}

/* --- Libraries and pipelines ------------------------------------------------- */

/* Compiles `source` with `options` into a library handle. */
static mh_status compile_library(mh_device *device, const char *source, MTLCompileOptions *options, mh_library **out,
                                 char **error) {
    NSString *text = [NSString stringWithUTF8String:source];
    if (text == nil) {
        return fail(error, @"the shader source is not UTF-8");
    }
    NSError *reason = nil;
    id<MTLLibrary> library = [HANDLE(MHDevice, device).device newLibraryWithSource:text options:options error:&reason];
    if (library == nil) {
        return fail_with(error, @"the shader source did not compile", reason);
    }
    MHLibrary *handle = [MHLibrary new];
    handle.device = HANDLE(MHDevice, device).device;
    handle.library = library;
    handle.pipelines = [NSMutableDictionary new];
    *out = (mh_library *)CFBridgingRetain(handle);
    return MH_OK;
}

mh_status mh_library_compile(mh_device *device, const char *source, mh_library **out, char **error) {
    MH_TRY
    return compile_library(device, source, [MTLCompileOptions new], out, error);
    MH_CATCH(error)
}

mh_status mh_library_compile_safe(mh_device *device, const char *source, mh_library **out, char **error) {
    MH_TRY
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.mathMode = MTLMathModeSafe;
    options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    return compile_library(device, source, options, out, error);
    MH_CATCH(error)
}

/* The libraries mh_library_compile_cached compiled, by device and key. The
 * cache holds them for the life of the process, so that every model that
 * takes the same kernel variant shares one library and its pipelines. */
static NSMutableDictionary<NSString *, MHLibrary *> *cached_libraries(void) {
    static NSMutableDictionary<NSString *, MHLibrary *> *cache;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
      cache = [NSMutableDictionary new];
    });
    return cache;
}

mh_status mh_library_compile_cached(mh_device *device, const char *key, const char *source,
                                    const char *const *macro_names, const uint32_t *macro_values, size_t count,
                                    mh_library **out, char **error) {
    MH_TRY
    NSString *name = [NSString stringWithUTF8String:key];
    NSString *text = [NSString stringWithUTF8String:source];
    if (name == nil || text == nil) {
        return fail(error, @"the cache key or the shader source is not UTF-8");
    }
    id<MTLDevice> metal = HANDLE(MHDevice, device).device;
    NSString *slot = [NSString stringWithFormat:@"%llu|%@", (unsigned long long)metal.registryID, name];
    NSMutableDictionary<NSString *, MHLibrary *> *cache = cached_libraries();
    @synchronized(cache) {
        MHLibrary *found = cache[slot];
        if (found != nil) {
            *out = (mh_library *)CFBridgingRetain(found);
            return MH_OK;
        }
        NSMutableDictionary<NSString *, NSObject *> *macros = [NSMutableDictionary new];
        for (size_t i = 0; i < count; i++) {
            NSString *macro = [NSString stringWithUTF8String:macro_names[i]];
            if (macro == nil) {
                return fail(error, @"a macro name is not UTF-8");
            }
            macros[macro] = @(macro_values[i]);
        }
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.preprocessorMacros = macros;
        NSError *reason = nil;
        id<MTLLibrary> library = [metal newLibraryWithSource:text options:options error:&reason];
        if (library == nil) {
            return fail_with(error, [NSString stringWithFormat:@"the shader source did not compile with %@", name],
                             reason);
        }
        MHLibrary *handle = [MHLibrary new];
        handle.device = metal;
        handle.library = library;
        handle.pipelines = [NSMutableDictionary new];
        cache[slot] = handle;
        *out = (mh_library *)CFBridgingRetain(handle);
    }
    return MH_OK;
    MH_CATCH(error)
}

char *mh_library_cache_keys(void) {
    NSMutableDictionary<NSString *, MHLibrary *> *cache = cached_libraries();
    NSString *joined = nil;
    @synchronized(cache) {
        joined = [[cache.allKeys sortedArrayUsingSelector:@selector(compare:)] componentsJoinedByString:@"\n"];
    }
    const char *text = joined.UTF8String;
    return strdup(text != NULL ? text : "");
}

void mh_library_release(mh_library *library) {
    if (library != NULL) {
        CFBridgingRelease(library);
    }
}

static NSString *pipeline_key(NSString *name, const mh_constant *constants, size_t count) {
    NSMutableString *key = [name mutableCopy];
    for (size_t i = 0; i < count; i++) {
        [key appendFormat:@"\x1f%u:%u:%u", constants[i].index, constants[i].kind, constants[i].bits];
    }
    return key;
}

static MTLFunctionConstantValues *constant_values(const mh_constant *constants, size_t count, char **error) {
    MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
    for (size_t i = 0; i < count; i++) {
        uint32_t bits = constants[i].bits;
        switch (constants[i].kind) {
        case MH_CONSTANT_UINT32:
            [values setConstantValue:&bits type:MTLDataTypeUInt atIndex:constants[i].index];
            break;
        case MH_CONSTANT_BOOL: {
            bool flag = bits != 0;
            [values setConstantValue:&flag type:MTLDataTypeBool atIndex:constants[i].index];
            break;
        }
        case MH_CONSTANT_FLOAT: {
            float value;
            memcpy(&value, &bits, sizeof value);
            [values setConstantValue:&value type:MTLDataTypeFloat atIndex:constants[i].index];
            break;
        }
        default:
            set_error(error, [NSString stringWithFormat:@"unknown constant kind %u at index %u", constants[i].kind,
                                                        constants[i].index]);
            return nil;
        }
    }
    return values;
}

mh_status mh_library_pipeline(mh_library *library, const char *function_name, const mh_constant *constants,
                              size_t constant_count, mh_pipeline **out, char **error) {
    MH_TRY
    MHLibrary *handle = HANDLE(MHLibrary, library);
    NSString *name = [NSString stringWithUTF8String:function_name];
    if (name == nil) {
        return fail(error, @"the function name is not UTF-8");
    }
    NSString *key = pipeline_key(name, constants, constant_count);
    @synchronized(handle) {
        MHPipeline *cached = handle.pipelines[key];
        if (cached != nil) {
            *out = (__bridge mh_pipeline *)cached;
            return MH_OK;
        }
        MTLFunctionConstantValues *values = constant_values(constants, constant_count, error);
        if (values == nil) {
            return MH_FAILED;
        }
        NSError *reason = nil;
        id<MTLFunction> function = [handle.library newFunctionWithName:name constantValues:values error:&reason];
        if (function == nil) {
            return fail_with(error, [NSString stringWithFormat:@"no function %@ in the library", name], reason);
        }
        id<MTLComputePipelineState> state = [handle.device newComputePipelineStateWithFunction:function error:&reason];
        if (state == nil) {
            return fail_with(error, [NSString stringWithFormat:@"no pipeline for %@", name], reason);
        }
        MHPipeline *pipeline = [MHPipeline new];
        pipeline.state = state;
        handle.pipelines[key] = pipeline;
        *out = (__bridge mh_pipeline *)pipeline;
        return MH_OK;
    }
    MH_CATCH(error)
}

uint32_t mh_pipeline_max_threads_per_threadgroup(const mh_pipeline *pipeline) {
    return (uint32_t)HANDLE(MHPipeline, pipeline).state.maxTotalThreadsPerThreadgroup;
}

uint32_t mh_pipeline_thread_execution_width(const mh_pipeline *pipeline) {
    return (uint32_t)HANDLE(MHPipeline, pipeline).state.threadExecutionWidth;
}

/* --- Passes ------------------------------------------------------------------- */

mh_status mh_pass_begin(mh_device *device, mh_pass **out, char **error) {
    MH_TRY
    id<MTLCommandBuffer> commands = [HANDLE(MHDevice, device).queue commandBuffer];
    if (commands == nil) {
        return fail(error, @"no command buffer");
    }
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    if (encoder == nil) {
        return fail(error, @"no compute encoder");
    }
    MHPass *handle = [MHPass new];
    handle.commands = commands;
    handle.encoder = encoder;
    *out = (mh_pass *)CFBridgingRetain(handle);
    return MH_OK;
    MH_CATCH(error)
}

static mh_status encoder_of(const mh_pass *pass, id<MTLComputeCommandEncoder> *encoder, char **error) {
    *encoder = HANDLE(MHPass, pass).encoder;
    if (*encoder == nil) {
        return fail(error, @"the pass is committed; nothing can be encoded into it");
    }
    return MH_OK;
}

mh_status mh_pass_set_pipeline(mh_pass *pass, const mh_pipeline *pipeline, char **error) {
    MH_TRY
    id<MTLComputeCommandEncoder> encoder;
    if (encoder_of(pass, &encoder, error) != MH_OK) {
        return MH_FAILED;
    }
    [encoder setComputePipelineState:HANDLE(MHPipeline, pipeline).state];
    return MH_OK;
    MH_CATCH(error)
}

mh_status mh_pass_set_buffer(mh_pass *pass, uint32_t index, const mh_buffer *buffer, size_t offset, char **error) {
    MH_TRY
    id<MTLComputeCommandEncoder> encoder;
    if (encoder_of(pass, &encoder, error) != MH_OK) {
        return MH_FAILED;
    }
    [encoder setBuffer:HANDLE(MHBuffer, buffer).buffer offset:offset atIndex:index];
    return MH_OK;
    MH_CATCH(error)
}

mh_status mh_pass_set_bytes(mh_pass *pass, uint32_t index, const void *bytes, size_t length, char **error) {
    MH_TRY
    id<MTLComputeCommandEncoder> encoder;
    if (encoder_of(pass, &encoder, error) != MH_OK) {
        return MH_FAILED;
    }
    [encoder setBytes:bytes length:length atIndex:index];
    return MH_OK;
    MH_CATCH(error)
}

mh_status mh_pass_dispatch_threads(mh_pass *pass, uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                   uint32_t group_x, uint32_t group_y, uint32_t group_z, char **error) {
    MH_TRY
    id<MTLComputeCommandEncoder> encoder;
    if (encoder_of(pass, &encoder, error) != MH_OK) {
        return MH_FAILED;
    }
    [encoder dispatchThreads:MTLSizeMake(grid_x, grid_y, grid_z)
        threadsPerThreadgroup:MTLSizeMake(group_x, group_y, group_z)];
    return MH_OK;
    MH_CATCH(error)
}

mh_status mh_pass_commit(mh_pass *pass, char **error) {
    MH_TRY
    MHPass *handle = HANDLE(MHPass, pass);
    id<MTLComputeCommandEncoder> encoder;
    if (encoder_of(pass, &encoder, error) != MH_OK) {
        return MH_FAILED;
    }
    [encoder endEncoding];
    handle.encoder = nil;
    [handle.commands commit];
    return MH_OK;
    MH_CATCH(error)
}

mh_status mh_pass_wait(mh_pass *pass, double *gpu_seconds, char **error) {
    MH_TRY
    MHPass *handle = HANDLE(MHPass, pass);
    if (handle.encoder != nil) {
        return fail(error, @"the pass is not committed; nothing to wait for");
    }
    [handle.commands waitUntilCompleted];
    if (handle.commands.status != MTLCommandBufferStatusCompleted) {
        return fail_with(error, [NSString stringWithFormat:@"the pass ended with status %lu", (unsigned long)handle.commands.status],
                         handle.commands.error);
    }
    if (gpu_seconds != NULL) {
        *gpu_seconds = handle.commands.GPUEndTime - handle.commands.GPUStartTime;
    }
    return MH_OK;
    MH_CATCH(error)
}

void mh_pass_release(mh_pass *pass) {
    if (pass != NULL) {
        MHPass *handle = HANDLE(MHPass, pass);
        // An encoder that was never ended would keep its command buffer open.
        if (handle.encoder != nil) {
            [handle.encoder endEncoding];
            handle.encoder = nil;
        }
        CFBridgingRelease(pass);
    }
}

//! Hand-written declarations of the Metal host module, `gpu/host/metal_host.h`.
//! The header is the contract; this file mirrors it function for function and
//! the GPU self-test exercises every declaration, since no compiler checks the
//! two against each other.

use std::ffi::{c_char, c_double, c_void};

/// An opaque handle of the host module. The zero-sized array keeps the type
/// from being constructed on the Rust side.
macro_rules! opaque {
    ($($name:ident),*) => {
        $(
            #[repr(C)]
            pub(crate) struct $name {
                _opaque: [u8; 0],
            }
        )*
    };
}

opaque!(MhDevice, MhBuffer, MhLibrary, MhPipeline, MhPass);

pub(crate) type MhStatus = i32;
pub(crate) const MH_OK: MhStatus = 0;

pub(crate) type MhConstantKind = u32;
pub(crate) const MH_CONSTANT_UINT32: MhConstantKind = 0;
pub(crate) const MH_CONSTANT_BOOL: MhConstantKind = 1;
pub(crate) const MH_CONSTANT_FLOAT: MhConstantKind = 2;

/// `mh_constant` of the header.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct MhConstant {
    pub(crate) index: u32,
    pub(crate) kind: MhConstantKind,
    pub(crate) bits: u32,
}

unsafe extern "C" {
    pub(crate) fn mh_string_free(string: *mut c_char);
    pub(crate) fn mh_page_size() -> usize;

    pub(crate) fn mh_device_family(family: *mut u32, name: *mut *mut c_char, error: *mut *mut c_char) -> MhStatus;
    pub(crate) fn mh_device_open(out: *mut *mut MhDevice, error: *mut *mut c_char) -> MhStatus;
    pub(crate) fn mh_device_release(device: *mut MhDevice);
    pub(crate) fn mh_device_name(device: *const MhDevice) -> *mut c_char;
    pub(crate) fn mh_device_gpu_family(device: *const MhDevice) -> u32;

    pub(crate) fn mh_buffer_create(
        device: *mut MhDevice,
        length: usize,
        out: *mut *mut MhBuffer,
        error: *mut *mut c_char,
    ) -> MhStatus;
    pub(crate) fn mh_buffer_wrap(
        device: *mut MhDevice,
        memory: *mut c_void,
        length: usize,
        out: *mut *mut MhBuffer,
        error: *mut *mut c_char,
    ) -> MhStatus;
    pub(crate) fn mh_buffer_contents(buffer: *const MhBuffer) -> *mut c_void;
    pub(crate) fn mh_buffer_length(buffer: *const MhBuffer) -> usize;
    pub(crate) fn mh_buffer_release(buffer: *mut MhBuffer);

    pub(crate) fn mh_library_compile(
        device: *mut MhDevice,
        source: *const c_char,
        out: *mut *mut MhLibrary,
        error: *mut *mut c_char,
    ) -> MhStatus;
    pub(crate) fn mh_library_compile_safe(
        device: *mut MhDevice,
        source: *const c_char,
        out: *mut *mut MhLibrary,
        error: *mut *mut c_char,
    ) -> MhStatus;
    pub(crate) fn mh_library_release(library: *mut MhLibrary);
    pub(crate) fn mh_library_compile_cached(
        device: *mut MhDevice,
        key: *const c_char,
        source: *const c_char,
        macro_names: *const *const c_char,
        macro_values: *const u32,
        count: usize,
        out: *mut *mut MhLibrary,
        error: *mut *mut c_char,
    ) -> MhStatus;
    pub(crate) fn mh_library_cache_keys() -> *mut c_char;

    pub(crate) fn mh_library_pipeline(
        library: *mut MhLibrary,
        function_name: *const c_char,
        constants: *const MhConstant,
        constant_count: usize,
        out: *mut *mut MhPipeline,
        error: *mut *mut c_char,
    ) -> MhStatus;
    pub(crate) fn mh_pipeline_max_threads_per_threadgroup(pipeline: *const MhPipeline) -> u32;
    pub(crate) fn mh_pipeline_thread_execution_width(pipeline: *const MhPipeline) -> u32;

    pub(crate) fn mh_pass_begin(device: *mut MhDevice, out: *mut *mut MhPass, error: *mut *mut c_char) -> MhStatus;
    pub(crate) fn mh_pass_set_pipeline(
        pass: *mut MhPass,
        pipeline: *const MhPipeline,
        error: *mut *mut c_char,
    ) -> MhStatus;
    pub(crate) fn mh_pass_set_buffer(
        pass: *mut MhPass,
        index: u32,
        buffer: *const MhBuffer,
        offset: usize,
        error: *mut *mut c_char,
    ) -> MhStatus;
    pub(crate) fn mh_pass_set_bytes(
        pass: *mut MhPass,
        index: u32,
        bytes: *const c_void,
        length: usize,
        error: *mut *mut c_char,
    ) -> MhStatus;
    pub(crate) fn mh_pass_dispatch_threads(
        pass: *mut MhPass,
        grid_x: u32,
        grid_y: u32,
        grid_z: u32,
        group_x: u32,
        group_y: u32,
        group_z: u32,
        error: *mut *mut c_char,
    ) -> MhStatus;
    pub(crate) fn mh_pass_commit(pass: *mut MhPass, error: *mut *mut c_char) -> MhStatus;
    pub(crate) fn mh_pass_wait(pass: *mut MhPass, gpu_seconds: *mut c_double, error: *mut *mut c_char) -> MhStatus;
    pub(crate) fn mh_pass_release(pass: *mut MhPass);
}

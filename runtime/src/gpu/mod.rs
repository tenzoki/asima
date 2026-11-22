//! The GPU layer: a safe interface over the Metal host module.
//!
//! Every Metal object lives inside the Objective-C module `gpu/host/`; this
//! module owns its handles and turns its error strings into [`Error`]. The
//! shader sources are embedded here and compiled on the device at run time
//! ([`SELFTEST_SOURCE`] is the first of them).
//!
//! Lifetimes: a [`Buffer`], a [`Library`] and a [`Pass`] are made by a
//! [`Device`] and may outlive the `Device` value, because the host module keeps
//! the Metal device alive behind each of them. A [`Pipeline`] borrows its
//! [`Library`]. A pass is encoded, then [`Pass::commit`]ted, then
//! [`SubmittedPass::wait`]ed for; the types make the order the only one.
//!
//! The GPU routines live in [`routines`], one module per routine over this
//! interface; [`reference`] holds the CPU forms the tests check them against.

mod host;
pub mod reference;
pub mod routines;
pub mod variants;

use std::ffi::{CStr, CString, c_char, c_void};
use std::fmt;
use std::marker::PhantomData;
use std::ptr::{self, NonNull};

/// The kernels of the GPU self-test and of the mapped-buffer probe.
pub const SELFTEST_SOURCE: &str = include_str!("../../gpu/kernels/selftest.metal");

// Every routine source is compiled behind `common.metal`, the helpers the
// sources share: a library compiled from a string has no file to include, so
// the two are joined here.

/// The kernels of the `linear` routine ([`routines::linear`]); the product
/// helpers of `linear_common.metal` stand between the common helpers and
/// the kernel source, as they do for `gated_mlp`.
pub const LINEAR_SOURCE: &str = concat!(
    include_str!("../../gpu/kernels/common.metal"),
    include_str!("../../gpu/kernels/linear_common.metal"),
    include_str!("../../gpu/kernels/linear.metal")
);

/// The kernels of the `attention_packed` routine ([`routines::attention`]).
pub const ATTENTION_SOURCE: &str =
    concat!(include_str!("../../gpu/kernels/common.metal"), include_str!("../../gpu/kernels/attention.metal"));

/// The kernels of the `norm_residual` routine ([`routines::norm`]).
pub const NORM_SOURCE: &str =
    concat!(include_str!("../../gpu/kernels/common.metal"), include_str!("../../gpu/kernels/norm.metal"));

/// The kernels of the `embed_sum_norm` routine ([`routines::embed`]).
pub const EMBED_SOURCE: &str =
    concat!(include_str!("../../gpu/kernels/common.metal"), include_str!("../../gpu/kernels/embed.metal"));

/// The kernels of the `pool_normalise` routine ([`routines::pool`]).
pub const POOL_SOURCE: &str =
    concat!(include_str!("../../gpu/kernels/common.metal"), include_str!("../../gpu/kernels/pool.metal"));

/// The kernels of the `gated_activation` routine ([`routines::gate`]).
pub const GATE_SOURCE: &str =
    concat!(include_str!("../../gpu/kernels/common.metal"), include_str!("../../gpu/kernels/gate.metal"));

/// The kernels of the `gated_mlp` routine ([`routines::mlp`]); the product
/// helpers of `linear_common.metal` stand in front of it, as for `linear`.
pub const MLP_SOURCE: &str = concat!(
    include_str!("../../gpu/kernels/common.metal"),
    include_str!("../../gpu/kernels/linear_common.metal"),
    include_str!("../../gpu/kernels/mlp.metal")
);

/// Every routine source, for a caller that compiles them all; each entry is
/// a complete library source.
pub const ROUTINE_SOURCES: [&str; 7] =
    [LINEAR_SOURCE, ATTENTION_SOURCE, NORM_SOURCE, EMBED_SOURCE, POOL_SOURCE, GATE_SOURCE, MLP_SOURCE];

/// The kernels of the `nvfp4` quantiser ([`routines::nvfp4`]). It stands
/// outside [`ROUTINE_SOURCES`] and the variant table: its library is compiled
/// by [`Device::compile_safe`], with safe math, and the source switches
/// floating-point contraction off, so that its float32 arithmetic is the CPU
/// reference's operation for operation.
pub const NVFP4_SOURCE: &str = include_str!("../../gpu/kernels/nvfp4.metal");

/// The largest number of bytes [`Pass::set_bytes`] binds; Metal's limit.
pub const MAX_INLINE_BYTES: usize = 4096;

/// An error the host module reported, or one the Rust side found before a
/// call reached the module, as its text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(String);

impl Error {
    /// An error found on the Rust side, with its text.
    pub(crate) fn new(text: impl Into<String>) -> Self {
        Error(text.into())
    }

    /// Takes the string the host module wrote into `error` and frees it.
    ///
    /// # Safety
    /// `error` holds a string the host module returned, or null.
    unsafe fn take(error: *mut c_char) -> Self {
        if error.is_null() {
            return Error("the host module failed without a message".to_string());
        }
        // SAFETY: the module returns a NUL-terminated string it allocated,
        // and nothing else frees it.
        let text = unsafe { CStr::from_ptr(error) }.to_string_lossy().into_owned();
        unsafe { host::mh_string_free(error) };
        Error(text)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

/// Runs one host call that follows the status-and-error convention and maps
/// its outcome to a `Result`.
macro_rules! host_call {
    ($call:expr) => {{
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: the caller of the macro upholds the call's own contract; the
        // error pointer is ours and read once.
        let status = unsafe { $call(&mut error) };
        if status == host::MH_OK { Ok(()) } else { Err(unsafe { Error::take(error) }) }
    }};
}

/// Checks the handle a successful host call wrote: a null one is a module
/// defect and is reported, not dereferenced.
fn handle<T>(raw: *mut T) -> Result<NonNull<T>, Error> {
    NonNull::new(raw).ok_or_else(|| Error("the host module reported success without a handle".to_string()))
}

/// The page size of the machine: a wrapped buffer starts on a page boundary
/// and covers whole pages.
#[must_use]
pub fn page_size() -> usize {
    // SAFETY: a pure query of the host module.
    unsafe { host::mh_page_size() }
}

// --- Device --------------------------------------------------------------------

/// The highest Apple GPU family of the system's default GPU, by number (0
/// when it supports none), and the GPU's name, read without opening a
/// device: the floor check of [`crate::device`] runs on it first.
pub fn default_gpu_family() -> Result<(u32, String), Error> {
    let mut family: u32 = 0;
    let mut name: *mut c_char = ptr::null_mut();
    host_call!(|error| host::mh_device_family(&raw mut family, &raw mut name, error))?;
    if name.is_null() {
        return Err(Error("the host module reported a GPU family without the GPU's name".to_string()));
    }
    // SAFETY: on success the module wrote a NUL-terminated string it
    // allocated, which is freed here and nowhere else.
    let text = unsafe {
        let text = CStr::from_ptr(name).to_string_lossy().into_owned();
        host::mh_string_free(name);
        text
    };
    Ok((family, text))
}

/// The system's default GPU with one command queue.
#[derive(Debug)]
pub struct Device {
    raw: NonNull<host::MhDevice>,
}

// SAFETY: the host module's device, buffer, library and pipeline handles may
// be used from any thread (metal_host.h, Conventions).
unsafe impl Send for Device {}
unsafe impl Sync for Device {}

impl Device {
    /// Opens the default GPU. Fails without one and below the Apple8 family,
    /// the M2's; a load refuses such a GPU earlier, naming the chip
    /// ([`crate::device`]).
    pub fn open() -> Result<Device, Error> {
        let mut raw: *mut host::MhDevice = ptr::null_mut();
        host_call!(|error| host::mh_device_open(&raw mut raw, error))?;
        Ok(Device { raw: handle(raw)? })
    }

    /// The device's name as Metal reports it.
    #[must_use]
    pub fn name(&self) -> String {
        // SAFETY: the device handle is live; the module returns a string it
        // allocated, which is freed below.
        unsafe {
            let name = host::mh_device_name(self.raw.as_ptr());
            let text = CStr::from_ptr(name).to_string_lossy().into_owned();
            host::mh_string_free(name);
            text
        }
    }

    /// The highest Apple GPU family the device supports, by number.
    #[must_use]
    pub fn gpu_family(&self) -> u32 {
        // SAFETY: the device handle is live.
        unsafe { host::mh_device_gpu_family(self.raw.as_ptr()) }
    }

    /// A buffer of `length` bytes in shared storage, zeroed by Metal.
    pub fn new_buffer(&self, length: usize) -> Result<Buffer, Error> {
        let mut raw: *mut host::MhBuffer = ptr::null_mut();
        host_call!(|error| host::mh_buffer_create(self.raw.as_ptr(), length, &raw mut raw, error))?;
        Ok(Buffer { raw: handle(raw)? })
    }

    /// Wraps memory the caller owns as a buffer without copying it. `memory`
    /// lies on a page boundary and `length` is a whole number of pages.
    ///
    /// # Safety
    /// The memory stays valid for `length` bytes until the buffer is dropped,
    /// and the caller writes to it through the GPU only where the memory is
    /// writable.
    pub unsafe fn wrap_buffer(&self, memory: *mut u8, length: usize) -> Result<Buffer, Error> {
        let mut raw: *mut host::MhBuffer = ptr::null_mut();
        host_call!(|error| host::mh_buffer_wrap(
            self.raw.as_ptr(),
            memory.cast::<c_void>(),
            length,
            &raw mut raw,
            error
        ))?;
        Ok(Buffer { raw: handle(raw)? })
    }

    /// Compiles Metal Shading Language source into a library.
    pub fn compile(&self, source: &str) -> Result<Library, Error> {
        let source = CString::new(source).map_err(|_| Error("the shader source holds a NUL byte".to_string()))?;
        let mut raw: *mut host::MhLibrary = ptr::null_mut();
        host_call!(|error| host::mh_library_compile(self.raw.as_ptr(), source.as_ptr(), &raw mut raw, error))?;
        Ok(Library { raw: handle(raw)?, macros: None })
    }

    /// Compiles Metal Shading Language source into a library with safe math
    /// (`MTLMathModeSafe`, IEEE 754 division, no fast-math rewrites) and the
    /// precise math functions, uncached: the options of a kernel whose
    /// float32 results are specified bit for bit ([`NVFP4_SOURCE`]).
    pub fn compile_safe(&self, source: &str) -> Result<Library, Error> {
        let source = CString::new(source).map_err(|_| Error("the shader source holds a NUL byte".to_string()))?;
        let mut raw: *mut host::MhLibrary = ptr::null_mut();
        host_call!(|error| host::mh_library_compile_safe(self.raw.as_ptr(), source.as_ptr(), &raw mut raw, error))?;
        Ok(Library { raw: handle(raw)?, macros: None })
    }

    /// Compiles `kernel`'s source with `macros` set
    /// (`MTLCompileOptions.preprocessorMacros`), or returns the library an
    /// earlier call compiled on this device for the same kernel, label and
    /// macros: the host keeps one library per key for the life of the
    /// process ([`cached_library_keys`]). `label` names the variant in the
    /// key, `m2`, `apple9` or a sweep candidate's.
    pub fn compile_variant(
        &self,
        kernel: variants::Kernel,
        label: &str,
        macros: &variants::MacroSet,
    ) -> Result<Library, Error> {
        let key = format!("{kernel}/{label}/{macros}");
        let key_text = CString::new(key).map_err(|_| Error("the library key holds a NUL byte".to_string()))?;
        let source =
            CString::new(kernel.source()).map_err(|_| Error("the shader source holds a NUL byte".to_string()))?;
        let names = macros
            .values()
            .iter()
            .map(|(name, _)| CString::new(*name))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| Error("a macro name holds a NUL byte".to_string()))?;
        let name_pointers: Vec<*const c_char> = names.iter().map(|name| name.as_ptr()).collect();
        let values: Vec<u32> = macros.values().iter().map(|(_, value)| *value).collect();
        let mut raw: *mut host::MhLibrary = ptr::null_mut();
        host_call!(|error| host::mh_library_compile_cached(
            self.raw.as_ptr(),
            key_text.as_ptr(),
            source.as_ptr(),
            name_pointers.as_ptr(),
            values.as_ptr(),
            values.len(),
            &raw mut raw,
            error
        ))?;
        Ok(Library { raw: handle(raw)?, macros: Some(macros.clone()) })
    }

    /// Begins a compute pass.
    pub fn begin_pass(&self) -> Result<Pass, Error> {
        let mut raw: *mut host::MhPass = ptr::null_mut();
        host_call!(|error| host::mh_pass_begin(self.raw.as_ptr(), &raw mut raw, error))?;
        Ok(Pass { raw: handle(raw)? })
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: the handle was returned by the module and is released once.
        unsafe { host::mh_device_release(self.raw.as_ptr()) }
    }
}

// --- Buffers -------------------------------------------------------------------

/// A Metal buffer in shared storage: the CPU and the GPU read the same bytes.
#[derive(Debug)]
pub struct Buffer {
    raw: NonNull<host::MhBuffer>,
}

// SAFETY: see `Device`.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    /// The length in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        // SAFETY: the buffer handle is live.
        unsafe { host::mh_buffer_length(self.raw.as_ptr()) }
    }

    /// Whether the buffer holds no byte.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The CPU address of the first byte.
    #[must_use]
    pub fn contents(&self) -> *mut u8 {
        // SAFETY: the buffer handle is live.
        unsafe { host::mh_buffer_contents(self.raw.as_ptr()) }.cast::<u8>()
    }

    /// The bytes as a slice.
    ///
    /// # Safety
    /// No pass that writes the buffer is in flight while the slice lives.
    #[must_use]
    pub unsafe fn bytes(&self) -> &[u8] {
        // SAFETY: shared storage is CPU-visible for the buffer's whole length;
        // the caller rules out a concurrent GPU write.
        unsafe { std::slice::from_raw_parts(self.contents(), self.len()) }
    }

    /// The bytes as a mutable slice. The exclusive borrow keeps the buffer out
    /// of every pass while the slice lives.
    ///
    /// # Safety
    /// No pass that uses the buffer is in flight, and a wrapped buffer's
    /// memory is writable.
    #[must_use]
    pub unsafe fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as for `bytes`, with the caller's exclusivity.
        unsafe { std::slice::from_raw_parts_mut(self.contents(), self.len()) }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: the handle was returned by the module and is released once.
        unsafe { host::mh_buffer_release(self.raw.as_ptr()) }
    }
}

// --- Libraries and pipelines ---------------------------------------------------

/// A function constant of a shader: the index of its `[[function_constant(n)]]`
/// declaration and its value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Constant {
    /// A `uint`.
    U32(u32, u32),
    /// A `bool`.
    Bool(u32, bool),
    /// A `float`.
    F32(u32, f32),
}

impl Constant {
    fn raw(self) -> host::MhConstant {
        match self {
            Constant::U32(index, value) => host::MhConstant { index, kind: host::MH_CONSTANT_UINT32, bits: value },
            Constant::Bool(index, value) => {
                host::MhConstant { index, kind: host::MH_CONSTANT_BOOL, bits: u32::from(value) }
            }
            Constant::F32(index, value) => {
                host::MhConstant { index, kind: host::MH_CONSTANT_FLOAT, bits: value.to_bits() }
            }
        }
    }
}

/// The keys of the libraries [`Device::compile_variant`] compiled in this
/// process, `<device registry id>|<kernel>/<label>/<macros>`, sorted.
#[must_use]
pub fn cached_library_keys() -> Vec<String> {
    // SAFETY: the call returns a string of the module's, freed below.
    let raw = unsafe { host::mh_library_cache_keys() };
    if raw.is_null() {
        return Vec::new();
    }
    // SAFETY: a NUL-terminated string the module allocated.
    let text = unsafe { CStr::from_ptr(raw) }.to_string_lossy().into_owned();
    // SAFETY: freed once, as the module's contract says.
    unsafe { host::mh_string_free(raw) };
    text.lines().filter(|line| !line.is_empty()).map(str::to_string).collect()
}

/// A compiled shader library with its cache of pipelines, and the macro set
/// it was compiled with (`None`: the source's own defaults).
#[derive(Debug)]
pub struct Library {
    raw: NonNull<host::MhLibrary>,
    macros: Option<variants::MacroSet>,
}

// SAFETY: see `Device`.
unsafe impl Send for Library {}
unsafe impl Sync for Library {}

impl Library {
    /// The value of the tunable macro `name` this library was compiled
    /// with: the macro set's, or the M2 default its source states
    /// (`gpu::variants`). A name no kernel has is an error.
    pub fn tunable(&self, name: &str) -> Result<u32, Error> {
        self.macros
            .as_ref()
            .and_then(|macros| macros.value(name))
            .or_else(|| variants::default_value(name))
            .ok_or_else(|| Error(format!("no kernel has the tunable {name}")))
    }

    /// The macro set the library was compiled with, if any.
    #[must_use]
    pub fn macros(&self) -> Option<&variants::MacroSet> {
        self.macros.as_ref()
    }

    /// The compute pipeline of `function_name`, specialised with `constants`.
    /// A repeated call with the same arguments returns the cached pipeline.
    pub fn pipeline(&self, function_name: &str, constants: &[Constant]) -> Result<Pipeline<'_>, Error> {
        let name = CString::new(function_name).map_err(|_| Error("the function name holds a NUL byte".to_string()))?;
        let raw_constants: Vec<host::MhConstant> = constants.iter().map(|constant| constant.raw()).collect();
        let mut raw: *mut host::MhPipeline = ptr::null_mut();
        host_call!(|error| host::mh_library_pipeline(
            self.raw.as_ptr(),
            name.as_ptr(),
            raw_constants.as_ptr(),
            raw_constants.len(),
            &raw mut raw,
            error
        ))?;
        Ok(Pipeline { raw: handle(raw)?, library: PhantomData })
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: the handle was returned by the module and is released once.
        unsafe { host::mh_library_release(self.raw.as_ptr()) }
    }
}

/// A compute pipeline, owned by its library.
#[derive(Debug, Clone, Copy)]
pub struct Pipeline<'library> {
    raw: NonNull<host::MhPipeline>,
    library: PhantomData<&'library Library>,
}

// SAFETY: see `Device`.
unsafe impl Send for Pipeline<'_> {}
unsafe impl Sync for Pipeline<'_> {}

impl Pipeline<'_> {
    /// The largest threadgroup the pipeline may be dispatched with.
    #[must_use]
    pub fn max_threads_per_threadgroup(&self) -> u32 {
        // SAFETY: the pipeline lives as long as the library it borrows.
        unsafe { host::mh_pipeline_max_threads_per_threadgroup(self.raw.as_ptr()) }
    }

    /// The number of threads the GPU runs in lockstep.
    #[must_use]
    pub fn thread_execution_width(&self) -> u32 {
        // SAFETY: as above.
        unsafe { host::mh_pipeline_thread_execution_width(self.raw.as_ptr()) }
    }
}

// --- Passes --------------------------------------------------------------------

/// A compute pass being encoded.
#[derive(Debug)]
pub struct Pass {
    raw: NonNull<host::MhPass>,
}

impl Pass {
    /// Selects the pipeline the following dispatches run.
    pub fn set_pipeline(&mut self, pipeline: Pipeline<'_>) -> Result<(), Error> {
        host_call!(|error| host::mh_pass_set_pipeline(self.raw.as_ptr(), pipeline.raw.as_ptr(), error))
    }

    /// Binds a buffer at `index` from `offset` on.
    pub fn set_buffer(&mut self, index: u32, buffer: &Buffer, offset: usize) -> Result<(), Error> {
        host_call!(|error| host::mh_pass_set_buffer(self.raw.as_ptr(), index, buffer.raw.as_ptr(), offset, error))
    }

    /// Binds a copy of `value` at `index`; at most [`MAX_INLINE_BYTES`].
    pub fn set_bytes<T: Copy>(&mut self, index: u32, value: &T) -> Result<(), Error> {
        let length = size_of::<T>();
        if length > MAX_INLINE_BYTES {
            return Err(Error(format!("{length} bytes exceed the {MAX_INLINE_BYTES} bytes set_bytes binds")));
        }
        host_call!(|error| host::mh_pass_set_bytes(
            self.raw.as_ptr(),
            index,
            ptr::from_ref(value).cast::<c_void>(),
            length,
            error
        ))
    }

    /// Dispatches `grid` threads in threadgroups of `group`.
    pub fn dispatch_threads(&mut self, grid: (u32, u32, u32), group: (u32, u32, u32)) -> Result<(), Error> {
        host_call!(|error| host::mh_pass_dispatch_threads(
            self.raw.as_ptr(),
            grid.0,
            grid.1,
            grid.2,
            group.0,
            group.1,
            group.2,
            error
        ))
    }

    /// Ends the encoding and hands the pass to the GPU.
    pub fn commit(self) -> Result<SubmittedPass, Error> {
        host_call!(|error| host::mh_pass_commit(self.raw.as_ptr(), error))?;
        let raw = self.raw;
        // The handle moves into the submitted pass; this value releases nothing.
        std::mem::forget(self);
        Ok(SubmittedPass { raw })
    }
}

impl Drop for Pass {
    fn drop(&mut self) {
        // SAFETY: the handle was returned by the module and is released once.
        unsafe { host::mh_pass_release(self.raw.as_ptr()) }
    }
}

/// A pass the GPU is running or has run.
#[derive(Debug)]
pub struct SubmittedPass {
    raw: NonNull<host::MhPass>,
}

impl SubmittedPass {
    /// Waits until the GPU has run the pass and returns the seconds the GPU
    /// spent on it. Fails when the command buffer reports an error.
    pub fn wait(self) -> Result<f64, Error> {
        let mut gpu_seconds = 0.0;
        host_call!(|error| host::mh_pass_wait(self.raw.as_ptr(), &raw mut gpu_seconds, error))?;
        Ok(gpu_seconds)
    }
}

impl Drop for SubmittedPass {
    fn drop(&mut self) {
        // SAFETY: the handle was returned by the module and is released once.
        unsafe { host::mh_pass_release(self.raw.as_ptr()) }
    }
}

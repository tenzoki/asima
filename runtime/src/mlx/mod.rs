//! MLX through mlx-c: the MLX path of the shipped runtime. The asirl
//! experiment built it (plan
//! `261114-1033-plan-asirl-experiment-multilingual-e5-base-over-mlx-c.md`,
//! step 2) behind a cargo feature, which layer plan step 7 retired; `build.rs`
//! links the mlx-c archives from the directory `runtime/foreign-libraries.json`
//! names.
//!
//! `ffi` holds the declarations read from the headers; this file wraps them so
//! that the forward of step 3 is written against owned handles and `Result`:
//!
//! - [`Array`] owns one `mlx_array` and frees it on drop; it is made from Rust
//!   memory ([`Array::from_f32`], [`Array::from_f16_bits`], [`Array::from_i32`],
//!   [`Array::from_bool`]) and read back after evaluation ([`Array::to_f32`],
//!   [`Array::to_f16_bits`]). [`Stream`] owns the GPU stream an operation is
//!   scheduled on, in one of two forms (`# Streams and threads` below).
//! - Every operation is a function taking `&Array` and `&Stream` and returning
//!   `Result<Array, Error>`: the `int` status of the C call becomes `Ok` or the
//!   `Err` below.
//! - **An MLX error is an [`Error`] of [`Code::Gpu`] and never an abort.**
//!   mlx-c's default error handler prints the message and exits the process;
//!   [`install_error_handler`] replaces it, once per process, with one that
//!   stores the message in a thread-local, and every wrapper that sees a
//!   failing status or a null handle takes that message as the error's
//!   reason. mlx-c calls the handler on the thread that made the failing call,
//!   before the call returns, which is what makes the thread-local the right
//!   store. [`Code::Gpu`] is the code because an MLX failure is a failure of
//!   the backend the model runs on, as a Metal failure is on the own path.
//!
//! Evaluation is lazy: an operation records a node, [`eval`] or
//! [`Array::eval`] runs the graph, and a readback evaluates first. The arrays
//! an operation returns are new handles; MLX shares the buffers underneath.
//!
//! # Streams and threads
//!
//! In MLX 0.32.4 a stream is bound to the thread that created it. The
//! default stream is kept per thread (`mlx/stream.cpp`,
//! `default_stream_storage`, a `thread_local`), and a stream's Metal command
//! encoder is registered in a map of the creating thread (`static` for the
//! first thread MLX saw, `thread_local` for every other,
//! `mlx/backend/metal/device.cpp`, `get_command_encoders`); evaluating an
//! array scheduled on it from another thread finds no encoder there, falls
//! through to a global map, and fails with "There is no Stream(gpu, n) in
//! current thread" (`get_command_encoder`). Synchronising the stream takes
//! the same lookup. So the two constructors differ in who may evaluate:
//!
//! - [`Stream::default_gpu`] is the calling thread's default stream, for a
//!   caller that creates and evaluates on one thread (the self-test).
//! - [`Stream::thread_unsafe_gpu`] is a new stream whose encoder is
//!   registered in the global map (`mlx_stream_new_thread_unsafe`,
//!   `new_thread_unsafe_stream`), so that any thread may evaluate on it.
//!   MLX synchronises nothing on such a stream; the caller serialises every
//!   evaluation on it, as `encoder_bert_mlx` does under its lock. Each call
//!   registers one more stream for the life of the process, as every MLX
//!   stream is; a model path takes one.
//!
//! The handles themselves move between threads: [`Stream`] and [`Array`] are
//! `Send`, and an evaluation on the wrong thread is an [`Error`], never
//! undefined behaviour. Neither is `Sync`, since evaluating an array writes
//! into it; a type that shares them across threads brings its own lock.
//!
//! # The shader library
//!
//! MLX's kernels are pre-built into `mlx.metallib`, a file the caller places
//! (spec C10). MLX reads the location once, when it first opens the device,
//! and looks in six places in order: a path set through
//! `mlx_metal_set_metallib_path` first, then beside the running binary,
//! bundle resources, and last the path the `CMake` build of MLX compiled into `libmlx.a`
//! (`mlx/backend/metal/device.cpp`, `load_default_library`, at the pinned
//! commit); a set path that fails to load throws, and the later places are
//! never tried. The build records under `bench/results/mlxc-build/` name the
//! compiled-in path, and on the build machine a file lies there.
//!
//! So asirl never leaves the path unset. [`set_shader_library`] is called by
//! every load over the MLX path with the load option `shader_library`: unset,
//! the location is `mlx.metallib` beside the caller's executable
//! ([`shader_library_location`]). The first call of the process checks that
//! the file exists and is readable, a missing one being [`Code::Missing`]
//! naming the backend, the path tried and the option that sets it, and only
//! then hands the path to MLX; a later call naming the same path does
//! nothing, and one naming another is [`Code::Argument`] naming both,
//! because MLX takes the path once per process. Every wrapper below that can
//! reach the device first calls [`ready`], which sets the default location
//! where no load has set one, so that no call of this module reaches MLX's
//! device with the path unset and none can load the compiled-in file.
//!
//! `encoder_bert_mlx` (step 3) is the XLM-RoBERTa forward written over these
//! wrappers.
//!
//! `recipe` and `cache_build` (companion plan
//! `261116-1028-plan-asirl-quantisation-cache-and-caller-gguf-v1.md`, step
//! 25) build the quantised file a generative model of the MLX path loads
//! from the cache: the recipe says per architecture what each published
//! tensor becomes, and the build writes it tensor by tensor, through
//! [`quantize`] for the mxfp8 and affine tensors and through the own nvfp4
//! kernel (`crate::gpu::routines::nvfp4`) for the nvfp4 ones.
//!
//! `decoder_qwen35` and `decoder_mistral` (layer plan step 21) are the text
//! models of the two generative models over these wrappers, loaded from that
//! file: `quantized_linear` is their quantised layer over
//! [`quantized_matmul`], and `decoder` what they share, the file's tensors
//! read into arrays, the key-value cache and the path's two calls.

pub mod cache_build;
pub mod decoder;
pub mod decoder_mistral;
pub mod decoder_qwen35;
pub mod encoder_bert_mlx;
pub mod ffi;
pub mod quantized_linear;
pub mod recipe;

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Mutex, Once};

use crate::{Code, Error};

// --- The error handler ------------------------------------------------------------

thread_local! {
    /// The message of the last MLX error on this thread, taken by the wrapper
    /// that saw the failing status.
    static LAST_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
}

static HANDLER: Once = Once::new();

unsafe extern "C" fn store_error(msg: *const c_char, _data: *mut c_void) {
    let text = if msg.is_null() {
        String::from("mlx reported an error without a message")
    } else {
        // SAFETY: mlx-c passes a NUL-terminated string that lives for the call.
        unsafe { CStr::from_ptr(msg) }.to_string_lossy().into_owned()
    };
    LAST_ERROR.with(|slot| *slot.borrow_mut() = Some(text));
}

/// Installs the error handler that turns an MLX error into an [`Error`].
/// [`ready`] calls it; a caller that reaches `ffi` directly calls [`ready`]
/// first, or an error exits the process through mlx-c's default handler.
pub fn install_error_handler() {
    HANDLER.call_once(|| {
        // SAFETY: the handler is a plain function with no data to free.
        unsafe { ffi::mlx_set_error_handler(Some(store_error), ptr::null_mut(), None) };
    });
}

/// Prepares the process for a call that can reach MLX's device: the error
/// handler installed, and the shader library's location set, the default
/// beside the executable where no load has set one (module header, `# The
/// shader library`). Every wrapper here that can open the device calls it.
pub fn ready() -> Result<(), Error> {
    install_error_handler();
    let mut slot = SHADER_LIBRARY.lock().map_err(|_| poisoned())?;
    if slot.is_none() {
        set_in(&mut slot, None)?;
    }
    Ok(())
}

// --- The shader library ----------------------------------------------------------

/// The file name of MLX's shader library, and of the default location.
pub const SHADER_LIBRARY_FILE: &str = "mlx.metallib";
/// The load option that names the location, as the C interface spells it.
pub const SHADER_LIBRARY_OPTION: &str = "shader_library";

/// The location handed to MLX in this process, once set.
static SHADER_LIBRARY: Mutex<Option<PathBuf>> = Mutex::new(None);

fn poisoned() -> Error {
    Error::internal("mlx: the lock of the shader library's location is poisoned")
}

/// The location a load names: `option` where set, else
/// [`SHADER_LIBRARY_FILE`] beside the caller's executable, since a static
/// library has no run-time location of its own (spec C10).
pub fn shader_library_location(option: Option<&Path>) -> Result<PathBuf, Error> {
    if let Some(path) = option {
        return Ok(path.to_path_buf());
    }
    let executable = std::env::current_exe().map_err(|error| {
        Error::new(
            Code::Missing,
            format!(
                "mlx: the shader library's default location is beside the executable, which the system does not name ({error}); set its location with the load option {SHADER_LIBRARY_OPTION}"
            ),
        )
    })?;
    let directory = executable.parent().unwrap_or_else(|| Path::new("/"));
    Ok(directory.join(SHADER_LIBRARY_FILE))
}

/// The location in force in this process, `None` before the first load or
/// call over MLX.
pub fn shader_library_in_force() -> Result<Option<PathBuf>, Error> {
    Ok(SHADER_LIBRARY.lock().map_err(|_| poisoned())?.clone())
}

/// Sets the shader library's location for the process before the first GPU
/// operation (module header, `# The shader library`): the location of
/// `option`, checked and handed to MLX on the first call, compared with the
/// one in force on every later call. Returns the location in force.
pub fn set_shader_library(option: Option<&Path>) -> Result<PathBuf, Error> {
    install_error_handler();
    let mut slot = SHADER_LIBRARY.lock().map_err(|_| poisoned())?;
    set_in(&mut slot, option)
}

/// [`set_shader_library`] under the lock the caller holds, so that the check
/// and the setting are one step for every thread.
fn set_in(slot: &mut Option<PathBuf>, option: Option<&Path>) -> Result<PathBuf, Error> {
    let wanted = shader_library_location(option)?;
    let named_by = if option.is_some() { "the load option" } else { "the default, beside the executable," };
    if let Some(in_force) = slot.as_ref() {
        if *in_force == wanted {
            return Ok(wanted);
        }
        return Err(Error::argument(format!(
            "mlx: the shader library is {} in this process, and {named_by} {SHADER_LIBRARY_OPTION} names {}; MLX takes the location once per process",
            in_force.display(),
            wanted.display()
        )));
    }
    let unusable = |reason: String, code: Code| {
        Error::new(
            code,
            format!(
                "mlx: the shader library {} {reason}; set its location with the load option {SHADER_LIBRARY_OPTION}, or place {SHADER_LIBRARY_FILE} beside the executable",
                wanted.display()
            ),
        )
    };
    match std::fs::metadata(&wanted) {
        Ok(metadata) if metadata.is_file() => {}
        Ok(_) => return Err(unusable("is not a file".to_string(), Code::Missing)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(unusable("does not exist".to_string(), Code::Missing));
        }
        Err(error) => return Err(unusable(format!("cannot be read ({error})"), Code::Io)),
    }
    std::fs::File::open(&wanted).map_err(|error| unusable(format!("cannot be read ({error})"), Code::Io))?;
    let text = wanted.to_str().ok_or_else(|| unusable("is not a UTF-8 path".to_string(), Code::Argument))?;
    let c_text = CString::new(text).map_err(|_| unusable("holds a NUL character".to_string(), Code::Argument))?;
    // SAFETY: a NUL-terminated string that outlives the call; MLX copies it.
    status(unsafe { ffi::mlx_metal_set_metallib_path(c_text.as_ptr()) }, "mlx_metal_set_metallib_path")?;
    *slot = Some(wanted.clone());
    Ok(wanted)
}

fn take_error(what: &str) -> Error {
    let message = LAST_ERROR.with(|slot| slot.borrow_mut().take());
    let reason = message.unwrap_or_else(|| format!("{what} failed and MLX gave no reason"));
    Error::new(Code::Gpu, format!("mlx: {reason}"))
}

/// The `int` status of an mlx-c call as a `Result`.
fn status(code: c_int, what: &str) -> Result<(), Error> {
    if code == 0 {
        // A call that succeeded may still have left a stale message from a
        // handler call it recovered from; the next failure overwrites it.
        Ok(())
    } else {
        Err(take_error(what))
    }
}

// --- Types -------------------------------------------------------------------------

/// The element types the runtime uses, by their `mlx_dtype` enumerators:
/// the forward's, and the cache build's (bf16 in, uint32 codes and uint8 or
/// bf16 scales out).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    /// `MLX_BOOL`.
    Bool,
    /// `MLX_UINT8`.
    Uint8,
    /// `MLX_UINT32`.
    Uint32,
    /// `MLX_INT32`.
    Int32,
    /// `MLX_FLOAT16`.
    Float16,
    /// `MLX_FLOAT32`.
    Float32,
    /// `MLX_BFLOAT16`.
    Bfloat16,
}

impl Dtype {
    /// The bytes of one element.
    #[must_use]
    pub fn size(self) -> usize {
        match self {
            Dtype::Bool | Dtype::Uint8 => 1,
            Dtype::Float16 | Dtype::Bfloat16 => 2,
            Dtype::Uint32 | Dtype::Int32 | Dtype::Float32 => 4,
        }
    }

    fn to_c(self) -> ffi::mlx_dtype {
        match self {
            Dtype::Bool => ffi::MLX_BOOL,
            Dtype::Uint8 => ffi::MLX_UINT8,
            Dtype::Uint32 => ffi::MLX_UINT32,
            Dtype::Int32 => ffi::MLX_INT32,
            Dtype::Float16 => ffi::MLX_FLOAT16,
            Dtype::Float32 => ffi::MLX_FLOAT32,
            Dtype::Bfloat16 => ffi::MLX_BFLOAT16,
        }
    }

    fn from_c(value: ffi::mlx_dtype) -> Result<Self, Error> {
        match value {
            ffi::MLX_BOOL => Ok(Dtype::Bool),
            ffi::MLX_UINT8 => Ok(Dtype::Uint8),
            ffi::MLX_UINT32 => Ok(Dtype::Uint32),
            ffi::MLX_INT32 => Ok(Dtype::Int32),
            ffi::MLX_FLOAT16 => Ok(Dtype::Float16),
            ffi::MLX_FLOAT32 => Ok(Dtype::Float32),
            ffi::MLX_BFLOAT16 => Ok(Dtype::Bfloat16),
            other => {
                Err(Error::new(Code::Gpu, format!("mlx: an array of dtype {other}, which the experiment does not use")))
            }
        }
    }
}

/// A GPU stream an operation is scheduled on (module header, `# Streams and
/// threads`).
pub struct Stream(ffi::mlx_stream);

// SAFETY: the handle is a heap object naming a stream by index and device;
// MLX reads it on any thread, and evaluating on the wrong thread is reported
// as an error (module header, `# Streams and threads`).
unsafe impl Send for Stream {}

impl Stream {
    fn metal_available() -> Result<(), Error> {
        ready()?;
        let mut available = false;
        // SAFETY: a plain out-parameter.
        status(unsafe { ffi::mlx_metal_is_available(&raw mut available) }, "mlx_metal_is_available")?;
        if available { Ok(()) } else { Err(Error::new(Code::Gpu, "mlx: the Metal backend is not available")) }
    }

    /// The calling thread's default GPU stream, usable from that thread
    /// alone (module header). Fails without a Metal device.
    pub fn default_gpu() -> Result<Self, Error> {
        Self::metal_available()?;
        // SAFETY: a constructor without arguments; a null handle is its failure.
        let stream = unsafe { ffi::mlx_default_gpu_stream_new() };
        if stream.ctx.is_null() {
            return Err(take_error("mlx_default_gpu_stream_new"));
        }
        Ok(Stream(stream))
    }

    /// A new GPU stream any thread may evaluate on, under the caller's own
    /// serialisation (module header). Fails without a Metal device.
    pub fn thread_unsafe_gpu() -> Result<Self, Error> {
        Self::metal_available()?;
        // SAFETY: a constructor of a value; a null handle is its failure.
        let device = unsafe { ffi::mlx_device_new_type(ffi::MLX_GPU, 0) };
        if device.ctx.is_null() {
            return Err(take_error("mlx_device_new_type"));
        }
        // SAFETY: the device handle is live for the call and freed once after
        // it; the stream handle, if not null, is the caller's.
        let stream = unsafe { ffi::mlx_stream_new_thread_unsafe(device) };
        let freed = unsafe { ffi::mlx_device_free(device) };
        if stream.ctx.is_null() {
            return Err(take_error("mlx_stream_new_thread_unsafe"));
        }
        if freed != 0 {
            // The stream is sound; the handle it was made from leaked, which
            // the caller should hear once rather than find in the footprint.
            unsafe { ffi::mlx_stream_free(stream) };
            return Err(take_error("mlx_device_free"));
        }
        Ok(Stream(stream))
    }

    /// Waits until everything scheduled on the stream is done.
    pub fn synchronize(&self) -> Result<(), Error> {
        // SAFETY: the handle is live while `self` is.
        status(unsafe { ffi::mlx_synchronize(self.0) }, "mlx_synchronize")
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: the handle is freed once, here. A failing free has no caller
        // to report to; the message it leaves is dropped so that it is not
        // read as the next call's reason.
        unsafe { ffi::mlx_stream_free(self.0) };
        LAST_ERROR.with(|slot| slot.borrow_mut().take());
    }
}

/// An owned `mlx_array`.
pub struct Array(ffi::mlx_array);

// SAFETY: the handle is MLX's reference-counted array, which any thread may
// hold and evaluate; where its stream is bound to another thread the
// evaluation fails as an error (module header, `# Streams and threads`).
unsafe impl Send for Array {}

impl Drop for Array {
    fn drop(&mut self) {
        if !self.0.ctx.is_null() {
            // SAFETY: the handle is freed once, here; see `Stream::drop`.
            unsafe { ffi::mlx_array_free(self.0) };
            LAST_ERROR.with(|slot| slot.borrow_mut().take());
        }
    }
}

/// The C shape of a Rust shape: `i32` extents, as `mlx_array_new_data` and
/// the shape-taking operations want them.
fn c_shape(shape: &[usize]) -> Result<Vec<c_int>, Error> {
    shape
        .iter()
        .map(|&extent| {
            c_int::try_from(extent)
                .map_err(|_| Error::new(Code::Argument, format!("mlx: an extent of {extent} does not fit a C int")))
        })
        .collect()
}

fn c_count(count: usize, what: &str) -> Result<c_int, Error> {
    c_int::try_from(count)
        .map_err(|_| Error::new(Code::Argument, format!("mlx: {what} of {count} does not fit a C int")))
}

impl Array {
    /// Wraps a handle an operation produced; the handle is the caller's to
    /// give up. A null handle is the failure the handler has the message of.
    fn from_result(handle: ffi::mlx_array, what: &str) -> Result<Self, Error> {
        if handle.ctx.is_null() {
            return Err(take_error(what));
        }
        Ok(Array(handle))
    }

    /// The handle, for an operation's argument. Null stands for an argument
    /// the header marks `may be null`.
    fn raw(array: Option<&Array>) -> ffi::mlx_array {
        array.map_or(ffi::mlx_array { ctx: ptr::null_mut() }, |array| array.0)
    }

    fn from_data(data: *const c_void, count: usize, shape: &[usize], dtype: Dtype) -> Result<Self, Error> {
        ready()?;
        let elements: usize = shape.iter().product();
        if elements != count {
            return Err(Error::new(
                Code::Argument,
                format!("mlx: {count} elements do not fill the shape {shape:?} of {elements}"),
            ));
        }
        let c_shape = c_shape(shape)?;
        let dim = c_count(c_shape.len(), "a dimension count")?;
        // SAFETY: `data` holds `count` elements of `dtype`, checked against the
        // shape above, and MLX copies them before returning.
        let handle = unsafe { ffi::mlx_array_new_data(data, c_shape.as_ptr(), dim, dtype.to_c()) };
        Array::from_result(handle, "mlx_array_new_data")
    }

    /// A float32 array of `shape` copied from `data`.
    pub fn from_f32(data: &[f32], shape: &[usize]) -> Result<Self, Error> {
        Array::from_data(data.as_ptr().cast(), data.len(), shape, Dtype::Float32)
    }

    /// A float16 array of `shape` copied from the binary16 bits `data`.
    pub fn from_f16_bits(data: &[u16], shape: &[usize]) -> Result<Self, Error> {
        Array::from_data(data.as_ptr().cast(), data.len(), shape, Dtype::Float16)
    }

    /// An int32 array of `shape` copied from `data`.
    pub fn from_i32(data: &[i32], shape: &[usize]) -> Result<Self, Error> {
        Array::from_data(data.as_ptr().cast(), data.len(), shape, Dtype::Int32)
    }

    /// A bool array of `shape` copied from `data`.
    pub fn from_bool(data: &[bool], shape: &[usize]) -> Result<Self, Error> {
        Array::from_data(data.as_ptr().cast(), data.len(), shape, Dtype::Bool)
    }

    /// A bfloat16 array of `shape` copied from `bytes`, two little-endian
    /// bytes per element: a tensor of a mapped weight file as it lies, with
    /// no conversion on the host (the cache build, `cache_build`). MLX
    /// copies the bytes before returning; a bf16 value has no alignment
    /// MLX's copy depends on beyond its two bytes.
    pub fn from_bf16_bytes(bytes: &[u8], shape: &[usize]) -> Result<Self, Error> {
        if !bytes.len().is_multiple_of(2) {
            return Err(Error::new(Code::Argument, format!("mlx: {} bytes are no whole bf16 elements", bytes.len())));
        }
        Array::from_data(bytes.as_ptr().cast(), bytes.len() / 2, shape, Dtype::Bfloat16)
    }

    /// An array of `dtype` and `shape` copied from `bytes`, the elements
    /// little-endian as they lie in a mapped weight file: the tensors of
    /// the cached quantised file a decoder loads (`decoder`). MLX copies the
    /// bytes before returning; arm64 reads an element at any alignment.
    pub fn from_bytes(bytes: &[u8], shape: &[usize], dtype: Dtype) -> Result<Self, Error> {
        let size = dtype.size();
        if !bytes.len().is_multiple_of(size) {
            return Err(Error::new(
                Code::Argument,
                format!("mlx: {} bytes are no whole {dtype:?} elements", bytes.len()),
            ));
        }
        Array::from_data(bytes.as_ptr().cast(), bytes.len() / size, shape, dtype)
    }

    /// The elements of the array as bytes in their own type, evaluated
    /// first, borrowed from MLX's buffer for as long as the array lives.
    /// The array must be row-contiguous, as every array an operation
    /// allocates fresh is (`mlx_quantize`'s results among them); a view MLX
    /// shares with another array may not be, and is not read here.
    pub fn bytes(&self) -> Result<&[u8], Error> {
        self.eval()?;
        // SAFETY: the handle is live while `self` is; after evaluation the
        // pointer is to `nbytes` bytes that live as long as the array, which
        // the returned borrow of `self` keeps.
        let data = unsafe { ffi::mlx_array_data_uint8(self.0) };
        if data.is_null() {
            return Err(take_error("mlx_array_data_uint8"));
        }
        let length = unsafe { ffi::mlx_array_nbytes(self.0) };
        Ok(unsafe { std::slice::from_raw_parts(data, length) })
    }

    /// A float32 scalar.
    pub fn scalar_f32(value: f32) -> Result<Self, Error> {
        Array::from_f32(&[value], &[])
    }

    /// A float16 scalar, `value` rounded to the nearest half. A scalar in
    /// the activations' own type keeps an operation in that type: MLX
    /// promotes a float16 array against a float32 scalar array to float32.
    pub fn scalar_f16(value: f32) -> Result<Self, Error> {
        Array::from_f16_bits(&[crate::gpu::reference::f32_to_f16(value)], &[])
    }

    /// The number of dimensions.
    #[must_use]
    pub fn ndim(&self) -> usize {
        // SAFETY: the handle is live while `self` is.
        unsafe { ffi::mlx_array_ndim(self.0) }
    }

    /// The shape.
    #[must_use]
    pub fn shape(&self) -> Vec<usize> {
        let ndim = self.ndim();
        // SAFETY: `mlx_array_shape` points at `ndim` extents that live as long
        // as the array does. An extent is never negative, so the magnitude is
        // the value.
        let extents = unsafe { std::slice::from_raw_parts(ffi::mlx_array_shape(self.0), ndim) };
        extents.iter().map(|&extent| extent.unsigned_abs() as usize).collect()
    }

    /// The number of elements.
    #[must_use]
    pub fn size(&self) -> usize {
        // SAFETY: the handle is live while `self` is.
        unsafe { ffi::mlx_array_size(self.0) }
    }

    /// The element type.
    pub fn dtype(&self) -> Result<Dtype, Error> {
        // SAFETY: the handle is live while `self` is.
        Dtype::from_c(unsafe { ffi::mlx_array_dtype(self.0) })
    }

    /// Evaluates this array and waits for it.
    pub fn eval(&self) -> Result<(), Error> {
        // SAFETY: the handle is live while `self` is.
        status(unsafe { ffi::mlx_array_eval(self.0) }, "mlx_array_eval")
    }

    fn expect_dtype(&self, dtype: Dtype) -> Result<(), Error> {
        let actual = self.dtype()?;
        if actual == dtype {
            Ok(())
        } else {
            Err(Error::new(Code::Argument, format!("mlx: the array is {actual:?}, the readback asks for {dtype:?}")))
        }
    }

    /// The elements of a float32 array, evaluated first.
    pub fn to_f32(&self) -> Result<Vec<f32>, Error> {
        self.expect_dtype(Dtype::Float32)?;
        self.eval()?;
        // SAFETY: evaluated, so the pointer is to `size` floats that live as
        // long as the array does; they are copied before anything else runs.
        let data = unsafe { ffi::mlx_array_data_float32(self.0) };
        if data.is_null() {
            return Err(take_error("mlx_array_data_float32"));
        }
        Ok(unsafe { std::slice::from_raw_parts(data, self.size()) }.to_vec())
    }

    /// The binary16 bits of a float16 array, evaluated first.
    pub fn to_f16_bits(&self) -> Result<Vec<u16>, Error> {
        self.expect_dtype(Dtype::Float16)?;
        self.eval()?;
        // SAFETY: as in `to_f32`, for `size` halves.
        let data = unsafe { ffi::mlx_array_data_float16(self.0) };
        if data.is_null() {
            return Err(take_error("mlx_array_data_float16"));
        }
        Ok(unsafe { std::slice::from_raw_parts(data, self.size()) }.to_vec())
    }
}

// --- Evaluation ------------------------------------------------------------------------

/// A vector of arrays for `mlx_eval`, freed on drop.
struct VectorArray(ffi::mlx_vector_array);

impl VectorArray {
    fn new(arrays: &[&Array]) -> Result<Self, Error> {
        let handles: Vec<ffi::mlx_array> = arrays.iter().map(|array| array.0).collect();
        // SAFETY: `handles` holds `len` live handles; MLX copies them.
        let vector = unsafe { ffi::mlx_vector_array_new_data(handles.as_ptr(), handles.len()) };
        if vector.ctx.is_null() {
            return Err(take_error("mlx_vector_array_new_data"));
        }
        Ok(VectorArray(vector))
    }
}

impl Drop for VectorArray {
    fn drop(&mut self) {
        // SAFETY: freed once, here; see `Stream::drop`.
        unsafe { ffi::mlx_vector_array_free(self.0) };
        LAST_ERROR.with(|slot| slot.borrow_mut().take());
    }
}

/// Evaluates the arrays and waits for them.
pub fn eval(arrays: &[&Array]) -> Result<(), Error> {
    let vector = VectorArray::new(arrays)?;
    // SAFETY: the vector is live for the call.
    status(unsafe { ffi::mlx_eval(vector.0) }, "mlx_eval")
}

/// Schedules the arrays' evaluation and returns at once; a readback or
/// [`Stream::synchronize`] waits.
pub fn async_eval(arrays: &[&Array]) -> Result<(), Error> {
    let vector = VectorArray::new(arrays)?;
    // SAFETY: the vector is live for the call.
    status(unsafe { ffi::mlx_async_eval(vector.0) }, "mlx_async_eval")
}

// --- Memory and versions ---------------------------------------------------------------

/// Sets MLX's buffer-cache limit in bytes and returns the previous one.
pub fn set_cache_limit(limit: usize) -> Result<usize, Error> {
    ready()?;
    let mut previous = 0usize;
    // SAFETY: a plain out-parameter.
    status(unsafe { ffi::mlx_set_cache_limit(&raw mut previous, limit) }, "mlx_set_cache_limit")?;
    Ok(previous)
}

/// Sets MLX's memory limit in bytes and returns the previous one.
///
/// In MLX 0.32.4 (`mlx/backend/metal/allocator.cpp` at the pinned commit)
/// the limit is no hard bound on the footprint: an evaluation waits for
/// running work while the active memory exceeds it, and the allocator frees
/// cached buffers once active plus cached memory reaches the smaller of the
/// limit and 0.95 of the device's recommended working set. Its default is
/// the smaller of 1.5 times that working set and 0.95 of the machine's
/// memory, and the cache limit's default is that same figure; setting the
/// memory limit leaves the cache limit as it is, so the MLX path sets both
/// (`encoder_bert_mlx`, `# The memory and cache limits`).
pub fn set_memory_limit(limit: usize) -> Result<usize, Error> {
    ready()?;
    let mut previous = 0usize;
    // SAFETY: a plain out-parameter.
    status(unsafe { ffi::mlx_set_memory_limit(&raw mut previous, limit) }, "mlx_set_memory_limit")?;
    Ok(previous)
}

/// The peak of MLX's active memory in bytes.
pub fn peak_memory() -> Result<usize, Error> {
    ready()?;
    let mut peak = 0usize;
    // SAFETY: a plain out-parameter.
    status(unsafe { ffi::mlx_get_peak_memory(&raw mut peak) }, "mlx_get_peak_memory")?;
    Ok(peak)
}

/// Frees MLX's buffer cache.
pub fn clear_cache() -> Result<(), Error> {
    ready()?;
    // SAFETY: no arguments.
    status(unsafe { ffi::mlx_clear_cache() }, "mlx_clear_cache")
}

/// MLX's version string, as the linked library reports it.
pub fn version() -> Result<String, Error> {
    install_error_handler();
    let mut string = ffi::mlx_string { ctx: ptr::null_mut() };
    // SAFETY: a null string handle is allocated by the call.
    status(unsafe { ffi::mlx_version(&raw mut string) }, "mlx_version")?;
    // SAFETY: the data pointer is valid while the string lives, and the string
    // is freed after the copy.
    let text = unsafe { CStr::from_ptr(ffi::mlx_string_data(string)) }.to_string_lossy().into_owned();
    unsafe { ffi::mlx_string_free(string) };
    Ok(text)
}

// --- Operations --------------------------------------------------------------------------
//
// Each wrapper passes a null result handle, which mlx-c allocates, and turns the
// status into a `Result`. The order of the arguments is the header's.

/// Runs one result-producing call and wraps what it produced.
fn op(what: &str, call: impl FnOnce(*mut ffi::mlx_array) -> c_int) -> Result<Array, Error> {
    let mut result = ffi::mlx_array { ctx: ptr::null_mut() };
    status(call(&raw mut result), what)?;
    Array::from_result(result, what)
}

/// `mlx_take`: the elements of `a` at `indices`, `a` read flat.
pub fn take(a: &Array, indices: &Array, s: &Stream) -> Result<Array, Error> {
    // SAFETY: every handle is live for the call.
    op("mlx_take", |res| unsafe { ffi::mlx_take(res, a.0, indices.0, s.0) })
}

/// `mlx_take_axis`: the slices of `a` at `indices` along `axis`; with axis 0
/// on a table, the rows the embedding gather needs.
pub fn take_axis(a: &Array, indices: &Array, axis: usize, s: &Stream) -> Result<Array, Error> {
    let axis = c_count(axis, "an axis")?;
    // SAFETY: every handle is live for the call.
    op("mlx_take_axis", |res| unsafe { ffi::mlx_take_axis(res, a.0, indices.0, axis, s.0) })
}

/// `mlx_take_along_axis`.
pub fn take_along_axis(a: &Array, indices: &Array, axis: usize, s: &Stream) -> Result<Array, Error> {
    let axis = c_count(axis, "an axis")?;
    // SAFETY: every handle is live for the call.
    op("mlx_take_along_axis", |res| unsafe { ffi::mlx_take_along_axis(res, a.0, indices.0, axis, s.0) })
}

/// `mlx_matmul`: `a @ b`.
pub fn matmul(a: &Array, b: &Array, s: &Stream) -> Result<Array, Error> {
    // SAFETY: every handle is live for the call.
    op("mlx_matmul", |res| unsafe { ffi::mlx_matmul(res, a.0, b.0, s.0) })
}

/// `mlx_addmm`: `alpha * (a @ b) + beta * c`.
pub fn addmm(c: &Array, a: &Array, b: &Array, alpha: f32, beta: f32, s: &Stream) -> Result<Array, Error> {
    // SAFETY: every handle is live for the call.
    op("mlx_addmm", |res| unsafe { ffi::mlx_addmm(res, c.0, a.0, b.0, alpha, beta, s.0) })
}

/// `mlx_astype`: the cast.
pub fn astype(a: &Array, dtype: Dtype, s: &Stream) -> Result<Array, Error> {
    // SAFETY: every handle is live for the call.
    op("mlx_astype", |res| unsafe { ffi::mlx_astype(res, a.0, dtype.to_c(), s.0) })
}

/// `mlx_erf`.
pub fn erf(a: &Array, s: &Stream) -> Result<Array, Error> {
    // SAFETY: every handle is live for the call.
    op("mlx_erf", |res| unsafe { ffi::mlx_erf(res, a.0, s.0) })
}

/// `mlx_tanh`.
pub fn tanh(a: &Array, s: &Stream) -> Result<Array, Error> {
    // SAFETY: every handle is live for the call.
    op("mlx_tanh", |res| unsafe { ffi::mlx_tanh(res, a.0, s.0) })
}

/// `mlx_add`.
pub fn add(a: &Array, b: &Array, s: &Stream) -> Result<Array, Error> {
    // SAFETY: every handle is live for the call.
    op("mlx_add", |res| unsafe { ffi::mlx_add(res, a.0, b.0, s.0) })
}

/// `mlx_subtract`.
pub fn subtract(a: &Array, b: &Array, s: &Stream) -> Result<Array, Error> {
    // SAFETY: every handle is live for the call.
    op("mlx_subtract", |res| unsafe { ffi::mlx_subtract(res, a.0, b.0, s.0) })
}

/// `mlx_multiply`.
pub fn multiply(a: &Array, b: &Array, s: &Stream) -> Result<Array, Error> {
    // SAFETY: every handle is live for the call.
    op("mlx_multiply", |res| unsafe { ffi::mlx_multiply(res, a.0, b.0, s.0) })
}

/// `mlx_divide`.
pub fn divide(a: &Array, b: &Array, s: &Stream) -> Result<Array, Error> {
    // SAFETY: every handle is live for the call.
    op("mlx_divide", |res| unsafe { ffi::mlx_divide(res, a.0, b.0, s.0) })
}

/// `mlx_sum_axis`.
pub fn sum_axis(a: &Array, axis: usize, keepdims: bool, s: &Stream) -> Result<Array, Error> {
    let axis = c_count(axis, "an axis")?;
    // SAFETY: every handle is live for the call.
    op("mlx_sum_axis", |res| unsafe { ffi::mlx_sum_axis(res, a.0, axis, keepdims, s.0) })
}

/// `mlx_sum_axes`.
pub fn sum_axes(a: &Array, axes: &[usize], keepdims: bool, s: &Stream) -> Result<Array, Error> {
    let axes = c_shape(axes)?;
    // SAFETY: every handle is live for the call; `axes` holds `len` ints.
    op("mlx_sum_axes", |res| unsafe { ffi::mlx_sum_axes(res, a.0, axes.as_ptr(), axes.len(), keepdims, s.0) })
}

/// `mlx_mean_axis`.
pub fn mean_axis(a: &Array, axis: usize, keepdims: bool, s: &Stream) -> Result<Array, Error> {
    let axis = c_count(axis, "an axis")?;
    // SAFETY: every handle is live for the call.
    op("mlx_mean_axis", |res| unsafe { ffi::mlx_mean_axis(res, a.0, axis, keepdims, s.0) })
}

/// `mlx_reshape`.
pub fn reshape(a: &Array, shape: &[usize], s: &Stream) -> Result<Array, Error> {
    let shape = c_shape(shape)?;
    // SAFETY: every handle is live for the call; `shape` holds `len` ints.
    op("mlx_reshape", |res| unsafe { ffi::mlx_reshape(res, a.0, shape.as_ptr(), shape.len(), s.0) })
}

/// `mlx_slice`: `start..stop` by `strides` per dimension, one entry each per
/// dimension of `a`.
pub fn slice(a: &Array, start: &[usize], stop: &[usize], strides: &[usize], s: &Stream) -> Result<Array, Error> {
    let (start, stop, strides) = (c_shape(start)?, c_shape(stop)?, c_shape(strides)?);
    // SAFETY: every handle is live for the call; each slice holds its `len` ints.
    op("mlx_slice", |res| unsafe {
        ffi::mlx_slice(
            res,
            a.0,
            start.as_ptr(),
            start.len(),
            stop.as_ptr(),
            stop.len(),
            strides.as_ptr(),
            strides.len(),
            s.0,
        )
    })
}

/// `mlx_transpose_axes`.
pub fn transpose_axes(a: &Array, axes: &[usize], s: &Stream) -> Result<Array, Error> {
    let axes = c_shape(axes)?;
    // SAFETY: every handle is live for the call; `axes` holds `len` ints.
    op("mlx_transpose_axes", |res| unsafe { ffi::mlx_transpose_axes(res, a.0, axes.as_ptr(), axes.len(), s.0) })
}

/// `mlx_expand_dims`.
pub fn expand_dims(a: &Array, axis: usize, s: &Stream) -> Result<Array, Error> {
    let axis = c_count(axis, "an axis")?;
    // SAFETY: every handle is live for the call.
    op("mlx_expand_dims", |res| unsafe { ffi::mlx_expand_dims(res, a.0, axis, s.0) })
}

/// `mlx_squeeze_axes`.
pub fn squeeze_axes(a: &Array, axes: &[usize], s: &Stream) -> Result<Array, Error> {
    let axes = c_shape(axes)?;
    // SAFETY: every handle is live for the call; `axes` holds `len` ints.
    op("mlx_squeeze_axes", |res| unsafe { ffi::mlx_squeeze_axes(res, a.0, axes.as_ptr(), axes.len(), s.0) })
}

/// `mlx_concatenate_axis`.
pub fn concatenate_axis(arrays: &[&Array], axis: usize, s: &Stream) -> Result<Array, Error> {
    let axis = c_count(axis, "an axis")?;
    let vector = VectorArray::new(arrays)?;
    // SAFETY: every handle is live for the call.
    op("mlx_concatenate_axis", |res| unsafe { ffi::mlx_concatenate_axis(res, vector.0, axis, s.0) })
}

/// `mlx_where`: `x` where `condition`, else `y`.
pub fn where_(condition: &Array, x: &Array, y: &Array, s: &Stream) -> Result<Array, Error> {
    // SAFETY: every handle is live for the call.
    op("mlx_where", |res| unsafe { ffi::mlx_where(res, condition.0, x.0, y.0, s.0) })
}

/// `mlx_equal`: `a == b` with broadcasting, a boolean array.
pub fn equal(a: &Array, b: &Array, s: &Stream) -> Result<Array, Error> {
    // SAFETY: every handle is live for the call.
    op("mlx_equal", |res| unsafe { ffi::mlx_equal(res, a.0, b.0, s.0) })
}

/// `mlx_rsqrt`.
pub fn rsqrt(a: &Array, s: &Stream) -> Result<Array, Error> {
    // SAFETY: every handle is live for the call.
    op("mlx_rsqrt", |res| unsafe { ffi::mlx_rsqrt(res, a.0, s.0) })
}

/// `mlx_square`.
pub fn square(a: &Array, s: &Stream) -> Result<Array, Error> {
    // SAFETY: every handle is live for the call.
    op("mlx_square", |res| unsafe { ffi::mlx_square(res, a.0, s.0) })
}

/// `mlx_full`: `shape` filled with the scalar `value`, as `dtype`.
pub fn full(shape: &[usize], value: &Array, dtype: Dtype, s: &Stream) -> Result<Array, Error> {
    let shape = c_shape(shape)?;
    // SAFETY: every handle is live for the call; `shape` holds `len` ints.
    op("mlx_full", |res| unsafe { ffi::mlx_full(res, shape.as_ptr(), shape.len(), value.0, dtype.to_c(), s.0) })
}

/// `mlx_zeros`.
pub fn zeros(shape: &[usize], dtype: Dtype, s: &Stream) -> Result<Array, Error> {
    let shape = c_shape(shape)?;
    // SAFETY: the stream handle is live for the call; `shape` holds `len` ints.
    op("mlx_zeros", |res| unsafe { ffi::mlx_zeros(res, shape.as_ptr(), shape.len(), dtype.to_c(), s.0) })
}

/// `mlx_quantize`: `w` quantised along its last axis in groups of `group`
/// elements at `bits` bits in `mode`, without a global scale; the result
/// is MLX's, in its order: the packed codes and the scales, and in the
/// mode `affine` the biases.
pub fn quantize(w: &Array, group: u32, bits: u32, mode: &CStr, s: &Stream) -> Result<Vec<Array>, Error> {
    let (group, bits) = (optional_int(group, "a group size")?, optional_int(bits, "a bit width")?);
    let mut result = ffi::mlx_vector_array { ctx: ptr::null_mut() };
    // SAFETY: every handle is live for the call; the mode string is
    // NUL-terminated and outlives it; the null global scale is `may be
    // null`; the result vector with a null `ctx` is allocated by the call.
    let code = unsafe { ffi::mlx_quantize(&raw mut result, w.0, group, bits, mode.as_ptr(), Array::raw(None), s.0) };
    if code != 0 || result.ctx.is_null() {
        if !result.ctx.is_null() {
            // SAFETY: a vector the call allocated, freed once.
            unsafe { ffi::mlx_vector_array_free(result) };
        }
        return Err(take_error("mlx_quantize"));
    }
    let vector = VectorArray(result);
    // SAFETY: the vector is live while `vector` is.
    let count = unsafe { ffi::mlx_vector_array_size(vector.0) };
    (0..count)
        // SAFETY: the vector is live for the call and `index` is below its
        // size; the result handle with a null `ctx` is allocated by the call.
        .map(|index| op("mlx_vector_array_get", |res| unsafe { ffi::mlx_vector_array_get(res, vector.0, index) }))
        .collect()
}

/// `mlx_fast_layer_norm` over the last axis; `weight` and `bias` may be
/// absent, as the header allows.
pub fn fast_layer_norm(
    x: &Array,
    weight: Option<&Array>,
    bias: Option<&Array>,
    eps: f32,
    s: &Stream,
) -> Result<Array, Error> {
    // SAFETY: every handle is live for the call; a null handle is `may be null`.
    op("mlx_fast_layer_norm", |res| unsafe {
        ffi::mlx_fast_layer_norm(res, x.0, Array::raw(weight), Array::raw(bias), eps, s.0)
    })
}

/// The mask of [`fast_scaled_dot_product_attention`].
#[derive(Clone, Copy)]
pub enum Mask<'a> {
    /// No mask: every query attends to every key.
    None,
    /// A boolean or additive mask array broadcast to `[batch, heads, queries, keys]`.
    Array(&'a Array),
    /// The causal mask MLX forms itself, aligned to the last key: query `i`
    /// of `q` attends to the keys up to `i + (k - q)`, which is what a
    /// decoder's queries over a key-value cache want.
    Causal,
}

/// The `mlx_optional_int` of a value.
fn optional_int(value: u32, what: &str) -> Result<ffi::mlx_optional_int, Error> {
    Ok(ffi::mlx_optional_int { value: c_count(value as usize, what)?, has_value: true })
}

/// `mlx_quantized_matmul` with the weight transposed: `x @ wᵀ` for `w`
/// quantised in `mode` (`"nvfp4"`, `"mxfp8"`, `"affine"`) in groups of
/// `group` at `bits` bits; `biases` is the mode `affine`'s alone.
#[allow(clippy::too_many_arguments)]
pub fn quantized_matmul(
    x: &Array,
    w: &Array,
    scales: &Array,
    biases: Option<&Array>,
    group: u32,
    bits: u32,
    mode: &CStr,
    s: &Stream,
) -> Result<Array, Error> {
    let (group, bits) = (optional_int(group, "a group size")?, optional_int(bits, "a bit width")?);
    // SAFETY: every handle is live for the call; the mode string is
    // NUL-terminated and outlives it; a null `biases` is `may be null`.
    op("mlx_quantized_matmul", |res| unsafe {
        ffi::mlx_quantized_matmul(res, x.0, w.0, scales.0, Array::raw(biases), true, group, bits, mode.as_ptr(), s.0)
    })
}

/// `mlx_dequantize` without a global scale, into `dtype`: the float values
/// of packed codes.
#[allow(clippy::too_many_arguments)]
pub fn dequantize(
    w: &Array,
    scales: &Array,
    biases: Option<&Array>,
    group: u32,
    bits: u32,
    mode: &CStr,
    dtype: Dtype,
    s: &Stream,
) -> Result<Array, Error> {
    let (group, bits) = (optional_int(group, "a group size")?, optional_int(bits, "a bit width")?);
    let dtype = ffi::mlx_optional_dtype { value: dtype.to_c(), has_value: true };
    // SAFETY: every handle is live for the call; the mode string is
    // NUL-terminated and outlives it; null handles are `may be null`.
    op("mlx_dequantize", |res| unsafe {
        ffi::mlx_dequantize(
            res,
            w.0,
            scales.0,
            Array::raw(biases),
            group,
            bits,
            mode.as_ptr(),
            Array::raw(None),
            dtype,
            s.0,
        )
    })
}

/// `mlx_fast_rms_norm` over the last axis; `weight` may be absent.
pub fn fast_rms_norm(x: &Array, weight: Option<&Array>, eps: f32, s: &Stream) -> Result<Array, Error> {
    // SAFETY: every handle is live for the call; a null handle is `may be null`.
    op("mlx_fast_rms_norm", |res| unsafe { ffi::mlx_fast_rms_norm(res, x.0, Array::raw(weight), eps, s.0) })
}

/// The frequencies of [`fast_rope`]: a base, or the periods per pair of
/// features.
#[derive(Clone, Copy)]
pub enum RopeFrequencies<'a> {
    /// `base^(-2i/dims)`, MLX's own.
    Base(f32),
    /// The period of each pair, `dims / 2` of them.
    Periods(&'a Array),
}

/// `mlx_fast_rope` over the first `dims` features of the last axis of
/// `[batch, heads, tokens, head width]`, the tokens at positions `offset`
/// on; `traditional` pairs neighbours, else the two halves.
pub fn fast_rope(
    x: &Array,
    dims: usize,
    traditional: bool,
    frequencies: RopeFrequencies<'_>,
    offset: usize,
    s: &Stream,
) -> Result<Array, Error> {
    let dims = c_count(dims, "a rotary width")?;
    let offset = c_count(offset, "a position")?;
    let (base, freqs) = match frequencies {
        RopeFrequencies::Base(base) => (ffi::mlx_optional_float { value: base, has_value: true }, None),
        RopeFrequencies::Periods(periods) => (ffi::mlx_optional_float { value: 0.0, has_value: false }, Some(periods)),
    };
    // SAFETY: every handle is live for the call; a null handle is `may be null`.
    op("mlx_fast_rope", |res| unsafe {
        ffi::mlx_fast_rope(res, x.0, dims, traditional, base, 1.0, offset, Array::raw(freqs), s.0)
    })
}

/// `mlx_fast_gated_delta_update` without a mask: the output
/// `[batch, tokens, value heads, value width]` and the final state
/// `[batch, value heads, value width, key width]`, from `state` where given,
/// else from zero.
#[allow(clippy::too_many_arguments)]
pub fn fast_gated_delta_update(
    queries: &Array,
    keys: &Array,
    values: &Array,
    gates: &Array,
    beta: &Array,
    state: Option<&Array>,
    s: &Stream,
) -> Result<(Array, Array), Error> {
    let mut result = ffi::mlx_vector_array { ctx: ptr::null_mut() };
    // SAFETY: every handle is live for the call; null handles are `may be
    // null`; the result vector with a null `ctx` is allocated by the call.
    let code = unsafe {
        ffi::mlx_fast_gated_delta_update(
            &raw mut result,
            queries.0,
            keys.0,
            values.0,
            gates.0,
            beta.0,
            Array::raw(state),
            Array::raw(None),
            s.0,
        )
    };
    if code != 0 || result.ctx.is_null() {
        if !result.ctx.is_null() {
            // SAFETY: a vector the call allocated, freed once.
            unsafe { ffi::mlx_vector_array_free(result) };
        }
        return Err(take_error("mlx_fast_gated_delta_update"));
    }
    let vector = VectorArray(result);
    // SAFETY: the vector is live while `vector` is.
    let count = unsafe { ffi::mlx_vector_array_size(vector.0) };
    if count != 2 {
        return Err(Error::new(Code::Gpu, format!("mlx_fast_gated_delta_update gave {count} arrays, not 2")));
    }
    // SAFETY: the vector is live for the call and the index is below its
    // size; the result handle with a null `ctx` is allocated by the call.
    let get = |index| op("mlx_vector_array_get", |res| unsafe { ffi::mlx_vector_array_get(res, vector.0, index) });
    Ok((get(0)?, get(1)?))
}

/// `mlx_conv1d` with stride 1, no padding and dilation 1, in `groups`
/// groups: `input` `[batch, length, channels]`, `weight` `[out, kernel, in /
/// groups]`.
pub fn conv1d(input: &Array, weight: &Array, groups: usize, s: &Stream) -> Result<Array, Error> {
    let groups = c_count(groups, "a group count")?;
    // SAFETY: every handle is live for the call.
    op("mlx_conv1d", |res| unsafe { ffi::mlx_conv1d(res, input.0, weight.0, 1, 0, 1, groups, s.0) })
}

/// `mlx_sigmoid`.
pub fn sigmoid(a: &Array, s: &Stream) -> Result<Array, Error> {
    // SAFETY: every handle is live for the call.
    op("mlx_sigmoid", |res| unsafe { ffi::mlx_sigmoid(res, a.0, s.0) })
}

/// `mlx_exp`.
pub fn exp(a: &Array, s: &Stream) -> Result<Array, Error> {
    // SAFETY: every handle is live for the call.
    op("mlx_exp", |res| unsafe { ffi::mlx_exp(res, a.0, s.0) })
}

/// `mlx_logaddexp`: `log(exp(a) + exp(b))`.
pub fn logaddexp(a: &Array, b: &Array, s: &Stream) -> Result<Array, Error> {
    // SAFETY: every handle is live for the call.
    op("mlx_logaddexp", |res| unsafe { ffi::mlx_logaddexp(res, a.0, b.0, s.0) })
}

/// `mlx_negative`.
pub fn negative(a: &Array, s: &Stream) -> Result<Array, Error> {
    // SAFETY: every handle is live for the call.
    op("mlx_negative", |res| unsafe { ffi::mlx_negative(res, a.0, s.0) })
}

/// `mlx_argmax_axis`: the index of the largest element along `axis`, the
/// lowest on a tie, as uint32.
pub fn argmax_axis(a: &Array, axis: usize, keepdims: bool, s: &Stream) -> Result<Array, Error> {
    let axis = c_count(axis, "an axis")?;
    // SAFETY: every handle is live for the call.
    op("mlx_argmax_axis", |res| unsafe { ffi::mlx_argmax_axis(res, a.0, axis, keepdims, s.0) })
}

/// `mlx_random_key`: the key of MLX's generator for `seed`.
pub fn random_key(seed: u64) -> Result<Array, Error> {
    // SAFETY: `res` is the slot `op` hands over.
    op("mlx_random_key", |res| unsafe { ffi::mlx_random_key(res, seed) })
}

/// `mlx_random_categorical`: one index drawn along `axis` from the softmax
/// of `logits` under `key`, as uint32. A measurement aid: the generation
/// loop samples with its own code (`crate::pipeline::sampler`).
pub fn random_categorical(logits: &Array, axis: usize, key: &Array, s: &Stream) -> Result<Array, Error> {
    let axis = c_count(axis, "an axis")?;
    // SAFETY: every handle is live for the call.
    op("mlx_random_categorical", |res| unsafe { ffi::mlx_random_categorical(res, logits.0, axis, key.0, s.0) })
}

/// `x · sigmoid(x)`.
pub fn silu(x: &Array, s: &Stream) -> Result<Array, Error> {
    multiply(x, &sigmoid(x, s)?, s)
}

/// `mlx_fast_scaled_dot_product_attention` over `[batch, heads, tokens, head
/// width]`, with the mask mode the header spells (`""`, `"array"` or
/// `"causal"`), no sinks, and the fused kernel left to MLX's choice.
pub fn fast_scaled_dot_product_attention(
    queries: &Array,
    keys: &Array,
    values: &Array,
    scale: f32,
    mask: Mask<'_>,
    s: &Stream,
) -> Result<Array, Error> {
    let (mode, mask_array): (&CStr, Option<&Array>) = match mask {
        Mask::None => (c"", None),
        Mask::Array(array) => (c"array", Some(array)),
        Mask::Causal => (c"causal", None),
    };
    // SAFETY: every handle is live for the call; the mode string is
    // NUL-terminated and outlives it; null handles are `may be null`.
    op("mlx_fast_scaled_dot_product_attention", |res| unsafe {
        ffi::mlx_fast_scaled_dot_product_attention(
            res,
            queries.0,
            keys.0,
            values.0,
            scale,
            mode.as_ptr(),
            Array::raw(mask_array),
            Array::raw(None),
            false,
            s.0,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shader_library_lies_beside_the_executable_unless_the_option_names_it() {
        let executable = std::env::current_exe().expect("the test binary's path");
        let default = shader_library_location(None).expect("a default location");
        assert_eq!(default, executable.parent().expect("a directory").join(SHADER_LIBRARY_FILE));
        let named = Path::new("/somewhere/else/mlx.metallib");
        assert_eq!(shader_library_location(Some(named)).expect("the named location"), named);
    }
}

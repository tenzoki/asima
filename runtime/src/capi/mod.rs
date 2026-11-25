//! The C interface: the `extern "C"` functions behind
//! `runtime/include/asirl.h`, over the pipelines of [`crate::pipeline`]:
//! loading, the model's kind and figures, and the error object here; the
//! three encoder calls in [`embed`] and [`labels`]; the one result handle
//! in [`result`]; the generation calls and the scoring call in
//! [`generate`].
//!
//! The header is the contract and this module keeps to it; the test
//! `runtime/tests/capi_layout.rs` reads both and refuses a function, a
//! struct field or an error constant that one side has and the other has
//! not. The declarations here use the header's names (`asirl_model`,
//! `asirl_error`, `asirl_load_options`), so that the two read alike.
//!
//! # Three rules at the boundary
//!
//! 1. **No Rust type crosses.** A handle is a pointer to a box this module
//!    owns; an option struct is `#[repr(C)]` over fixed-width fields; a
//!    string is a NUL-terminated `c_char` pointer in both directions.
//! 2. **No panic crosses.** Every function runs its body under
//!    [`guarded`], which turns a panic into an [`Error`] of
//!    [`Code::Internal`] carrying the panic's message; a panic that reached
//!    an `extern "C"` function would abort the process.
//! 3. **Every failure is a code and an object.** A fallible function
//!    returns the error's code and, when the caller passed an `error`
//!    pointer, hands it the [`asirl_error`] it owns.
//!
//! The ownership rules are the header's: `out` arguments hand ownership
//! to the caller, plain pointers stay with the object they were read from,
//! and every release function accepts NULL.

#![allow(non_camel_case_types)]

pub mod embed;
pub mod generate;
pub mod labels;
pub mod result;

use std::ffi::{CStr, CString, c_char};
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::ptr;

use crate::config::Head;
use crate::device::ChipClass;
use crate::error::{Code, Error};
use crate::gpu::Device;
use crate::model::{Backend, LoadOptions, Model, is_generative};
use crate::route::Reason;

/// The status of a call that succeeded: `ASIRL_OK` of the header.
pub const ASIRL_OK: i32 = 0;

/// What `asirl_model_kind` answers: `ASIRL_KIND_EMBED` of the header, an
/// embedder.
pub const ASIRL_KIND_EMBED: i32 = 1;
/// `ASIRL_KIND_LABEL_TOKENS` of the header, a token classifier.
pub const ASIRL_KIND_LABEL_TOKENS: i32 = 2;
/// `ASIRL_KIND_LABEL_PAIRS` of the header, a sequence classifier.
pub const ASIRL_KIND_LABEL_PAIRS: i32 = 3;
/// `ASIRL_KIND_GENERATE` of the header, a generative model.
pub const ASIRL_KIND_GENERATE: i32 = 4;

/// `ASIRL_BACKEND_ROUTED` of the header: the load option `backend` unset,
/// the load routed.
pub const ASIRL_BACKEND_ROUTED: i32 = 0;
/// `ASIRL_BACKEND_OWN` of the header: the own Metal path.
pub const ASIRL_BACKEND_OWN: i32 = 1;
/// `ASIRL_BACKEND_MLX` of the header: MLX through mlx-c.
pub const ASIRL_BACKEND_MLX: i32 = 2;
/// `ASIRL_BACKEND_LLAMACPP` of the header: llama.cpp.
pub const ASIRL_BACKEND_LLAMACPP: i32 = 3;

/// `ASIRL_CACHE_UNUSED` of the header: the load needed no cached file.
pub const ASIRL_CACHE_UNUSED: i32 = 0;
/// `ASIRL_CACHE_HIT` of the header: the load found the cached file.
pub const ASIRL_CACHE_HIT: i32 = 1;
/// `ASIRL_CACHE_BUILT` of the header: the load built the cached file.
pub const ASIRL_CACHE_BUILT: i32 = 2;

/// `ASIRL_CHIP_CLASS_M2` of the header: a GPU of the Apple8 family.
pub const ASIRL_CHIP_CLASS_M2: i32 = ChipClass::M2 as i32;
/// `ASIRL_CHIP_CLASS_M3` of the header: a GPU of the Apple9 family or later.
pub const ASIRL_CHIP_CLASS_M3: i32 = ChipClass::M3 as i32;

/// `ASIRL_ROUTE_NONE` of the header: no route chose the backend, which only
/// a NULL model answers, since every load is routed (layer plan step 14).
pub const ASIRL_ROUTE_NONE: i32 = 0;
/// `ASIRL_ROUTE_MEMBER` of the header: the routing entry of a model of the set.
pub const ASIRL_ROUTE_MEMBER: i32 = Reason::Member as i32;
/// `ASIRL_ROUTE_FAMILY` of the header: the family rule, for a model outside the set.
pub const ASIRL_ROUTE_FAMILY: i32 = Reason::Family as i32;
/// `ASIRL_ROUTE_OVERRIDE` of the header: the caller's load option `backend`.
pub const ASIRL_ROUTE_OVERRIDE: i32 = Reason::Override as i32;
/// `ASIRL_ROUTE_FILE` of the header: a GGUF file a caller brings, which
/// llama.cpp alone reads.
pub const ASIRL_ROUTE_FILE: i32 = Reason::File as i32;

/// The number of `ASIRL_BACKEND_*` a backend has.
fn backend_number(backend: Backend) -> i32 {
    match backend {
        Backend::Own => ASIRL_BACKEND_OWN,
        Backend::Mlx => ASIRL_BACKEND_MLX,
        Backend::LlamaCpp => ASIRL_BACKEND_LLAMACPP,
    }
}

/// The kind of a model: a generative model by its configuration, an
/// encoder by its head.
fn kind_of(model: &Model) -> i32 {
    kind_of_config(model.config())
}

/// The kind of a configuration, as [`kind_of`] answers it for a model.
fn kind_of_config(config: &crate::config::ModelConfig) -> i32 {
    if is_generative(config) {
        return ASIRL_KIND_GENERATE;
    }
    match config.head {
        Head::None => ASIRL_KIND_EMBED,
        Head::TokenLabels(_) => ASIRL_KIND_LABEL_TOKENS,
        Head::SequenceLabels(_) => ASIRL_KIND_LABEL_PAIRS,
    }
}

/// The library's version, as `asirl_version` returns it: the crate
/// version, `+`, and the build id `build.rs` computed (the commit's first
/// twelve characters, `.dirty` when the inputs differed from it).
pub const VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), "+", env!("ASIRL_BUILD_ID"));

/// The build in words, as `asirl_build` returns it (`build.rs`).
pub const BUILD: &str = env!("ASIRL_BUILD_DESCRIPTION");

/// The full commit the library was built from, `unknown` where git could
/// not say (`build.rs`).
pub const BUILD_COMMIT: &str = env!("ASIRL_BUILD_COMMIT");

const VERSION_C: &str = concat!(env!("CARGO_PKG_VERSION"), "+", env!("ASIRL_BUILD_ID"), "\0");
const BUILD_C: &str = concat!(env!("ASIRL_BUILD_DESCRIPTION"), "\0");
const EMPTY_C: &str = "\0";

/// A loaded model behind `asirl_model *`, with the name of its weights as
/// the C string `asirl_model_weights` hands out.
pub struct asirl_model {
    model: Model,
    weights: CString,
    kernel_variants: CString,
}

/// What went wrong behind `asirl_error *`: the code and the reason, the
/// file in front where one is known, as a C string.
pub struct asirl_error {
    code: Code,
    message: CString,
}

impl asirl_error {
    fn new(error: &Error) -> asirl_error {
        // A reason never holds a NUL; should one arrive, the text is kept
        // readable rather than cut at the first NUL.
        let text = error.to_string().replace('\0', "\u{FFFD}");
        let message = CString::new(text).expect("no NUL remains");
        asirl_error { code: error.code(), message }
    }

    /// The code.
    #[must_use]
    pub fn code(&self) -> Code {
        self.code
    }

    /// The reason, the file in front where one is known.
    #[must_use]
    pub fn message(&self) -> &str {
        // The text was a Rust string when the object was made.
        self.message.to_str().unwrap_or_default()
    }
}

/// `asirl_load_options` of the header.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct asirl_load_options {
    /// The memory limit in bytes; 0 for the machine's own figure.
    pub memory_limit: u64,
    /// One of `ASIRL_BACKEND_*`; `ASIRL_BACKEND_ROUTED` (0) routes the load.
    pub backend: i32,
    /// The location of `mlx.metallib`; NULL for beside the executable.
    pub shader_library: *const c_char,
    /// The cache directory; NULL for none, which a load whose path needs a
    /// cached file refuses.
    pub cache_dir: *const c_char,
    /// The weights the load runs in place of the routed ones; NULL for the
    /// routed ones.
    pub weights: *const c_char,
    /// The kernel variants of the own path, `"m2"` or
    /// `"apple9:<kernel>,<kernel>"`; NULL for the routing entry's.
    pub kernel_variants: *const c_char,
}

impl Default for asirl_load_options {
    fn default() -> Self {
        asirl_load_options {
            memory_limit: 0,
            backend: ASIRL_BACKEND_ROUTED,
            shader_library: ptr::null(),
            cache_dir: ptr::null(),
            weights: ptr::null(),
            kernel_variants: ptr::null(),
        }
    }
}

impl asirl_load_options {
    /// The options as the loader takes them; an unknown backend number, or a
    /// shader-library or cache location, weights name or variant request that is not UTF-8,
    /// is an argument error.
    ///
    /// # Safety
    ///
    /// `shader_library`, `cache_dir`, `weights` and `kernel_variants` are
    /// each NULL or a NUL-terminated string that outlives the call.
    unsafe fn to_options(self) -> Result<LoadOptions, Error> {
        let backend = match self.backend {
            ASIRL_BACKEND_ROUTED => None,
            ASIRL_BACKEND_OWN => Some(Backend::Own),
            ASIRL_BACKEND_MLX => Some(Backend::Mlx),
            ASIRL_BACKEND_LLAMACPP => Some(Backend::LlamaCpp),
            other => {
                return Err(Error::argument(format!(
                    "backend is {other}; it takes ASIRL_BACKEND_ROUTED (0), ASIRL_BACKEND_OWN (1), ASIRL_BACKEND_MLX (2) or ASIRL_BACKEND_LLAMACPP (3)"
                )));
            }
        };
        let shader_library = if self.shader_library.is_null() {
            None
        } else {
            // SAFETY: the caller's contract above.
            Some(PathBuf::from(unsafe { text_argument(self.shader_library, "shader_library") }?))
        };
        let cache_dir = if self.cache_dir.is_null() {
            None
        } else {
            // SAFETY: the caller's contract above.
            Some(PathBuf::from(unsafe { text_argument(self.cache_dir, "cache_dir") }?))
        };
        let weights = if self.weights.is_null() {
            None
        } else {
            // SAFETY: the caller's contract above.
            Some(unsafe { text_argument(self.weights, "weights") }?.to_string())
        };
        let kernel_variants = if self.kernel_variants.is_null() {
            None
        } else {
            // SAFETY: the caller's contract above.
            Some(unsafe { text_argument(self.kernel_variants, "kernel_variants") }?.to_string())
        };
        Ok(LoadOptions {
            memory_limit: (self.memory_limit > 0).then_some(self.memory_limit),
            backend,
            shader_library,
            cache_dir,
            weights,
            kernel_variants,
            ..LoadOptions::default()
        })
    }
}

/// Runs `body` with every panic caught: the body's result, or an
/// [`Error`] of [`Code::Internal`] carrying the panic's message.
pub(crate) fn guarded<T>(body: impl FnOnce() -> Result<T, Error>) -> Result<T, Error> {
    match panic::catch_unwind(AssertUnwindSafe(body)) {
        Ok(result) => result,
        Err(payload) => {
            let message = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("a panic without a message");
            Err(Error::internal(format!("a panic inside the runtime: {message}")))
        }
    }
}

/// Hands the caller the error through `error` when it asked for it, and
/// returns the error's code.
///
/// # Safety
///
/// `error` is NULL or a valid pointer to write.
pub(crate) unsafe fn fail(error: *mut *mut asirl_error, failure: &Error) -> i32 {
    if !error.is_null() {
        // SAFETY: the caller's contract above.
        unsafe { *error = Box::into_raw(Box::new(asirl_error::new(failure))) };
    }
    failure.code().number()
}

/// Writes `value` to `out` and NULL to `error`, the success of a call that
/// hands out an object.
///
/// # Safety
///
/// `out` is a valid pointer to write; `error` is NULL or one.
pub(crate) unsafe fn succeed<T>(out: *mut *mut T, error: *mut *mut asirl_error, value: T) -> i32 {
    // SAFETY: the caller's contract above.
    unsafe {
        *out = Box::into_raw(Box::new(value));
        if !error.is_null() {
            *error = ptr::null_mut();
        }
    }
    ASIRL_OK
}

/// The text behind a C string the caller passed, as an argument error
/// when it is not UTF-8.
///
/// # Safety
///
/// `text` is a NUL-terminated string that outlives the call.
pub(crate) unsafe fn text_argument<'a>(text: *const c_char, what: &str) -> Result<&'a str, Error> {
    if text.is_null() {
        return Err(Error::argument(format!("{what} is NULL")));
    }
    // SAFETY: the caller's contract above.
    unsafe { CStr::from_ptr(text) }.to_str().map_err(|error| Error::argument(format!("{what} is not UTF-8: {error}")))
}

/// The `count` texts behind an array of C strings the caller passed, each
/// an argument error when it is NULL or not UTF-8.
///
/// # Safety
///
/// `texts` points to `count` NUL-terminated strings that outlive the call,
/// or `count` is 0.
pub(crate) unsafe fn texts_argument<'a>(
    texts: *const *const c_char,
    count: usize,
    what: &str,
) -> Result<Vec<&'a str>, Error> {
    if texts.is_null() && count > 0 {
        return Err(Error::argument(format!("{what} is NULL for a count of {count}")));
    }
    let mut borrowed = Vec::with_capacity(count);
    for index in 0..count {
        // SAFETY: the caller's contract above: `count` pointers lie at `texts`.
        let text = unsafe { *texts.add(index) };
        // SAFETY: the caller's contract above.
        borrowed.push(unsafe { text_argument(text, &format!("{what}[{index}]")) }?);
    }
    Ok(borrowed)
}

/// The library's version (header: `asirl_version`).
#[unsafe(no_mangle)]
pub extern "C" fn asirl_version() -> *const c_char {
    VERSION_C.as_ptr().cast::<c_char>()
}

/// The build in words (header: `asirl_build`).
#[unsafe(no_mangle)]
pub extern "C" fn asirl_build() -> *const c_char {
    BUILD_C.as_ptr().cast::<c_char>()
}

/// Loads the model of directory `dir`, or the GGUF file a caller brings
/// that `dir` names, on the default GPU (header: `asirl_model_load`).
///
/// # Safety
///
/// `dir` is a NUL-terminated string; `options` is NULL or points to a
/// `asirl_load_options` whose `shader_library`, `cache_dir` and `weights` are
/// each NULL or a NUL-terminated string; `out` is a valid pointer to write; `error` is NULL
/// or one.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_model_load(
    dir: *const c_char,
    options: *const asirl_load_options,
    out: *mut *mut asirl_model,
    error: *mut *mut asirl_error,
) -> i32 {
    let loaded = guarded(|| {
        if out.is_null() {
            return Err(Error::argument("out is NULL"));
        }
        // SAFETY: the caller's contract above.
        let dir = unsafe { text_argument(dir, "dir") }?;
        // SAFETY: the caller's contract above.
        let options = if options.is_null() { asirl_load_options::default() } else { unsafe { *options } };
        // SAFETY: the caller's contract above covers the option's string.
        let options = unsafe { options.to_options() }?;
        // The GPU floor before the device is opened, so that a Mac below the
        // M2 is refused naming its chip (`crate::device`); `Model::load`
        // takes the cached answer.
        crate::device::chip_class()?;
        let device = Device::open()?;
        let model = Model::load(Path::new(dir), device, &options)?;
        let weights = CString::new(model.weights_name()).map_err(|_| Error::internal("a weights name holds a NUL"))?;
        let kernel_variants =
            CString::new(model.kernel_variants()).map_err(|_| Error::internal("a variant report holds a NUL"))?;
        Ok(asirl_model { model, weights, kernel_variants })
    });
    match loaded {
        // SAFETY: `out` was checked above; `error` by the caller's contract.
        Ok(model) => unsafe { succeed(out, error, model) },
        // SAFETY: the caller's contract above.
        Err(failure) => unsafe { fail(error, &failure) },
    }
}

/// Releases a model (header: `asirl_model_release`).
///
/// # Safety
///
/// `model` is NULL or a pointer `asirl_model_load` handed out, released
/// once and used by no other call afterwards or at the same time.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_model_release(model: *mut asirl_model) {
    if model.is_null() {
        return;
    }
    // SAFETY: the caller's contract above. A panic in a destructor is a
    // defect this function cannot report; it is swallowed rather than
    // aborting the caller's process.
    let _ = guarded(|| {
        drop(unsafe { Box::from_raw(model) });
        Ok(())
    });
}

/// The model behind a handle, or an argument error for NULL.
///
/// # Safety
///
/// `model` is NULL or a live handle.
pub(crate) unsafe fn model_ref<'a>(model: *const asirl_model) -> Result<&'a Model, Error> {
    if model.is_null() {
        return Err(Error::argument("model is NULL"));
    }
    // SAFETY: the caller's contract above.
    Ok(unsafe { &(*model).model })
}

/// Which call the model answers (header: `asirl_model_kind`): one of
/// `ASIRL_KIND_*`; 0 for NULL.
///
/// # Safety
///
/// `model` is NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_model_kind(model: *const asirl_model) -> i32 {
    // SAFETY: the caller's contract above.
    guarded(|| unsafe { model_ref(model) }.map(kind_of)).unwrap_or(0)
}

/// The width of an uncut embedding (header: `asirl_model_dimension`); 0 for
/// NULL.
///
/// # Safety
///
/// `model` is NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_model_dimension(model: *const asirl_model) -> usize {
    // SAFETY: the caller's contract above.
    guarded(|| unsafe { model_ref(model) }.map(Model::width)).unwrap_or(0)
}

/// The token limit a text is shortened to unless the caller sets one
/// (header: `asirl_model_token_limit`); 0 for NULL.
///
/// # Safety
///
/// `model` is NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_model_token_limit(model: *const asirl_model) -> usize {
    // SAFETY: the caller's contract above.
    guarded(|| unsafe { model_ref(model) }.map(Model::token_limit)).unwrap_or(0)
}

/// The seconds the load took (header: `asirl_model_load_seconds`); 0 for
/// NULL.
///
/// # Safety
///
/// `model` is NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_model_load_seconds(model: *const asirl_model) -> f64 {
    // SAFETY: the caller's contract above.
    guarded(|| unsafe { model_ref(model) }.map(Model::load_seconds)).unwrap_or(0.0)
}

/// The chip class of this machine (header: `asirl_device_chip_class`):
/// `ASIRL_CHIP_CLASS_M2` or `ASIRL_CHIP_CLASS_M3`; 0 below the floor or
/// without a GPU, with the error handed out through `error`.
///
/// # Safety
///
/// `error` is NULL or a valid pointer to write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_device_chip_class(error: *mut *mut asirl_error) -> i32 {
    match guarded(crate::device::chip_class) {
        Ok(class) => {
            if !error.is_null() {
                // SAFETY: the caller's contract above.
                unsafe { *error = ptr::null_mut() };
            }
            class.number()
        }
        Err(failure) => {
            // SAFETY: the caller's contract above.
            unsafe { fail(error, &failure) };
            0
        }
    }
}

/// The chip class the model's load ran under (header:
/// `asirl_model_chip_class`); 0 for NULL.
///
/// # Safety
///
/// `model` is NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_model_chip_class(model: *const asirl_model) -> i32 {
    // SAFETY: the caller's contract above.
    guarded(|| unsafe { model_ref(model) }.map(|model| model.chip_class().number())).unwrap_or(0)
}

/// The backend the model's load took and why (header: `asirl_model_backend`):
/// one of `ASIRL_BACKEND_OWN`, `ASIRL_BACKEND_MLX` or
/// `ASIRL_BACKEND_LLAMACPP`, with the reason, one of `ASIRL_ROUTE_*`,
/// written to `reason` where it is not NULL; 0 and `ASIRL_ROUTE_NONE` for
/// NULL.
///
/// # Safety
///
/// `model` is NULL or a live handle; `reason` is NULL or a valid pointer to
/// write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_model_backend(model: *const asirl_model, reason: *mut i32) -> i32 {
    // SAFETY: the caller's contract above.
    let chosen = guarded(|| unsafe { model_ref(model) }.map(|model| (model.backend(), model.reason()))).ok();
    if !reason.is_null() {
        let number = chosen.and_then(|(_, why)| why).map_or(ASIRL_ROUTE_NONE, Reason::number);
        // SAFETY: the caller's contract above.
        unsafe { *reason = number };
    }
    chosen.map_or(0, |(backend, _)| backend_number(backend))
}

/// The weights the model runs (header: `asirl_model_weights`): `f16` on
/// every encoder backend; "" for NULL. The string belongs to the model.
///
/// # Safety
///
/// `model` is NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_model_weights(model: *const asirl_model) -> *const c_char {
    if model.is_null() {
        return EMPTY_C.as_ptr().cast::<c_char>();
    }
    // SAFETY: the caller's contract above.
    unsafe { (*model).weights.as_ptr() }
}

/// The kernel variants the model's forward dispatches (header:
/// `asirl_model_kernel_variants`): `"<kernel>=<m2|apple9>,…"` sorted by
/// kernel on the own path, "" on the MLX and llama.cpp paths and for NULL.
/// The string belongs to the model.
///
/// # Safety
///
/// `model` is NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_model_kernel_variants(model: *const asirl_model) -> *const c_char {
    if model.is_null() {
        return EMPTY_C.as_ptr().cast::<c_char>();
    }
    // SAFETY: the caller's contract above.
    unsafe { (*model).kernel_variants.as_ptr() }
}

/// The limits the model's backend applied at load (header:
/// `asirl_model_backend_limits`): 1 with MLX's memory and cache limits
/// written on the MLX path, 0 with nothing written on a path that sets none
/// or for NULL.
///
/// # Safety
///
/// `model` is NULL or a live handle; `memory_limit` and `cache_limit` are
/// each NULL or a valid pointer to write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_model_backend_limits(
    model: *const asirl_model,
    memory_limit: *mut u64,
    cache_limit: *mut u64,
) -> i32 {
    // SAFETY: the caller's contract above.
    let limits = guarded(|| unsafe { model_ref(model) }.map(Model::backend_limits)).ok().flatten();
    let Some(limits) = limits else {
        return 0;
    };
    // SAFETY: the caller's contract above.
    unsafe {
        if !memory_limit.is_null() {
            *memory_limit = limits.memory;
        }
        if !cache_limit.is_null() {
            *cache_limit = limits.cache;
        }
    }
    1
}

/// How the model's load used the cache (header: `asirl_model_cache_state`):
/// `ASIRL_CACHE_HIT` or `ASIRL_CACHE_BUILT` on a path that loads a cached
/// file, `ASIRL_CACHE_UNUSED` on the others and for NULL.
///
/// # Safety
///
/// `model` is NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_model_cache_state(model: *const asirl_model) -> i32 {
    // SAFETY: the caller's contract above.
    guarded(|| unsafe { model_ref(model) }.map(|model| model.cache_state().number())).unwrap_or(ASIRL_CACHE_UNUSED)
}

/// The seconds the load spent building the cached file (header:
/// `asirl_model_cache_build_seconds`); 0 where the load built nothing and
/// for NULL.
///
/// # Safety
///
/// `model` is NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_model_cache_build_seconds(model: *const asirl_model) -> f64 {
    // SAFETY: the caller's contract above.
    guarded(|| unsafe { model_ref(model) }.map(|model| model.cache_build_seconds().unwrap_or(0.0))).unwrap_or(0.0)
}

/// The code of an error (header: `asirl_error_code`); 0 for NULL.
///
/// # Safety
///
/// `error` is NULL or a pointer a failing call handed out.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_error_code(error: *const asirl_error) -> i32 {
    if error.is_null() {
        return ASIRL_OK;
    }
    // SAFETY: the caller's contract above.
    unsafe { (*error).code }.number()
}

/// The reason of an error (header: `asirl_error_message`); "" for NULL.
///
/// # Safety
///
/// `error` is NULL or a pointer a failing call handed out.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_error_message(error: *const asirl_error) -> *const c_char {
    if error.is_null() {
        return EMPTY_C.as_ptr().cast::<c_char>();
    }
    // SAFETY: the caller's contract above.
    unsafe { (*error).message.as_ptr() }
}

/// Frees an error (header: `asirl_error_free`).
///
/// # Safety
///
/// `error` is NULL or a pointer a failing call handed out, freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_error_free(error: *mut asirl_error) {
    if !error.is_null() {
        // SAFETY: the caller's contract above.
        drop(unsafe { Box::from_raw(error) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::CacheState;

    #[test]
    fn the_load_options_carry_the_backend_and_the_shader_library() {
        let routed = unsafe { asirl_load_options::default().to_options() }.expect("the defaults");
        assert_eq!(routed, LoadOptions::default());
        let location = c"/somewhere/mlx.metallib";
        let cache = c"/somewhere/asirl-cache";
        let named = asirl_load_options {
            memory_limit: 7,
            backend: ASIRL_BACKEND_MLX,
            shader_library: location.as_ptr(),
            cache_dir: cache.as_ptr(),
            weights: c"f16".as_ptr(),
            kernel_variants: c"apple9:linear".as_ptr(),
        };
        let options = unsafe { named.to_options() }.expect("the options");
        assert_eq!(options.kernel_variants.as_deref(), Some("apple9:linear"));
        assert_eq!(options.memory_limit, Some(7));
        assert_eq!(options.backend, Some(Backend::Mlx));
        assert_eq!(options.shader_library, Some(PathBuf::from("/somewhere/mlx.metallib")));
        assert_eq!(options.cache_dir, Some(PathBuf::from("/somewhere/asirl-cache")));
        assert_eq!(options.weights.as_deref(), Some("f16"));
        for (number, backend) in [(ASIRL_BACKEND_OWN, Backend::Own), (ASIRL_BACKEND_LLAMACPP, Backend::LlamaCpp)] {
            let options = asirl_load_options { backend: number, ..asirl_load_options::default() };
            assert_eq!(unsafe { options.to_options() }.expect("a backend").backend, Some(backend));
        }
        let unknown = asirl_load_options { backend: 4, ..asirl_load_options::default() };
        let error = unsafe { unknown.to_options() }.expect_err("an unknown backend");
        assert_eq!(error.code(), Code::Argument);
        assert!(error.to_string().contains("ASIRL_BACKEND_LLAMACPP"), "{error}");
    }

    #[test]
    fn a_panic_becomes_an_internal_error_with_its_message() {
        let error = guarded(|| -> Result<(), Error> { panic!("a defect at line {}", 7) }).unwrap_err();
        assert_eq!(error.code(), Code::Internal);
        assert_eq!(error.to_string(), "a panic inside the runtime: a defect at line 7");
        let error = guarded(|| -> Result<(), Error> { panic!("literal") }).unwrap_err();
        assert_eq!(error.to_string(), "a panic inside the runtime: literal");
        assert_eq!(guarded(|| Ok(3)).unwrap(), 3);
    }

    #[test]
    fn the_version_names_the_crate_and_the_build() {
        assert!(VERSION.starts_with(concat!(env!("CARGO_PKG_VERSION"), "+")), "{VERSION}");
        assert_eq!(VERSION_C.trim_end_matches('\0'), VERSION);
        assert!(BUILD.starts_with("commit "), "{BUILD}");
        assert!(BUILD_COMMIT == "unknown" || BUILD_COMMIT.len() == 40, "{BUILD_COMMIT}");
        // SAFETY: a static C string.
        let text = unsafe { CStr::from_ptr(asirl_version()) }.to_str().expect("UTF-8");
        assert_eq!(text, VERSION);
    }

    #[test]
    fn a_missing_directory_gives_an_io_error_through_the_boundary() {
        let dir = CString::new("/nowhere/asirl-capi-test").expect("a C string");
        let mut model: *mut asirl_model = ptr::null_mut();
        let mut error: *mut asirl_error = ptr::null_mut();
        // SAFETY: valid pointers for every argument.
        let status = unsafe { asirl_model_load(dir.as_ptr(), ptr::null(), &raw mut model, &raw mut error) };
        assert_eq!(status, Code::Io.number());
        assert!(model.is_null());
        assert!(!error.is_null());
        // SAFETY: the error the call handed out.
        unsafe {
            assert_eq!(asirl_error_code(error), Code::Io.number());
            let message = CStr::from_ptr(asirl_error_message(error)).to_str().expect("UTF-8");
            assert!(message.contains("config.json"), "{message}");
            asirl_error_free(error);
        }
        // A NUL argument and a NULL error pointer: the code alone.
        // SAFETY: valid pointers, `error` NULL by design.
        let status = unsafe { asirl_model_load(ptr::null(), ptr::null(), &raw mut model, ptr::null_mut()) };
        assert_eq!(status, Code::Argument.number());
        // SAFETY: NULL is accepted everywhere.
        unsafe {
            assert_eq!(asirl_error_code(ptr::null()), ASIRL_OK);
            assert_eq!(CStr::from_ptr(asirl_error_message(ptr::null())).to_bytes(), b"");
            asirl_error_free(ptr::null_mut());
            asirl_model_release(ptr::null_mut());
            assert_eq!(asirl_model_dimension(ptr::null()), 0);
            assert_eq!(asirl_model_kind(ptr::null()), 0);
        }
    }

    #[test]
    fn the_device_chip_class_is_the_m2_class_on_the_reference_machine_and_null_is_zero() {
        let mut error: *mut asirl_error = ptr::null_mut();
        // SAFETY: a valid pointer to write.
        let class = unsafe { asirl_device_chip_class(&raw mut error) };
        assert!(error.is_null(), "no error on a GPU at or above the floor");
        assert!(class == ASIRL_CHIP_CLASS_M2 || class == ASIRL_CHIP_CLASS_M3, "a class, got {class}");
        // SAFETY: NULL is accepted.
        assert_eq!(unsafe { asirl_device_chip_class(ptr::null_mut()) }, class);
        // SAFETY: NULL is accepted.
        assert_eq!(unsafe { asirl_model_chip_class(ptr::null()) }, 0);
        // NULL sets no limits and writes nothing.
        let (mut memory, mut cache) = (7u64, 7u64);
        // SAFETY: NULL is accepted; the two pointers are valid to write.
        assert_eq!(unsafe { asirl_model_backend_limits(ptr::null(), &raw mut memory, &raw mut cache) }, 0);
        assert_eq!((memory, cache), (7, 7));
        // SAFETY: NULL is accepted.
        assert_eq!(unsafe { asirl_model_cache_state(ptr::null()) }, ASIRL_CACHE_UNUSED);
        // SAFETY: NULL is accepted.
        assert!(unsafe { asirl_model_cache_build_seconds(ptr::null()) }.to_bits() == 0, "0 seconds for NULL");
        // NULL took no backend and no route, and runs no weights.
        let mut reason = 7;
        // SAFETY: NULL is accepted; `reason` is valid to write.
        assert_eq!(unsafe { asirl_model_backend(ptr::null(), &raw mut reason) }, 0);
        assert_eq!(reason, ASIRL_ROUTE_NONE);
        // SAFETY: NULL is accepted for both.
        assert_eq!(unsafe { asirl_model_backend(ptr::null(), ptr::null_mut()) }, 0);
        // SAFETY: NULL is accepted; the result is a static C string.
        assert_eq!(unsafe { CStr::from_ptr(asirl_model_weights(ptr::null())) }.to_bytes(), b"");
        assert_eq!(
            [ASIRL_ROUTE_MEMBER, ASIRL_ROUTE_FAMILY, ASIRL_ROUTE_OVERRIDE],
            [Reason::Member.number(), Reason::Family.number(), Reason::Override.number()]
        );
        assert_eq!(Backend::ALL.map(backend_number), [ASIRL_BACKEND_OWN, ASIRL_BACKEND_MLX, ASIRL_BACKEND_LLAMACPP]);
        assert_eq!(
            [ASIRL_CACHE_UNUSED, ASIRL_CACHE_HIT, ASIRL_CACHE_BUILT],
            [CacheState::Unused.number(), CacheState::Hit.number(), CacheState::Built.number()]
        );
    }

    /// A scratch model directory holding one `config.json` of `text`, under
    /// the system's temporary directory and never under `models/`.
    fn scratch_config(name: &str, text: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("asirl-capi-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("the scratch directory is made");
        std::fs::write(dir.join("config.json"), text).expect("config.json is written");
        dir
    }

    /// Loads `dir` through the boundary and returns the code and the message.
    fn load_failure(dir: &Path) -> (i32, String) {
        let dir = CString::new(dir.to_str().expect("UTF-8")).expect("a C string");
        let mut model: *mut asirl_model = ptr::null_mut();
        let mut error: *mut asirl_error = ptr::null_mut();
        // SAFETY: valid pointers for every argument.
        let status = unsafe { asirl_model_load(dir.as_ptr(), ptr::null(), &raw mut model, &raw mut error) };
        assert!(model.is_null());
        assert!(!error.is_null());
        // SAFETY: the error the call handed out.
        let (code, message) = unsafe {
            let message = CStr::from_ptr(asirl_error_message(error)).to_str().expect("UTF-8").to_owned();
            let code = asirl_error_code(error);
            asirl_error_free(error);
            (code, message)
        };
        assert_eq!(status, code);
        (code, message)
    }

    #[test]
    fn a_damaged_an_incomplete_and_an_unsupported_config_each_give_their_code_through_the_boundary() {
        // Damaged: the file is not JSON.
        let dir = scratch_config("damaged", "{\"model_type\": \"bert\",");
        let (code, message) = load_failure(&dir);
        assert_eq!(code, Code::Format.number(), "{message}");
        assert!(message.contains("config.json"), "{message}");
        println!("format: {message}");
        std::fs::remove_dir_all(&dir).expect("removed");

        // Incomplete: well-formed JSON that lacks what the runtime needs.
        let dir = scratch_config("incomplete", "{\"model_type\": \"bert\", \"architectures\": [\"BertModel\"]}");
        let (code, message) = load_failure(&dir);
        assert_eq!(code, Code::Missing.number(), "{message}");
        assert!(message.contains("config.json"), "{message}");
        println!("missing: {message}");
        std::fs::remove_dir_all(&dir).expect("removed");

        // Unsupported: an architecture the runtime has no path for.
        let dir = scratch_config("unsupported", "{\"model_type\": \"gpt2\", \"architectures\": [\"GPT2Model\"]}");
        let (code, message) = load_failure(&dir);
        assert_eq!(code, Code::Unsupported.number(), "{message}");
        assert!(message.contains("gpt2"), "{message}");
        println!("unsupported: {message}");
        std::fs::remove_dir_all(&dir).expect("removed");
    }

    #[test]
    fn both_generative_models_answer_the_generate_kind_by_their_configuration() {
        // The published config.json of each generative model, where it is
        // fetched under models/; the kind reads the configuration alone, so
        // no weight is loaded (issue 261125-0700).
        let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../models");
        for name in ["qwen3.5-9b", "ministral-3-14b"] {
            let dir = models.join(name);
            if !dir.join("config.json").is_file() {
                println!("{name}: skipped, not fetched");
                continue;
            }
            let config = crate::config::ModelConfig::read(&dir).expect("the configuration");
            assert_eq!(config.head, Head::None, "{name} carries no head, so the head alone would answer embed");
            assert_eq!(kind_of_config(&config), ASIRL_KIND_GENERATE, "{name}");
        }
        // The encoders answer by their head: the walk of runtime/tests/capi_models.rs.
        assert_eq!(
            [ASIRL_KIND_EMBED, ASIRL_KIND_LABEL_TOKENS, ASIRL_KIND_LABEL_PAIRS, ASIRL_KIND_GENERATE],
            [1, 2, 3, 4]
        );
    }

    #[test]
    fn a_text_array_is_borrowed_whole_or_refused_at_the_first_fault() {
        let texts = [CString::new("one").expect("a C string"), CString::new("zwei").expect("a C string")];
        let pointers: Vec<*const c_char> = texts.iter().map(|text| text.as_ptr()).collect();
        // SAFETY: two live C strings.
        let borrowed = unsafe { texts_argument(pointers.as_ptr(), 2, "texts") }.unwrap();
        assert_eq!(borrowed, ["one", "zwei"]);
        // SAFETY: a NULL array with a count of 0 is the empty call.
        assert!(unsafe { texts_argument(ptr::null(), 0, "texts") }.unwrap().is_empty());
        // SAFETY: NULL with a count is refused before anything is read.
        let error = unsafe { texts_argument(ptr::null(), 2, "texts") }.unwrap_err();
        assert_eq!(error.to_string(), "texts is NULL for a count of 2");
        let with_null = [texts[0].as_ptr(), ptr::null()];
        // SAFETY: the first pointer is live, the second NULL by design.
        let error = unsafe { texts_argument(with_null.as_ptr(), 2, "texts") }.unwrap_err();
        assert_eq!(error.to_string(), "texts[1] is NULL");
    }
}

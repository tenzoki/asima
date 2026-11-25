//! The llama.cpp path: hand-written bindings to llama.cpp's C interface
//! ([`ffi`]), the process-wide backend and its log, and own model code over
//! the library ([`embedder`]: Qwen3-Embedding-0.6B as an embedder).
//!
//! # What crosses the boundary
//!
//! The library is linked statically from the archives
//! `runtime/foreign-libraries.json` lists for llama.cpp, built at the M2
//! baseline under `bench/vendor/llama.cpp/install-lib/` (`runtime/build.rs`).
//! asirl hands it a GGUF file its own converter wrote into the cache
//! directory the caller named (`crate::cache`, `crate::gguf::qwen3`,
//! `crate::gguf::mistral3`), or a GGUF file a caller brings for a model
//! outside the set, as it is (`crate::model`, `# A GGUF file a caller
//! brings`), and asirl's own token ids; it takes back one pooled vector per
//! sequence ([`embedder`]) or the scores over the vocabulary ([`decoder`]).
//! The library reads a caller's file itself, its vocabulary included, and
//! asirl reads only the file's header, before the library sees it
//! (`crate::gguf::read::ModelHeader`). The library's tokenizer, its
//! template function and its whole-file quantiser are neither declared nor
//! called ([`ffi`], module header).
//!
//! # The backend and the log
//!
//! [`init`] initialises the backend once per process and routes the
//! library's log, its own and ggml's, into the runtime before the first
//! other call: nothing the library logs reaches the caller's standard error.
//! A warning or an error the library logs is kept in a bounded buffer and
//! becomes part of the reason of the next error the path reports, so that a
//! failure the library explains only in its log is explained in the error
//! value. While a model loads, the library's informational lines are kept as
//! well ([`Capture`]): the sizes of the buffers it allocated, which the load
//! holds against the budget ([`BufferSizes`]), are reported there and
//! nowhere else in the C interface.
//!
//! # Errors are values
//!
//! Every failure of the library is an [`Error`] whose reason starts with
//! `llama.cpp:` and names the call and what the library reported ([`error`]).
//! A failure that the library would turn into an abort of the process
//! (`GGML_ABORT`, `GGML_ASSERT`) is kept from arising rather than caught,
//! since an abort cannot be caught: the embedder checks every batch against
//! the context it was created with (the token count against `n_batch`, the
//! sequence slots against `n_seq_max`, every id against the vocabulary)
//! before it calls `llama_decode`, which itself reports an invalid batch as a
//! status and not an abort.

pub mod decoder;
pub mod embedder;
pub(crate) mod ffi;

use std::ffi::{CStr, c_char, c_void};
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::error::{Code, Error};

/// The bytes of the library's warnings and errors kept for the next error
/// (module header, `# The backend and the log`).
const LOG_KEEP: usize = 4096;

/// What the log callback keeps: the warnings and errors since the last
/// error took them, and during a load every line.
#[derive(Default)]
struct Log {
    /// The warnings and errors, at most [`LOG_KEEP`] bytes, the newest kept.
    problems: String,
    /// Every line while a [`Capture`] is held.
    captured: Option<String>,
    /// The level of the line a `GGML_LOG_LEVEL_CONT` piece continues.
    last_level: ffi::ggml_log_level,
}

fn log() -> MutexGuard<'static, Log> {
    static LOG: OnceLock<Mutex<Log>> = OnceLock::new();
    // A panic while the lock was held leaves text, not an invariant.
    LOG.get_or_init(Mutex::default).lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The log callback: keeps the text (module header). It never unwinds: a
/// panic inside it would cross into C.
unsafe extern "C" fn log_callback(level: ffi::ggml_log_level, text: *const c_char, _user_data: *mut c_void) {
    if text.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(|| {
        // SAFETY: the library passes a NUL-terminated string valid for the call.
        let text = unsafe { CStr::from_ptr(text) }.to_string_lossy();
        let mut log = log();
        let level = if level == ffi::GGML_LOG_LEVEL_CONT { log.last_level } else { level };
        log.last_level = level;
        if let Some(captured) = log.captured.as_mut() {
            captured.push_str(&text);
        }
        if level == ffi::GGML_LOG_LEVEL_WARN || level == ffi::GGML_LOG_LEVEL_ERROR {
            log.problems.push_str(&text);
            if log.problems.len() > LOG_KEEP {
                let mut cut = log.problems.len() - LOG_KEEP;
                while !log.problems.is_char_boundary(cut) {
                    cut += 1;
                }
                log.problems.drain(..cut);
            }
        }
    });
}

/// Initialises the backend and routes its log, once per process (module
/// header). Every entry point of the path calls it first.
pub fn init() {
    static INIT: OnceLock<()> = OnceLock::new();
    INIT.get_or_init(|| {
        // SAFETY: a callback of the declared type that lives as long as the
        // process; the backend's initialisation takes no argument.
        unsafe {
            ffi::llama_log_set(Some(log_callback), std::ptr::null_mut());
            ffi::llama_backend_init();
        }
    });
}

/// The warnings and errors the library logged since the last call, taken.
fn take_problems() -> String {
    std::mem::take(&mut log().problems)
}

/// The error of the call `call`, whose failure the library reported as
/// `reason`, with the warnings and errors it logged since (module header,
/// `# Errors are values`).
#[must_use]
pub fn error(code: Code, call: &str, reason: &str) -> Error {
    let logged = take_problems();
    let logged = logged.trim();
    if logged.is_empty() {
        Error::new(code, format!("llama.cpp: {call}: {reason}"))
    } else {
        Error::new(code, format!("llama.cpp: {call}: {reason}; the library logged: {}", logged.replace('\n', " | ")))
    }
}

/// Every line the library logs while it is held, for one load (module
/// header). Loads take the capture one at a time: the log is the process's.
pub struct Capture {
    _serial: MutexGuard<'static, ()>,
}

impl Capture {
    /// Starts capturing; waits while another load captures.
    #[must_use]
    pub fn start() -> Capture {
        static SERIAL: Mutex<()> = Mutex::new(());
        let serial = SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut log = log();
        log.captured = Some(String::new());
        log.problems.clear();
        drop(log);
        Capture { _serial: serial }
    }

    /// The text logged so far.
    #[must_use]
    pub fn text(&self) -> String {
        log().captured.clone().unwrap_or_default()
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        log().captured = None;
    }
}

/// The buffers the library reports it allocated for one model and context,
/// read from its log ("`<device> <kind> buffer size = <n> MiB`", the lines of
/// `llama_model_load`, `llama_kv_cache` and `llama_context` at the pinned
/// commit), in bytes, summed over the devices.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BufferSizes {
    /// The model's tensors (`model buffer size`): on the Metal backend the
    /// mapped file wrapped, which the file term counts.
    pub model: u64,
    /// The key-value cache (`KV buffer size`).
    pub kv: u64,
    /// The compute graph's buffers (`compute buffer size`).
    pub compute: u64,
    /// The output buffer (`output buffer size`).
    pub output: u64,
}

impl BufferSizes {
    /// The sizes the log text `text` reports. A size is printed in MiB with
    /// two decimals, so each is rounded up to the next whole MiB, which bounds
    /// the printed figure's rounding from above.
    #[must_use]
    pub fn parse(text: &str) -> BufferSizes {
        let mut sizes = BufferSizes::default();
        for line in text.lines() {
            let Some((before, after)) = line.split_once(" buffer size =") else {
                continue;
            };
            let Some(mib) = after.trim().strip_suffix("MiB").and_then(|figure| figure.trim().parse::<f64>().ok())
            else {
                continue;
            };
            #[allow(
                clippy::cast_sign_loss,
                clippy::cast_possible_truncation,
                reason = "a buffer size the library printed, non-negative and far below 2^44 MiB"
            )]
            let bytes = (mib.ceil() as u64) << 20;
            let kind = before.trim_end();
            if kind.ends_with("model") {
                sizes.model += bytes;
            } else if kind.ends_with("KV") {
                sizes.kv += bytes;
            } else if kind.ends_with("compute") {
                sizes.compute += bytes;
            } else if kind.ends_with("output") {
                sizes.output += bytes;
            }
        }
        sizes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_buffer_sizes_are_read_from_the_library_log_lines() {
        let text = "load_tensors:   CPU_Mapped model buffer size =   296.36 MiB\n\
                    load_tensors: Metal_Mapped model buffer size =  1136.36 MiB\n\
                    llama_context:  Metal_Host  output buffer size =     0.58 MiB\n\
                    llama_kv_cache:      Metal KV buffer size =  3584.00 MiB\n\
                    llama_kv_cache: size = 3584.00 MiB ( 32768 cells,  28 layers, 16/1 seqs), K (f16): 1792.00 MiB\n\
                    llama_context:      Metal compute buffer size =   312.75 MiB\n\
                    llama_context:        CPU compute buffer size =    68.02 MiB\n";
        let sizes = BufferSizes::parse(text);
        assert_eq!(sizes.model, (297 + 1137) << 20);
        assert_eq!(sizes.output, 1 << 20);
        assert_eq!(sizes.kv, 3584 << 20);
        assert_eq!(sizes.compute, (313 + 69) << 20);
    }

    #[test]
    fn an_error_names_the_library_and_the_call() {
        init();
        let error = error(Code::Gpu, "llama_decode", "it returned -1");
        assert_eq!(error.code(), Code::Gpu);
        assert!(error.reason().starts_with("llama.cpp: llama_decode: it returned -1"), "{error}");
    }
}

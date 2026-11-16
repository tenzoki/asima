//! The one error type of the runtime: a code, the file it concerns, and the
//! reason in words.
//!
//! The code is what the C interface hands to a caller as the integer of
//! `asirl_error_code` (`crate::capi`, plan step 31), the reason what
//! `asirl_error_message` returns. The numbers of [`Code`] are therefore fixed
//! here, never reordered, and a code added later takes the next number: the C
//! header `runtime/include/asirl.h` repeats them as `ASIRL_ERROR_*`, the test
//! `runtime/tests/capi_layout.rs` holds the two lists together, and a Go
//! caller compares against them. `0` is `ASIRL_OK` and never an error code.
//!
//! A module that finds an error builds it with the constructor of its code and
//! the reason; whoever knows the file adds it with [`Error::in_file`]. The
//! reason never repeats the file, so the text reads
//! `<file>: <reason>` once and not twice.

use std::fmt;
use std::path::{Path, PathBuf};

/// What kind of failure an [`Error`] reports, with the number the C interface
/// returns for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum Code {
    /// A file could not be read or opened; the reason carries the system's
    /// message.
    Io = 1,
    /// A file's content is not what its format requires: malformed JSON, a
    /// value of the wrong type, a header that contradicts itself.
    Format = 2,
    /// A file is well formed but lacks something the runtime needs: a field,
    /// a key, a file of a set. The reason names it.
    Missing = 3,
    /// A file is well formed and names something the runtime does not
    /// implement: an architecture, a tokenizer stage, an activation. The
    /// reason names it.
    Unsupported = 4,
    /// A model needs more memory than the machine, or the caller's budget,
    /// provides. The reason states need and available amount.
    Memory = 5,
    /// The GPU refused a call or failed a pass: a shader that did not
    /// compile, a buffer that could not be made, a command buffer that
    /// reported an error. The reason carries the host module's message.
    Gpu = 6,
    /// A caller's argument the runtime cannot act on: a cut beyond the
    /// model's width, a token limit of zero or beyond the position table.
    /// The reason names the argument and the bound.
    Argument = 7,
    /// A defect of the runtime itself: a panic caught at the C boundary
    /// (`crate::capi`), where no Rust unwinding may cross. The reason
    /// carries the panic's message.
    Internal = 8,
}

impl Code {
    /// The integer the C interface returns for this code.
    #[must_use]
    pub fn number(self) -> i32 {
        self as i32
    }
}

/// An error of the runtime: the code, the file it concerns when one is known,
/// and the reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    code: Code,
    file: Option<PathBuf>,
    reason: String,
}

impl Error {
    /// An error of `code` with its reason and no file yet.
    #[must_use]
    pub fn new(code: Code, reason: impl Into<String>) -> Self {
        Error { code, file: None, reason: reason.into() }
    }

    /// A [`Code::Io`] error.
    #[must_use]
    pub fn io(reason: impl Into<String>) -> Self {
        Error::new(Code::Io, reason)
    }

    /// A [`Code::Format`] error.
    #[must_use]
    pub fn format(reason: impl Into<String>) -> Self {
        Error::new(Code::Format, reason)
    }

    /// A [`Code::Missing`] error.
    #[must_use]
    pub fn missing(reason: impl Into<String>) -> Self {
        Error::new(Code::Missing, reason)
    }

    /// A [`Code::Unsupported`] error.
    #[must_use]
    pub fn unsupported(reason: impl Into<String>) -> Self {
        Error::new(Code::Unsupported, reason)
    }

    /// A [`Code::Memory`] error.
    #[must_use]
    pub fn memory(reason: impl Into<String>) -> Self {
        Error::new(Code::Memory, reason)
    }

    /// A [`Code::Gpu`] error.
    #[must_use]
    pub fn gpu(reason: impl Into<String>) -> Self {
        Error::new(Code::Gpu, reason)
    }

    /// A [`Code::Argument`] error.
    #[must_use]
    pub fn argument(reason: impl Into<String>) -> Self {
        Error::new(Code::Argument, reason)
    }

    /// A [`Code::Internal`] error.
    #[must_use]
    pub fn internal(reason: impl Into<String>) -> Self {
        Error::new(Code::Internal, reason)
    }

    /// The same error, attributed to `file`. A file already set is kept: the
    /// innermost reader knows the file best.
    #[must_use]
    pub fn in_file(mut self, file: &Path) -> Self {
        if self.file.is_none() {
            self.file = Some(file.to_path_buf());
        }
        self
    }

    /// The code.
    #[must_use]
    pub fn code(&self) -> Code {
        self.code
    }

    /// The file the error concerns, when one is known.
    #[must_use]
    pub fn file(&self) -> Option<&Path> {
        self.file.as_deref()
    }

    /// The reason, without the file.
    #[must_use]
    pub fn reason(&self) -> &str {
        &self.reason
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.file {
            Some(file) => write!(f, "{}: {}", file.display(), self.reason),
            None => f.write_str(&self.reason),
        }
    }
}

impl std::error::Error for Error {}

/// The GPU layer's error, which carries the host module's text and no file,
/// as a [`Code::Gpu`] error.
impl From<crate::gpu::Error> for Error {
    fn from(error: crate::gpu::Error) -> Self {
        Error::gpu(error.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_code_numbers_are_fixed() {
        assert_eq!(Code::Io.number(), 1);
        assert_eq!(Code::Format.number(), 2);
        assert_eq!(Code::Missing.number(), 3);
        assert_eq!(Code::Unsupported.number(), 4);
        assert_eq!(Code::Memory.number(), 5);
        assert_eq!(Code::Gpu.number(), 6);
        assert_eq!(Code::Argument.number(), 7);
        assert_eq!(Code::Internal.number(), 8);
    }

    #[test]
    fn the_text_names_the_file_once_and_the_first_file_is_kept() {
        let error = Error::format("line 1, column 2: unexpected end of input");
        assert_eq!(error.to_string(), "line 1, column 2: unexpected end of input");
        assert_eq!(error.file(), None);

        let error = error.in_file(Path::new("m/config.json"));
        assert_eq!(error.to_string(), "m/config.json: line 1, column 2: unexpected end of input");
        assert_eq!(error.code(), Code::Format);

        let error = error.in_file(Path::new("elsewhere.json"));
        assert_eq!(error.file(), Some(Path::new("m/config.json")));
    }
}

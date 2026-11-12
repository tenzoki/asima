//! asima: an inference runtime for Apple Silicon Macs.
//!
//! The runtime is own code over Apple's system libraries and takes no
//! third-party package. Its GPU layer is `gpu`: the Metal host module, written
//! in Objective-C under `runtime/gpu/host/`, behind a safe Rust interface, and
//! the GPU routines as Metal Shading Language sources embedded in the library.
//!
//! The model files are read by `json` (the JSON reader, a tree for small
//! files and an event stream for large ones) and `config` (a model's
//! `config.json` as a typed description of its architecture) and `weights`
//! (the safetensors files, mapped and handed to the GPU without a copy, and
//! the memory check that runs before a model computes). Every failure these
//! report is an [`Error`]: a [`Code`], the file and the reason, the type the
//! C interface maps to its error codes.

pub mod config;
pub mod error;
pub mod gpu;
pub mod json;
pub mod weights;

pub use error::{Code, Error};

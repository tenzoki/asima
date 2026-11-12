//! asima: an inference runtime for Apple Silicon Macs.
//!
//! The runtime is own code over Apple's system libraries and takes no
//! third-party package. Its GPU layer is `gpu`: the Metal host module, written
//! in Objective-C under `runtime/gpu/host/`, behind a safe Rust interface, and
//! the GPU routines as Metal Shading Language sources embedded in the library.

pub mod gpu;

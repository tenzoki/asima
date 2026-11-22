//! asirl: an inference runtime for Apple Silicon Macs.
//!
//! The runtime is own code over Apple's system libraries and takes no
//! third-party package. Its GPU layer is `gpu`: the Metal host module, written
//! in Objective-C under `runtime/gpu/host/`, behind a safe Rust interface, and
//! the GPU routines as Metal Shading Language sources embedded in the library.
//!
//! The model files are read by `json` (the JSON reader, a tree for small
//! files and an event stream for large ones) and `config` (a model's
//! `config.json` as a typed description of its architecture) and `weights`
//! (the safetensors files and the checkpoint archives `torch.save` writes,
//! mapped and handed to the GPU without a copy, and
//! the memory check that runs before a model computes). Every failure these
//! report is an [`Error`]: a [`Code`], the file and the reason, the type the
//! C interface maps to its error codes.
//!
//! Text handling is `unicode` and `tokenizer`: the character properties the
//! tokenizers need, read from tables generated out of the Unicode Character
//! Database at the versions the reference tokenizer's components use, so
//! that no operating-system text service enters the token ids; and the
//! tokenizers themselves, a `tokenizer.json` read into typed stages and the
//! text put through them as the reference library does it.
//!
//! `template` is the chat-template interpreter of the generative models: a
//! model's `chat_template.jinja` read into a syntax tree, every construct
//! outside the set the published templates use refused by name and place,
//! and rendered with a conversation and the caller's template variables
//! into the prompt text the reference renders.
//!
//! A model is loaded by `model` (`Model::load`: the files read, the memory
//! budget checked before any GPU buffer exists, the weights wrapped and
//! bound to the typed path of the architecture, `model::encoder_bert` for
//! BERT and XLM-RoBERTa with the label head of `model::heads` on top where
//! the model carries one, `model::encoder_gte` for GTE), and run by
//! `pipeline` (`pipeline::embed`,
//! `pipeline::label_tokens`, `pipeline::label_pairs`: texts or pairs
//! tokenised in parallel, sorted, packed, one command buffer per packed
//! batch, pooled and normalised or labelled on the GPU, returned in the
//! caller's order with the shortened flag).
//!
//! `capi` is the C interface over it, declared in `runtime/include/asirl.h`
//! and linked as the static library `libasirl.a`: handles, option structs
//! and the error object, every panic caught at the boundary. The Go package
//! `go/asirl` wraps that interface and nothing else.
//!
//! `device` holds the GPU floor and the chip class: the highest Apple GPU
//! family of the device, below Apple8 (the M2's) refused naming the chip,
//! Apple8 the M2 class, Apple9 and later the M3 class, run first in every
//! load and cached for the process.
//!
//! `route` is the router: the routing table `bench/harness/routing.py`
//! generates from the manifest's routing entries, embedded and parsed with
//! the runtime's own JSON reader, one table per chip class, a model of the
//! set recognised by the SHA-256 of its `config.json` and any other model
//! routed by its family's preference order.
//!
//! `cache` is the one directory the caller names for every file asirl
//! derives from published weights, each written once, keyed by the
//! source's `sha256` (the workspace's one SHA-256, on the `ARMv8` SHA-2
//! instructions), locked against two builds and renamed into place so that
//! an interrupted build leaves nothing accepted. `gguf` writes the files of
//! the llama.cpp path: the streaming GGUF writer, the header reader, and the
//! converter for `qwen3`.
//!
//! `mlx` is the MLX path: hand-written bindings to mlx-c and safe wrappers
//! over them, the shader-library location set once per process before the
//! first GPU operation, and own model code over MLX's kernels. The archives
//! of the mlx-c build are linked from the directory
//! `runtime/foreign-libraries.json` names (`build.rs`).
//!
//! `llama` is the llama.cpp path: hand-written bindings to the functions of
//! `llama.h` the embedder needs, the backend initialised once per process
//! with its log routed into the runtime's errors, and the Qwen3 embedder fed
//! asirl's own token ids from the GGUF file `gguf` wrote into the cache
//! directory. The archives of the library build are linked from the
//! directory the list names for llama.cpp (`build.rs`).

pub mod cache;
pub mod capi;
pub mod config;
pub mod device;
pub mod error;
pub mod gguf;
pub mod gpu;
pub mod json;
pub mod llama;
pub mod mlx;
pub mod model;
pub mod pipeline;
pub mod route;
pub mod sha256;
pub mod template;
pub mod tokenizer;
pub mod unicode;
pub mod weights;

pub use error::{Code, Error};

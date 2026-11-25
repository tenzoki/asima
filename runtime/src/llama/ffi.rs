//! Hand-written declarations of llama.cpp's C interface, read from the header
//! `include/llama.h` (with the `ggml.h` and `ggml-backend.h` types it names)
//! of the library build `bench/tools/build_llamacpp.sh` installs under
//! `bench/vendor/llama.cpp/install-lib/include/`, at the pinned tag `v0.9.0`
//! (`cd959bae`). The header is the contract; `runtime/tests/llama_layout.rs`
//! holds every function here to its declaration by name, parameter count and
//! type spelling, and every struct here to the header's struct field for
//! field, since no compiler checks the two against each other. No binding
//! generator stands between the header and this file.
//!
//! **The set is what the two model paths and the converter need and nothing
//! more**: for the embedder (layer plan `261115-1524-…`, step 11) the
//! backend's initialisation, the model's load and release with their default
//! parameters, the context's creation and release with theirs, the batch's
//! allocation and release, the decode, the pooled embedding of a sequence,
//! the context's memory and its clearing, the log callback, and three
//! accessors the load checks its settings with (the width of the output, the
//! context, the micro-batch); for the decoder (step 22) the scores of one
//! output row and the vocabulary's size, which the load holds to
//! `config.json`; and for the quantising converter (step 22) `ggml.h`'s
//! per-tensor quantiser `ggml_quantize_chunk`, whether a type needs an
//! importance matrix, and a row's size in a type. None of the symbols
//! `runtime/foreign-libraries.json` forbids is declared: not the whole-file
//! quantiser `llama_model_quantize`, not the tokenizer functions
//! `llama_tokenize`, `llama_detokenize` and `llama_token_to_piece`, not the
//! template function `llama_chat_apply_template`; the path is fed asirl's own
//! token ids (spec C4). `llama_backend_free` is not declared either: the
//! backend is initialised once per process and lives as long as it, as the
//! model's Metal device does.
//!
//! A C `enum` is an `int` on the arm64 ABI, so every enum the structs carry is
//! an alias of `c_int` under the header's name, with the enumerators the path
//! sets as constants at the values the header gives them. A C `bool` is
//! Rust's `bool`. The structs are `#[repr(C)]` in the header's field order, so
//! that the padding the C compiler inserts is the padding Rust inserts.

#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_int, c_void};

/// `struct llama_model` of `llama.h`: opaque.
#[repr(C)]
pub struct llama_model {
    _opaque: [u8; 0],
}

/// `struct llama_context` of `llama.h`: opaque.
#[repr(C)]
pub struct llama_context {
    _opaque: [u8; 0],
}

/// `struct llama_vocab` of `llama.h`: opaque; read for its size alone.
#[repr(C)]
pub struct llama_vocab {
    _opaque: [u8; 0],
}

/// `struct llama_memory_i` of `llama.h`, behind `llama_memory_t`: opaque.
#[repr(C)]
pub struct llama_memory_i {
    _opaque: [u8; 0],
}

/// `llama_memory_t` of `llama.h`.
pub type llama_memory_t = *mut llama_memory_i;

/// `struct llama_model_tensor_buft_override` of `llama.h`: never set here.
#[repr(C)]
pub struct llama_model_tensor_buft_override {
    _opaque: [u8; 0],
}

/// `struct llama_model_kv_override` of `llama.h`: never set here.
#[repr(C)]
pub struct llama_model_kv_override {
    _opaque: [u8; 0],
}

/// `struct llama_sampler_seq_config` of `llama.h`: never set here.
#[repr(C)]
pub struct llama_sampler_seq_config {
    _opaque: [u8; 0],
}

/// `struct ggml_backend_device` of `ggml-backend.h`, behind `ggml_backend_dev_t`.
#[repr(C)]
pub struct ggml_backend_device {
    _opaque: [u8; 0],
}

/// `ggml_backend_dev_t` of `ggml-backend.h`.
pub type ggml_backend_dev_t = *mut ggml_backend_device;

/// `struct ggml_tensor` of `ggml.h`, named by the evaluation callback.
#[repr(C)]
pub struct ggml_tensor {
    _opaque: [u8; 0],
}

/// `llama_pos` of `llama.h`.
pub type llama_pos = i32;
/// `llama_token` of `llama.h`.
pub type llama_token = i32;
/// `llama_seq_id` of `llama.h`.
pub type llama_seq_id = i32;

/// `enum llama_split_mode` of `llama.h`.
pub type llama_split_mode = c_int;
/// `enum llama_load_mode` of `llama.h`.
pub type llama_load_mode = c_int;
/// `LLAMA_LOAD_MODE_MMAP`: the file mapped, wrapped by the Metal backend.
pub const LLAMA_LOAD_MODE_MMAP: llama_load_mode = 1;
/// `enum llama_lazy_mode` of `llama.h`.
pub type llama_lazy_mode = c_int;
/// `enum llama_context_type` of `llama.h`.
pub type llama_context_type = c_int;
/// `enum llama_rope_scaling_type` of `llama.h`.
pub type llama_rope_scaling_type = c_int;
/// `enum llama_pooling_type` of `llama.h`.
pub type llama_pooling_type = c_int;
/// `LLAMA_POOLING_TYPE_MEAN`: the mean over each sequence.
pub const LLAMA_POOLING_TYPE_MEAN: llama_pooling_type = 1;
/// `LLAMA_POOLING_TYPE_CLS`: the first token of each sequence.
pub const LLAMA_POOLING_TYPE_CLS: llama_pooling_type = 2;
/// `LLAMA_POOLING_TYPE_LAST`: the last token of each sequence.
pub const LLAMA_POOLING_TYPE_LAST: llama_pooling_type = 3;
/// `enum llama_attention_type` of `llama.h`.
pub type llama_attention_type = c_int;
/// `enum llama_flash_attn_type` of `llama.h`.
pub type llama_flash_attn_type = c_int;
/// `LLAMA_FLASH_ATTN_TYPE_AUTO`: the library decides, as the comparison
/// runner leaves it (`bench/llamacpp/runner.cpp`).
pub const LLAMA_FLASH_ATTN_TYPE_AUTO: llama_flash_attn_type = -1;
/// `enum ggml_type` of `ggml.h`.
pub type ggml_type = c_int;
/// `enum ggml_log_level` of `ggml.h`.
pub type ggml_log_level = c_int;
/// `GGML_LOG_LEVEL_WARN`.
pub const GGML_LOG_LEVEL_WARN: ggml_log_level = 3;
/// `GGML_LOG_LEVEL_ERROR`.
pub const GGML_LOG_LEVEL_ERROR: ggml_log_level = 4;
/// `GGML_LOG_LEVEL_CONT`: the continuation of the previous line.
pub const GGML_LOG_LEVEL_CONT: ggml_log_level = 5;

/// `llama_progress_callback` of `llama.h`.
pub type llama_progress_callback = Option<unsafe extern "C" fn(progress: f32, user_data: *mut c_void) -> bool>;
/// `ggml_backend_sched_eval_callback` of `ggml-backend.h`.
pub type ggml_backend_sched_eval_callback =
    Option<unsafe extern "C" fn(t: *mut ggml_tensor, ask: bool, user_data: *mut c_void) -> bool>;
/// `ggml_abort_callback` of `ggml.h`.
pub type ggml_abort_callback = Option<unsafe extern "C" fn(data: *mut c_void) -> bool>;
/// `ggml_log_callback` of `ggml.h`.
pub type ggml_log_callback =
    Option<unsafe extern "C" fn(level: ggml_log_level, text: *const c_char, user_data: *mut c_void)>;

/// `struct llama_model_params` of `llama.h`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct llama_model_params {
    pub devices: *mut ggml_backend_dev_t,
    pub tensor_buft_overrides: *const llama_model_tensor_buft_override,
    pub n_gpu_layers: i32,
    pub split_mode: llama_split_mode,
    pub load_mode: llama_load_mode,
    pub lazy_mode: llama_lazy_mode,
    pub main_gpu: i32,
    pub tensor_split: *const f32,
    pub progress_callback: llama_progress_callback,
    pub progress_callback_user_data: *mut c_void,
    pub kv_overrides: *const llama_model_kv_override,
    pub vocab_only: bool,
    pub check_tensors: bool,
    pub use_extra_bufts: bool,
    pub no_host: bool,
    pub no_alloc: bool,
    pub load_mtp: bool,
}

/// `struct llama_context_params` of `llama.h`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct llama_context_params {
    pub n_ctx: u32,
    pub n_batch: u32,
    pub n_ubatch: u32,
    pub n_seq_max: u32,
    pub n_rs_seq: u32,
    pub n_outputs_max: u32,
    pub n_outputs_max_per_seq: u32,
    pub n_threads: i32,
    pub n_threads_batch: i32,
    pub ctx_type: llama_context_type,
    pub rope_scaling_type: llama_rope_scaling_type,
    pub pooling_type: llama_pooling_type,
    pub attention_type: llama_attention_type,
    pub flash_attn_type: llama_flash_attn_type,
    pub rope_freq_base: f32,
    pub rope_freq_scale: f32,
    pub yarn_ext_factor: f32,
    pub yarn_attn_factor: f32,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub yarn_orig_ctx: u32,
    pub defrag_thold: f32,
    pub cb_eval: ggml_backend_sched_eval_callback,
    pub cb_eval_user_data: *mut c_void,
    pub type_k: ggml_type,
    pub type_v: ggml_type,
    pub moe_cache_size: usize,
    pub abort_callback: ggml_abort_callback,
    pub abort_callback_data: *mut c_void,
    pub embeddings: bool,
    pub offload_kqv: bool,
    pub no_perf: bool,
    pub op_offload: bool,
    pub swa_full: bool,
    pub kv_unified: bool,
    pub samplers: *mut llama_sampler_seq_config,
    pub n_samplers: usize,
    pub ctx_other: *mut llama_context,
}

/// `struct llama_batch` of `llama.h` (`typedef struct llama_batch {...}
/// llama_batch;`), passed by value.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct llama_batch {
    pub n_tokens: i32,
    pub token: *mut llama_token,
    pub embd: *mut f32,
    pub pos: *mut llama_pos,
    pub n_seq_id: *mut i32,
    pub seq_id: *mut *mut llama_seq_id,
    pub logits: *mut i8,
}

unsafe extern "C" {
    pub fn llama_model_default_params() -> llama_model_params;
    pub fn llama_context_default_params() -> llama_context_params;
    pub fn llama_backend_init();
    pub fn llama_model_load_from_file(path_model: *const c_char, params: llama_model_params) -> *mut llama_model;
    pub fn llama_model_free(model: *mut llama_model);
    pub fn llama_init_from_model(model: *mut llama_model, params: llama_context_params) -> *mut llama_context;
    pub fn llama_free(ctx: *mut llama_context);
    pub fn llama_n_ctx(ctx: *const llama_context) -> u32;
    pub fn llama_n_ubatch(ctx: *const llama_context) -> u32;
    pub fn llama_get_memory(ctx: *const llama_context) -> llama_memory_t;
    pub fn llama_model_n_embd_out(model: *const llama_model) -> i32;
    pub fn llama_memory_clear(mem: llama_memory_t, data: bool);
    pub fn llama_batch_init(n_tokens: i32, embd: i32, n_seq_max: i32) -> llama_batch;
    pub fn llama_batch_free(batch: llama_batch);
    pub fn llama_decode(ctx: *mut llama_context, batch: llama_batch) -> i32;
    pub fn llama_get_embeddings_seq(ctx: *mut llama_context, seq_id: llama_seq_id) -> *mut f32;
    pub fn llama_get_logits_ith(ctx: *mut llama_context, i: i32) -> *mut f32;
    pub fn llama_model_get_vocab(model: *const llama_model) -> *const llama_vocab;
    pub fn llama_vocab_n_tokens(vocab: *const llama_vocab) -> i32;
    pub fn llama_log_set(log_callback: ggml_log_callback, user_data: *mut c_void);
    pub fn ggml_quantize_requires_imatrix(r#type: ggml_type) -> bool;
    pub fn ggml_quantize_chunk(
        r#type: ggml_type,
        src: *const f32,
        dst: *mut c_void,
        start: i64,
        nrows: i64,
        n_per_row: i64,
        imatrix: *const f32,
    ) -> usize;
    pub fn ggml_row_size(r#type: ggml_type, ne: i64) -> usize;
}

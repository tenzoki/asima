//! The XLM-RoBERTa forward over MLX's kernels, through mlx-c: the model path
//! the asirl experiment built (plan
//! `261114-1033-plan-asirl-experiment-multilingual-e5-base-over-mlx-c.md`,
//! step 3), part of the shipped build since layer plan step 7. It is
//! selected at load by the route, the routing entry of the device's chip
//! class or the backend of the load options (`crate::model::Model::load`,
//! layer plan step 14), which sets MLX's
//! shader library before the stream below is made (`crate::mlx`, `# The
//! shader library`). The measurements below were run in the experiment
//! build, with the cargo feature `mlx-experiment` that step 7 retired.
//!
//! # The seam, provisionally
//!
//! This path is **per-backend model code**: it repeats the stage order of
//! `crate::model::encoder_bert` over MLX arrays instead of sharing that
//! module's stage code through an operation-level trait. That is the
//! provisional choice of the plan (`## Approach`, "The seam is above the
//! forward, provisionally"): it is the shape a llama.cpp path forces in any
//! case, so choosing it here commits nothing the layer would not have to
//! accept for one backend anyway. Whether the MLX path should instead share
//! `encoder_bert.rs`'s stage order through a trait with two implementations
//! is the open question of finding 3 of the analysis
//! `261114-0922-asirl-three-backend-forecast.md` for the spec revision (step
//! 8), and this module decides it in neither direction. The friction finding
//! 3 names, an eager recorder over explicit buffers beside a lazy graph of
//! immutable arrays, is visible here: nothing is encoded into a pass, every
//! operation returns a new array, and one `eval` per batch runs the graph.
//!
//! # The stages
//!
//! The order is `encoder_bert.rs`'s (`# The stages` there). Level 0 is the
//! embedding sum and its norm: the word row of every token (`take_axis` over
//! the word table), plus the position row at `index + pad_token_id + 1` (the
//! family's offset, 0 for BERT), plus the one type row, then
//! `fast_layer_norm` with the configuration's epsilon. Then per layer, with
//! `t` the batch's rows, `w` the hidden size and `i` the intermediate size:
//!
//! | Stage | Operation | Reads | Writes |
//! |---|---|---|---|
//! | query, key, value | `addmm` over the fused `w × 3w` weight, the `3w` bias | `x` | `qkv`, `t × 3w` |
//! | self-attention | `fast_scaled_dot_product_attention`, in the mask form below | `qkv` as three column slices | `attention`, `t × w` |
//! | output | `addmm` | `attention` | `o` |
//! | attention norm | `fast_layer_norm(o + x)` | `o`, `x` | `x1` |
//! | intermediate | `addmm`, then GELU in the erf form `h · (1 + erf(h / √2)) / 2` | `x1` | `ffn`, `t × i` |
//! | down | `addmm` | `ffn` | `down` |
//! | output norm | `fast_layer_norm(down + x1)` | `down`, `x1` | `x` |
//!
//! After the last layer the pooling of the embedder: the hidden state cast
//! to float32, one product with a `sequences × t` pooling matrix built from
//! the extent table (a row of `1 / length` over a sequence's rows for mean
//! pooling, a single one for the first or the last token), the cut to the
//! caller's dimensions, and the L2 normalisation where the model's modules
//! prescribe it, all in float32, as the MLX runner of the harness
//! (`bench/mlx/enc.py`) pooled and normalised in float32 after casting the
//! last hidden state. One `eval` per batch, in the readback of the pooled
//! rows.
//!
//! # The heads
//!
//! Since layer plan step 9 the path carries the two label heads of
//! `crate::model::heads` (the reference for both) over the same hidden state,
//! bound to the same tensor names, which stand without the encoder's prefix
//! (`classifier.weight`; `classifier.dense.weight`,
//! `classifier.out_proj.weight`), and copied to float16 like every other
//! parameter:
//!
//! - **The token head** ([`EncoderBertMlx::token_scores`]): one `addmm` of
//!   `classifier` over every row of the batch, `t × labels` scores in
//!   float16, read back as float32. The one-score form of sat-3l-sm and the
//!   thirteen labels of the named-entity model are the same product.
//! - **The pair head** ([`EncoderBertMlx::pair_scores`]): the `<s>` row of
//!   every sequence (`take_axis` at the extents' starts), cast to float32;
//!   `classifier.dense` with `tanh`, then `classifier.out_proj`, both in
//!   float32 over the float16 copies cast for the product, as the own head
//!   runs its two products in fp32 whatever the activation type;
//!   `sequences × labels` scores.
//!
//! Both end at the scores, which is the seam of the decision
//! `261115-1524-where-does-the-mlx-paths-seam-lie-…` (a packed batch in,
//! pooled rows, token scores or pair scores out), and the label pipelines
//! decide on the CPU from them exactly as they do for the own path: the
//! sigmoid against the threshold for one score, the argmax with its softmax
//! probability for several (`crate::model::heads::token_label`), the softmax
//! in f64 for a pair. The sigmoid and the softmax are therefore not taken on
//! the GPU here: a token-label call in windows averages a token's **scores**
//! over the windows that hold it before the sigmoid, as wtpsplit does, so a
//! sigmoid inside the head would average probabilities instead and change
//! the labels.
//!
//! # The configuration: fp16 throughout
//!
//! Every floating-point parameter is copied at load into an MLX array in
//! float16, the norm parameters and the biases included, which is what the
//! runner's `set_dtype(mx.float16)` did to the model the figures of record
//! were taken from (`bench/results/compare-encoders/multilingual-e5-base/20261113T212306Z-mlx.json`,
//! `settings.load`). The three projection weights of a layer are fused into
//! one `3w × w` array as the own path fuses them. The products' inputs and
//! outputs are float16; MLX accumulates inside its kernels in float32, and
//! `fast_layer_norm` computes in float32 and writes the input's type. The
//! mapped weight files stay mapped and are **not** wrapped as GPU buffers,
//! so the memory reading of step 6 counts the copies in the footprint and
//! the file term is zero; the budget check of `crate::weights::budget` runs
//! before the copy, unchanged. On its way into MLX's buffer each parameter
//! passes through the host once: it is converted into one buffer of exactly
//! its halves (the fused projection into its rows of one such buffer), which
//! MLX copies and the binder frees. The system allocator keeps freed pages
//! of that size in the footprint (`crate::weights::budget`, `# The MLX
//! path`, the staging term), so the conversion allocates nothing beside
//! that one buffer per tensor: no buffer per thread, no buffer that grows.
//!
//! # The mask form
//!
//! The pipeline hands the path a packed batch: the sequences' rows back to
//! back with an extent table and no padding. The attention of such a batch
//! has two forms, both behind [`MaskForm`]:
//!
//! - [`MaskForm::BlockDiagonal`]: one attention call per batch over all
//!   `t` rows with a boolean `t × t` mask that is true where a row's
//!   sequence index equals a column's, built on the GPU from a `t` vector
//!   of sequence indices (`equal` over the two broadcasts).
//! - [`MaskForm::PerSequence`]: one attention call per sequence over a
//!   slice of the rows, with no mask, the outputs concatenated along the
//!   rows.
//!
//! Both pass the layer test and the check set of C7 (minimum cosine over
//! the 224 texts 0.999958732 block-diagonal, 0.999960257 per-sequence, on
//! 2026-11-14); the faster over the frozen request set is the default,
//! measured with the experiment's switch (`ASIRL_BACKEND=mlx`, retired by
//! layer plan step 14) and `ASIRL_MODELS=models
//! ASIRL_MODEL=multilingual-e5-base cargo test --offline --release
//! --features asirl/mlx-experiment --test closeness -- --ignored --nocapture
//! wall_time`, five timed passes after a warm-up, once per form through
//! `ASIRL_MLX_MASK_FORM`. **Measured on 2026-11-14** on the reference
//! machine (Apple M2 Max, mains power, load average 2.26 at the start,
//! under the harness's bar of 3.0; 40 requests, 1 456 texts, 176 604
//! tokens):
//!
//! | Form | Timed passes (s) | Median | Spread |
//! |---|---|---|---|
//! | per-sequence | 3.964, 4.523, 4.550, 4.563, 4.745 | **4.550 s** | 0.781 s |
//! | block-diagonal | 7.121, 7.256, 7.279, 7.371, 7.380 | 7.279 s | 0.259 s |
//!
//! Per-sequence is the default ([`MaskForm::DEFAULT`]). The block-diagonal
//! form computes the scores of every row against every row of the batch,
//! `t²` pairs for a batch of `t` rows, and masks fifteen sixteenths of them
//! away, where the per-sequence form computes each sequence's `l²` alone;
//! with sixteen sequences of about equal length that is up to sixteen times
//! the attention work, and the figures show it. An earlier run of the same
//! command on the same day started at a load average of 3.89, above the bar,
//! and had one pass of 12.4 s and 13.1 s in each form; it does not count,
//! and the table is the run behind the bar. The slower form stays selectable
//! through the variable for the record. Beside the figures: the MLX runner's
//! figure of record on this set is 5.079 s (spread 0.417 s) and asirl's own
//! path's 5.918 s (0.106 s), both of 2026-11-13; step 5 of the plan takes
//! the comparison under the protocol, and this header does not.
//!
//! # The memory and cache limits
//!
//! MLX keeps the buffers a freed array held in a cache and, with no limit
//! set, lets that cache grow to what the machine offers: the MLX runner of
//! the harness read a peak footprint of 22 991 719 928 bytes on this model
//! on 2026-11-13, and this path 41.15 GiB on 2026-11-14 (experiment report
//! `261114-1749-…`, finding 5), both on a 64 GB machine. The budget sets the
//! path's two limits ([`MlxLimits`], `crate::weights::budget`, `# The MLX
//! path`), and [`EncoderBertMlx::new`] applies them before the stream and the
//! first array exist: `mlx_set_memory_limit` with the budget's available
//! amount and `mlx_set_cache_limit` with the cache term of the rule
//! [`CacheRule::RULE`](crate::weights::budget::CacheRule::RULE), a multiple
//! of this model's own activation term. MLX holds both limits per process,
//! so the last load sets them for every model of the process. The path
//! reports what it applied ([`EncoderBertMlx::limits`]), and the C interface
//! passes it on (`asirl_model_backend_limits`), so that a record carries the
//! limits the runtime set and not a figure computed beside it.
//!
//! # Levels, and no stage timers
//!
//! [`EncoderBertMlx::hidden_states`] reports the hidden state after the
//! embedding and after every layer, each an `eval` of the hidden state and a
//! readback in float32: the layer test's input, costing a graph break per
//! level that the pipeline never pays ([`EncoderBertMlx::encode_batch`]
//! evaluates once per batch). The stage timers of `crate::pipeline::timers`
//! are not implemented for this path: MLX's scheduler owns the command
//! buffers, so no dispatch can be committed and waited for on its own and no
//! GPU time can be attributed to a stage (finding 3 of the analysis); a call
//! with timers is refused as an argument error naming the experiment where
//! the timers are handed in (`crate::pipeline::embed`).
//!
//! # Threads
//!
//! The C interface promises its caller no thread: the Go runner loads on
//! whatever OS thread the scheduler gives its goroutine and may run the
//! first `Embed` on another, and a C caller may do the same. In MLX 0.32.4
//! a stream is bound to the thread that created it (`crate::mlx`, `# Streams
//! and threads`): the default GPU stream is one per thread, and its Metal
//! command encoder is registered in the creating thread's map, so an `eval`
//! of arrays scheduled on the loading thread's default stream fails on any
//! other thread with "There is no Stream(gpu, 0) in current thread". The
//! path therefore takes no default stream. [`EncoderBertMlx::new`] creates
//! one stream per model through [`Stream::thread_unsafe_gpu`]
//! (`mlx_stream_new_thread_unsafe`), whose encoder MLX registers in its
//! global map, so that any thread may evaluate on it; MLX synchronises
//! nothing on such a stream, and the path supplies the serialisation: every
//! forward runs under one lock per model, as the own path's calls run one at
//! a time under the workspace lock, and the load runs on one thread before
//! the model exists. That lock and that stream are what the `Send` and
//! `Sync` below rest on; the arrays themselves are MLX's reference-counted
//! handles, which any thread may hold. Two models of this path hold two
//! streams and two locks and are not serialised against each other; the
//! experiment runs one. `runtime/tests/mlx_threads.rs` holds the path to
//! this: a model loaded on one thread and run on another.

use std::fmt;
use std::sync::Mutex;
use std::thread;

use crate::config::Head;
use crate::error::{Code, Error};
use crate::gpu::reference::{bf16_to_f32, f32_to_f16};
use crate::gpu::routines::linear::{Activation, WeightDtype};
use crate::gpu::routines::pool::{PoolOptions, Pooling};
use crate::gpu::routines::{Extent, Precision};
use crate::model::encoder_bert::{BertShape, PathOptions, WeightCopy};
use crate::weights::budget::MlxLimits;
use crate::weights::{Tensor, Weights};

use super::{self as mlx, Array, Dtype, Mask, Stream};

/// The form of the attention over a packed batch (module header, `# The
/// mask form`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskForm {
    /// One call per batch with a block-diagonal boolean mask from the
    /// extent table.
    BlockDiagonal,
    /// One call per sequence over its rows, no mask.
    PerSequence,
}

impl MaskForm {
    /// The environment variable that selects the form; the experiment's
    /// switch beside the retired backend switch, read in
    /// `crate::model::Model::load`.
    pub const VARIABLE: &str = "ASIRL_MLX_MASK_FORM";

    /// The form the path takes when the variable is unset: the faster of
    /// the two over the frozen request set of multilingual-e5-base,
    /// measured on 2026-11-14 as the module header says (five timed passes
    /// each, the median): per-sequence 4.550 s, block-diagonal 7.279 s.
    pub const DEFAULT: MaskForm = MaskForm::PerSequence;

    /// The form `word` names: `block-diagonal` or `per-sequence`.
    pub fn parse(word: &str) -> Result<MaskForm, Error> {
        match word {
            "block-diagonal" => Ok(MaskForm::BlockDiagonal),
            "per-sequence" => Ok(MaskForm::PerSequence),
            other => Err(Error::argument(format!(
                "{} is \"{other}\"; the mask form is block-diagonal or per-sequence",
                Self::VARIABLE
            ))),
        }
    }

    /// The form's name, the word `parse` takes and the record carries.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            MaskForm::BlockDiagonal => "block-diagonal",
            MaskForm::PerSequence => "per-sequence",
        }
    }
}

/// A linear map as the forward uses it: the weight transposed to `k × n`
/// (so that `addmm(bias, x, weight)` is `x · Wᵀ + b`) and the bias of `n`.
struct Map {
    weight_t: Array,
    bias: Array,
}

/// A `LayerNorm`'s scale and shift.
struct NormWeights {
    gamma: Array,
    beta: Array,
}

/// The arrays of one layer.
struct Layer {
    qkv: Map,
    output: Map,
    attention_norm: NormWeights,
    intermediate: Map,
    down: Map,
    output_norm: NormWeights,
}

/// The constants of the GELU in the erf form, as float16 scalars so that
/// the activation stays in the activations' type (`Array::scalar_f16`).
struct GeluConstants {
    inv_sqrt2: Array,
    one: Array,
    half: Array,
}

/// The label head a model carries on this path (module header, `# The
/// heads`).
enum MlxHead {
    /// `classifier` over every row.
    Tokens { classifier: Map },
    /// `classifier.dense` with `tanh` and `classifier.out_proj` over the
    /// `<s>` rows.
    Sequence { dense: Map, out_proj: Map },
}

impl MlxHead {
    /// Binds the head `config.json` announces, if any, to the tensors
    /// `crate::model::heads::HeadPath::bind` binds.
    fn bind(binder: &mut Binder<'_>, head: &Head, width: usize) -> Result<Option<MlxHead>, Error> {
        let labels = |names: &[String]| {
            if names.is_empty() {
                Err(Error::format("a head with 0 labels, which the path cannot take"))
            } else {
                Ok(names.len())
            }
        };
        Ok(match head {
            Head::None => None,
            Head::TokenLabels(names) => {
                Some(MlxHead::Tokens { classifier: binder.map("classifier", labels(names)?, width)? })
            }
            Head::SequenceLabels(names) => Some(MlxHead::Sequence {
                dense: binder.map("classifier.dense", width, width)?,
                out_proj: binder.map("classifier.out_proj", labels(names)?, width)?,
            }),
        })
    }

    /// The head's name in the debug output.
    fn name(&self) -> &'static str {
        match self {
            MlxHead::Tokens { .. } => "tokens",
            MlxHead::Sequence { .. } => "sequence",
        }
    }
}

/// The path of one model over MLX: its shape, its float16 arrays, and the
/// lock every forward runs under.
pub struct EncoderBertMlx {
    shape: BertShape,
    options: PathOptions,
    mask_form: MaskForm,
    /// The memory and cache limits applied at load (`# The memory and cache
    /// limits`).
    limits: MlxLimits,
    stream: Stream,
    word: Array,
    position: Array,
    /// Row 0 of the type table, `1 × w`: every token is type 0 because the
    /// path takes single texts, as the own path does.
    type_row: Array,
    embed_norm: NormWeights,
    layers: Vec<Layer>,
    /// The label head, `None` for an embedder.
    head: Option<MlxHead>,
    gelu: GeluConstants,
    /// The bytes of every array the weights were copied into.
    weight_bytes: usize,
    lock: Mutex<()>,
}

// SAFETY: see the module header, `# Threads`: `stream` is a thread-unsafe
// stream of MLX 0.32.4, registered for every thread, the arrays are handles
// any thread may hold, and every MLX call over them after the load runs under
// `lock`.
unsafe impl Send for EncoderBertMlx {}
unsafe impl Sync for EncoderBertMlx {}

impl fmt::Debug for EncoderBertMlx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EncoderBertMlx")
            .field("shape", &self.shape)
            .field("mask_form", &self.mask_form)
            .field("limits", &self.limits)
            .field("layers", &self.layers.len())
            .field("head", &self.head.as_ref().map(MlxHead::name))
            .field("weight_bytes", &self.weight_bytes)
            .finish_non_exhaustive()
    }
}

/// `bytes`, elements of `from`, written into `out` as binary16 bits, one
/// half per element: a half stays as it is, a float or a bfloat16 is
/// rounded to the nearest half (`f32_to_f16`).
fn convert_into(bytes: &[u8], from: WeightDtype, out: &mut [u16]) {
    assert_eq!(bytes.len(), out.len() * from.size(), "one half per element");
    match from {
        WeightDtype::F16 => {
            for (half, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *half = u16::from_ne_bytes([chunk[0], chunk[1]]);
            }
        }
        WeightDtype::F32 => {
            for (half, chunk) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *half = f32_to_f16(f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
        WeightDtype::Bf16 => {
            for (half, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *half = f32_to_f16(bf16_to_f32(u16::from_ne_bytes([chunk[0], chunk[1]])));
            }
        }
    }
}

/// [`convert_into`] over the machine's cores for a large tensor, each thread
/// writing its own range of `out`: the word table of multilingual-e5-base is
/// 192 million elements, and the conversion is the whole of the load's CPU
/// work. The threads write into the caller's one buffer and allocate
/// nothing, so the host staging of a load is that buffer alone
/// (`crate::weights::budget`, `# The MLX path`, the staging term).
fn to_f16_into(bytes: &[u8], from: WeightDtype, out: &mut [u16]) {
    const PER_THREAD_MINIMUM: usize = 1 << 20;
    let elements = out.len();
    let threads = thread::available_parallelism().map_or(1, usize::from).min(elements / PER_THREAD_MINIMUM).max(1);
    if threads == 1 {
        convert_into(bytes, from, out);
        return;
    }
    assert_eq!(bytes.len(), elements * from.size(), "one half per element");
    let per_thread = elements.div_ceil(threads);
    thread::scope(|scope| {
        for (source, target) in bytes.chunks(per_thread * from.size()).zip(out.chunks_mut(per_thread)) {
            scope.spawn(move || convert_into(source, from, target));
        }
    });
}

/// `bytes`, elements of `from`, as binary16 bits in one buffer of exactly
/// their halves ([`to_f16_into`]).
fn to_f16_bits(bytes: &[u8], from: WeightDtype) -> Vec<u16> {
    let mut out = vec![0u16; bytes.len() / from.size()];
    to_f16_into(bytes, from, &mut out);
    out
}

/// Looks tensors up by the names `EncoderBert::new` binds, with the same
/// checks, and copies each into a float16 array.
struct Binder<'w> {
    weights: &'w Weights,
    dtype: WeightDtype,
    stream: &'w Stream,
    bytes: usize,
}

impl<'w> Binder<'w> {
    /// The tensor `name` checked against `shape`; a table or product weight
    /// (`parameter` false) must have the model's dtype, a bias or norm
    /// parameter may have any, since every one is converted to a half.
    fn tensor(&self, name: &str, shape: &[usize], parameter: bool) -> Result<Tensor<'w>, Error> {
        let tensor = self.weights.tensor(name)?;
        if tensor.shape() != shape {
            return Err(Error::format(format!(
                "tensor \"{name}\" has shape {:?}, the model path needs {shape:?}",
                tensor.shape()
            ))
            .in_file(tensor.file()));
        }
        if !parameter && tensor.weight_dtype() != self.dtype {
            return Err(Error::format(format!(
                "tensor \"{name}\" is {:?}, the model path needs {:?}: the word table is {:?} and every table and product weight shares its dtype",
                tensor.weight_dtype(),
                self.dtype,
                self.dtype
            ))
            .in_file(tensor.file()));
        }
        Ok(tensor)
    }

    /// A float16 array of `shape` from the halves `bits`.
    fn array(&mut self, bits: &[u16], shape: &[usize]) -> Result<Array, Error> {
        self.bytes += bits.len() * 2;
        Array::from_f16_bits(bits, shape)
    }

    /// The tensor `name` of `shape` as a float16 array.
    fn table(&mut self, name: &str, shape: &[usize], parameter: bool) -> Result<Array, Error> {
        let tensor = self.tensor(name, shape, parameter)?;
        let bits = to_f16_bits(tensor.bytes(), tensor.weight_dtype());
        self.array(&bits, shape)
    }

    /// The weight `n × k` transposed to `k × n` and evaluated, so that the
    /// transposition is paid once at load and not in every forward.
    fn transposed(&self, weight: &Array) -> Result<Array, Error> {
        let weight_t = mlx::transpose_axes(weight, &[1, 0], self.stream)?;
        weight_t.eval()?;
        Ok(weight_t)
    }

    /// A linear map `prefix.weight` of `n` rows of `k` with its bias.
    fn map(&mut self, prefix: &str, n: usize, k: usize) -> Result<Map, Error> {
        let weight = self.table(&format!("{prefix}.weight"), &[n, k], false)?;
        Ok(Map { weight_t: self.transposed(&weight)?, bias: self.table(&format!("{prefix}.bias"), &[n], true)? })
    }

    /// The three projections of a layer as one `3w × w` weight, transposed,
    /// and one `3w` bias, as the own path fuses them; each projection is
    /// converted straight into its rows of the fused buffer.
    fn fused(&mut self, prefixes: [&str; 3], width: usize) -> Result<Map, Error> {
        let mut weight_bits = vec![0u16; 3 * width * width];
        let mut bias_bits = vec![0u16; 3 * width];
        for ((prefix, weight_rows), bias_rows) in
            prefixes.into_iter().zip(weight_bits.chunks_mut(width * width)).zip(bias_bits.chunks_mut(width))
        {
            let weight = self.tensor(&format!("{prefix}.weight"), &[width, width], false)?;
            to_f16_into(weight.bytes(), weight.weight_dtype(), weight_rows);
            let bias = self.tensor(&format!("{prefix}.bias"), &[width], true)?;
            to_f16_into(bias.bytes(), bias.weight_dtype(), bias_rows);
        }
        let weight = self.array(&weight_bits, &[3 * width, width])?;
        Ok(Map { weight_t: self.transposed(&weight)?, bias: self.array(&bias_bits, &[3 * width])? })
    }

    /// A `LayerNorm`'s `prefix.weight` and `prefix.bias` of `width`.
    fn norm(&mut self, prefix: &str, width: usize) -> Result<NormWeights, Error> {
        Ok(NormWeights {
            gamma: self.table(&format!("{prefix}.weight"), &[width], true)?,
            beta: self.table(&format!("{prefix}.bias"), &[width], true)?,
        })
    }
}

/// One packed batch as the forward takes it: the arrays the CPU built from
/// the ids and the extent table.
struct Batch<'a> {
    tokens: usize,
    extents: &'a [Extent],
    ids: Array,
    positions: Array,
    /// The sequence index of every row, for the block-diagonal mask.
    sequence: Array,
}

impl EncoderBertMlx {
    /// The word table's name under the prefix, the tensor whose dtype is the
    /// model's (`crate::model::Model::load` reads it for the shape).
    pub const WORD_TABLE: &str = "embeddings.word_embeddings.weight";

    /// Binds the path of `shape` to `weights` under `prefix` (the one
    /// `EncoderBert::prefix` found) and copies every parameter into float16
    /// arrays (module header). `shape` is `BertShape::of` the configuration,
    /// computed by the caller. `limits` are the budget's two limits (`# The
    /// memory and cache limits`), applied before the stream and the first
    /// array exist. `head` is the head `config.json` announces, bound on top
    /// where there is one (`# The heads`). The path's stream is one any
    /// thread may run on (`# Threads`); the caller's thread binds nothing.
    pub fn new(
        shape: BertShape,
        prefix: &str,
        head: &Head,
        weights: &Weights,
        mask_form: MaskForm,
        limits: MlxLimits,
    ) -> Result<Self, Error> {
        if shape.activation != Activation::Gelu {
            return Err(Error::unsupported(format!(
                "the MLX path composes the activation in the erf form of GELU and not {:?}",
                shape.activation
            )));
        }
        // Both limits are MLX's per process and nothing restores the previous
        // ones: the last load sets them (`# The memory and cache limits`).
        let word = |bytes: u64, what: &str| {
            usize::try_from(bytes)
                .map_err(|_| Error::argument(format!("mlx: a {what} of {bytes} bytes does not fit the machine's word")))
        };
        mlx::set_memory_limit(word(limits.memory, "memory limit")?)?;
        mlx::set_cache_limit(word(limits.cache, "cache limit")?)?;
        let stream = Stream::thread_unsafe_gpu()?;
        let mut binder = Binder { weights, dtype: shape.dtype, stream: &stream, bytes: 0 };
        let (width, intermediate) = (shape.width as usize, shape.intermediate as usize);
        let mut layers = Vec::with_capacity(shape.layers as usize);
        for index in 0..shape.layers {
            let at = |suffix: &str| format!("{prefix}encoder.layer.{index}.{suffix}");
            layers.push(Layer {
                qkv: binder.fused(
                    [&at("attention.self.query"), &at("attention.self.key"), &at("attention.self.value")],
                    width,
                )?,
                output: binder.map(&at("attention.output.dense"), width, width)?,
                attention_norm: binder.norm(&at("attention.output.LayerNorm"), width)?,
                intermediate: binder.map(&at("intermediate.dense"), intermediate, width)?,
                down: binder.map(&at("output.dense"), width, intermediate)?,
                output_norm: binder.norm(&at("output.LayerNorm"), width)?,
            });
        }
        let word = binder.table(&format!("{prefix}{}", Self::WORD_TABLE), &[shape.vocab as usize, width], false)?;
        let position = binder.table(
            &format!("{prefix}embeddings.position_embeddings.weight"),
            &[shape.positions as usize, width],
            false,
        )?;
        let types = binder.table(
            &format!("{prefix}embeddings.token_type_embeddings.weight"),
            &[shape.types as usize, width],
            false,
        )?;
        let type_row = mlx::slice(&types, &[0, 0], &[1, width], &[1, 1], &stream)?;
        type_row.eval()?;
        let embed_norm = binder.norm(&format!("{prefix}embeddings.LayerNorm"), width)?;
        let head = MlxHead::bind(&mut binder, head, width)?;
        let gelu = GeluConstants {
            inv_sqrt2: Array::scalar_f16(std::f32::consts::FRAC_1_SQRT_2)?,
            one: Array::scalar_f16(1.0)?,
            half: Array::scalar_f16(0.5)?,
        };
        let weight_bytes = binder.bytes;
        Ok(EncoderBertMlx {
            shape,
            options: PathOptions { activations: Precision::F16, weights: WeightCopy::F16, fuse_qkv: true },
            mask_form,
            limits,
            stream,
            word,
            position,
            type_row,
            embed_norm,
            layers,
            head,
            gelu,
            weight_bytes,
            lock: Mutex::new(()),
        })
    }

    /// The dimensions of the path.
    #[must_use]
    pub fn shape(&self) -> &BertShape {
        &self.shape
    }

    /// The options in the own path's terms: fp16 activations, every weight
    /// copied to fp16, the fused projection; what the path runs with and
    /// what a record describes it as.
    #[must_use]
    pub fn options(&self) -> &PathOptions {
        &self.options
    }

    /// The mask form the path runs with.
    #[must_use]
    pub fn mask_form(&self) -> MaskForm {
        self.mask_form
    }

    /// The memory and cache limits applied at load (`# The memory and cache
    /// limits`).
    #[must_use]
    pub fn limits(&self) -> MlxLimits {
        self.limits
    }

    /// The bytes of the float16 copies of every parameter: what the path
    /// holds beyond the mapped files.
    #[must_use]
    pub fn own_weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// The arrays of one packed batch: `ids` are the rows in order, `extents`
    /// the sequences over them. Checks the table against the rows and the
    /// position table, and every id against the word table.
    fn batch<'a>(&self, ids: &[u32], extents: &'a [Extent]) -> Result<Batch<'a>, Error> {
        let shape = &self.shape;
        let tokens = ids.len();
        let usable = shape.positions.saturating_sub(shape.position_offset).max(1);
        Extent::check_table(extents, tokens as u32, usable)?;
        let covered: usize = extents.iter().map(|extent| extent.length as usize).sum();
        if covered != tokens {
            return Err(Error::argument(format!(
                "the extent table covers {covered} rows and the batch holds {tokens}"
            )));
        }
        if let Some(id) = ids.iter().find(|&&id| id >= shape.vocab) {
            return Err(Error::argument(format!(
                "the token id {id} is outside the word table of {} rows",
                shape.vocab
            )));
        }
        let mut positions = vec![0i32; tokens];
        let mut sequence = vec![0i32; tokens];
        for (index, extent) in extents.iter().enumerate() {
            let (start, length) = (extent.start as usize, extent.length as usize);
            // The table check above bounds every position by the position
            // table and every index by the sequences, so none wraps.
            for (offset, row) in (start..start + length).enumerate() {
                positions[row] = (shape.position_offset + offset as u32).cast_signed();
                sequence[row] = (index as u32).cast_signed();
            }
        }
        // Every id is below the word table's rows, checked above.
        let ids: Vec<i32> = ids.iter().map(|&id| id.cast_signed()).collect();
        Ok(Batch {
            tokens,
            extents,
            ids: Array::from_i32(&ids, &[tokens])?,
            positions: Array::from_i32(&positions, &[tokens])?,
            sequence: Array::from_i32(&sequence, &[tokens])?,
        })
    }

    /// `x · Wᵀ + b` over the rows of `x`.
    fn product(&self, x: &Array, map: &Map) -> Result<Array, Error> {
        mlx::addmm(&map.bias, x, &map.weight_t, 1.0, 1.0, &self.stream)
    }

    /// `LayerNorm(x + residual)` with the layer's parameters.
    fn norm_residual(&self, x: &Array, residual: &Array, weights: &NormWeights) -> Result<Array, Error> {
        let sum = mlx::add(x, residual, &self.stream)?;
        mlx::fast_layer_norm(&sum, Some(&weights.gamma), Some(&weights.beta), self.shape.eps, &self.stream)
    }

    /// `h · (1 + erf(h / √2)) / 2`, the erf form `hidden_act` `gelu` names.
    fn gelu(&self, h: &Array) -> Result<Array, Error> {
        let s = &self.stream;
        let scaled = mlx::multiply(h, &self.gelu.inv_sqrt2, s)?;
        let erf = mlx::erf(&scaled, s)?;
        let gate = mlx::add(&erf, &self.gelu.one, s)?;
        let product = mlx::multiply(h, &gate, s)?;
        mlx::multiply(&product, &self.gelu.half, s)
    }

    /// The column slice `[from, to)` of `qkv` as `[1, heads, t, head_dim]`.
    fn heads(&self, qkv: &Array, tokens: usize, from: usize, to: usize) -> Result<Array, Error> {
        let s = &self.stream;
        let (heads, head_dim) = (self.shape.heads as usize, self.shape.head_dim as usize);
        let columns = mlx::slice(qkv, &[0, from], &[tokens, to], &[1, 1], s)?;
        let split = mlx::reshape(&columns, &[1, tokens, heads, head_dim], s)?;
        mlx::transpose_axes(&split, &[0, 2, 1, 3], s)
    }

    /// The self-attention of a layer over the packed rows, in the path's
    /// mask form; `mask` is the batch's block-diagonal mask, built once per
    /// batch by the caller for that form, `None` for one sequence or the
    /// per-sequence form. Returns `t × w`.
    fn attention(&self, qkv: &Array, batch: &Batch<'_>, mask: Option<&Array>) -> Result<Array, Error> {
        let s = &self.stream;
        let (tokens, width) = (batch.tokens, self.shape.width as usize);
        let heads = self.shape.heads as usize;
        let head_dim = self.shape.head_dim as usize;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let q = self.heads(qkv, tokens, 0, width)?;
        let k = self.heads(qkv, tokens, width, 2 * width)?;
        let v = self.heads(qkv, tokens, 2 * width, 3 * width)?;
        let attended = match (self.mask_form, mask) {
            (MaskForm::BlockDiagonal, Some(mask)) => {
                mlx::fast_scaled_dot_product_attention(&q, &k, &v, scale, Mask::Array(mask), s)?
            }
            (MaskForm::BlockDiagonal | MaskForm::PerSequence, _) if batch.extents.len() == 1 => {
                mlx::fast_scaled_dot_product_attention(&q, &k, &v, scale, Mask::None, s)?
            }
            (MaskForm::BlockDiagonal, None) => {
                return Err(Error::internal("the block-diagonal form was run without its mask"));
            }
            (MaskForm::PerSequence, _) => {
                let mut parts = Vec::with_capacity(batch.extents.len());
                for extent in batch.extents {
                    let (start, end) = (extent.start as usize, (extent.start + extent.length) as usize);
                    let rows = |array: &Array| {
                        mlx::slice(array, &[0, 0, start, 0], &[1, heads, end, head_dim], &[1, 1, 1, 1], s)
                    };
                    let (q, k, v) = (rows(&q)?, rows(&k)?, rows(&v)?);
                    parts.push(mlx::fast_scaled_dot_product_attention(&q, &k, &v, scale, Mask::None, s)?);
                }
                let refs: Vec<&Array> = parts.iter().collect();
                mlx::concatenate_axis(&refs, 2, s)?
            }
        };
        let merged = mlx::transpose_axes(&attended, &[0, 2, 1, 3], s)?;
        mlx::reshape(&merged, &[tokens, width], s)
    }

    /// The block-diagonal mask of a batch of more than one sequence, `t × t`
    /// boolean, true where two rows belong to one sequence; `None` where the
    /// form or the batch needs none.
    fn mask(&self, batch: &Batch<'_>) -> Result<Option<Array>, Error> {
        if self.mask_form != MaskForm::BlockDiagonal || batch.extents.len() == 1 {
            return Ok(None);
        }
        let s = &self.stream;
        let rows = mlx::expand_dims(&batch.sequence, 1, s)?;
        let columns = mlx::expand_dims(&batch.sequence, 0, s)?;
        Ok(Some(mlx::equal(&rows, &columns, s)?))
    }

    /// The whole forward over one batch: the hidden state after the last
    /// layer, `t × w` in float16. `level` is told the hidden state after the
    /// embedding (0) and after each layer (`n`).
    fn forward(
        &self,
        batch: &Batch<'_>,
        mut level: impl FnMut(usize, &Array) -> Result<(), Error>,
    ) -> Result<Array, Error> {
        let s = &self.stream;
        let word = mlx::take_axis(&self.word, &batch.ids, 0, s)?;
        let position = mlx::take_axis(&self.position, &batch.positions, 0, s)?;
        let sum = mlx::add(&word, &position, s)?;
        let sum = mlx::add(&sum, &self.type_row, s)?;
        let mut x =
            mlx::fast_layer_norm(&sum, Some(&self.embed_norm.gamma), Some(&self.embed_norm.beta), self.shape.eps, s)?;
        level(0, &x)?;
        let mask = self.mask(batch)?;
        for (index, layer) in self.layers.iter().enumerate() {
            let qkv = self.product(&x, &layer.qkv)?;
            let attention = self.attention(&qkv, batch, mask.as_ref())?;
            let o = self.product(&attention, &layer.output)?;
            let x1 = self.norm_residual(&o, &x, &layer.attention_norm)?;
            let h = self.product(&x1, &layer.intermediate)?;
            let h = self.gelu(&h)?;
            let down = self.product(&h, &layer.down)?;
            x = self.norm_residual(&down, &x1, &layer.output_norm)?;
            level(index + 1, &x)?;
        }
        Ok(x)
    }

    /// The pooled rows of a batch, `sequences × width` in float32 (module
    /// header): the hidden state cast to float32, pooled through the
    /// pooling matrix of the extents, cut to `width` columns and scaled to
    /// unit length where `options` ask for it.
    fn pool(&self, hidden: &Array, extents: &[Extent], options: PoolOptions, width: usize) -> Result<Array, Error> {
        let s = &self.stream;
        let tokens: usize = extents.iter().map(|extent| extent.length as usize).sum();
        let sequences = extents.len();
        let mut matrix = vec![0f32; sequences * tokens];
        for (row, extent) in extents.iter().enumerate() {
            let (start, length) = (extent.start as usize, extent.length as usize);
            match options.pooling {
                Pooling::Mean => {
                    let weight = 1.0 / length as f32;
                    matrix[row * tokens + start..row * tokens + start + length].fill(weight);
                }
                Pooling::First => matrix[row * tokens + start] = 1.0,
                Pooling::Last => matrix[row * tokens + start + length - 1] = 1.0,
            }
        }
        let matrix = Array::from_f32(&matrix, &[sequences, tokens])?;
        let hidden = mlx::astype(hidden, Dtype::Float32, s)?;
        let mut pooled = mlx::matmul(&matrix, &hidden, s)?;
        let full = self.shape.width as usize;
        if width < full {
            pooled = mlx::slice(&pooled, &[0, 0], &[sequences, width], &[1, 1], s)?;
        }
        if options.normalise {
            let squares = mlx::square(&pooled, s)?;
            let norm = mlx::sum_axis(&squares, 1, true, s)?;
            let scale = mlx::rsqrt(&norm, s)?;
            pooled = mlx::multiply(&pooled, &scale, s)?;
        }
        Ok(pooled)
    }

    /// Encodes one packed batch and returns its pooled rows, `sequences ×
    /// width` floats back to back, under `pooling` (module header): the
    /// embedding pipeline's call per batch, one evaluation per batch in the
    /// readback. `ids` are the rows in order, `extents` the sequences over
    /// them, `width` at most the hidden size.
    pub fn encode_batch(
        &self,
        ids: &[u32],
        extents: &[Extent],
        pooling: PoolOptions,
        width: usize,
    ) -> Result<Vec<f32>, Error> {
        if width == 0 || width > self.shape.width as usize {
            return Err(Error::argument(format!("a cut to {width} columns; the hidden size is {}", self.shape.width)));
        }
        let _guard = self.lock.lock().map_err(|_| Error::gpu("the MLX path's lock is poisoned"))?;
        let batch = self.batch(ids, extents)?;
        let hidden = self.forward(&batch, |_, _| Ok(()))?;
        let pooled = self.pool(&hidden, extents, pooling, width)?;
        pooled.to_f32()
    }

    /// The error of a head call on a model that carries another head or none.
    fn no_head(call: &str, head: &str) -> Error {
        Error::argument(format!("the MLX path's {call} needs a {head} head, which the model does not carry"))
    }

    /// `x · Wᵀ + b` in float32 over the float16 copies of `map`, cast for the
    /// product: the pair head's two products (module header, `# The heads`).
    fn product_f32(&self, x: &Array, map: &Map) -> Result<Array, Error> {
        let s = &self.stream;
        let weight_t = mlx::astype(&map.weight_t, Dtype::Float32, s)?;
        let bias = mlx::astype(&map.bias, Dtype::Float32, s)?;
        mlx::addmm(&bias, x, &weight_t, 1.0, 1.0, s)
    }

    /// The token head over one packed batch (module header, `# The heads`):
    /// `t × labels` scores, row by row in the batch's order, back to back in
    /// float32. `ids` and `extents` as [`EncoderBertMlx::encode_batch`] takes
    /// them; one evaluation per batch, in the readback.
    pub fn token_scores(&self, ids: &[u32], extents: &[Extent]) -> Result<Vec<f32>, Error> {
        let Some(MlxHead::Tokens { classifier }) = &self.head else {
            return Err(Self::no_head("token scores", "token-label"));
        };
        let _guard = self.lock.lock().map_err(|_| Error::gpu("the MLX path's lock is poisoned"))?;
        let batch = self.batch(ids, extents)?;
        let hidden = self.forward(&batch, |_, _| Ok(()))?;
        let scores = self.product(&hidden, classifier)?;
        mlx::astype(&scores, Dtype::Float32, &self.stream)?.to_f32()
    }

    /// The pair head over one packed batch (module header, `# The heads`):
    /// `sequences × labels` scores, one row per sequence in the extents'
    /// order, back to back in float32; one evaluation per batch.
    pub fn pair_scores(&self, ids: &[u32], extents: &[Extent]) -> Result<Vec<f32>, Error> {
        let Some(MlxHead::Sequence { dense, out_proj }) = &self.head else {
            return Err(Self::no_head("pair scores", "sequence-label"));
        };
        let _guard = self.lock.lock().map_err(|_| Error::gpu("the MLX path's lock is poisoned"))?;
        let batch = self.batch(ids, extents)?;
        let s = &self.stream;
        let hidden = self.forward(&batch, |_, _| Ok(()))?;
        // The table check of `batch` bounds every start by the rows.
        let starts: Vec<i32> = extents.iter().map(|extent| extent.start.cast_signed()).collect();
        let starts = Array::from_i32(&starts, &[extents.len()])?;
        let first = mlx::take_axis(&hidden, &starts, 0, s)?;
        let first = mlx::astype(&first, Dtype::Float32, s)?;
        let dense = mlx::tanh(&self.product_f32(&first, dense)?, s)?;
        self.product_f32(&dense, out_proj)?.to_f32()
    }

    /// The hidden state of one sequence after the embedding (entry 0) and
    /// after each layer (entry `n`), each `ids.len() × width` row-major in
    /// float32: the layer test's input, one evaluation per level.
    pub fn hidden_states(&self, ids: &[u32]) -> Result<Vec<Vec<f32>>, Error> {
        let _guard = self.lock.lock().map_err(|_| Error::gpu("the MLX path's lock is poisoned"))?;
        let extents = [Extent { start: 0, length: ids.len() as u32 }];
        let batch = self.batch(ids, &extents)?;
        let mut states = Vec::with_capacity(self.layers.len() + 1);
        self.forward(&batch, |_, x| {
            let wide = mlx::astype(x, Dtype::Float32, &self.stream)?;
            states.push(wide.to_f32()?);
            Ok(())
        })?;
        Ok(states)
    }
}

/// The error of a call with stage timers on this path (module header,
/// `# Levels, and no stage timers`).
#[must_use]
pub fn timers_not_implemented() -> Error {
    Error::new(
        Code::Argument,
        "stage timers are not implemented for the MLX path: MLX's scheduler owns the command buffers, so no dispatch can be timed on its own; run the call without timers",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mask_form_parses_its_two_names() {
        assert_eq!(MaskForm::parse("block-diagonal").unwrap(), MaskForm::BlockDiagonal);
        assert_eq!(MaskForm::parse("per-sequence").unwrap(), MaskForm::PerSequence);
        let error = MaskForm::parse("padded").unwrap_err();
        assert_eq!(error.code(), Code::Argument);
        assert!(error.to_string().contains("ASIRL_MLX_MASK_FORM"), "{error}");
        assert_eq!(MaskForm::DEFAULT.name(), MaskForm::parse(MaskForm::DEFAULT.name()).unwrap().name());
    }

    /// The single-threaded conversion into a buffer of its own.
    fn halves(bytes: &[u8], from: WeightDtype) -> Vec<u16> {
        let mut out = vec![0u16; bytes.len() / from.size()];
        convert_into(bytes, from, &mut out);
        out
    }

    #[test]
    fn every_weight_dtype_converts_to_halves_and_the_split_keeps_the_order() {
        let floats: Vec<u8> = [1.0f32, -2.5, 0.1].iter().flat_map(|v| v.to_ne_bytes()).collect();
        let converted = halves(&floats, WeightDtype::F32);
        assert_eq!(converted[0], f32_to_f16(1.0));
        assert_eq!(converted[1], f32_to_f16(-2.5));
        assert_eq!(converted[2], f32_to_f16(0.1));
        let bf16: Vec<u8> = crate::gpu::reference::f32_to_bf16(3.0).to_ne_bytes().to_vec();
        assert_eq!(halves(&bf16, WeightDtype::Bf16), [f32_to_f16(3.0)]);
        let f16: Vec<u8> = f32_to_f16(1.5).to_ne_bytes().to_vec();
        assert_eq!(halves(&f16, WeightDtype::F16), [f32_to_f16(1.5)]);
        // The threaded conversion equals the plain one over a large table,
        // whose element count the threads do not divide evenly.
        let large: Vec<u8> =
            (0..(3 << 20) + 7).map(|i| (i % 251) as f32 * 0.25).flat_map(|v: f32| v.to_ne_bytes()).collect();
        assert_eq!(to_f16_bits(&large, WeightDtype::F32), halves(&large, WeightDtype::F32));
        // A slice of a larger buffer is written and nothing beside it.
        let mut fused = vec![7u16; 5];
        to_f16_into(&floats, WeightDtype::F32, &mut fused[1..4]);
        assert_eq!(fused, [7, converted[0], converted[1], converted[2], 7]);
    }
}

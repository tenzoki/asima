//! What the two MLX decoders share (layer plan step 21): the cached
//! quantised file read into MLX arrays, the key-value cache, the path the
//! model holds, and its two calls.
//!
//! # The weights
//!
//! A generative model the routing sends to the MLX path runs a quantised
//! configuration, and its tensors come from the file the cache holds
//! (`crate::model::mlx_cached_file`, built by `crate::mlx::cache_build` on a
//! miss). [`TensorFile`] maps that file and copies its tensors into MLX
//! arrays one at a time, as they lie: the packed codes as uint32, the scales
//! as uint8 or bfloat16, the global scales and `A_log` as float32, every
//! other tensor as bfloat16. The mapping is released once the path is
//! bound; what stays is the arrays, [`DecoderMlx::own_weight_bytes`] of
//! them. The vision towers were dropped by the build and are never read.
//!
//! # The two calls
//!
//! - [`DecoderMlx::prompt`] runs `ids` from position 0, in chunks of
//!   [`PREFILL_CHUNK`] rows so that the activations are bounded by the
//!   chunk and not by the prompt, and returns the most likely next token at
//!   every position: the scoring of a continuation under teacher forcing.
//!   The head is scored in float32 over [`HEAD_ROWS`] rows at a time, and
//!   the most likely token is the lowest id on an exact tie, as the
//!   reference decoder takes it.
//! - [`DecoderMlx::step`] appends one token after what `prompt` and earlier
//!   steps ran and returns its float32 scores over the vocabulary, for the
//!   caller's sampling loop.
//!
//! The state between calls (the key-value cache of every full-attention
//! layer, by concatenation, and the convolution and recurrent state of
//! every linear-attention layer) lives in the path behind one lock, so the
//! calls on one model run one at a time. A call that would run past
//! [`DecoderMlx::context`] positions, the length the load's budget estimate
//! is sized for, is refused as [`Code::Argument`] before anything runs.
//!
//! # Streams and limits
//!
//! As `encoder_bert_mlx`: the budget's two limits are applied before the
//! first array exists, the path takes one stream any thread may evaluate
//! on, and the lock serialises every evaluation on it.

use std::path::Path;
use std::sync::Mutex;

use crate::mlx::decoder_mistral::DecoderMistral;
use crate::mlx::decoder_qwen35::DecoderQwen35;
use crate::mlx::{self, Array, Dtype, Stream};
use crate::model::encoder_bert::{BertShape, PathOptions};
use crate::weights::budget::MlxLimits;
use crate::weights::mmap::MappedFile;
use crate::weights::safetensors::{self, Header};
use crate::{Code, Error};

/// The rows of one prompt chunk: the activations of the prompt pass are
/// those of this many rows, whatever the prompt's length. The reference
/// decoder's own prefill chunk (`bench/reference/<model>/generation-record.json`).
pub const PREFILL_CHUNK: usize = 2048;

/// The rows the head is scored over at a time: a float32 block of
/// `HEAD_ROWS × vocab` scores.
pub const HEAD_ROWS: usize = 256;

/// The positions a generative load over the MLX path is sized for, prompt
/// and generated tokens together, unless the model was trained for fewer:
/// the budget's key-value cache and recurrent state are estimated at this
/// length (`crate::weights::budget`, `Need::estimate_mlx_generate`), and a
/// call past it is refused. It holds the longest prompt of the model set's
/// generation references (about 11 500 tokens) and their 256 steps.
pub const GENERATE_CONTEXT: usize = 16384;

/// The cached quantised file, mapped, with its validated header.
pub struct TensorFile {
    mapped: MappedFile,
    header: Header,
}

impl TensorFile {
    /// Maps the file at `path` and reads its header.
    pub fn open(path: &Path) -> Result<TensorFile, Error> {
        let mapped = MappedFile::open(path)?;
        let header = Header::parse(mapped.bytes()).map_err(|error| error.in_file(path))?;
        Ok(TensorFile { mapped, header })
    }

    /// The bytes of every tensor the file holds: what the copies take.
    #[must_use]
    pub fn tensor_bytes(&self) -> u64 {
        self.header.data_len() as u64
    }

    /// The bytes of the largest tensor, the one copy in flight at a time.
    #[must_use]
    pub fn largest_tensor_bytes(&self) -> u64 {
        self.header.tensors().iter().map(|tensor| tensor.byte_len() as u64).max().unwrap_or(0)
    }

    /// Whether the file holds a tensor of that name.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.header.tensor(name).is_some()
    }

    /// The shape of tensor `name`.
    pub fn shape(&self, name: &str) -> Result<Vec<usize>, Error> {
        Ok(self.info(name)?.shape.clone())
    }

    fn info(&self, name: &str) -> Result<&safetensors::TensorInfo, Error> {
        self.header.tensor(name).ok_or_else(|| {
            Error::format(format!("the cached MLX file holds no tensor {name}")).in_file(self.mapped.path())
        })
    }

    /// Tensor `name` copied into an MLX array of its own type, its shape
    /// held to `shape` where given.
    pub fn array(&self, name: &str, shape: Option<&[usize]>) -> Result<Array, Error> {
        let info = self.info(name)?;
        if let Some(shape) = shape
            && info.shape != shape
        {
            return Err(Error::format(format!(
                "the cached MLX file holds {name} as {:?}, and the model's configuration wants {shape:?}",
                info.shape
            ))
            .in_file(self.mapped.path()));
        }
        let dtype = match info.dtype {
            safetensors::Dtype::U8 => Dtype::Uint8,
            safetensors::Dtype::U32 => Dtype::Uint32,
            safetensors::Dtype::I32 => Dtype::Int32,
            safetensors::Dtype::F16 => Dtype::Float16,
            safetensors::Dtype::BF16 => Dtype::Bfloat16,
            safetensors::Dtype::F32 => Dtype::Float32,
            other => {
                return Err(Error::format(format!(
                    "the cached MLX file holds {name} as {}, a type the decoder does not read",
                    other.name()
                ))
                .in_file(self.mapped.path()));
            }
        };
        let begin = self.header.data_start() + info.begin;
        let end = self.header.data_start() + info.end;
        let bytes = self.mapped.bytes().get(begin..end).ok_or_else(|| {
            Error::format(format!("{name} lies past the end of the cached MLX file")).in_file(self.mapped.path())
        })?;
        let array = Array::from_bytes(bytes, &info.shape, dtype)?;
        // Each copy is made before the next is read, so that one tensor at a
        // time is in flight beside the arrays already bound.
        array.eval()?;
        Ok(array)
    }

    /// A bfloat16 vector of `width` entries (a norm's weight, a bias).
    pub fn vector(&self, name: &str, width: usize) -> Result<Array, Error> {
        self.array(name, Some(&[width]))
    }
}

/// The key-value cache of one full-attention layer, grown by
/// concatenation along the token axis of `[batch, heads, tokens, head
/// width]`.
#[derive(Default)]
pub struct KvCache {
    keys: Option<Array>,
    values: Option<Array>,
}

impl KvCache {
    /// Appends `keys` and `values` and returns the whole cache.
    pub fn append(&mut self, keys: Array, values: Array, s: &Stream) -> Result<(&Array, &Array), Error> {
        let joined = |held: Option<&Array>, new: Array| -> Result<Array, Error> {
            match held {
                Some(held) => mlx::concatenate_axis(&[held, &new], 2, s),
                None => Ok(new),
            }
        };
        let keys = joined(self.keys.as_ref(), keys)?;
        let values = joined(self.values.as_ref(), values)?;
        self.keys = Some(keys);
        self.values = Some(values);
        match (&self.keys, &self.values) {
            (Some(keys), Some(values)) => Ok((keys, values)),
            _ => Err(Error::internal("the key-value cache was just filled")),
        }
    }

    /// The arrays the cache holds, for evaluation.
    pub fn arrays(&self) -> impl Iterator<Item = &Array> {
        self.keys.iter().chain(self.values.iter())
    }
}

/// The most likely token at each row of `hidden` (`[rows, width]`, the
/// final norm's output) under `head`, scored in float32 [`HEAD_ROWS`] rows
/// at a time; the indices are scheduled, not evaluated.
pub fn most_likely(
    hidden: &Array,
    head: &dyn Fn(&Array) -> Result<Array, Error>,
    s: &Stream,
) -> Result<Vec<Array>, Error> {
    let shape = hidden.shape();
    let (rows, width) = (shape[0], shape[1]);
    let mut picks = Vec::with_capacity(rows.div_ceil(HEAD_ROWS));
    for start in (0..rows).step_by(HEAD_ROWS) {
        let stop = (start + HEAD_ROWS).min(rows);
        let block = mlx::slice(hidden, &[start, 0], &[stop, width], &[1, 1], s)?;
        let scores = head(&mlx::astype(&block, Dtype::Float32, s)?)?;
        picks.push(mlx::argmax_axis(&scores, 1, false, s)?);
    }
    Ok(picks)
}

/// The ids of evaluated argmax arrays, in order.
pub fn read_ids(picks: &[Array], s: &Stream) -> Result<Vec<u32>, Error> {
    let mut ids = Vec::new();
    for pick in picks {
        // The vocabularies hold fewer than 2^24 entries, so the float32 copy
        // of an index is the index.
        let values = mlx::astype(pick, Dtype::Float32, s)?.to_f32()?;
        #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
        ids.extend(values.into_iter().map(|value| value as u32));
    }
    Ok(ids)
}

/// The ids of a call as the int32 array `[1, n]` the embedding gathers by,
/// each held to the vocabulary.
pub fn id_array(ids: &[u32], vocab: usize) -> Result<Array, Error> {
    let mut values = Vec::with_capacity(ids.len());
    for &id in ids {
        if id as usize >= vocab {
            return Err(Error::argument(format!("the token id {id} lies outside the vocabulary of {vocab}")));
        }
        values.push(id.cast_signed());
    }
    Array::from_i32(&values, &[1, ids.len()])
}

/// The family's stack, the code of `decoder_qwen35` or `decoder_mistral`.
enum Family {
    Qwen35(DecoderQwen35),
    Mistral(DecoderMistral),
}

impl Family {
    fn vocab(&self) -> usize {
        match self {
            Family::Qwen35(model) => model.vocab(),
            Family::Mistral(model) => model.vocab(),
        }
    }

    fn reset(&mut self) {
        match self {
            Family::Qwen35(model) => model.reset(),
            Family::Mistral(model) => model.reset(),
        }
    }

    /// The final norm's output for `ids` at positions `offset` on, `[1, n,
    /// width]`, with the state advanced; the caller evaluates it.
    fn hidden(&mut self, ids: &Array, offset: usize, s: &Stream) -> Result<Array, Error> {
        match self {
            Family::Qwen35(model) => model.hidden(ids, offset, s),
            Family::Mistral(model) => model.hidden(ids, offset, s),
        }
    }

    fn state(&self) -> Vec<&Array> {
        match self {
            Family::Qwen35(model) => model.state(),
            Family::Mistral(model) => model.state(),
        }
    }

    fn head(&self, x: &Array, s: &Stream) -> Result<Array, Error> {
        match self {
            Family::Qwen35(model) => model.head(x, s),
            Family::Mistral(model) => model.head(x, s),
        }
    }
}

/// What the lock guards: the stream, the stack with its state, and how many
/// positions the state holds.
struct Inner {
    stream: Stream,
    family: Family,
    length: usize,
}

/// A generative model over MLX (module header).
pub struct DecoderMlx {
    inner: Mutex<Inner>,
    shape: BertShape,
    options: PathOptions,
    limits: MlxLimits,
    weight_bytes: usize,
    context: usize,
    name: &'static str,
}

// SAFETY: the stream and the arrays are touched only under `inner`'s lock,
// and the stream is one any thread may evaluate on (module header).
unsafe impl Send for DecoderMlx {}
unsafe impl Sync for DecoderMlx {}

impl std::fmt::Debug for DecoderMlx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecoderMlx")
            .field("family", &self.name)
            .field("shape", &self.shape)
            .field("context", &self.context)
            .field("weight_bytes", &self.weight_bytes)
            .finish_non_exhaustive()
    }
}

/// What a family's loader hands back to [`DecoderMlx::bind`].
pub enum Bound {
    /// The 9B's hybrid stack.
    Qwen35(DecoderQwen35),
    /// The 14B's stack.
    Mistral(DecoderMistral),
}

impl DecoderMlx {
    /// Applies the budget's `limits`, then makes the stream and the arrays
    /// through `bind`, which reads them from `file` (module header, `# The
    /// weights`). `shape` is the model's dimensions in the form the model
    /// reports them, `context` the positions the load was estimated at.
    pub fn new(
        file: &TensorFile,
        shape: BertShape,
        context: usize,
        limits: MlxLimits,
        bind: impl FnOnce(&TensorFile, &Stream) -> Result<Bound, Error>,
    ) -> Result<DecoderMlx, Error> {
        let word = |bytes: u64, what: &str| {
            usize::try_from(bytes)
                .map_err(|_| Error::argument(format!("mlx: a {what} of {bytes} bytes does not fit the machine's word")))
        };
        mlx::set_memory_limit(word(limits.memory, "memory limit")?)?;
        mlx::set_cache_limit(word(limits.cache, "cache limit")?)?;
        let stream = Stream::thread_unsafe_gpu()?;
        let (family, name) = match bind(file, &stream)? {
            Bound::Qwen35(model) => (Family::Qwen35(model), "qwen3_5"),
            Bound::Mistral(model) => (Family::Mistral(model), "mistral3"),
        };
        Ok(DecoderMlx {
            inner: Mutex::new(Inner { stream, family, length: 0 }),
            shape,
            options: PathOptions::STEP_30,
            limits,
            weight_bytes: usize::try_from(file.tensor_bytes()).unwrap_or(usize::MAX),
            context,
            name,
        })
    }

    /// The model's dimensions.
    #[must_use]
    pub fn shape(&self) -> &BertShape {
        &self.shape
    }

    /// The own path's options; the decoder has none of its own.
    #[must_use]
    pub fn options(&self) -> &PathOptions {
        &self.options
    }

    /// The limits the load applied.
    #[must_use]
    pub fn limits(&self) -> MlxLimits {
        self.limits
    }

    /// The bytes of the arrays copied from the cached file.
    #[must_use]
    pub fn own_weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// The positions a call may reach, prompt and steps together.
    #[must_use]
    pub fn context(&self) -> usize {
        self.context
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, Inner>, Error> {
        self.inner.lock().map_err(|_| Error::internal("a call on the MLX decoder panicked while it held the lock"))
    }

    fn admit(&self, from: usize, tokens: usize) -> Result<(), Error> {
        if from + tokens > self.context {
            return Err(Error::new(
                Code::Argument,
                format!(
                    "the call reaches position {}, past the {} positions the load of this {} model is sized for",
                    from + tokens,
                    self.context,
                    self.name
                ),
            ));
        }
        Ok(())
    }

    /// The most likely next token at every position of `ids`, run from
    /// position 0 (module header, `# The two calls`). The state then holds
    /// `ids`, and [`DecoderMlx::step`] continues after them.
    pub fn prompt(&self, ids: &[u32]) -> Result<Vec<u32>, Error> {
        if ids.is_empty() {
            return Err(Error::argument("a prompt of no tokens"));
        }
        self.admit(0, ids.len())?;
        let mut guard = self.lock()?;
        let inner = &mut *guard;
        inner.family.reset();
        inner.length = 0;
        let vocab = inner.family.vocab();
        let mut picked = Vec::with_capacity(ids.len());
        for chunk in ids.chunks(PREFILL_CHUNK) {
            let s = &inner.stream;
            let hidden = inner.family.hidden(&id_array(chunk, vocab)?, inner.length, s)?;
            let width = hidden.shape()[2];
            let rows = mlx::reshape(&hidden, &[chunk.len(), width], s)?;
            let family = &inner.family;
            let picks = most_likely(&rows, &|x| family.head(x, s), s)?;
            let mut evaluated: Vec<&Array> = picks.iter().collect();
            evaluated.extend(family.state());
            mlx::eval(&evaluated)?;
            picked.extend(read_ids(&picks, s)?);
            inner.length += chunk.len();
        }
        Ok(picked)
    }

    /// The float32 scores of the token after `id`, appended at the end of
    /// what the state holds (module header, `# The two calls`).
    pub fn step(&self, id: u32) -> Result<Vec<f32>, Error> {
        let mut guard = self.lock()?;
        let inner = &mut *guard;
        self.admit(inner.length, 1)?;
        let s = &inner.stream;
        let vocab = inner.family.vocab();
        let hidden = inner.family.hidden(&id_array(&[id], vocab)?, inner.length, s)?;
        let width = hidden.shape()[2];
        let row = mlx::astype(&mlx::reshape(&hidden, &[1, width], s)?, Dtype::Float32, s)?;
        let scores = inner.family.head(&row, s)?;
        let mut evaluated = vec![&scores];
        evaluated.extend(inner.family.state());
        mlx::eval(&evaluated)?;
        let scores = scores.to_f32()?;
        inner.length += 1;
        Ok(scores)
    }

    /// Empties the state: the next call starts at position 0.
    pub fn reset(&self) -> Result<(), Error> {
        let mut inner = self.lock()?;
        inner.family.reset();
        inner.length = 0;
        Ok(())
    }
}

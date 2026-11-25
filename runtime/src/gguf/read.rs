//! The GGUF header reader: the metadata and the tensor infos of a file,
//! validated before a byte of the data section is read.
//!
//! [`GgufFile::read`] reads only the header from disk, growing its read
//! until the header is whole, so a 17 GB file costs its header; the
//! tensors' bytes are then read through a mapping by whoever needs them
//! ([`GgufFile::tensor_bytes`]). The cache module reads a cached file's
//! `asirl.` keys with it before it accepts the file, the converter's test
//! compares two files with it, and the runtime reads a GGUF file a caller
//! brings with it before libllama is called ([`ModelHeader`]; companion
//! plan `261116-1028-…`, step 27).
//!
//! # A caller's file
//!
//! [`ModelHeader::of`] reads what a GGUF file a caller brings says about its
//! model from the architecture's own keys, `<arch>` being
//! `general.architecture`: the layers (`<arch>.block_count`), the width
//! (`<arch>.embedding_length`), the feed-forward width
//! (`<arch>.feed_forward_length`), the query and key-value heads
//! (`<arch>.attention.head_count`, `<arch>.attention.head_count_kv`, the
//! query heads where absent), the head width
//! (`<arch>.attention.key_length`, the width over the heads where absent),
//! the context length (`<arch>.context_length`) and, where present,
//! `<arch>.pooling_type`. A count stored per layer as an array is taken at
//! its largest. The vocabulary's size is the rows of `token_embd.weight`,
//! or `<arch>.vocab_size` where the file has no such tensor: a shape, never
//! the vocabulary itself. A pooling type of mean, cls or last makes the
//! file an embedder; none, unspecified or absent a generative model; rank
//! (a reranker's) is refused as unsupported. No `tokenizer.` key is read:
//! the file's vocabulary and its chat template stay unread (spec C4, C5.7).
//!
//! What is checked, each refused with
//! [`Code::Format`](crate::error::Code::Format): the magic and the version
//! 3; every string is UTF-8 and lies inside the file; every value type and
//! array element type is one the format defines; an array of arrays is
//! refused, as `gguf.h` refuses it; the alignment is a power of two; every
//! tensor offset is a multiple of it; and, for a tensor of a type this
//! module knows, its bytes lie inside the file. A tensor of a type the
//! module does not know keeps its number and has no length here.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use super::{ALIGNMENT_KEY, DEFAULT_ALIGNMENT, GgmlType, MAGIC, VERSION, Value, ValueType};
use crate::config::{Activation, DecoderConfig};
use crate::error::Error;
use crate::gpu::routines::pool::Pooling;

/// The largest header the reader grows its read to: the 9B's vocabulary of
/// 248 thousand tokens and its merges take some tens of MB.
pub const MAX_HEADER_BYTES: usize = 512 << 20;

/// One tensor info.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    /// The name.
    pub name: String,
    /// The dimensions in ggml's order, innermost first.
    pub dims: Vec<u64>,
    /// The ggml type's number.
    pub ty: u32,
    /// The offset inside the data section.
    pub offset: u64,
}

impl TensorInfo {
    /// The type, where this module knows it.
    #[must_use]
    pub fn ggml_type(&self) -> Option<GgmlType> {
        GgmlType::from_id(self.ty)
    }

    /// The byte length, for a type this module knows.
    #[must_use]
    pub fn byte_len(&self) -> Option<u64> {
        self.ggml_type().and_then(|ty| ty.byte_len(&self.dims).ok())
    }
}

/// A file's header, read.
#[derive(Debug, Clone, PartialEq)]
pub struct GgufFile {
    metadata: Vec<(String, Value)>,
    tensors: Vec<TensorInfo>,
    alignment: u64,
    /// Where the data section starts.
    data_start: u64,
}

impl GgufFile {
    /// Reads the header of the file at `path`; the error names the file.
    pub fn read(path: &Path) -> Result<GgufFile, Error> {
        GgufFile::read_header(path).map_err(|error| error.in_file(path))
    }

    fn read_header(path: &Path) -> Result<GgufFile, Error> {
        let mut file = File::open(path).map_err(|error| Error::io(error.to_string()))?;
        let file_len = file.metadata().map_err(|error| Error::io(error.to_string()))?.len();
        let mut bytes = Vec::new();
        let mut want = 1usize << 20;
        loop {
            let target = want.min(usize::try_from(file_len).unwrap_or(usize::MAX));
            if bytes.len() < target {
                let mut more = vec![0u8; target - bytes.len()];
                file.read_exact(&mut more).map_err(|error| Error::io(error.to_string()))?;
                bytes.extend_from_slice(&more);
            }
            match GgufFile::parse_prefix(&bytes, file_len) {
                Ok(parsed) => return Ok(parsed),
                Err(Short) if (bytes.len() as u64) < file_len && want < MAX_HEADER_BYTES => want *= 4,
                Err(Short) => {
                    return Err(Error::format(format!(
                        "the header does not end inside the file's first {} bytes",
                        bytes.len()
                    )));
                }
                Err(Invalid(error)) => return Err(error),
            }
        }
    }

    /// Reads the header of a whole file held in memory.
    pub fn parse(file: &[u8]) -> Result<GgufFile, Error> {
        match GgufFile::parse_prefix(file, file.len() as u64) {
            Ok(parsed) => Ok(parsed),
            Err(Short) => Err(Error::format("the file ends inside its header")),
            Err(Invalid(error)) => Err(error),
        }
    }

    /// Parses a header from the first bytes of a file of `file_len` bytes.
    fn parse_prefix(bytes: &[u8], file_len: u64) -> Result<GgufFile, Failure> {
        let mut cursor = Cursor { bytes, at: 0 };
        let magic = cursor.u32()?;
        if magic != MAGIC {
            return Err(invalid(format!("the magic is {magic:#010x}, not GGUF")));
        }
        let version = cursor.u32()?;
        if version != VERSION {
            return Err(invalid(format!("the version is {version}; the reader reads {VERSION}")));
        }
        let tensor_count = cursor.u64()?;
        let metadata_count = cursor.u64()?;
        let mut metadata = Vec::new();
        for _ in 0..metadata_count {
            let key = cursor.string()?;
            let ty = cursor.value_type()?;
            let value = cursor.value(ty)?;
            metadata.push((key, value));
        }
        let alignment = match metadata.iter().find(|(key, _)| key == ALIGNMENT_KEY) {
            Some((_, Value::U32(value))) => u64::from(*value),
            Some(_) => return Err(invalid(format!("{ALIGNMENT_KEY} is not a u32"))),
            None => DEFAULT_ALIGNMENT,
        };
        if !alignment.is_power_of_two() {
            return Err(invalid(format!("the alignment {alignment} is not a power of two")));
        }
        let mut tensors = Vec::new();
        for _ in 0..tensor_count {
            let name = cursor.string()?;
            let n_dims = cursor.u32()?;
            if n_dims > 4 {
                return Err(invalid(format!("tensor \"{name}\" has {n_dims} dimensions; ggml has at most 4")));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(cursor.u64()?);
            }
            let ty = cursor.u32()?;
            let offset = cursor.u64()?;
            if offset % alignment != 0 {
                return Err(invalid(format!("tensor \"{name}\" starts at {offset}, not a multiple of {alignment}")));
            }
            tensors.push(TensorInfo { name, dims, ty, offset });
        }
        let data_start = super::pad(cursor.at as u64, alignment);
        for tensor in &tensors {
            if let Some(length) = tensor.byte_len() {
                let end = data_start.checked_add(tensor.offset).and_then(|start| start.checked_add(length));
                if end.is_none_or(|end| end > file_len) {
                    return Err(invalid(format!(
                        "tensor \"{}\" of {length} bytes at {} ends beyond the file's {file_len} bytes",
                        tensor.name, tensor.offset
                    )));
                }
            }
        }
        Ok(GgufFile { metadata, tensors, alignment, data_start })
    }

    /// The metadata in file order.
    #[must_use]
    pub fn metadata(&self) -> &[(String, Value)] {
        &self.metadata
    }

    /// The value of a key.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.iter().find(|(known, _)| known == key).map(|(_, value)| value)
    }

    /// The tensor infos in file order.
    #[must_use]
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    /// The data alignment.
    #[must_use]
    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    /// Where the data section starts in the file.
    #[must_use]
    pub fn data_start(&self) -> u64 {
        self.data_start
    }

    /// The bytes of tensor `index` inside `file`, the whole file's bytes (a
    /// mapping); a tensor of a type this module does not know is an error.
    pub fn tensor_bytes<'a>(&self, file: &'a [u8], index: usize) -> Result<&'a [u8], Error> {
        let tensor = &self.tensors[index];
        let length = tensor.byte_len().ok_or_else(|| {
            Error::unsupported(format!(
                "tensor \"{}\" has the ggml type {}, which the reader does not size",
                tensor.name, tensor.ty
            ))
        })?;
        let start = usize::try_from(self.data_start + tensor.offset)
            .map_err(|_| Error::format("the tensor lies beyond the address space"))?;
        let end = start + usize::try_from(length).map_err(|_| Error::format("the tensor exceeds the address space"))?;
        file.get(start..end).ok_or_else(|| {
            Error::format(format!("tensor \"{}\" ends beyond the {} bytes given", tensor.name, file.len()))
        })
    }
}

/// The name of the token table, whose rows are the vocabulary's size.
const TOKEN_TABLE: &str = "token_embd.weight";

/// `enum llama_pooling_type` of `llama.h`, as `<arch>.pooling_type` stores it.
const POOLING_NONE: i64 = 0;
const POOLING_MEAN: i64 = 1;
const POOLING_CLS: i64 = 2;
const POOLING_LAST: i64 = 3;
const POOLING_RANK: i64 = 4;

/// The model of a GGUF file a caller brings, as its own header states it
/// (module header, `# A caller's file`).
#[derive(Debug, Clone, PartialEq)]
pub struct ModelHeader {
    /// `general.architecture`.
    pub architecture: String,
    /// The dimensions. `hidden_act` is not stated by a header: it is
    /// [`Activation::Silu`] and decides nothing, since the library's graph
    /// applies the architecture's own; `rms_norm_eps` is the header's, or 0
    /// where it states none.
    pub decoder: DecoderConfig,
    /// The pooling of an embedder; `None` for a generative model.
    pub pooling: Option<Pooling>,
}

impl ModelHeader {
    /// Reads the model of `file` from its architecture's keys (module
    /// header, `# A caller's file`). A key that is missing or not a count
    /// is a [`Code::Format`](crate::error::Code::Format) error naming it;
    /// the pooling type rank is [`Code::Unsupported`](crate::error::Code::Unsupported).
    pub fn of(file: &GgufFile) -> Result<ModelHeader, Error> {
        let architecture = file
            .get("general.architecture")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::format("the header has no string general.architecture"))?
            .to_owned();
        let key = |name: &str| format!("{architecture}.{name}");
        let optional = |name: &str| -> Result<Option<usize>, Error> {
            let full = key(name);
            match file.get(&full) {
                None => Ok(None),
                Some(value) => {
                    count(value).map(Some).ok_or_else(|| Error::format(format!("{full} is not a count: {value:?}")))
                }
            }
        };
        let required =
            |name: &str| optional(name)?.ok_or_else(|| Error::format(format!("the header has no {}", key(name))));
        let hidden_size = required("embedding_length")?;
        let num_attention_heads = required("attention.head_count")?;
        if hidden_size == 0 || num_attention_heads == 0 {
            return Err(Error::format(format!(
                "{} is {hidden_size} and {} {num_attention_heads}; the model needs both above 0",
                key("embedding_length"),
                key("attention.head_count")
            )));
        }
        let num_key_value_heads = optional("attention.head_count_kv")?.unwrap_or(num_attention_heads);
        let head_dim = optional("attention.key_length")?.unwrap_or(hidden_size / num_attention_heads);
        let vocab_size = match file.tensors().iter().find(|tensor| tensor.name == TOKEN_TABLE) {
            Some(table) => match table.dims.as_slice() {
                [_, rows] => usize::try_from(*rows)
                    .map_err(|_| Error::format(format!("{TOKEN_TABLE} has {rows} rows, beyond the address space")))?,
                dims => return Err(Error::format(format!("{TOKEN_TABLE} has the dimensions {dims:?}, not two"))),
            },
            None => optional("vocab_size")?.ok_or_else(|| {
                Error::format(format!("the header has no tensor {TOKEN_TABLE} and no {}", key("vocab_size")))
            })?,
        };
        let rms_norm_eps = match file.get(&key("attention.layer_norm_rms_epsilon")) {
            Some(Value::F32(eps)) => f64::from(*eps),
            Some(Value::F64(eps)) => *eps,
            _ => 0.0,
        };
        let decoder = DecoderConfig {
            hidden_size,
            num_hidden_layers: required("block_count")?,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            intermediate_size: required("feed_forward_length")?,
            vocab_size,
            max_position_embeddings: required("context_length")?,
            rms_norm_eps,
            hidden_act: Activation::Silu,
        };
        let pooling_key = key("pooling_type");
        let pooling = match file.get(&pooling_key) {
            None => None,
            Some(value) => match integer(value) {
                Some(kind) if kind < 0 || kind == POOLING_NONE => None,
                Some(POOLING_MEAN) => Some(Pooling::Mean),
                Some(POOLING_CLS) => Some(Pooling::First),
                Some(POOLING_LAST) => Some(Pooling::Last),
                Some(POOLING_RANK) => {
                    return Err(Error::unsupported(format!(
                        "{pooling_key} is {POOLING_RANK} (rank), a reranker's; asirl serves an embedder of mean, cls or last-token pooling and a generative model"
                    )));
                }
                _ => {
                    return Err(Error::format(format!(
                        "{pooling_key} is {value:?}, no pooling type llama.cpp defines"
                    )));
                }
            },
        };
        Ok(ModelHeader { architecture, decoder, pooling })
    }

    /// Whether the file is a generative model: no pooling.
    #[must_use]
    pub fn is_generative(&self) -> bool {
        self.pooling.is_none()
    }
}

/// An integer value of any width and sign, widened.
fn integer(value: &Value) -> Option<i64> {
    match *value {
        Value::I8(value) => Some(i64::from(value)),
        Value::I16(value) => Some(i64::from(value)),
        Value::I32(value) => Some(i64::from(value)),
        Value::I64(value) => Some(value),
        _ => value.as_u64().and_then(|value| i64::try_from(value).ok()),
    }
}

/// A count: a non-negative integer, or the largest of an array of them (a
/// count the header stores per layer).
fn count(value: &Value) -> Option<usize> {
    match value {
        Value::Array(_, items) => {
            let counts: Option<Vec<usize>> = items.iter().map(count).collect();
            counts?.into_iter().max()
        }
        other => integer(other).and_then(|value| usize::try_from(value).ok()),
    }
}

/// Why a parse of a prefix stopped.
enum Failure {
    /// The prefix ended inside the header: read more.
    Short,
    /// The header is malformed.
    Invalid(Error),
}

use Failure::{Invalid, Short};

fn invalid(reason: String) -> Failure {
    Invalid(Error::format(reason))
}

struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Cursor<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], Failure> {
        let end = self.at.checked_add(n).ok_or(Short)?;
        let slice = self.bytes.get(self.at..end).ok_or(Short)?;
        self.at = end;
        Ok(slice)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], Failure> {
        let mut out = [0u8; N];
        out.copy_from_slice(self.take(N)?);
        Ok(out)
    }

    fn u32(&mut self) -> Result<u32, Failure> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64, Failure> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn string(&mut self) -> Result<String, Failure> {
        let length = self.u64()?;
        let length = usize::try_from(length).map_err(|_| invalid(format!("a string of {length} bytes")))?;
        if length > MAX_HEADER_BYTES {
            return Err(invalid(format!("a string of {length} bytes is longer than any header")));
        }
        let bytes = self.take(length)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| invalid("a string is not UTF-8".to_owned()))
    }

    fn value_type(&mut self) -> Result<ValueType, Failure> {
        let id = self.u32()?;
        ValueType::from_id(id).ok_or_else(|| invalid(format!("the value type {id} is not one the format defines")))
    }

    fn value(&mut self, ty: ValueType) -> Result<Value, Failure> {
        Ok(match ty {
            ValueType::U8 => Value::U8(self.array::<1>()?[0]),
            ValueType::I8 => Value::I8(i8::from_le_bytes(self.array()?)),
            ValueType::U16 => Value::U16(u16::from_le_bytes(self.array()?)),
            ValueType::I16 => Value::I16(i16::from_le_bytes(self.array()?)),
            ValueType::U32 => Value::U32(self.u32()?),
            ValueType::I32 => Value::I32(i32::from_le_bytes(self.array()?)),
            ValueType::F32 => Value::F32(f32::from_le_bytes(self.array()?)),
            ValueType::Bool => match self.array::<1>()?[0] {
                0 => Value::Bool(false),
                1 => Value::Bool(true),
                other => return Err(invalid(format!("a bool holds {other}"))),
            },
            ValueType::String => Value::String(self.string()?),
            ValueType::U64 => Value::U64(self.u64()?),
            ValueType::I64 => Value::I64(i64::from_le_bytes(self.array()?)),
            ValueType::F64 => Value::F64(f64::from_le_bytes(self.array()?)),
            ValueType::Array => {
                let element = self.value_type()?;
                if element == ValueType::Array {
                    return Err(invalid("an array of arrays".to_owned()));
                }
                let count = self.u64()?;
                if count > MAX_HEADER_BYTES as u64 {
                    return Err(invalid(format!("an array of {count} elements is longer than any header")));
                }
                // Every element takes at least one byte, so the bytes left bound the count.
                let mut items = Vec::with_capacity((count as usize).min(self.bytes.len() - self.at));
                for _ in 0..count {
                    items.push(self.value(element)?);
                }
                Value::Array(element, items)
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Code;
    use crate::gguf::{Plan, TensorSpec};

    /// A file of `metadata` with a token table of `rows` rows of 8 f32, its
    /// bytes zero.
    fn file(metadata: Vec<(String, Value)>, rows: u64) -> GgufFile {
        let tensors = vec![TensorSpec { name: TOKEN_TABLE.to_owned(), dims: vec![8, rows], ty: GgmlType::F32 }];
        let plan = Plan::new(metadata, tensors).expect("a plan");
        let mut bytes = Vec::new();
        plan.write(&mut bytes, |_, spec, sink| {
            let length = usize::try_from(spec.byte_len()?).expect("small");
            sink.write_all(&vec![0u8; length]).map_err(crate::gguf::write_error)
        })
        .expect("written");
        GgufFile::parse(&bytes).expect("parsed")
    }

    fn keys(pooling: Option<Value>) -> Vec<(String, Value)> {
        let mut metadata = vec![
            ("general.architecture".to_owned(), Value::String("qwen3".to_owned())),
            ("qwen3.block_count".to_owned(), Value::U32(2)),
            ("qwen3.context_length".to_owned(), Value::U32(256)),
            ("qwen3.embedding_length".to_owned(), Value::U32(8)),
            (
                "qwen3.feed_forward_length".to_owned(),
                Value::Array(ValueType::U32, vec![Value::U32(12), Value::U32(16)]),
            ),
            ("qwen3.attention.head_count".to_owned(), Value::U32(2)),
            ("qwen3.attention.layer_norm_rms_epsilon".to_owned(), Value::F32(1e-6)),
            ("tokenizer.chat_template".to_owned(), Value::String("never read".to_owned())),
        ];
        if let Some(pooling) = pooling {
            metadata.push(("qwen3.pooling_type".to_owned(), pooling));
        }
        metadata
    }

    #[test]
    fn a_header_states_the_model_its_kind_and_its_dimensions() {
        let generative = ModelHeader::of(&file(keys(None), 40)).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(generative.architecture, "qwen3");
        assert!(generative.is_generative());
        let decoder = &generative.decoder;
        assert_eq!(
            (decoder.num_hidden_layers, decoder.hidden_size, decoder.num_attention_heads, decoder.num_key_value_heads),
            (2, 8, 2, 2),
            "the key-value heads are the query heads where the header states none"
        );
        assert_eq!(
            (decoder.head_dim, decoder.intermediate_size),
            (4, 16),
            "the width over the heads; the largest per-layer width"
        );
        assert_eq!((decoder.vocab_size, decoder.max_position_embeddings), (40, 256), "the token table's rows");
        assert_eq!(ModelHeader::of(&file(keys(Some(Value::U32(0))), 40)).unwrap().pooling, None);
        assert_eq!(ModelHeader::of(&file(keys(Some(Value::I32(-1))), 40)).unwrap().pooling, None);
        for (stored, pooling) in [(1, Pooling::Mean), (2, Pooling::First), (3, Pooling::Last)] {
            let embedder = ModelHeader::of(&file(keys(Some(Value::U32(stored))), 40)).unwrap();
            assert_eq!(embedder.pooling, Some(pooling));
            assert!(!embedder.is_generative());
        }
    }

    #[test]
    fn a_header_without_a_key_or_with_a_reranker_pooling_is_refused_naming_it() {
        let rank = ModelHeader::of(&file(keys(Some(Value::U32(4))), 40)).unwrap_err();
        assert_eq!(rank.code(), Code::Unsupported);
        assert!(rank.reason().contains("qwen3.pooling_type is 4 (rank)"), "{rank}");
        let unknown = ModelHeader::of(&file(keys(Some(Value::U32(9))), 40)).unwrap_err();
        assert_eq!(unknown.code(), Code::Format);
        let mut missing = keys(None);
        missing.retain(|(key, _)| key != "qwen3.context_length");
        let error = ModelHeader::of(&file(missing, 40)).unwrap_err();
        assert_eq!(error.code(), Code::Format);
        assert!(error.reason().contains("qwen3.context_length"), "{error}");
        let mut no_architecture = keys(None);
        no_architecture.retain(|(key, _)| key != "general.architecture");
        assert!(ModelHeader::of(&file(no_architecture, 40)).unwrap_err().reason().contains("general.architecture"));
    }
}

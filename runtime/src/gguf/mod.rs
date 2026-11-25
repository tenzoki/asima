//! GGUF, the file format llama.cpp loads: the runtime's own streaming
//! writer, the header reader ([`read`]), the `qwen3` converter ([`qwen3`])
//! that writes a model's GGUF from its published safetensors, and the
//! `mistral3` converter ([`mistral3`]) that writes a quantised one, its
//! types chosen by [`recipe`] and its rows quantised by [`quantise`].
//!
//! **The format, version 3** (`gguf-py/gguf/gguf_writer.py` and
//! `ggml/include/gguf.h` at the pinned llama.cpp commit), every number
//! little-endian: the magic `GGUF`, the version as `u32`, the tensor count
//! and the metadata count as `u64`; the metadata, each a key (a string:
//! `u64` length and UTF-8 bytes), a `u32` value type and the value; the
//! tensor infos, each a name, the dimension count as `u32`, the dimensions
//! as `u64` innermost first (ggml's order, the reverse of the safetensors
//! shape), the ggml type as `u32` and the offset into the data section as
//! `u64`; padding to the alignment; the data section, every tensor starting
//! at a multiple of the alignment and padded with zeros to the next one.
//! The alignment is `general.alignment` where the metadata sets it and
//! [`DEFAULT_ALIGNMENT`] otherwise.
//!
//! **Why an own writer.** `gguf.h`'s writer needs every tensor resident in
//! a ggml context before it writes, which for the 9B's 17 GB of shards is
//! the model in memory. [`Plan`] instead fixes every tensor's type and shape
//! before the first byte, so the file's length and every offset are known
//! (the cache module declares the length before it builds), writes the
//! header, and then asks a source for one tensor's bytes at a time, in
//! header order. The source of the converter casts from the mapped
//! safetensors as it goes; no tensor is held whole in memory.
//!
//! **The cast.** [`f32_to_f16`] rounds to nearest, ties to even, with
//! subnormals, infinities and NaN as numpy's `astype(np.float16)` gives
//! them, because the Python converter casts through numpy: bf16 is widened
//! to f32 exactly and then rounded once.

pub mod mistral3;
pub mod quantise;
pub mod qwen3;
pub mod read;
pub mod recipe;

use std::io::Write;
use std::path::Path;

use crate::cache::Stamp;
use crate::error::Error;
use crate::weights::safetensors::Dtype;

/// The magic number, `GGUF` read as a little-endian `u32`.
pub const MAGIC: u32 = 0x4655_4747;
/// The format version this module writes and reads.
pub const VERSION: u32 = 3;
/// The data alignment of a file whose metadata does not set one.
pub const DEFAULT_ALIGNMENT: u64 = 32;
/// The metadata key of a custom alignment.
pub const ALIGNMENT_KEY: &str = "general.alignment";

/// The version of this writer, stamped into every cached GGUF
/// (`asirl.format_version`); a change to what the writer emits raises it,
/// and every cached file of an earlier version is built anew.
pub const WRITER_VERSION: u32 = 1;

/// The version of the cast of [`write_cast`], stamped as
/// `asirl.quantiser_version` into a cached GGUF whose tensors it computed.
pub const CAST_VERSION: u32 = 1;

/// The cache's stamp as GGUF metadata, under its `asirl.` keys.
#[must_use]
pub fn stamp_metadata(stamp: &Stamp) -> Vec<(String, Value)> {
    let [sha, files, weights, format, quantiser, total] = Stamp::KEYS;
    vec![
        (sha.to_owned(), Value::String(stamp.source_sha256.clone())),
        (files.to_owned(), Value::strings(stamp.source_files.iter().cloned())),
        (weights.to_owned(), Value::String(stamp.weights.clone())),
        (format.to_owned(), Value::U32(stamp.format_version)),
        (quantiser.to_owned(), Value::U32(stamp.quantiser_version)),
        (total.to_owned(), Value::U64(stamp.total_bytes)),
    ]
}

/// The stamp of the GGUF file at `path`; a key missing or of another type
/// is [`Code::Missing`](crate::error::Code::Missing).
pub fn read_stamp(path: &Path) -> Result<Stamp, Error> {
    let file = read::GgufFile::read(path)?;
    let [sha, files, weights, format, quantiser, total] = Stamp::KEYS;
    let missing = |key: &str| Error::missing(format!("the file carries no {key} of the expected type")).in_file(path);
    let string = |key: &str| file.get(key).and_then(Value::as_str).map(str::to_owned).ok_or_else(|| missing(key));
    let number = |key: &str| file.get(key).and_then(Value::as_u64).ok_or_else(|| missing(key));
    let source_files = match file.get(files) {
        Some(Value::Array(ValueType::String, items)) => {
            items.iter().filter_map(Value::as_str).map(str::to_owned).collect()
        }
        _ => return Err(missing(files)),
    };
    Ok(Stamp {
        source_sha256: string(sha)?,
        source_files,
        weights: string(weights)?,
        format_version: u32::try_from(number(format)?).map_err(|_| missing(format))?,
        quantiser_version: u32::try_from(number(quantiser)?).map_err(|_| missing(quantiser))?,
        total_bytes: number(total)?,
    })
}

/// The ggml tensor types the runtime writes or reads, with their numbers in
/// `ggml.h`'s `enum ggml_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    /// `GGML_TYPE_F32`.
    F32,
    /// `GGML_TYPE_F16`.
    F16,
    /// `GGML_TYPE_Q8_0`: blocks of 32, an f16 scale and 32 signed bytes.
    Q8_0,
    /// `GGML_TYPE_Q4_K`: super-blocks of 256.
    Q4K,
    /// `GGML_TYPE_Q5_K`: super-blocks of 256.
    Q5K,
    /// `GGML_TYPE_Q6_K`: super-blocks of 256.
    Q6K,
    /// `GGML_TYPE_BF16`.
    Bf16,
}

impl GgmlType {
    /// The number `ggml.h` gives the type.
    #[must_use]
    pub fn id(self) -> u32 {
        match self {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            GgmlType::Q8_0 => 8,
            GgmlType::Q4K => 12,
            GgmlType::Q5K => 13,
            GgmlType::Q6K => 14,
            GgmlType::Bf16 => 30,
        }
    }

    /// The type of a number, or `None` for one this module does not know.
    #[must_use]
    pub fn from_id(id: u32) -> Option<GgmlType> {
        Some(match id {
            0 => GgmlType::F32,
            1 => GgmlType::F16,
            8 => GgmlType::Q8_0,
            12 => GgmlType::Q4K,
            13 => GgmlType::Q5K,
            14 => GgmlType::Q6K,
            30 => GgmlType::Bf16,
            _ => return None,
        })
    }

    /// The name as `gguf-py` spells it.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            GgmlType::F32 => "F32",
            GgmlType::F16 => "F16",
            GgmlType::Q8_0 => "Q8_0",
            GgmlType::Q4K => "Q4_K",
            GgmlType::Q5K => "Q5_K",
            GgmlType::Q6K => "Q6_K",
            GgmlType::Bf16 => "BF16",
        }
    }

    /// Elements per block and bytes per block (`GGML_QUANT_SIZES`).
    #[must_use]
    pub fn block(self) -> (u64, u64) {
        match self {
            GgmlType::F32 => (1, 4),
            GgmlType::F16 | GgmlType::Bf16 => (1, 2),
            GgmlType::Q8_0 => (32, 34),
            GgmlType::Q4K => (256, 144),
            GgmlType::Q5K => (256, 176),
            GgmlType::Q6K => (256, 210),
        }
    }

    /// The bytes of a tensor of `dims` (innermost first) in this type; an
    /// innermost dimension that is not a whole number of blocks is a format
    /// error, as ggml refuses it.
    pub fn byte_len(self, dims: &[u64]) -> Result<u64, Error> {
        let (per_block, block_bytes) = self.block();
        let inner = dims.first().copied().unwrap_or(1);
        if inner % per_block != 0 {
            return Err(Error::format(format!(
                "a row of {inner} elements is not a whole number of {} blocks of {per_block}",
                self.name()
            )));
        }
        let elements = dims.iter().try_fold(1u64, |product, &dim| product.checked_mul(dim));
        elements
            .and_then(|elements| (elements / per_block).checked_mul(block_bytes))
            .ok_or_else(|| Error::format(format!("the tensor of dimensions {dims:?} overflows 64 bits")))
    }
}

/// The value types of the metadata, with their numbers in the format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ValueType {
    /// 0.
    U8,
    /// 1.
    I8,
    /// 2.
    U16,
    /// 3.
    I16,
    /// 4.
    U32,
    /// 5.
    I32,
    /// 6.
    F32,
    /// 7, one byte 0 or 1.
    Bool,
    /// 8.
    String,
    /// 9: an element type, a `u64` count and the elements.
    Array,
    /// 10.
    U64,
    /// 11.
    I64,
    /// 12.
    F64,
}

impl ValueType {
    /// The number the format gives the type.
    #[must_use]
    pub fn id(self) -> u32 {
        match self {
            ValueType::U8 => 0,
            ValueType::I8 => 1,
            ValueType::U16 => 2,
            ValueType::I16 => 3,
            ValueType::U32 => 4,
            ValueType::I32 => 5,
            ValueType::F32 => 6,
            ValueType::Bool => 7,
            ValueType::String => 8,
            ValueType::Array => 9,
            ValueType::U64 => 10,
            ValueType::I64 => 11,
            ValueType::F64 => 12,
        }
    }

    /// The type of a number, or `None` outside the format.
    #[must_use]
    pub fn from_id(id: u32) -> Option<ValueType> {
        Some(match id {
            0 => ValueType::U8,
            1 => ValueType::I8,
            2 => ValueType::U16,
            3 => ValueType::I16,
            4 => ValueType::U32,
            5 => ValueType::I32,
            6 => ValueType::F32,
            7 => ValueType::Bool,
            8 => ValueType::String,
            9 => ValueType::Array,
            10 => ValueType::U64,
            11 => ValueType::I64,
            12 => ValueType::F64,
            _ => return None,
        })
    }
}

/// One metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// `u8`.
    U8(u8),
    /// `i8`.
    I8(i8),
    /// `u16`.
    U16(u16),
    /// `i16`.
    I16(i16),
    /// `u32`.
    U32(u32),
    /// `i32`.
    I32(i32),
    /// `f32`.
    F32(f32),
    /// `bool`.
    Bool(bool),
    /// A UTF-8 string.
    String(String),
    /// An array of one element type; every element is of that type.
    Array(ValueType, Vec<Value>),
    /// `u64`.
    U64(u64),
    /// `i64`.
    I64(i64),
    /// `f64`.
    F64(f64),
}

impl Value {
    /// The value's type.
    #[must_use]
    pub fn value_type(&self) -> ValueType {
        match self {
            Value::U8(_) => ValueType::U8,
            Value::I8(_) => ValueType::I8,
            Value::U16(_) => ValueType::U16,
            Value::I16(_) => ValueType::I16,
            Value::U32(_) => ValueType::U32,
            Value::I32(_) => ValueType::I32,
            Value::F32(_) => ValueType::F32,
            Value::Bool(_) => ValueType::Bool,
            Value::String(_) => ValueType::String,
            Value::Array(_, _) => ValueType::Array,
            Value::U64(_) => ValueType::U64,
            Value::I64(_) => ValueType::I64,
            Value::F64(_) => ValueType::F64,
        }
    }

    /// The string, for a string value.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(text) => Some(text),
            _ => None,
        }
    }

    /// An unsigned integer value of any width, widened.
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(value) => Some(u64::from(value)),
            Value::U16(value) => Some(u64::from(value)),
            Value::U32(value) => Some(u64::from(value)),
            Value::U64(value) => Some(value),
            _ => None,
        }
    }

    /// An array of strings.
    #[must_use]
    pub fn strings(items: impl IntoIterator<Item = String>) -> Value {
        Value::Array(ValueType::String, items.into_iter().map(Value::String).collect())
    }

    /// The bytes the value takes in the file, its type tag not included.
    fn encoded_len(&self) -> u64 {
        match self {
            Value::U8(_) | Value::I8(_) | Value::Bool(_) => 1,
            Value::U16(_) | Value::I16(_) => 2,
            Value::U32(_) | Value::I32(_) | Value::F32(_) => 4,
            Value::U64(_) | Value::I64(_) | Value::F64(_) => 8,
            Value::String(text) => 8 + text.len() as u64,
            Value::Array(_, items) => 4 + 8 + items.iter().map(Value::encoded_len).sum::<u64>(),
        }
    }

    /// Appends the value, its type tag not included.
    fn encode(&self, out: &mut Vec<u8>) {
        match self {
            Value::U8(value) => out.push(*value),
            Value::I8(value) => out.extend_from_slice(&value.to_le_bytes()),
            Value::Bool(value) => out.push(u8::from(*value)),
            Value::U16(value) => out.extend_from_slice(&value.to_le_bytes()),
            Value::I16(value) => out.extend_from_slice(&value.to_le_bytes()),
            Value::U32(value) => out.extend_from_slice(&value.to_le_bytes()),
            Value::I32(value) => out.extend_from_slice(&value.to_le_bytes()),
            Value::F32(value) => out.extend_from_slice(&value.to_le_bytes()),
            Value::U64(value) => out.extend_from_slice(&value.to_le_bytes()),
            Value::I64(value) => out.extend_from_slice(&value.to_le_bytes()),
            Value::F64(value) => out.extend_from_slice(&value.to_le_bytes()),
            Value::String(text) => encode_string(text, out),
            Value::Array(element, items) => {
                out.extend_from_slice(&element.id().to_le_bytes());
                out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                for item in items {
                    item.encode(out);
                }
            }
        }
    }
}

fn encode_string(text: &str, out: &mut Vec<u8>) {
    out.extend_from_slice(&(text.len() as u64).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
}

/// One tensor of a file: its name, its dimensions innermost first, and its
/// type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    /// The name.
    pub name: String,
    /// The dimensions in ggml's order, innermost first.
    pub dims: Vec<u64>,
    /// The type.
    pub ty: GgmlType,
}

impl TensorSpec {
    /// The tensor's bytes in the data section, its padding not included.
    pub fn byte_len(&self) -> Result<u64, Error> {
        self.ty
            .byte_len(&self.dims)
            .map_err(|error| Error::format(format!("tensor \"{}\": {}", self.name, error.reason())))
    }
}

/// A file fixed before its first byte: the metadata in the order it is
/// written, the tensors in the order of the infos and the data section,
/// and from those the offsets and the total length.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    metadata: Vec<(String, Value)>,
    tensors: Vec<TensorSpec>,
    alignment: u64,
    /// Per tensor: its offset in the data section and its byte length.
    extents: Vec<(u64, u64)>,
    /// The bytes before the data section, its padding included.
    header_len: u64,
    total_len: u64,
}

impl Plan {
    /// Fixes a file. A key given twice, a tensor name given twice, an
    /// alignment that is not a power of two, and a tensor whose dimensions
    /// do not fit its type are format errors.
    pub fn new(metadata: Vec<(String, Value)>, tensors: Vec<TensorSpec>) -> Result<Plan, Error> {
        let mut keys: Vec<&str> = metadata.iter().map(|(key, _)| key.as_str()).collect();
        keys.sort_unstable();
        if let Some([key, _]) = keys.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(Error::format(format!("the metadata key \"{key}\" is given twice")));
        }
        let mut names: Vec<&str> = tensors.iter().map(|tensor| tensor.name.as_str()).collect();
        names.sort_unstable();
        if let Some([name, _]) = names.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(Error::format(format!("the tensor \"{name}\" is given twice")));
        }
        let alignment = match metadata.iter().find(|(key, _)| key == ALIGNMENT_KEY) {
            Some((_, Value::U32(value))) => u64::from(*value),
            Some((_, other)) => {
                return Err(Error::format(format!("{ALIGNMENT_KEY} is a {:?}, not a u32", other.value_type())));
            }
            None => DEFAULT_ALIGNMENT,
        };
        if !alignment.is_power_of_two() {
            return Err(Error::format(format!("the alignment {alignment} is not a power of two")));
        }
        let mut header_len: u64 = 4 + 4 + 8 + 8;
        for (key, value) in &metadata {
            header_len += 8 + key.len() as u64 + 4 + value.encoded_len();
        }
        let mut extents = Vec::with_capacity(tensors.len());
        let mut offset = 0u64;
        for tensor in &tensors {
            header_len += 8 + tensor.name.len() as u64 + 4 + 8 * tensor.dims.len() as u64 + 4 + 8;
            let length = tensor.byte_len()?;
            extents.push((offset, length));
            offset += pad(length, alignment);
        }
        let header_len = pad(header_len, alignment);
        Ok(Plan { metadata, tensors, alignment, extents, header_len, total_len: header_len + offset })
    }

    /// The metadata in file order.
    #[must_use]
    pub fn metadata(&self) -> &[(String, Value)] {
        &self.metadata
    }

    /// The tensors in file order.
    #[must_use]
    pub fn tensors(&self) -> &[TensorSpec] {
        &self.tensors
    }

    /// The data alignment.
    #[must_use]
    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    /// The file's length in bytes.
    #[must_use]
    pub fn total_len(&self) -> u64 {
        self.total_len
    }

    /// The bytes before the data section, its padding included.
    #[must_use]
    pub fn header_len(&self) -> u64 {
        self.header_len
    }

    /// The header: everything before the first tensor's bytes.
    #[must_use]
    pub fn header_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(usize::try_from(self.header_len).unwrap_or(0));
        out.extend_from_slice(&MAGIC.to_le_bytes());
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.metadata.len() as u64).to_le_bytes());
        for (key, value) in &self.metadata {
            encode_string(key, &mut out);
            out.extend_from_slice(&value.value_type().id().to_le_bytes());
            value.encode(&mut out);
        }
        for (tensor, (offset, _)) in self.tensors.iter().zip(&self.extents) {
            encode_string(&tensor.name, &mut out);
            out.extend_from_slice(&(tensor.dims.len() as u32).to_le_bytes());
            for dim in &tensor.dims {
                out.extend_from_slice(&dim.to_le_bytes());
            }
            out.extend_from_slice(&tensor.ty.id().to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
        }
        out.resize(usize::try_from(self.header_len).unwrap_or(out.len()), 0);
        out
    }

    /// Writes the file: the header, then each tensor in order, its bytes
    /// asked of `source` (the tensor's index and spec, and the sink to
    /// write them into), then its padding. A source that writes another
    /// number of bytes than the tensor's length is an internal error naming
    /// the tensor; a failed write is an I/O error. Returns the bytes
    /// written, which is [`Plan::total_len`].
    pub fn write<W, S>(&self, out: &mut W, mut source: S) -> Result<u64, Error>
    where
        W: Write + ?Sized,
        S: FnMut(usize, &TensorSpec, &mut dyn Write) -> Result<(), Error>,
    {
        let header = self.header_bytes();
        out.write_all(&header).map_err(write_error)?;
        let zeros = vec![0u8; usize::try_from(self.alignment).unwrap_or(0)];
        for (index, (tensor, &(_, length))) in self.tensors.iter().zip(&self.extents).enumerate() {
            let mut counted = Counted { inner: &mut *out, count: 0 };
            source(index, tensor, &mut counted)?;
            if counted.count != length {
                return Err(Error::internal(format!(
                    "the source wrote {} bytes for tensor \"{}\", which takes {length}",
                    counted.count, tensor.name
                )));
            }
            let padding = pad(length, self.alignment) - length;
            out.write_all(&zeros[..usize::try_from(padding).unwrap_or(0)]).map_err(write_error)?;
        }
        Ok(self.total_len)
    }
}

/// `n` rounded up to a multiple of `alignment`, a power of two.
#[must_use]
pub fn pad(n: u64, alignment: u64) -> u64 {
    n.div_ceil(alignment) * alignment
}

/// A writer that counts what passes through it.
struct Counted<'a, W: Write + ?Sized> {
    inner: &'a mut W,
    count: u64,
}

impl<W: Write + ?Sized> Write for Counted<'_, W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let written = self.inner.write(buf)?;
        self.count += written as u64;
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// A failed write as an error, the system's message in the reason, where
/// the cache module finds a full disk (`crate::cache`).
#[must_use]
#[allow(clippy::needless_pass_by_value, reason = "the function is the argument of `map_err`")]
pub fn write_error(error: std::io::Error) -> Error {
    Error::io(format!("the write failed: {error}"))
}

/// The elements cast per write of [`write_cast`]: 64 Ki elements, a
/// buffer of at most 256 KiB, so a tensor never exists whole in memory.
const CAST_CHUNK: usize = 1 << 16;

/// Writes the elements `bytes` holds in the safetensors type `from` as the
/// ggml type `to`: f32, f16 or bf16 into f32 or f16, bf16 kept as bf16.
/// f16 from f32 or bf16 is rounded by [`f32_to_f16`] from the exact f32
/// value; every other pair is exact. A pair outside these is unsupported.
pub fn write_cast(from: Dtype, bytes: &[u8], to: GgmlType, sink: &mut dyn Write) -> Result<(), Error> {
    let size = from.element_size();
    let widen: fn(&[u8]) -> f32 = match from {
        Dtype::F32 => |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        Dtype::F16 => |b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])),
        Dtype::BF16 => |b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]])),
        other => return Err(Error::unsupported(format!("a tensor of {other} has no cast to {}", to.name()))),
    };
    if (from, to) == (Dtype::F32, GgmlType::F32)
        || (from, to) == (Dtype::F16, GgmlType::F16)
        || (from, to) == (Dtype::BF16, GgmlType::Bf16)
    {
        return sink.write_all(bytes).map_err(write_error);
    }
    let out_size = match to {
        GgmlType::F32 => 4,
        GgmlType::F16 => 2,
        other => return Err(Error::unsupported(format!("a tensor of {from} has no cast to {}", other.name()))),
    };
    let mut buffer = Vec::with_capacity(CAST_CHUNK * out_size);
    for chunk in bytes.chunks(CAST_CHUNK * size) {
        buffer.clear();
        for element in chunk.chunks_exact(size) {
            let value = widen(element);
            if out_size == 4 {
                buffer.extend_from_slice(&value.to_le_bytes());
            } else {
                buffer.extend_from_slice(&f32_to_f16(value).to_le_bytes());
            }
        }
        sink.write_all(&buffer).map_err(write_error)?;
    }
    Ok(())
}

/// A bf16 value, its bits, widened to f32 exactly.
#[must_use]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// An f16 value, its bits, widened to f32 exactly.
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x3ff);
    let magnitude = match (exponent, mantissa) {
        (0, 0) => 0,
        (0, _) => {
            // A subnormal: normalise the mantissa.
            let shift = mantissa.leading_zeros() - 21;
            let mantissa = (mantissa << shift) & 0x3ff;
            ((113 - shift) << 23) | (mantissa << 13)
        }
        (0x1f, _) => 0x7f80_0000 | (mantissa << 13),
        _ => ((exponent + 112) << 23) | (mantissa << 13),
    };
    f32::from_bits(sign | magnitude)
}

/// An f32 rounded to f16 bits, to nearest with ties to even, as numpy's
/// `npy_floatbits_to_halfbits` rounds: values beyond the largest finite f16
/// become infinities, values below the smallest subnormal round to zero or
/// to it, NaN stays NaN with its upper mantissa bits and the quiet bit set.
#[must_use]
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = (bits >> 23) & 0xff;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0xff {
        if mantissa == 0 {
            return sign | 0x7c00;
        }
        // NaN: keep the top mantissa bits and make sure one is set.
        let kept = (mantissa >> 13) as u16;
        return sign | 0x7c00 | kept | 0x0200;
    }
    // The f32 exponents of the f16 range: 113 to 142 are normal f16
    // values (exponents 1 to 30 against the bias 15), 102 to 112 subnormal
    // ones, and below 102 the value is under half the smallest subnormal.
    if exponent >= 143 {
        return sign | 0x7c00;
    }
    if exponent < 102 {
        return sign;
    }
    if exponent <= 112 {
        let full = mantissa | 0x0080_0000;
        let shift = 126 - exponent;
        let kept = full >> shift;
        let rest = full & ((1 << shift) - 1);
        let halfway = 1 << (shift - 1);
        let rounded = if rest > halfway || (rest == halfway && kept & 1 == 1) { kept + 1 } else { kept };
        // A carry into bit 10 gives the smallest normal f16, which is right.
        return sign | rounded as u16;
    }
    let kept = mantissa >> 13;
    let rest = mantissa & 0x1fff;
    let mut half = ((exponent - 112) << 10) | kept;
    if rest > 0x1000 || (rest == 0x1000 && kept & 1 == 1) {
        // A carry out of the mantissa moves into the exponent, up to the
        // infinity's pattern, which is the right result.
        half += 1;
    }
    sign | half as u16
}

#[cfg(test)]
mod tests {
    use super::*;
    use read::GgufFile;

    #[test]
    fn the_f16_cast_rounds_to_nearest_even() {
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
        assert_eq!(f32_to_f16(65504.0), 0x7bff);
        assert_eq!(f32_to_f16(65520.0), 0x7c00);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7c00);
        assert_eq!(f32_to_f16(0.0), 0);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        // 1 + 2^-11 lies halfway between 1 and the next f16; the even one is 1.
        assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11)), 0x3c00);
        // 1 + 3 * 2^-11 lies halfway between two; the even one is above.
        assert_eq!(f32_to_f16(1.0 + 3.0 * 2f32.powi(-11)), 0x3c02);
        // The smallest subnormal and half of it (a tie, to even: zero).
        assert_eq!(f32_to_f16(2f32.powi(-24)), 0x0001);
        assert_eq!(f32_to_f16(2f32.powi(-25)), 0x0000);
        assert_eq!(f32_to_f16(1.5 * 2f32.powi(-24)), 0x0002);
        assert_eq!(f32_to_f16(2f32.powi(-14)), 0x0400);
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    }

    #[test]
    fn every_f16_survives_the_round_trip() {
        for bits in 0..=u16::MAX {
            let value = f16_to_f32(bits);
            if value.is_nan() {
                continue;
            }
            assert_eq!(f32_to_f16(value), bits, "bits {bits:#06x}");
        }
    }

    /// A synthetic model written by the plan and read back by the header
    /// reader: the metadata, the infos, the offsets and the bytes.
    #[test]
    fn a_written_file_reads_back() {
        let metadata = vec![
            ("general.architecture".to_owned(), Value::String("test".to_owned())),
            ("test.block_count".to_owned(), Value::U32(2)),
            ("test.eps".to_owned(), Value::F32(1e-6)),
            ("test.flag".to_owned(), Value::Bool(true)),
            ("test.words".to_owned(), Value::strings(["a".to_owned(), "bc".to_owned()])),
            ("test.ids".to_owned(), Value::Array(ValueType::I32, vec![Value::I32(-1), Value::I32(7)])),
        ];
        let tensors = vec![
            TensorSpec { name: "a".to_owned(), dims: vec![3, 2], ty: GgmlType::F16 },
            TensorSpec { name: "b".to_owned(), dims: vec![5], ty: GgmlType::F32 },
        ];
        let plan = Plan::new(metadata.clone(), tensors.clone()).unwrap();
        let mut file = Vec::new();
        let written = plan
            .write(&mut file, |index, spec, sink| {
                let length = spec.byte_len().unwrap() as usize;
                sink.write_all(&vec![index as u8 + 1; length]).map_err(write_error)
            })
            .unwrap();
        assert_eq!(written, file.len() as u64);
        assert_eq!(plan.total_len(), file.len() as u64);
        let read = GgufFile::parse(&file).unwrap();
        assert_eq!(read.metadata(), metadata.as_slice());
        assert_eq!(read.tensors().len(), 2);
        for (info, spec) in read.tensors().iter().zip(&tensors) {
            assert_eq!(info.name, spec.name);
            assert_eq!(info.dims, spec.dims);
            assert_eq!(info.ty, spec.ty.id());
            assert_eq!(info.offset % DEFAULT_ALIGNMENT, 0);
        }
        assert_eq!(read.tensor_bytes(&file, 0).unwrap(), &[1u8; 12][..]);
        assert_eq!(read.tensor_bytes(&file, 1).unwrap(), &[2u8; 20][..]);
    }

    #[test]
    fn a_source_that_writes_the_wrong_length_is_refused() {
        let plan =
            Plan::new(Vec::new(), vec![TensorSpec { name: "a".to_owned(), dims: vec![4], ty: GgmlType::F32 }]).unwrap();
        let error = plan.write(&mut Vec::new(), |_, _, sink| sink.write_all(&[0; 3]).map_err(write_error)).unwrap_err();
        assert!(error.reason().contains("tensor \"a\""), "{}", error.reason());
    }

    #[test]
    fn a_duplicate_key_is_refused() {
        let metadata = vec![("k".to_owned(), Value::U8(1)), ("k".to_owned(), Value::U8(2))];
        assert!(Plan::new(metadata, Vec::new()).is_err());
    }
}

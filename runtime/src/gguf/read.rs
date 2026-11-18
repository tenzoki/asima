//! The GGUF header reader: the metadata and the tensor infos of a file,
//! validated before a byte of the data section is read.
//!
//! [`GgufFile::read`] reads only the header from disk, growing its read
//! until the header is whole, so a 17 GB file costs its header; the
//! tensors' bytes are then read through a mapping by whoever needs them
//! ([`GgufFile::tensor_bytes`]). The cache module reads a cached file's
//! `asirl.` keys with it before it accepts the file, the converter's test
//! compares two files with it, and from step 27 the runtime reads a
//! caller's GGUF with it before libllama is called.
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
use crate::error::Error;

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

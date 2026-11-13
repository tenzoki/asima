//! The safetensors format: a file's header, validated before a byte of the
//! data section is read, and the index of a sharded set.
//!
//! A file is an 8-byte little-endian length `n`, `n` bytes of JSON and the
//! data section. The JSON maps each tensor name to an object with `dtype`,
//! `shape` and `data_offsets`, the latter a pair `[begin, end)` of byte
//! offsets into the data section, and may carry `__metadata__`, a map of
//! strings to strings, which [`Header::metadata`] keeps. A sharded set is
//! `model.safetensors.index.json`, whose `weight_map` names the shard that
//! holds each tensor, beside the shards.
//!
//! What [`Header::parse`] checks, each refused with
//! [`Code::Format`](crate::error::Code::Format) and a reason naming the
//! tensor: the length prefix lies inside the file and under
//! [`MAX_HEADER_BYTES`]; the JSON reads (through [`crate::json`]) and is an
//! object; every tensor has a known `dtype`, a `shape` of non-negative
//! integers and `data_offsets` with `begin <= end <= data length`; the byte
//! length equals the product of the shape and the element size; and, with
//! the tensors in offset order, no two overlap, no byte of the data section
//! belongs to no tensor, and the last tensor ends where the section ends,
//! the rule of the reference implementation. A dtype outside [`Dtype`] is a
//! format error; a dtype the format knows and the runtime does not compute
//! on (`I64` for the position ids of a BERT file, for example) passes the
//! header and is refused by name when the tensor is asked for as a weight
//! ([`super::Weights::tensor`]), so that one such buffer does not make a
//! file unreadable.

use std::fmt;
use std::path::Path;

use crate::error::Error;
use crate::gpu::routines::linear::WeightDtype;
use crate::json::Value;

/// The bytes of the length prefix.
pub const PREFIX_BYTES: usize = 8;

/// The largest header the reader accepts: the format's own limit, and a
/// bound on what is read as a tree.
pub const MAX_HEADER_BYTES: usize = 100 * 1024 * 1024;

/// The key of the metadata object inside the header.
pub const METADATA_KEY: &str = "__metadata__";

/// The element types the format defines, with their names as the header
/// spells them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    /// `BOOL`, one byte.
    Bool,
    /// `U8`.
    U8,
    /// `I8`.
    I8,
    /// `F8_E5M2`.
    F8E5M2,
    /// `F8_E4M3`.
    F8E4M3,
    /// `I16`.
    I16,
    /// `U16`.
    U16,
    /// `F16`, IEEE 754 binary16.
    F16,
    /// `BF16`, the upper half of a binary32.
    BF16,
    /// `I32`.
    I32,
    /// `U32`.
    U32,
    /// `F32`, IEEE 754 binary32.
    F32,
    /// `F64`.
    F64,
    /// `I64`.
    I64,
    /// `U64`.
    U64,
}

impl Dtype {
    /// Every type, in the order of the format's description.
    pub const ALL: [Dtype; 15] = [
        Dtype::Bool,
        Dtype::U8,
        Dtype::I8,
        Dtype::F8E5M2,
        Dtype::F8E4M3,
        Dtype::I16,
        Dtype::U16,
        Dtype::F16,
        Dtype::BF16,
        Dtype::I32,
        Dtype::U32,
        Dtype::F32,
        Dtype::F64,
        Dtype::I64,
        Dtype::U64,
    ];

    /// The type the header names, or `None` for a name the format does not
    /// define.
    #[must_use]
    pub fn parse(name: &str) -> Option<Dtype> {
        Dtype::ALL.into_iter().find(|dtype| dtype.name() == name)
    }

    /// The name as the header spells it.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Dtype::Bool => "BOOL",
            Dtype::U8 => "U8",
            Dtype::I8 => "I8",
            Dtype::F8E5M2 => "F8_E5M2",
            Dtype::F8E4M3 => "F8_E4M3",
            Dtype::I16 => "I16",
            Dtype::U16 => "U16",
            Dtype::F16 => "F16",
            Dtype::BF16 => "BF16",
            Dtype::I32 => "I32",
            Dtype::U32 => "U32",
            Dtype::F32 => "F32",
            Dtype::F64 => "F64",
            Dtype::I64 => "I64",
            Dtype::U64 => "U64",
        }
    }

    /// The bytes of one element.
    #[must_use]
    pub fn element_size(self) -> usize {
        match self {
            Dtype::Bool | Dtype::U8 | Dtype::I8 | Dtype::F8E5M2 | Dtype::F8E4M3 => 1,
            Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => 2,
            Dtype::I32 | Dtype::U32 | Dtype::F32 => 4,
            Dtype::F64 | Dtype::I64 | Dtype::U64 => 8,
        }
    }

    /// The type as the GPU routines take it, or `None` for a type the
    /// runtime does not compute on.
    #[must_use]
    pub fn weight(self) -> Option<WeightDtype> {
        match self {
            Dtype::F32 => Some(WeightDtype::F32),
            Dtype::F16 => Some(WeightDtype::F16),
            Dtype::BF16 => Some(WeightDtype::Bf16),
            _ => None,
        }
    }
}

impl fmt::Display for Dtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// One tensor of a header: its type, shape and byte range inside the data
/// section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    /// The name, the header's key.
    pub name: String,
    /// The element type.
    pub dtype: Dtype,
    /// The dimensions; empty for a scalar.
    pub shape: Vec<usize>,
    /// The first byte, relative to the data section.
    pub begin: usize,
    /// One past the last byte, relative to the data section.
    pub end: usize,
}

impl TensorInfo {
    /// The number of elements, the product of the shape.
    #[must_use]
    pub fn elements(&self) -> usize {
        self.shape.iter().product()
    }

    /// The bytes the tensor spans.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.end - self.begin
    }
}

/// A validated header: the tensors in file order, the metadata, and where
/// the data section lies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Header {
    tensors: Vec<TensorInfo>,
    metadata: Vec<(String, String)>,
    data_start: usize,
    data_len: usize,
}

impl Header {
    /// Reads and validates the header at the start of `file`, the whole
    /// file's bytes; only the header's bytes are read.
    pub fn parse(file: &[u8]) -> Result<Header, Error> {
        if file.len() < PREFIX_BYTES {
            return Err(Error::format(format!(
                "the file holds {} bytes, fewer than the {PREFIX_BYTES}-byte header length",
                file.len()
            )));
        }
        let mut prefix = [0u8; PREFIX_BYTES];
        prefix.copy_from_slice(&file[..PREFIX_BYTES]);
        let header_len = u64::from_le_bytes(prefix);
        let header_len = match usize::try_from(header_len) {
            Ok(len) if len <= MAX_HEADER_BYTES => len,
            _ => {
                return Err(Error::format(format!(
                    "the header length {header_len} exceeds the {MAX_HEADER_BYTES} bytes the format allows"
                )));
            }
        };
        let data_start = PREFIX_BYTES + header_len;
        if data_start > file.len() {
            return Err(Error::format(format!(
                "the header length {header_len} reaches past the end of the file, which holds {} bytes",
                file.len()
            )));
        }
        let data_len = file.len() - data_start;
        let value = Value::parse(&file[PREFIX_BYTES..data_start])
            .map_err(|error| Error::format(format!("header: {}", error.reason())))?;
        let Some(members) = value.as_object() else {
            return Err(Error::format(format!("the header must be an object, found {}", value.kind())));
        };
        let mut tensors = Vec::with_capacity(members.len());
        let mut metadata = Vec::new();
        for (name, member) in members {
            if name == METADATA_KEY {
                metadata = parse_metadata(member)?;
            } else {
                tensors.push(parse_tensor(name, member, data_len)?);
            }
        }
        check_layout(&tensors, data_len)?;
        Ok(Header { tensors, metadata, data_start, data_len })
    }

    /// The tensors in file order.
    #[must_use]
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    /// The tensor named `name`, if the header has it.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|tensor| tensor.name == name)
    }

    /// The `__metadata__` pairs in file order; empty when the header has
    /// none.
    #[must_use]
    pub fn metadata(&self) -> &[(String, String)] {
        &self.metadata
    }

    /// The tensors and the metadata, taken out of the header for a table
    /// that no longer needs the header's own checks.
    #[must_use]
    pub fn into_parts(self) -> (Vec<TensorInfo>, Vec<(String, String)>) {
        (self.tensors, self.metadata)
    }

    /// The offset of the data section inside the file.
    #[must_use]
    pub fn data_start(&self) -> usize {
        self.data_start
    }

    /// The length of the data section.
    #[must_use]
    pub fn data_len(&self) -> usize {
        self.data_len
    }
}

fn parse_metadata(value: &Value) -> Result<Vec<(String, String)>, Error> {
    let Some(members) = value.as_object() else {
        return Err(Error::format(format!("`{METADATA_KEY}` must be an object of strings, found {}", value.kind())));
    };
    members
        .iter()
        .map(|(key, value)| match value.as_str() {
            Some(text) => Ok((key.clone(), text.to_string())),
            None => Err(Error::format(format!("`{METADATA_KEY}` names {} for \"{key}\", not a string", value.kind()))),
        })
        .collect()
}

fn parse_tensor(name: &str, value: &Value, data_len: usize) -> Result<TensorInfo, Error> {
    let Some(members) = value.as_object() else {
        return Err(Error::format(format!("tensor \"{name}\" must be an object, found {}", value.kind())));
    };
    let field = |key: &str| {
        members
            .iter()
            .find(|(member, _)| member == key)
            .map(|(_, value)| value)
            .ok_or_else(|| Error::format(format!("tensor \"{name}\" lacks `{key}`")))
    };

    let dtype = field("dtype")?;
    let Some(dtype_name) = dtype.as_str() else {
        return Err(Error::format(format!("tensor \"{name}\": `dtype` must be a string, found {}", dtype.kind())));
    };
    let Some(dtype) = Dtype::parse(dtype_name) else {
        return Err(Error::format(format!("tensor \"{name}\" has the unknown dtype \"{dtype_name}\"")));
    };

    let shape = non_negative_list(field("shape")?).ok_or_else(|| {
        Error::format(format!("tensor \"{name}\": `shape` must be an array of non-negative integers"))
    })?;

    let offsets = non_negative_list(field("data_offsets")?).filter(|offsets| offsets.len() == 2).ok_or_else(|| {
        Error::format(format!("tensor \"{name}\": `data_offsets` must be an array of two non-negative integers"))
    })?;
    let (begin, end) = (offsets[0], offsets[1]);
    if begin > end || end > data_len {
        return Err(Error::format(format!(
            "tensor \"{name}\" spans bytes [{begin}, {end}) of a data section of {data_len} bytes"
        )));
    }

    let elements = shape.iter().try_fold(1usize, |product, &dimension| product.checked_mul(dimension));
    let expected = elements.and_then(|elements| elements.checked_mul(dtype.element_size()));
    let Some(expected) = expected else {
        return Err(Error::format(format!("tensor \"{name}\": the shape {shape:?} overflows the address space")));
    };
    if expected != end - begin {
        return Err(Error::format(format!(
            "tensor \"{name}\" spans {} bytes, and its shape {shape:?} of {dtype} needs {expected}",
            end - begin
        )));
    }
    Ok(TensorInfo { name: name.to_string(), dtype, shape, begin, end })
}

/// The array of non-negative integers `value` holds, or `None` for anything
/// else.
fn non_negative_list(value: &Value) -> Option<Vec<usize>> {
    value.as_array()?.iter().map(|entry| entry.as_u64().and_then(|number| usize::try_from(number).ok())).collect()
}

/// The tensors in offset order cover the data section once: no overlap, no
/// gap, and the last ends where the section ends.
fn check_layout(tensors: &[TensorInfo], data_len: usize) -> Result<(), Error> {
    let mut order: Vec<&TensorInfo> = tensors.iter().collect();
    order.sort_by_key(|tensor| (tensor.begin, tensor.end));
    let mut covered = 0usize;
    let mut previous: Option<&TensorInfo> = None;
    for tensor in order {
        if tensor.begin < covered {
            let other = previous.expect("a covered byte has a tensor");
            return Err(Error::format(format!(
                "tensor \"{}\" at [{}, {}) overlaps tensor \"{}\" at [{}, {})",
                tensor.name, tensor.begin, tensor.end, other.name, other.begin, other.end
            )));
        }
        if tensor.begin > covered {
            return Err(Error::format(format!(
                "bytes [{covered}, {}) of the data section belong to no tensor",
                tensor.begin
            )));
        }
        covered = tensor.end;
        previous = Some(tensor);
    }
    if covered != data_len {
        return Err(Error::format(format!("the tensors end at byte {covered} and the data section holds {data_len}")));
    }
    Ok(())
}

/// The index of a sharded set: which shard holds each tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Index {
    shards: Vec<String>,
    weight_map: Vec<(String, usize)>,
    total_size: Option<u64>,
}

impl Index {
    /// Reads the index file at `path`; the error names the file.
    pub fn read(path: &Path) -> Result<Index, Error> {
        let value = Value::read_file(path)?;
        Index::from_value(&value).map_err(|error| error.in_file(path))
    }

    /// The index the document `value` describes.
    pub fn from_value(value: &Value) -> Result<Index, Error> {
        let Some(members) = value.as_object() else {
            return Err(Error::format(format!("the index must be an object, found {}", value.kind())));
        };
        let Some(map) = members.iter().find(|(key, _)| key == "weight_map").map(|(_, value)| value) else {
            return Err(Error::missing("the index lacks `weight_map`"));
        };
        let Some(entries) = map.as_object() else {
            return Err(Error::format(format!("`weight_map` must be an object of strings, found {}", map.kind())));
        };
        let mut shards: Vec<String> = Vec::new();
        let mut weight_map = Vec::with_capacity(entries.len());
        for (tensor, shard) in entries {
            let Some(shard) = shard.as_str() else {
                return Err(Error::format(format!(
                    "`weight_map` names {} for tensor \"{tensor}\", not a file name",
                    shard.kind()
                )));
            };
            if shard.is_empty() || shard.contains('/') || shard.contains('\\') {
                return Err(Error::format(format!(
                    "`weight_map` names \"{shard}\" for tensor \"{tensor}\", which is not a plain file name"
                )));
            }
            let index = shards.iter().position(|known| known == shard).unwrap_or_else(|| {
                shards.push(shard.to_string());
                shards.len() - 1
            });
            weight_map.push((tensor.clone(), index));
        }
        let total_size = value.get("metadata").and_then(|metadata| metadata.get("total_size")).and_then(Value::as_u64);
        Ok(Index { shards, weight_map, total_size })
    }

    /// The shard file names, distinct, in the order the map first names
    /// them.
    #[must_use]
    pub fn shards(&self) -> &[String] {
        &self.shards
    }

    /// Every tensor the map names with the position of its shard in
    /// [`Index::shards`], in file order.
    #[must_use]
    pub fn weight_map(&self) -> &[(String, usize)] {
        &self.weight_map
    }

    /// `metadata.total_size`, the tensor bytes of the set, where the index
    /// states it.
    #[must_use]
    pub fn total_size(&self) -> Option<u64> {
        self.total_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Code;

    /// A file with the given header text and data bytes.
    fn file(header: &str, data: &[u8]) -> Vec<u8> {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(data);
        bytes
    }

    fn refuse(header: &str, data: &[u8]) -> String {
        match Header::parse(&file(header, data)) {
            Ok(header) => panic!("accepted {header:?}"),
            Err(error) => {
                assert_eq!(error.code(), Code::Format);
                error.reason().to_string()
            }
        }
    }

    #[test]
    fn every_dtype_round_trips_with_its_size() {
        for dtype in Dtype::ALL {
            assert_eq!(Dtype::parse(dtype.name()), Some(dtype));
            assert!(matches!(dtype.element_size(), 1 | 2 | 4 | 8));
        }
        assert_eq!(Dtype::parse("F4"), None);
        assert_eq!(Dtype::F32.weight(), Some(WeightDtype::F32));
        assert_eq!(Dtype::BF16.weight(), Some(WeightDtype::Bf16));
        assert_eq!(Dtype::I64.weight(), None);
    }

    #[test]
    fn a_header_is_read_with_its_tensors_and_metadata() {
        let text = r#"{"__metadata__": {"format": "pt"}, "b": {"dtype": "F16", "shape": [2, 2], "data_offsets": [4, 12]}, "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}, "s": {"dtype": "BF16", "shape": [], "data_offsets": [12, 14]}}"#;
        let header = Header::parse(&file(text, &[0u8; 14])).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(header.metadata(), [("format".to_string(), "pt".to_string())]);
        assert_eq!(header.tensors().len(), 3);
        assert_eq!(header.tensors()[0].name, "b");
        let s = header.tensor("s").expect("the scalar");
        assert_eq!(s.elements(), 1);
        assert_eq!(s.byte_len(), 2);
        assert_eq!(header.data_start(), PREFIX_BYTES + text.len());
        assert_eq!(header.data_len(), 14);
        assert_eq!(header.tensor("x"), None);
    }

    #[test]
    fn a_damaged_header_is_refused_by_name() {
        let one = r#"{"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}"#;
        assert!(refuse(one, &[0u8; 4]).contains("tensor \"a\" spans bytes [0, 8) of a data section of 4 bytes"));
        let wrong = r#"{"a": {"dtype": "F32", "shape": [3], "data_offsets": [0, 8]}}"#;
        assert!(refuse(wrong, &[0u8; 8]).contains("spans 8 bytes, and its shape [3] of F32 needs 12"));
        let unknown = r#"{"a": {"dtype": "F4", "shape": [2], "data_offsets": [0, 8]}}"#;
        assert_eq!(refuse(unknown, &[0u8; 8]), "tensor \"a\" has the unknown dtype \"F4\"");
        let overlap = r#"{"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}, "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}}"#;
        assert_eq!(refuse(overlap, &[0u8; 12]), "tensor \"b\" at [4, 12) overlaps tensor \"a\" at [0, 8)");
        let gap = r#"{"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}, "b": {"dtype": "F32", "shape": [1], "data_offsets": [8, 12]}}"#;
        assert_eq!(refuse(gap, &[0u8; 12]), "bytes [4, 8) of the data section belong to no tensor");
        let short = r#"{"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}"#;
        assert_eq!(refuse(short, &[0u8; 8]), "the tensors end at byte 4 and the data section holds 8");
        let lacking = r#"{"a": {"dtype": "F32", "shape": [1]}}"#;
        assert_eq!(refuse(lacking, &[0u8; 4]), "tensor \"a\" lacks `data_offsets`");
        let negative = r#"{"a": {"dtype": "F32", "shape": [-1], "data_offsets": [0, 4]}}"#;
        assert!(refuse(negative, &[0u8; 4]).contains("`shape` must be an array of non-negative integers"));
        let meta = r#"{"__metadata__": {"k": 1}}"#;
        assert!(refuse(meta, &[]).contains("not a string"));
        assert!(refuse("[]", &[]).contains("must be an object, found an array"));
        assert!(refuse("{", &[]).starts_with("header:"));
    }

    #[test]
    fn a_truncated_or_empty_file_is_refused() {
        let error = Header::parse(&[]).unwrap_err();
        assert!(error.reason().contains("fewer than the 8-byte header length"), "{error}");
        let error = Header::parse(&1000u64.to_le_bytes()).unwrap_err();
        assert!(error.reason().contains("reaches past the end of the file"), "{error}");
        let error = Header::parse(&u64::MAX.to_le_bytes()).unwrap_err();
        assert!(error.reason().contains("exceeds"), "{error}");
    }

    #[test]
    fn an_index_names_its_shards_once() {
        let text = r#"{"metadata": {"total_size": 20}, "weight_map": {"a": "s1.safetensors", "b": "s2.safetensors", "c": "s1.safetensors"}}"#;
        let index =
            Index::from_value(&Value::parse(text.as_bytes()).expect("json")).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(index.shards(), ["s1.safetensors", "s2.safetensors"]);
        assert_eq!(index.weight_map(), [("a".to_string(), 0), ("b".to_string(), 1), ("c".to_string(), 0)]);
        assert_eq!(index.total_size(), Some(20));

        let error = Index::from_value(&Value::parse(b"{}").expect("json")).unwrap_err();
        assert_eq!(error.code(), Code::Missing);
        let error = Index::from_value(&Value::parse(br#"{"weight_map": {"a": "../x"}}"#).expect("json")).unwrap_err();
        assert_eq!(error.code(), Code::Format);
        assert!(error.reason().contains("not a plain file name"), "{error}");
    }
}

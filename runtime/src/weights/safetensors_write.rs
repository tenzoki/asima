//! The streaming safetensors writer: a file whose every tensor's name, type
//! and shape are known before its first byte is computed, written header
//! first and then tensor by tensor, never holding more than the tensor in
//! hand (layer plan `261115-1524-…`, decision 4: "Its writer computes every
//! output tensor's shape and type from the recipe before the first byte is
//! written, writes the header, and then streams the tensors in header
//! order; it never holds more than one tensor").
//!
//! [`Layout::new`] takes the tensors in the order they will be written and
//! the `__metadata__` strings, places the tensors back to back in that
//! order, and renders the header: the 8-byte little-endian length, then the
//! JSON, padded with spaces to a multiple of 8 bytes so that the data
//! section starts on an 8-byte boundary, as the reference implementation
//! pads it. The file the layout describes passes [`super::safetensors::Header::parse`]:
//! every range lies inside the data section, the ranges cover it once and
//! in order, and each range's length is its shape's. [`Layout::total_len`]
//! is the file's length, known before anything is written, which is what
//! the cache checks free space against and stamps (`crate::cache`).
//!
//! [`Writer`] holds the order: [`Writer::tensor`] takes the next tensor of
//! the layout by name, a tensor out of order or of another length is an
//! internal error naming it, and [`Writer::finish`] refuses a file that
//! lacks a tensor. A tensor's bytes may be handed over in pieces
//! ([`Writer::piece`]), so that a tensor converted on the host is written
//! chunk by chunk.
//!
//! The element alignment inside the data section follows from the order the
//! caller gives: a tensor starts on a multiple of its element size where
//! every tensor before it ends on one, and the layout reports a tensor that
//! does not ([`Layout::misaligned`]); the format allows it, and a reader
//! that copies the bytes, as the MLX path does, does not depend on it.

use std::fmt::Write as _;
use std::io::Write;

use super::safetensors::{Dtype, METADATA_KEY, PREFIX_BYTES};
use crate::error::Error;

/// One tensor of a file to be written: its name, type and shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    /// The name, the header's key.
    pub name: String,
    /// The element type.
    pub dtype: Dtype,
    /// The dimensions; empty for a scalar.
    pub shape: Vec<usize>,
}

impl TensorSpec {
    /// A tensor of `name`, `dtype` and `shape`.
    #[must_use]
    pub fn new(name: impl Into<String>, dtype: Dtype, shape: Vec<usize>) -> TensorSpec {
        TensorSpec { name: name.into(), dtype, shape }
    }

    /// The bytes the tensor spans; a shape that overflows is refused.
    pub fn byte_len(&self) -> Result<usize, Error> {
        self.shape
            .iter()
            .try_fold(self.dtype.element_size(), |product, &dimension| product.checked_mul(dimension))
            .ok_or_else(|| Error::internal(format!("tensor \"{}\": the shape {:?} overflows", self.name, self.shape)))
    }
}

/// Where every tensor of a file lies, and its header, before a byte of data
/// is written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    /// The length prefix and the padded JSON.
    header: Vec<u8>,
    /// The tensors in file order with their `[begin, end)` in the data section.
    tensors: Vec<(TensorSpec, usize, usize)>,
    data_len: usize,
}

impl Layout {
    /// The layout of `tensors`, in this order, with `metadata` as the
    /// header's `__metadata__` strings (empty: none). A name given twice, an
    /// empty name or one equal to `__metadata__` is an internal error.
    pub fn new(tensors: Vec<TensorSpec>, metadata: &[(String, String)]) -> Result<Layout, Error> {
        let mut names: Vec<&str> = tensors.iter().map(|tensor| tensor.name.as_str()).collect();
        names.sort_unstable();
        if let Some([name, _]) = names.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(Error::internal(format!("the file would hold tensor \"{name}\" twice")));
        }
        if let Some(name) = names.iter().find(|name| name.is_empty() || **name == METADATA_KEY) {
            return Err(Error::internal(format!("\"{name}\" is no tensor name a safetensors file can carry")));
        }
        let mut placed = Vec::with_capacity(tensors.len());
        let mut data_len = 0usize;
        for tensor in tensors {
            let end = data_len
                .checked_add(tensor.byte_len()?)
                .ok_or_else(|| Error::internal("the data section overflows the address space"))?;
            placed.push((tensor, data_len, end));
            data_len = end;
        }

        let mut json = String::from("{");
        let mut first = true;
        if !metadata.is_empty() {
            json.push_str(&quoted(METADATA_KEY));
            json.push_str(":{");
            for (index, (key, value)) in metadata.iter().enumerate() {
                if index > 0 {
                    json.push(',');
                }
                json.push_str(&quoted(key));
                json.push(':');
                json.push_str(&quoted(value));
            }
            json.push('}');
            first = false;
        }
        for (tensor, begin, end) in &placed {
            if !first {
                json.push(',');
            }
            first = false;
            let shape: Vec<String> = tensor.shape.iter().map(ToString::to_string).collect();
            let _ = write!(
                json,
                "{}:{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{begin},{end}]}}",
                quoted(&tensor.name),
                tensor.dtype.name(),
                shape.join(",")
            );
        }
        json.push('}');
        // The data section starts on an 8-byte boundary; the padding is
        // blanks, which the JSON reads as whitespace.
        let padded = (PREFIX_BYTES + json.len()).div_ceil(8) * 8 - PREFIX_BYTES;
        let mut header = (padded as u64).to_le_bytes().to_vec();
        header.extend_from_slice(json.as_bytes());
        header.resize(PREFIX_BYTES + padded, b' ');
        Ok(Layout { header, tensors: placed, data_len })
    }

    /// The file's length: the header and the data section.
    #[must_use]
    pub fn total_len(&self) -> u64 {
        (self.header.len() + self.data_len) as u64
    }

    /// The length prefix and the padded JSON, the file's first bytes.
    #[must_use]
    pub fn header(&self) -> &[u8] {
        &self.header
    }

    /// The tensors in file order.
    pub fn tensors(&self) -> impl Iterator<Item = &TensorSpec> {
        self.tensors.iter().map(|(tensor, _, _)| tensor)
    }

    /// The tensors that start on no multiple of their element size, counted
    /// from the file's start (module header).
    pub fn misaligned(&self) -> impl Iterator<Item = &TensorSpec> {
        let start = self.header.len();
        self.tensors
            .iter()
            .filter(move |(tensor, begin, _)| !(start + begin).is_multiple_of(tensor.dtype.element_size()))
            .map(|(tensor, _, _)| tensor)
    }
}

/// The JSON string of `text`, with the escapes RFC 8259 requires: the
/// header's names, and the cache stamp's list of files
/// (`crate::mlx::cache_build`).
#[must_use]
pub fn quoted(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            control if u32::from(control) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(control));
            }
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

/// Writes a file of a [`Layout`]: the header at once, then each tensor in
/// the layout's order.
pub struct Writer<'a> {
    out: &'a mut dyn Write,
    layout: &'a Layout,
    /// The index of the tensor being written, or of the next one.
    next: usize,
    /// The bytes of tensor `next` written so far.
    written: usize,
}

impl<'a> Writer<'a> {
    /// Writes the layout's header to `out` and returns the writer of its
    /// tensors.
    pub fn begin(layout: &'a Layout, out: &'a mut dyn Write) -> Result<Writer<'a>, Error> {
        out.write_all(&layout.header).map_err(|error| Error::io(format!("the write failed: {error}")))?;
        Ok(Writer { out, layout, next: 0, written: 0 })
    }

    /// The tensor the layout places next, the one [`Writer::tensor`] or
    /// [`Writer::piece`] writes; `None` once every tensor is written.
    #[must_use]
    pub fn expected(&self) -> Option<&'a TensorSpec> {
        self.layout.tensors.get(self.next).map(|(tensor, _, _)| tensor)
    }

    /// Writes the whole of tensor `name`, which must be the next of the
    /// layout and not yet begun, from `bytes` of its exact length.
    pub fn tensor(&mut self, name: &str, bytes: &[u8]) -> Result<(), Error> {
        if self.written != 0 {
            return Err(Error::internal(format!("tensor \"{name}\" is begun in pieces and handed over whole")));
        }
        let length = self.check(name)?;
        if bytes.len() != length {
            return Err(Error::internal(format!(
                "tensor \"{name}\" spans {length} bytes in the layout and {} were handed over",
                bytes.len()
            )));
        }
        self.piece(name, bytes)
    }

    /// Writes the next `bytes` of tensor `name`, the next of the layout;
    /// the tensor is complete once its length is reached, and bytes beyond
    /// it are refused.
    pub fn piece(&mut self, name: &str, bytes: &[u8]) -> Result<(), Error> {
        let length = self.check(name)?;
        if self.written + bytes.len() > length {
            return Err(Error::internal(format!(
                "tensor \"{name}\" spans {length} bytes, and {} would be written",
                self.written + bytes.len()
            )));
        }
        self.out.write_all(bytes).map_err(|error| Error::io(format!("the write failed: {error}")))?;
        self.written += bytes.len();
        if self.written == length {
            self.next += 1;
            self.written = 0;
        }
        Ok(())
    }

    /// Checks that every tensor of the layout is written in full.
    pub fn finish(self) -> Result<(), Error> {
        match self.expected() {
            None => Ok(()),
            Some(tensor) => Err(Error::internal(format!(
                "the file ends before tensor \"{}\" is written in full ({} of its bytes)",
                tensor.name, self.written
            ))),
        }
    }

    /// The length of tensor `name` where it is the one due, else the error
    /// naming the one due.
    fn check(&self, name: &str) -> Result<usize, Error> {
        match self.layout.tensors.get(self.next) {
            Some((tensor, begin, end)) if tensor.name == name => Ok(end - begin),
            Some((tensor, _, _)) => {
                Err(Error::internal(format!("tensor \"{name}\" is handed over while \"{}\" is due", tensor.name)))
            }
            None => Err(Error::internal(format!("tensor \"{name}\" is handed over after the last tensor"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::safetensors::Header;

    fn specs() -> Vec<TensorSpec> {
        vec![
            TensorSpec::new("a.weight", Dtype::U32, vec![2, 3]),
            TensorSpec::new("a.global_scale", Dtype::F32, vec![]),
            TensorSpec::new("a.scales", Dtype::U8, vec![2, 3]),
            TensorSpec::new("b \"quoted\"", Dtype::BF16, vec![5]),
        ]
    }

    #[test]
    fn a_written_file_reads_back_with_its_tensors_metadata_and_length() {
        let metadata = vec![("format".to_string(), "mlx".to_string()), ("k".to_string(), "[\"x\"]".to_string())];
        let layout = Layout::new(specs(), &metadata).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(layout.header().len() % 8, 0, "the data section starts on 8 bytes");
        let mut out = Vec::new();
        let mut writer = Writer::begin(&layout, &mut out).unwrap_or_else(|error| panic!("{error}"));
        writer.tensor("a.weight", &[1u8; 24]).unwrap_or_else(|error| panic!("{error}"));
        writer.tensor("a.global_scale", &2.5f32.to_le_bytes()).unwrap_or_else(|error| panic!("{error}"));
        writer.piece("a.scales", &[3u8; 4]).unwrap_or_else(|error| panic!("{error}"));
        writer.piece("a.scales", &[3u8; 2]).unwrap_or_else(|error| panic!("{error}"));
        writer.tensor("b \"quoted\"", &[4u8; 10]).unwrap_or_else(|error| panic!("{error}"));
        writer.finish().unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(out.len() as u64, layout.total_len());

        let header = Header::parse(&out).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(header.metadata(), metadata.as_slice());
        let names: Vec<&str> = header.tensors().iter().map(|tensor| tensor.name.as_str()).collect();
        assert_eq!(names, ["a.weight", "a.global_scale", "a.scales", "b \"quoted\""]);
        let scale = header.tensor("a.global_scale").expect("the scalar");
        assert!(scale.shape.is_empty());
        let start = header.data_start();
        assert_eq!(&out[start + scale.begin..start + scale.end], 2.5f32.to_le_bytes());
        let misaligned: Vec<&str> = layout.misaligned().map(|tensor| tensor.name.as_str()).collect();
        assert_eq!(misaligned, Vec::<&str>::new(), "U32, F32, then 6 U8 bytes and a BF16 at an even offset");
    }

    #[test]
    fn the_writer_holds_the_order_the_lengths_and_the_end() {
        let layout = Layout::new(specs(), &[]).unwrap_or_else(|error| panic!("{error}"));
        let mut out = Vec::new();
        let mut writer = Writer::begin(&layout, &mut out).unwrap_or_else(|error| panic!("{error}"));
        let error = writer.tensor("a.scales", &[0u8; 6]).unwrap_err();
        assert!(error.reason().contains("while \"a.weight\" is due"), "{error}");
        let error = writer.tensor("a.weight", &[0u8; 23]).unwrap_err();
        assert!(error.reason().contains("spans 24 bytes"), "{error}");
        writer.tensor("a.weight", &[0u8; 24]).unwrap_or_else(|error| panic!("{error}"));
        let error = writer.finish().unwrap_err();
        assert!(error.reason().contains("before tensor \"a.global_scale\""), "{error}");

        let twice = vec![TensorSpec::new("x", Dtype::U8, vec![1]), TensorSpec::new("x", Dtype::U8, vec![1])];
        assert!(Layout::new(twice, &[]).unwrap_err().reason().contains("twice"));
        let reserved = vec![TensorSpec::new(METADATA_KEY, Dtype::U8, vec![1])];
        assert!(Layout::new(reserved, &[]).is_err());
    }

    #[test]
    fn a_tensor_after_an_odd_run_of_bytes_is_reported_misaligned() {
        let layout =
            Layout::new(vec![TensorSpec::new("s", Dtype::U8, vec![3]), TensorSpec::new("w", Dtype::U32, vec![1])], &[])
                .unwrap_or_else(|error| panic!("{error}"));
        let misaligned: Vec<&str> = layout.misaligned().map(|tensor| tensor.name.as_str()).collect();
        assert_eq!(misaligned, ["w"]);
    }
}

//! The GPU routines of the runtime, one module per routine of the plan's
//! `### GPU routines` table. Each module owns a shader source under
//! `runtime/gpu/kernels/`, makes the pipeline for one configuration through
//! the library's cache and encodes its dispatch into a [`super::Pass`]; the
//! caller owns the buffers, the pass and the wait.
//!
//! The encoder routines work on a **packed batch**: the token rows of every
//! sequence of a request lie back to back in one buffer, and an extent table
//! of one [`Extent`] per sequence names where each starts and how long it
//! is. No row is padding, so no padded position is ever computed, and the
//! extent table is the only mask there is.

pub mod attention;
pub mod embed;
pub mod gate;
pub mod linear;
pub mod mlp;
pub mod norm;
pub mod pool;
pub mod qlinear;

use super::Error;

/// The element type of the activation buffers a routine reads and writes
/// (`AT` of `common.metal`). Every encoder kernel is instantiated for both;
/// the arithmetic inside is fp32 either way, so the two differ in storage
/// and in the rounding of what is written. The plan starts every model in
/// fp32 and switches fp16 on per model where the closeness test still
/// passes (step 32); the model path makes the choice
/// (`crate::model::encoder_bert::PathOptions`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Precision {
    /// IEEE 754 binary32 activations.
    #[default]
    F32,
    /// IEEE 754 binary16 activations.
    F16,
}

impl Precision {
    /// Both precisions, for the tests.
    pub const ALL: [Precision; 2] = [Precision::F32, Precision::F16];

    /// The size of one activation in bytes.
    #[must_use]
    pub fn size(self) -> usize {
        match self {
            Precision::F32 => 4,
            Precision::F16 => 2,
        }
    }

    /// The suffix of a kernel's host name for this precision: none for
    /// fp32, `_f16` for fp16 (the instantiation macros of the kernel sources).
    #[must_use]
    pub fn suffix(self) -> &'static str {
        match self {
            Precision::F32 => "",
            Precision::F16 => "_f16",
        }
    }

    /// The name in a record or a report.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Precision::F32 => "fp32",
            Precision::F16 => "fp16",
        }
    }
}

/// One sequence of a packed batch: the row of its first token and its
/// length in tokens. The layout is the kernels' `Extent` of `common.metal`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Extent {
    /// The row of the sequence's first token.
    pub start: u32,
    /// The number of tokens; at least one.
    pub length: u32,
}

impl Extent {
    /// The bytes of one extent in the table.
    pub const SIZE: usize = size_of::<Extent>();

    /// Checks a table against the batch it describes: every sequence has at
    /// least one token, lies inside `tokens` rows, and none is longer than
    /// `max_length`. The sequences need not be ordered and may not overlap
    /// for the routines' results to be meaningful, but overlap is the
    /// caller's to rule out: a routine reads what the table says.
    pub fn check_table(extents: &[Extent], tokens: u32, max_length: u32) -> Result<(), Error> {
        for (index, extent) in extents.iter().enumerate() {
            if extent.length == 0 {
                return Err(Error::new(format!("sequence {index} is empty")));
            }
            let end = u64::from(extent.start) + u64::from(extent.length);
            if end > u64::from(tokens) {
                return Err(Error::new(format!("sequence {index} ends at row {end}, the batch holds {tokens} rows")));
            }
            if extent.length > max_length {
                return Err(Error::new(format!(
                    "sequence {index} has {} tokens, the longest allowed is {max_length}",
                    extent.length
                )));
            }
        }
        Ok(())
    }

    /// The extents of sequences of the given lengths, back to back from row 0.
    #[must_use]
    pub fn packed(lengths: &[u32]) -> Vec<Extent> {
        let mut start = 0;
        lengths
            .iter()
            .map(|&length| {
                let extent = Extent { start, length };
                start += length;
                extent
            })
            .collect()
    }
}

/// An operand in a buffer: the buffer and the byte offset of its first element.
#[derive(Debug, Clone, Copy)]
pub struct Operand<'a> {
    /// The buffer that holds the operand.
    pub buffer: &'a super::Buffer,
    /// The byte offset of the first element.
    pub offset: usize,
}

impl<'a> Operand<'a> {
    /// The operand at the start of `buffer`.
    #[must_use]
    pub fn whole(buffer: &'a super::Buffer) -> Self {
        Operand { buffer, offset: 0 }
    }

    /// Checks that `count` elements of `element_size` bytes from the offset on
    /// lie inside the buffer, naming the operand in the error.
    pub(crate) fn check(&self, name: &str, count: usize, element_size: usize) -> Result<(), Error> {
        let needed = count.checked_mul(element_size).and_then(|bytes| bytes.checked_add(self.offset));
        match needed {
            Some(end) if end <= self.buffer.len() => Ok(()),
            _ => Err(Error::new(format!(
                "operand {name} needs {count} elements of {element_size} bytes from offset {}, the buffer holds {} bytes",
                self.offset,
                self.buffer.len()
            ))),
        }
    }

    /// Checks the operand's extent as [`Operand::check`] does, and that its
    /// offset is a multiple of `element_size`.
    pub(crate) fn check_aligned(&self, name: &str, count: usize, element_size: usize) -> Result<(), Error> {
        self.check(name, count, element_size)?;
        if !self.offset.is_multiple_of(element_size) {
            return Err(Error::new(format!(
                "operand {name} starts at offset {}, which is not a multiple of its element size {element_size}",
                self.offset
            )));
        }
        Ok(())
    }
}

/// The elements `rows` rows of `columns` at `stride` span.
pub(crate) fn extent(rows: u32, columns: u32, stride: u32) -> usize {
    if rows == 0 {
        return 0;
    }
    (rows as usize - 1) * stride as usize + columns as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_table_is_checked_against_its_batch() {
        let extents = Extent::packed(&[3, 1, 4]);
        assert_eq!(extents[2], Extent { start: 4, length: 4 });
        assert!(Extent::check_table(&extents, 8, 4).is_ok());
        assert!(Extent::check_table(&extents, 7, 4).is_err(), "the last sequence runs past the batch");
        assert!(Extent::check_table(&extents, 8, 3).is_err(), "a sequence over the longest length");
        assert!(Extent::check_table(&[Extent { start: 0, length: 0 }], 8, 4).is_err(), "an empty sequence");
        assert_eq!(extent(3, 4, 10), 24);
        assert_eq!(extent(0, 4, 10), 0);
    }

    #[test]
    fn a_precision_names_its_size_and_suffix() {
        assert_eq!(Precision::default(), Precision::F32);
        assert_eq!(Precision::F32.size(), 4);
        assert_eq!(Precision::F16.size(), 2);
        assert_eq!(Precision::F32.suffix(), "");
        assert_eq!(Precision::F16.suffix(), "_f16");
        assert_eq!(Precision::F16.name(), "fp16");
    }
}

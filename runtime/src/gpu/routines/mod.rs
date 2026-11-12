//! The GPU routines of the runtime, one module per routine of the plan's
//! `### GPU routines` table. Each module owns a shader source under
//! `runtime/gpu/kernels/`, makes the pipeline for one configuration through
//! the library's cache and encodes its dispatch into a [`super::Pass`]; the
//! caller owns the buffers, the pass and the wait.

pub mod linear;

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
    pub(crate) fn check(&self, name: &str, count: usize, element_size: usize) -> Result<(), super::Error> {
        let needed = count.checked_mul(element_size).and_then(|bytes| bytes.checked_add(self.offset));
        match needed {
            Some(end) if end <= self.buffer.len() => Ok(()),
            _ => Err(super::Error::new(format!(
                "operand {name} needs {count} elements of {element_size} bytes from offset {}, the buffer holds {} bytes",
                self.offset,
                self.buffer.len()
            ))),
        }
    }
}

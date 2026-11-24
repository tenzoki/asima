//! A weight file mapped read-only and, on request, handed to the GPU as a
//! buffer without a copy.
//!
//! `mmap` and `munmap` are declared by hand as `extern "C"`, the way the
//! Metal host module is reached: libSystem is one of Apple's system
//! libraries and every Rust program links it, so no package enters the
//! build. The mapping is private and read-only; nothing writes through it,
//! and the file's pages are read from disk only where something reads them.
//!
//! # The alignment rule
//!
//! Metal wraps memory without a copy only from a page boundary and over
//! whole pages (`mh_buffer_wrap`, `metal_host.h`). A tensor never starts on
//! one: the data section begins after the 8-byte length and the JSON header,
//! and the tensors follow each other inside it. The rule is therefore **one
//! buffer per file**: [`MappedFile::wrap`] wraps the whole mapping once, from
//! its page-aligned start over its length rounded up to whole pages, and a
//! tensor is a byte offset into that buffer, bound with `set_buffer`'s
//! offset, the way every GPU routine already takes an operand
//! ([`crate::gpu::routines::Operand`]). The alternative, one buffer per
//! tensor over the pages the tensor touches, would still need the same
//! offset inside the first page and would make hundreds of buffers per file
//! where one does. The routines require of an offset only that it is a
//! multiple of the element size, and the `linear` routine reads four
//! elements at once only where the offset is a multiple of 16 bytes
//! (`runtime/src/gpu/routines/linear.rs`), so a tensor that the publisher's
//! file lays out at a 4-byte offset is read correctly and, at worst, by
//! single elements.
//!
//! The bytes of the last page beyond the end of the file are zero, as the
//! system fills a partial page, and no tensor reaches them.
//!
//! The one exception to one buffer per file is the cache build, which wraps
//! one tensor's pages at a time ([`MappedFile::wrap_range`],
//! [`WrappedRange`], `# Ranges`), so that it never holds a whole shard as a
//! GPU buffer.

use std::ffi::{c_int, c_void};
use std::fs::File;
use std::marker::PhantomData;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;

use crate::error::Error;
use crate::gpu::{Buffer, Device, page_size};

// <sys/mman.h> of macOS.
const PROT_READ: c_int = 0x01;
const MAP_PRIVATE: c_int = 0x02;
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

unsafe extern "C" {
    fn mmap(
        address: *mut c_void,
        length: usize,
        protection: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(address: *mut c_void, length: usize) -> c_int;
}

/// A file mapped read-only for its whole length, and the GPU buffer over the
/// mapping once [`MappedFile::wrap`] has made it.
#[derive(Debug)]
pub struct MappedFile {
    // Declared before the mapping so that it is dropped first: Metal must
    // not hold a buffer over memory that has been unmapped.
    buffer: Option<Buffer>,
    address: NonNull<u8>,
    length: usize,
    path: PathBuf,
}

// SAFETY: the mapping is read-only and private, so two threads reading it
// share nothing that changes; the buffer is `Send + Sync` by its own rule.
unsafe impl Send for MappedFile {}
unsafe impl Sync for MappedFile {}

impl MappedFile {
    /// Maps the file at `path`. An empty file is refused: there is nothing
    /// to map, and no weight file is empty.
    pub fn open(path: &Path) -> Result<MappedFile, Error> {
        MappedFile::map(path).map_err(|error| error.in_file(path))
    }

    fn map(path: &Path) -> Result<MappedFile, Error> {
        let file = File::open(path).map_err(|error| Error::io(error.to_string()))?;
        let length = file.metadata().map_err(|error| Error::io(error.to_string()))?.len();
        let length = usize::try_from(length)
            .map_err(|_| Error::io(format!("the file holds {length} bytes, more than the address space")))?;
        if length == 0 {
            return Err(Error::format("the file is empty"));
        }
        // SAFETY: a fresh private read-only mapping of a file this process
        // holds open; the system chooses the address.
        let address = unsafe { mmap(std::ptr::null_mut(), length, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        if address == MAP_FAILED {
            return Err(Error::io(format!("mmap failed: {}", std::io::Error::last_os_error())));
        }
        let address = NonNull::new(address.cast::<u8>()).ok_or_else(|| Error::io("mmap returned a null address"))?;
        // The mapping outlives the descriptor: the file is closed here and
        // the pages stay mapped.
        drop(file);
        Ok(MappedFile { buffer: None, address, length, path: path.to_path_buf() })
    }

    /// The file's bytes. A page is read from disk when it is first touched.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: the mapping is readable for `length` bytes while it lives.
        unsafe { std::slice::from_raw_parts(self.address.as_ptr(), self.length) }
    }

    /// The file's length in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.length
    }

    /// Whether the file holds no byte; never, since an empty file is refused.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// The length rounded up to whole pages, which the mapping and the
    /// buffer cover.
    #[must_use]
    pub fn page_length(&self) -> usize {
        self.length.div_ceil(page_size()) * page_size()
    }

    /// The file's path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Wraps the whole mapping as a GPU buffer without a copy; a second
    /// call keeps the first buffer.
    pub fn wrap(&mut self, device: &Device) -> Result<(), Error> {
        if self.buffer.is_some() {
            return Ok(());
        }
        // SAFETY: the mapping is page aligned, as `mmap` guarantees, and
        // `page_length` bytes from it are mapped; the buffer is dropped
        // before the mapping (field order) and the memory is read-only, so
        // no pass may write through it, which the weights' routines never do.
        let buffer = unsafe { device.wrap_buffer(self.address.as_ptr(), self.page_length()) }
            .map_err(|error| Error::io(format!("the GPU did not wrap the mapping: {error}")).in_file(&self.path))?;
        self.buffer = Some(buffer);
        Ok(())
    }

    /// The GPU buffer over the mapping, once wrapped.
    #[must_use]
    pub fn buffer(&self) -> Option<&Buffer> {
        self.buffer.as_ref()
    }

    /// Wraps the whole pages that hold bytes `begin..end` of the file as a
    /// GPU buffer of its own, without a copy, and leaves the rest of the
    /// mapping unwrapped (`# Ranges` below). The buffer borrows the file, so
    /// it is released before the mapping is.
    pub fn wrap_range(&self, device: &Device, begin: usize, end: usize) -> Result<WrappedRange<'_>, Error> {
        if begin >= end || end > self.length {
            return Err(Error::internal(format!(
                "the byte range [{begin}, {end}) is no non-empty range of a file of {} bytes",
                self.length
            ))
            .in_file(&self.path));
        }
        let page = page_size();
        let start = begin / page * page;
        let length = (end - start).div_ceil(page) * page;
        // SAFETY: the mapping is page aligned and `page_length` bytes from it
        // are mapped; `start` is a page boundary and `start + length` lies
        // within `page_length`, since `end <= length`. The buffer borrows
        // `self`, so it is dropped before the mapping, and the memory is
        // read-only, which the routines that take a weight never write.
        let buffer = unsafe { device.wrap_buffer(self.address.as_ptr().add(start), length) }.map_err(|error| {
            Error::io(format!("the GPU did not wrap bytes [{begin}, {end}): {error}")).in_file(&self.path)
        })?;
        Ok(WrappedRange { buffer, offset: begin - start, start, _file: PhantomData })
    }
}

/// The whole pages around one byte range of a mapped file, wrapped as a GPU
/// buffer of their own ([`MappedFile::wrap_range`]).
///
/// # Ranges
///
/// The cache build (`crate::mlx::cache_build`) reads a source of 17 GB one
/// tensor at a time, so it wraps one tensor's pages at a time and never a
/// whole shard: the build's file term is then the largest range it wrapped
/// at once (`crate::weights::budget`, `# The build`), not the shards. The
/// alignment rule is the one above, applied to the range: the buffer starts
/// at the page boundary at or below the range's first byte and covers whole
/// pages, and the range's first byte lies at [`WrappedRange::offset`]
/// inside it.
#[derive(Debug)]
pub struct WrappedRange<'file> {
    buffer: Buffer,
    offset: usize,
    start: usize,
    _file: PhantomData<&'file MappedFile>,
}

impl WrappedRange<'_> {
    /// The buffer over the pages.
    #[must_use]
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// The offset of the range's first byte inside the buffer.
    #[must_use]
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// The file offset of the buffer's first byte, a page boundary.
    #[must_use]
    pub fn start(&self) -> usize {
        self.start
    }

    /// The bytes wrapped, whole pages: what the range adds to the build's
    /// file term while it lives.
    #[must_use]
    pub fn len(&self) -> usize {
        self.buffer.len()
    }

    /// Whether no byte is wrapped; never, since an empty range is refused.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.buffer.is_empty()
    }
}

impl Drop for MappedFile {
    fn drop(&mut self) {
        // The buffer, if any, is already gone: it is declared first.
        // SAFETY: the address and length are those `mmap` returned.
        unsafe { munmap(self.address.as_ptr().cast::<c_void>(), self.length) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Code;

    #[test]
    fn a_file_is_mapped_in_full_and_an_absent_or_empty_one_is_refused() {
        let dir = std::env::temp_dir().join(format!("asirl-mmap-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch directory");
        let path = dir.join("bytes.bin");
        let content: Vec<u8> = (0..70_000u32).map(|i| i as u8).collect();
        std::fs::write(&path, &content).expect("written");
        let mapped = MappedFile::open(&path).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(mapped.len(), content.len());
        assert!(!mapped.is_empty());
        assert_eq!(mapped.bytes(), &content[..]);
        assert_eq!(mapped.page_length() % page_size(), 0);
        assert!(mapped.page_length() >= mapped.len());
        assert_eq!(mapped.path(), path);
        assert!(mapped.buffer().is_none());

        let empty = dir.join("empty.bin");
        std::fs::write(&empty, b"").expect("written");
        let error = MappedFile::open(&empty).unwrap_err();
        assert_eq!(error.code(), Code::Format);
        assert_eq!(error.file(), Some(empty.as_path()));

        let error = MappedFile::open(&dir.join("absent.bin")).unwrap_err();
        assert_eq!(error.code(), Code::Io);
        drop(mapped);
        std::fs::remove_dir_all(&dir).expect("removed");
    }
}

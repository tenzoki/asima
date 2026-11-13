//! The checkpoint archive `torch.save` writes (`pytorch_model.bin` since torch 1.6): a
//! ZIP archive of stored entries, read from its central directory, and its
//! tensors resolved to byte ranges inside the mapped file.
//!
//! # The archive
//!
//! `torch.save` writes a ZIP archive with one directory, `<name>/` (the
//! file's stem, `pytorch_model`), holding `data.pkl` (the state dictionary
//! as a pickle stream, [`super::pickle`]), `data/<key>` (one entry per
//! storage, the raw little-endian elements), `version` (the serialisation
//! format's version, `3`) and, in newer files, `byteorder` (`little`) and
//! `.data/serialization_id`. Every entry is **stored**, never compressed,
//! which is what lets a tensor be read where it lies in the mapping, as a
//! safetensors tensor is; a compressed entry is refused by name with
//! [`Code::Unsupported`](crate::error::Code::Unsupported), the one thing a
//! well-formed archive may hold that this reader does not implement.
//!
//! What the two archives of the model set look like (read on 2026-11-13):
//! every local file header carries the general-purpose flags `0x0808`, so
//! its size fields are zero and the sizes stand in the central directory
//! alone (bit 3, the data descriptor) and the names are UTF-8 (bit 11); the
//! end-of-central-directory record is followed, in both files, by a ZIP64
//! locator and record although neither file nor any field needs 64 bits;
//! and every `data/<key>` entry's local header carries an extra field of
//! id `0x4246` whose length pads the entry's data to a multiple of 64
//! bytes. [`Archive::parse`] reads all of that: the sizes from the central
//! directory, the ZIP64 record when the locator is there, the ZIP64 extra
//! field (id `0x0001`) of a central-directory entry whose 32-bit fields are
//! saturated, and the data offset as the local header's fixed part plus its
//! name and extra lengths, whatever the extra holds. Measured alignment:
//! all 391 storage entries of bge-m3 and all 200 of the named-entity model
//! start at a multiple of 64 bytes.
//!
//! # The tensors
//!
//! [`Checkpoint::parse`] reads the archive, finds the one `*/data.pkl`
//! entry, interprets it ([`super::pickle::parse`]) and resolves every tensor
//! to `<name>/data/<key>`: the entry must exist
//! ([`Code::Missing`](crate::error::Code::Missing) naming the key and the
//! tensor), hold exactly the elements the persistent id states
//! ([`Code::Format`](crate::error::Code::Format)), and the tensor's offset
//! and shape must lie inside it (`Format`). A **storage offset** and a
//! **storage two tensors share** are handled: each tensor is a byte range,
//! and two ranges may overlap or start late. A **stride that is not the
//! row-major one** (a transposed or sliced view saved as such) is refused
//! with `Unsupported` naming the tensor, the shape and the stride: the
//! routines read a weight as one contiguous run, and no file of the model
//! set has such a tensor (both archives: zero non-contiguous tensors, zero
//! storage offsets, zero shared storages). The `byteorder` entry, when it
//! is there, must read `little`; a file without it (the named-entity model's,
//! written by an older torch) is little-endian, as every file torch
//! writes on the machines this project runs on.
//!
//! The result is one [`TensorInfo`] per tensor with `begin` and `end` as
//! **absolute** offsets into the file (the data section of a checkpoint is
//! the whole file, `data_start` 0), so that [`super::Weights`] treats a
//! checkpoint and a safetensors file alike.

use crate::error::Error;

use super::pickle;
use super::safetensors::TensorInfo;

// The signatures and fixed sizes of the ZIP format (APPNOTE 4.3 to 4.5).
const LOCAL_HEADER_SIGNATURE: [u8; 4] = [b'P', b'K', 3, 4];
const CENTRAL_HEADER_SIGNATURE: [u8; 4] = [b'P', b'K', 1, 2];
const END_SIGNATURE: [u8; 4] = [b'P', b'K', 5, 6];
const ZIP64_END_SIGNATURE: [u8; 4] = [b'P', b'K', 6, 6];
const ZIP64_LOCATOR_SIGNATURE: [u8; 4] = [b'P', b'K', 6, 7];
const LOCAL_HEADER_BYTES: usize = 30;
const CENTRAL_HEADER_BYTES: usize = 46;
const END_BYTES: usize = 22;
const ZIP64_END_BYTES: usize = 56;
const ZIP64_LOCATOR_BYTES: usize = 20;
/// The longest archive comment, which bounds the search for the end record.
const MAX_COMMENT_BYTES: usize = u16::MAX as usize;
/// The extra field that carries 64-bit sizes and offsets.
const ZIP64_EXTRA_ID: u16 = 0x0001;
/// The compression method of a stored entry.
const STORED: u16 = 0;
/// The general-purpose flag of an encrypted entry.
const FLAG_ENCRYPTED: u16 = 0x0001;

/// The name of the pickle entry inside the archive's directory.
pub const PICKLE_ENTRY: &str = "data.pkl";
/// The directory of the storage entries inside the archive's directory.
pub const DATA_DIR: &str = "data";
/// The entry naming the serialisation format's version.
pub const VERSION_ENTRY: &str = "version";
/// The entry naming the byte order, in newer files.
pub const BYTEORDER_ENTRY: &str = "byteorder";

/// One stored entry: its name and where its bytes lie in the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// The name, as the central directory spells it.
    pub name: String,
    /// The first byte of the entry's data inside the file.
    pub offset: usize,
    /// The entry's length in bytes.
    pub len: usize,
}

impl Entry {
    /// One past the last byte.
    #[must_use]
    pub fn end(&self) -> usize {
        self.offset + self.len
    }
}

/// The directory of a ZIP archive of stored entries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Archive {
    entries: Vec<Entry>,
}

/// Little-endian fields out of a slice, each read checked against its
/// length by the caller's slicing.
fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    let mut buffer = [0u8; 8];
    buffer.copy_from_slice(&bytes[at..at + 8]);
    u64::from_le_bytes(buffer)
}

/// A 64-bit count or offset of the format as a `usize`, refused when it does
/// not fit the address space.
fn offset(value: u64, what: &str) -> Result<usize, Error> {
    usize::try_from(value).map_err(|_| Error::format(format!("zip: {what} is {value}, beyond the address space")))
}

impl Archive {
    /// Reads the central directory of the archive `file` (the whole file's
    /// bytes) and locates every entry's data; only the directory and each
    /// entry's local header are read (module header).
    pub fn parse(file: &[u8]) -> Result<Archive, Error> {
        let (count, directory_start, directory_len) = Archive::directory(file)?;
        let directory_end = directory_start
            .checked_add(directory_len)
            .filter(|&end| end <= file.len())
            .ok_or_else(|| {
                Error::format(format!(
                    "zip: the central directory spans bytes [{directory_start}, {directory_start} + {directory_len}) of a file of {} bytes",
                    file.len()
                ))
            })?;
        let mut entries = Vec::with_capacity(count.min(1 << 16));
        let mut at = directory_start;
        for index in 0..count {
            let entry = Archive::central_entry(file, &mut at, directory_end, index)?;
            entries.push(entry);
        }
        if at != directory_end {
            return Err(Error::format(format!(
                "zip: the central directory holds {count} entries over {} bytes and states {directory_len}",
                at - directory_start
            )));
        }
        let mut names: Vec<&str> = entries.iter().map(|entry| entry.name.as_str()).collect();
        names.sort_unstable();
        if let Some([first, ..]) = names.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(Error::format(format!("zip: the entry \"{first}\" is in the directory twice")));
        }
        Ok(Archive { entries })
    }

    /// The entry count and the central directory's offset and length, from
    /// the end record or, where a ZIP64 locator precedes it, the ZIP64 end
    /// record.
    fn directory(file: &[u8]) -> Result<(usize, usize, usize), Error> {
        if file.len() < END_BYTES {
            return Err(Error::format(format!(
                "zip: the file holds {} bytes, fewer than the {END_BYTES}-byte end-of-central-directory record",
                file.len()
            )));
        }
        // The record is the last thing in the file but for its comment,
        // whose length it states: the match is the position whose comment
        // length reaches the end exactly.
        let lowest = file.len().saturating_sub(END_BYTES + MAX_COMMENT_BYTES);
        let end_at = (lowest..=file.len() - END_BYTES).rev().find(|&at| {
            file[at..at + 4] == END_SIGNATURE && at + END_BYTES + usize::from(u16_at(file, at + 20)) == file.len()
        });
        let Some(end_at) = end_at else {
            return Err(Error::format(
                "zip: no end-of-central-directory record; the file is not a ZIP archive or is truncated",
            ));
        };
        let end = &file[end_at..end_at + END_BYTES];
        let count = u16_at(end, 10);
        let directory_len = u32_at(end, 12);
        let directory_start = u32_at(end, 16);

        let locator_at = end_at.checked_sub(ZIP64_LOCATOR_BYTES);
        if let Some(locator_at) = locator_at.filter(|&at| file[at..at + 4] == ZIP64_LOCATOR_SIGNATURE) {
            let record_at = offset(u64_at(file, locator_at + 8), "the ZIP64 end record's offset")?;
            if record_at + ZIP64_END_BYTES > locator_at || file[record_at..record_at + 4] != ZIP64_END_SIGNATURE {
                return Err(Error::format(format!(
                    "zip: the ZIP64 locator points at byte {record_at}, where no ZIP64 end record stands"
                )));
            }
            let record = &file[record_at..record_at + ZIP64_END_BYTES];
            let count = offset(u64_at(record, 32), "the entry count")?;
            let directory_len = offset(u64_at(record, 40), "the central directory's length")?;
            let directory_start = offset(u64_at(record, 48), "the central directory's offset")?;
            return Ok((count, directory_start, directory_len));
        }
        if count == u16::MAX || directory_len == u32::MAX || directory_start == u32::MAX {
            return Err(Error::format(
                "zip: the end record saturates a field, which needs the ZIP64 record, and no ZIP64 locator precedes it",
            ));
        }
        Ok((usize::from(count), directory_start as usize, directory_len as usize))
    }

    /// One central-directory entry at `*at`, advanced past it, with its data
    /// located through its local header.
    fn central_entry(file: &[u8], at: &mut usize, directory_end: usize, index: usize) -> Result<Entry, Error> {
        let start = *at;
        if start + CENTRAL_HEADER_BYTES > directory_end || file[start..start + 4] != CENTRAL_HEADER_SIGNATURE {
            return Err(Error::format(format!(
                "zip: central directory entry {index} at byte {start} has no central file header"
            )));
        }
        let header = &file[start..start + CENTRAL_HEADER_BYTES];
        let flags = u16_at(header, 8);
        let method = u16_at(header, 10);
        let mut compressed = u64::from(u32_at(header, 20));
        let mut uncompressed = u64::from(u32_at(header, 24));
        let name_len = usize::from(u16_at(header, 28));
        let extra_len = usize::from(u16_at(header, 30));
        let comment_len = usize::from(u16_at(header, 32));
        let mut local_at = u64::from(u32_at(header, 42));
        let end = start + CENTRAL_HEADER_BYTES + name_len + extra_len + comment_len;
        if end > directory_end {
            return Err(Error::format(format!(
                "zip: central directory entry {index} at byte {start} reaches past the directory's end"
            )));
        }
        let name_start = start + CENTRAL_HEADER_BYTES;
        let name = std::str::from_utf8(&file[name_start..name_start + name_len])
            .map_err(|_| Error::format(format!("zip: the name of central directory entry {index} is not UTF-8")))?
            .to_string();
        *at = end;

        // The ZIP64 extra field carries, in this order, each of the three
        // 64-bit values whose 32-bit field is saturated.
        let extra = &file[name_start + name_len..name_start + name_len + extra_len];
        let mut cursor = 0;
        while cursor + 4 <= extra.len() {
            let id = u16_at(extra, cursor);
            let len = usize::from(u16_at(extra, cursor + 2));
            let field = extra.get(cursor + 4..cursor + 4 + len).ok_or_else(|| {
                Error::format(format!("zip: the extra field 0x{id:04x} of \"{name}\" reaches past the extra data"))
            })?;
            if id == ZIP64_EXTRA_ID {
                let mut taken = 0;
                let mut next = |what: &str| -> Result<u64, Error> {
                    let value = field.get(taken..taken + 8).ok_or_else(|| {
                        Error::format(format!("zip: the ZIP64 extra field of \"{name}\" lacks {what}"))
                    })?;
                    taken += 8;
                    Ok(u64_at(value, 0))
                };
                if uncompressed == u64::from(u32::MAX) {
                    uncompressed = next("the uncompressed size")?;
                }
                if compressed == u64::from(u32::MAX) {
                    compressed = next("the compressed size")?;
                }
                if local_at == u64::from(u32::MAX) {
                    local_at = next("the local header offset")?;
                }
            }
            cursor += 4 + len;
        }

        if flags & FLAG_ENCRYPTED != 0 {
            return Err(Error::unsupported(format!("zip: the entry \"{name}\" is encrypted")));
        }
        if method != STORED {
            return Err(Error::unsupported(format!(
                "zip: the entry \"{name}\" is compressed (method {method}); the reader takes stored entries only, as torch writes them"
            )));
        }
        if compressed != uncompressed {
            return Err(Error::format(format!(
                "zip: the stored entry \"{name}\" states {compressed} compressed and {uncompressed} uncompressed bytes"
            )));
        }
        let len = offset(uncompressed, &format!("the size of \"{name}\""))?;
        let local_at = offset(local_at, &format!("the local header offset of \"{name}\""))?;

        // The local header: its fixed part, then the name and the extra
        // field, whatever the extra holds (torch's alignment padding among
        // it); the data follows. Its size fields are not read: with the
        // data-descriptor flag they are zero.
        if local_at + LOCAL_HEADER_BYTES > file.len() || file[local_at..local_at + 4] != LOCAL_HEADER_SIGNATURE {
            return Err(Error::format(format!(
                "zip: the entry \"{name}\" names a local header at byte {local_at}, where none stands"
            )));
        }
        let local = &file[local_at..local_at + LOCAL_HEADER_BYTES];
        let local_name_len = usize::from(u16_at(local, 26));
        let local_extra_len = usize::from(u16_at(local, 28));
        let data_at = local_at + LOCAL_HEADER_BYTES + local_name_len + local_extra_len;
        let data_end = data_at.checked_add(len).filter(|&end| end <= file.len()).ok_or_else(|| {
            Error::format(format!(
                "zip: the entry \"{name}\" spans bytes [{data_at}, {data_at} + {len}) of a file of {} bytes",
                file.len()
            ))
        })?;
        let local_name = file
            .get(local_at + LOCAL_HEADER_BYTES..local_at + LOCAL_HEADER_BYTES + local_name_len)
            .filter(|_| local_at + LOCAL_HEADER_BYTES + local_name_len <= data_end);
        if local_name != Some(name.as_bytes()) {
            return Err(Error::format(format!(
                "zip: the local header of \"{name}\" at byte {local_at} carries another name"
            )));
        }
        Ok(Entry { name, offset: data_at, len })
    }

    /// Every entry in directory order.
    #[must_use]
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// The entry named `name`, if the archive has it.
    #[must_use]
    pub fn entry(&self, name: &str) -> Option<&Entry> {
        self.entries.iter().find(|entry| entry.name == name)
    }
}

/// A checkpoint archive read: its tensors as byte ranges into the file,
/// and what its `version` and `byteorder` entries say.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Checkpoint {
    /// The archive's directory name, the prefix of every entry.
    pub prefix: String,
    /// The tensors in the dictionary's order, `begin` and `end` absolute.
    pub tensors: Vec<TensorInfo>,
    /// `version` and `byteorder`, where the archive has them.
    pub metadata: Vec<(String, String)>,
}

impl Checkpoint {
    /// Reads the archive `file` as a checkpoint (module header).
    pub fn parse(file: &[u8]) -> Result<Checkpoint, Error> {
        let archive = Archive::parse(file)?;
        let suffix = format!("/{PICKLE_ENTRY}");
        let mut pickles = archive.entries().iter().filter(|entry| entry.name.ends_with(&suffix));
        let Some(pickle_entry) = pickles.next() else {
            return Err(Error::missing(format!("the archive has no entry \"*/{PICKLE_ENTRY}\"")));
        };
        if let Some(second) = pickles.next() {
            return Err(Error::format(format!(
                "the archive holds two state dictionaries, \"{}\" and \"{}\"",
                pickle_entry.name, second.name
            )));
        }
        let prefix = pickle_entry.name[..pickle_entry.name.len() - suffix.len()].to_string();

        let mut metadata = Vec::new();
        for name in [VERSION_ENTRY, BYTEORDER_ENTRY] {
            if let Some(entry) = archive.entry(&format!("{prefix}/{name}")) {
                let text = std::str::from_utf8(&file[entry.offset..entry.end()])
                    .map_err(|_| Error::format(format!("the entry \"{}\" is not UTF-8", entry.name)))?;
                metadata.push((name.to_string(), text.trim().to_string()));
            }
        }
        if let Some((_, order)) = metadata.iter().find(|(name, _)| name == BYTEORDER_ENTRY)
            && order != "little"
        {
            return Err(Error::unsupported(format!(
                "the archive states the byte order \"{order}\"; the runtime reads little-endian files"
            )));
        }

        let descriptions = pickle::parse(&file[pickle_entry.offset..pickle_entry.end()])?;
        let mut tensors = Vec::with_capacity(descriptions.len());
        for tensor in descriptions {
            let name = &tensor.name;
            let dtype = tensor.dtype();
            let size = dtype.element_size();
            let entry_name = format!("{prefix}/{DATA_DIR}/{}", tensor.storage.key);
            let Some(entry) = archive.entry(&entry_name) else {
                return Err(Error::missing(format!(
                    "tensor \"{name}\" names the storage key \"{}\", and the archive has no entry \"{entry_name}\"",
                    tensor.storage.key
                )));
            };
            let storage_bytes = tensor.storage.elements.checked_mul(size).ok_or_else(|| {
                Error::format(format!(
                    "tensor \"{name}\": the storage's {} elements overflow the address space",
                    tensor.storage.elements
                ))
            })?;
            if storage_bytes != entry.len {
                return Err(Error::format(format!(
                    "tensor \"{name}\": the entry \"{entry_name}\" holds {} bytes, and the pickle states {} elements of {dtype} ({storage_bytes} bytes)",
                    entry.len, tensor.storage.elements
                )));
            }
            let Some(elements) = tensor.elements() else {
                return Err(Error::format(format!(
                    "tensor \"{name}\": the shape {:?} overflows the address space",
                    tensor.shape
                )));
            };
            let last = tensor.offset.checked_add(elements);
            if last.is_none_or(|last| last > tensor.storage.elements) {
                return Err(Error::format(format!(
                    "tensor \"{name}\" spans elements [{}, {} + {elements}) of a storage of {} elements",
                    tensor.offset, tensor.offset, tensor.storage.elements
                )));
            }
            if !tensor.is_contiguous() {
                return Err(Error::unsupported(format!(
                    "tensor \"{name}\" has shape {:?} with stride {:?}, not the row-major stride; the runtime reads a tensor as one contiguous run",
                    tensor.shape, tensor.stride
                )));
            }
            let begin = entry.offset + tensor.offset * size;
            tensors.push(TensorInfo {
                name: tensor.name,
                dtype,
                shape: tensor.shape,
                begin,
                end: begin + elements * size,
            });
        }
        Ok(Checkpoint { prefix, tensors, metadata })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Code;

    /// A stored entry for the test's writer.
    struct Stored<'a> {
        name: &'a str,
        data: &'a [u8],
    }

    /// A minimal archive of stored entries, sizes in the local headers, no
    /// ZIP64 record.
    fn archive(entries: &[Stored<'_>]) -> Vec<u8> {
        let mut file = Vec::new();
        let mut central = Vec::new();
        for entry in entries {
            let local_at = file.len() as u32;
            file.extend_from_slice(&LOCAL_HEADER_SIGNATURE);
            file.extend_from_slice(&[20, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            file.extend_from_slice(&0u32.to_le_bytes());
            file.extend_from_slice(&(entry.data.len() as u32).to_le_bytes());
            file.extend_from_slice(&(entry.data.len() as u32).to_le_bytes());
            file.extend_from_slice(&(entry.name.len() as u16).to_le_bytes());
            file.extend_from_slice(&0u16.to_le_bytes());
            file.extend_from_slice(entry.name.as_bytes());
            file.extend_from_slice(entry.data);

            central.extend_from_slice(&CENTRAL_HEADER_SIGNATURE);
            central.extend_from_slice(&[20, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            central.extend_from_slice(&0u32.to_le_bytes());
            central.extend_from_slice(&(entry.data.len() as u32).to_le_bytes());
            central.extend_from_slice(&(entry.data.len() as u32).to_le_bytes());
            central.extend_from_slice(&(entry.name.len() as u16).to_le_bytes());
            central.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            central.extend_from_slice(&local_at.to_le_bytes());
            central.extend_from_slice(entry.name.as_bytes());
        }
        let directory_at = file.len() as u32;
        file.extend_from_slice(&central);
        file.extend_from_slice(&END_SIGNATURE);
        file.extend_from_slice(&[0, 0, 0, 0]);
        file.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        file.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        file.extend_from_slice(&(central.len() as u32).to_le_bytes());
        file.extend_from_slice(&directory_at.to_le_bytes());
        file.extend_from_slice(&0u16.to_le_bytes());
        file
    }

    #[test]
    fn the_directory_is_read_and_every_entry_located() {
        let file = archive(&[Stored { name: "m/a", data: b"hello" }, Stored { name: "m/b", data: &[1, 2, 3] }]);
        let archive = Archive::parse(&file).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(archive.entries().len(), 2);
        let a = archive.entry("m/a").expect("a");
        assert_eq!(&file[a.offset..a.end()], b"hello");
        assert_eq!(a.offset, LOCAL_HEADER_BYTES + 3);
        let b = archive.entry("m/b").expect("b");
        assert_eq!(&file[b.offset..b.end()], &[1, 2, 3]);
        assert!(archive.entry("m/c").is_none());
    }

    #[test]
    fn a_damaged_archive_is_refused_by_reason() {
        let error = Archive::parse(b"PK").unwrap_err();
        assert_eq!(error.code(), Code::Format);
        assert!(error.reason().contains("fewer than the 22-byte"), "{error}");
        let error = Archive::parse(&[0u8; 40]).unwrap_err();
        assert!(error.reason().contains("no end-of-central-directory record"), "{error}");

        let good = archive(&[Stored { name: "m/a", data: b"hello" }]);
        let mut truncated = good.clone();
        truncated.truncate(good.len() - 1);
        let error = Archive::parse(&truncated).unwrap_err();
        assert!(error.reason().contains("no end-of-central-directory record"), "{error}");

        // A directory offset past the end.
        let mut damaged = good.clone();
        let at = good.len() - 6;
        damaged[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        let error = Archive::parse(&damaged).unwrap_err();
        assert!(error.reason().contains("saturates a field"), "{error}");
        damaged[at..at + 4].copy_from_slice(&(good.len() as u32).to_le_bytes());
        let error = Archive::parse(&damaged).unwrap_err();
        assert!(error.reason().contains("central directory spans"), "{error}");

        // The one entry twice.
        let two = archive(&[Stored { name: "m/a", data: b"x" }, Stored { name: "m/a", data: b"y" }]);
        let error = Archive::parse(&two).unwrap_err();
        assert_eq!(error.reason(), "zip: the entry \"m/a\" is in the directory twice");
    }

    #[test]
    fn a_checkpoint_without_a_pickle_is_missing_it() {
        let file = archive(&[Stored { name: "m/version", data: b"3\n" }]);
        let error = Checkpoint::parse(&file).unwrap_err();
        assert_eq!(error.code(), Code::Missing);
        assert!(error.reason().contains("*/data.pkl"), "{error}");
        let file = archive(&[Stored { name: "m/data.pkl", data: b"x" }, Stored { name: "n/data.pkl", data: b"y" }]);
        let error = Checkpoint::parse(&file).unwrap_err();
        assert!(error.reason().contains("two state dictionaries"), "{error}");
        let file = archive(&[
            Stored { name: "m/data.pkl", data: &[0x80, 2, b'}', b'.'] },
            Stored { name: "m/byteorder", data: b"big" },
        ]);
        let error = Checkpoint::parse(&file).unwrap_err();
        assert_eq!(error.code(), Code::Unsupported);
        assert!(error.reason().contains("\"big\""), "{error}");
        let file = archive(&[
            Stored { name: "m/data.pkl", data: &[0x80, 2, b'}', b'.'] },
            Stored { name: "m/version", data: b"3\n" },
        ]);
        let checkpoint = Checkpoint::parse(&file).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(checkpoint.prefix, "m");
        assert_eq!(checkpoint.tensors, []);
        assert_eq!(checkpoint.metadata, [("version".to_string(), "3".to_string())]);
    }
}

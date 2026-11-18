//! The cache: the one directory the caller names, holding every file asirl
//! derives from a model's published weights (the GGUF files of the
//! llama.cpp path, the quantised safetensors files of the MLX path), each
//! written once, keyed by the source's hash, and safe against an
//! interrupted build and against two loads building at once.
//!
//! **The key and the layout.** A file is
//! `<cache_dir>/<model name>-<weights>-<first 12 hex of the source hash>.<extension>`.
//! The source hash is the runtime's own SHA-256 ([`crate::sha256`]) over the
//! published weight files concatenated in index order, so every load of a
//! cached configuration reads the source once. Each file carries a
//! [`Stamp`] in its own metadata under an `asirl.` prefix: the full source
//! hash, the source files' names, the configuration (`weights`), the
//! format's and the quantiser's versions, and its own total length. A load
//! accepts the file at the key's name only when the stamp equals the one it
//! expects and the file's length is the stamped length; anything else is
//! built anew and replaces it (spec C5.2).
//!
//! **A build** takes an advisory lock, `flock` on `<file>.lock` in the same
//! directory, and looks for the file again under the lock, since another
//! load may have built it while this one waited. Then it removes every
//! `<file>.partial-*` the directory holds (under the lock no build is
//! running, so any partial is a killed process's), checks the free space
//! (`statvfs`) against the declared length, writes into
//! `<file>.partial-<pid>`, syncs it (`fsync`), renames it to the final name
//! and syncs the directory. A load accepts only the final name, so an
//! interrupted build leaves nothing accepted, and a second load waits on
//! the lock and then finds the file. The lock file stays: removing it would
//! let a third load lock a new file while a second still holds the old.
//!
//! **The errors**, each naming the directory and the reason, before any
//! byte is written where the check allows it: no directory named and a
//! path that is no directory are [`Code::Argument`](crate::error::Code::Argument);
//! a directory that cannot be written on a miss, free space below the
//! declared length, and a write that meets `ENOSPC` are
//! [`Code::Io`](crate::error::Code::Io), the partial removed. Nothing is
//! quantised into memory instead (C5.10). A hit in a directory that cannot
//! be written loads normally: a hit takes no lock and writes nothing.
//!
//! **The file's format is a value** ([`CachedFormat`]): the GGUF writer of
//! the llama.cpp path here, the safetensors writer of the MLX path from
//! plan step 25. The module returns the opened file and the [`CacheState`]
//! the load reports (C5.9). A load that holds a budget passes its build
//! term ([`Cache::open_or_build_within`]): it is checked on a miss before
//! the build starts, and a build that does not fit is refused unbuilt.
//!
//! The three system calls are hand-written declarations, as the host module
//! calls the system's other functions: `flock(2)`, `statvfs(3)` and
//! `fsync(2)`.

use std::ffi::CString;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::os::raw::{c_char, c_int, c_uint, c_ulong};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::error::Error;
use crate::sha256::Sha256;

/// `LOCK_EX` of `<sys/fcntl.h>`.
const LOCK_EX: c_int = 0x02;

/// `ENOSPC` of `<sys/errno.h>`.
const ENOSPC: i32 = 28;

/// `struct statvfs` of `<sys/statvfs.h>` on macOS: `fsblkcnt_t` and
/// `fsfilcnt_t` are `unsigned int` there.
#[repr(C)]
#[derive(Default)]
#[allow(clippy::struct_field_names, reason = "the fields carry the names of <sys/statvfs.h>")]
struct StatVfs {
    f_bsize: c_ulong,
    f_frsize: c_ulong,
    f_blocks: c_uint,
    f_bfree: c_uint,
    f_bavail: c_uint,
    f_files: c_uint,
    f_ffree: c_uint,
    f_favail: c_uint,
    f_fsid: c_ulong,
    f_flag: c_ulong,
    f_namemax: c_ulong,
}

unsafe extern "C" {
    fn flock(fd: c_int, operation: c_int) -> c_int;
    fn statvfs(path: *const c_char, buf: *mut StatVfs) -> c_int;
    fn fsync(fd: c_int) -> c_int;
}

/// The bytes read from the source per read while it is hashed.
const HASH_CHUNK: usize = 8 << 20;

/// The hex digits of the source hash in a file's name.
pub const KEY_HEX_DIGITS: usize = 12;

/// How a load used the cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CacheState {
    /// The load needed no cached file.
    Unused,
    /// The load found the file and accepted it.
    Hit,
    /// The load built the file.
    Built,
}

impl CacheState {
    /// The number the C interface reports (`ASIRL_CACHE_UNUSED` 0, `HIT`
    /// 1, `BUILT` 2).
    #[must_use]
    pub fn number(self) -> i32 {
        match self {
            CacheState::Unused => 0,
            CacheState::Hit => 1,
            CacheState::Built => 2,
        }
    }
}

/// What a cached file states about itself, under the `asirl.` keys of its
/// metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stamp {
    /// `asirl.source_sha256`: the SHA-256 of the published weight files
    /// in index order, 64 hex digits.
    pub source_sha256: String,
    /// `asirl.source_files`: their names, in that order.
    pub source_files: Vec<String>,
    /// `asirl.weights`: the configuration, for example `f16`.
    pub weights: String,
    /// `asirl.format_version`: the writer's version.
    pub format_version: u32,
    /// `asirl.quantiser_version`: the version of what computed the tensors.
    pub quantiser_version: u32,
    /// `asirl.total_bytes`: the file's own length.
    pub total_bytes: u64,
}

impl Stamp {
    /// The metadata keys of the stamp.
    pub const KEYS: [&str; 6] = [
        "asirl.source_sha256",
        "asirl.source_files",
        "asirl.weights",
        "asirl.format_version",
        "asirl.quantiser_version",
        "asirl.total_bytes",
    ];
}

/// One file format the cache can hold, with the writer that builds the
/// file of one load.
pub trait CachedFormat {
    /// The file name's extension, `gguf` or `safetensors`.
    fn extension(&self) -> &'static str;

    /// The writer's version, stamped and compared.
    fn format_version(&self) -> u32;

    /// The version of the quantiser or cast, stamped and compared.
    fn quantiser_version(&self) -> u32;

    /// The length of the file written with `stamp`. It must not depend on
    /// the value of `stamp.total_bytes`, which the cache fills in from it.
    fn total_len(&self, stamp: &Stamp) -> Result<u64, Error>;

    /// Writes the whole file with `stamp` in its metadata.
    fn write(&self, stamp: &Stamp, out: &mut dyn Write) -> Result<(), Error>;

    /// Reads the stamp of a file at `path`; a file that is no file of the
    /// format, or carries no stamp, is an error.
    fn read_stamp(&self, path: &Path) -> Result<Stamp, Error>;
}

/// What one load asks of the cache.
#[derive(Debug, Clone)]
pub struct Request<'a> {
    /// The model's name, the first part of the file's name.
    pub model_name: &'a str,
    /// The configuration, for example `f16`.
    pub weights: &'a str,
    /// The published weight files in index order.
    pub source_files: &'a [PathBuf],
}

/// The cached file a load opened.
#[derive(Debug)]
pub struct Cached {
    /// The file's path.
    pub path: PathBuf,
    /// The file, open for reading.
    pub file: File,
    /// Whether it was a hit or built.
    pub state: CacheState,
    /// The build's duration in seconds, where the load built it.
    pub build_seconds: Option<f64>,
}

/// The source of the free-space figure a build is checked against.
type FreeSpace = Box<dyn Fn(&Path) -> Result<u64, Error> + Send + Sync>;

/// The cache over one directory.
pub struct Cache {
    dir: PathBuf,
    free_space: FreeSpace,
}

impl std::fmt::Debug for Cache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cache").field("dir", &self.dir).finish_non_exhaustive()
    }
}

impl Cache {
    /// The cache over `dir`, the directory the caller named. Nothing is
    /// checked until a load asks.
    #[must_use]
    pub fn new(dir: &Path) -> Cache {
        Cache { dir: dir.to_path_buf(), free_space: Box::new(available_bytes) }
    }

    /// The cache with another source of the free space: the tests inject a
    /// figure; the runtime reads `statvfs`.
    #[must_use]
    pub fn with_free_space(
        mut self,
        free_space: impl Fn(&Path) -> Result<u64, Error> + Send + Sync + 'static,
    ) -> Cache {
        self.free_space = Box::new(free_space);
        self
    }

    /// The directory.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Opens the file `request` names, building it with `format` where it
    /// is missing or not accepted.
    pub fn open_or_build(&self, request: &Request<'_>, format: &dyn CachedFormat) -> Result<Cached, Error> {
        self.open_or_build_within(request, format, &|| Ok(()))
    }

    /// [`Cache::open_or_build`] with the budget's build term: on a miss,
    /// `admit` runs under the lock before anything is removed or written,
    /// and its error refuses the build with the directory left as it was
    /// (`crate::weights::budget`, `# The build`). A hit never calls it.
    pub fn open_or_build_within(
        &self,
        request: &Request<'_>,
        format: &dyn CachedFormat,
        admit: &dyn Fn() -> Result<(), Error>,
    ) -> Result<Cached, Error> {
        self.check_dir()?;
        let source_sha256 = hash_sources(request.source_files)?;
        let source_files = request
            .source_files
            .iter()
            .map(|path| path.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default())
            .collect();
        let mut stamp = Stamp {
            source_sha256,
            source_files,
            weights: request.weights.to_owned(),
            format_version: format.format_version(),
            quantiser_version: format.quantiser_version(),
            total_bytes: 0,
        };
        stamp.total_bytes = format.total_len(&stamp)?;
        if format.total_len(&stamp)? != stamp.total_bytes {
            return Err(Error::internal("the format's length depends on the stamped length"));
        }
        let name = format!(
            "{}-{}-{}.{}",
            request.model_name,
            request.weights,
            &stamp.source_sha256[..KEY_HEX_DIGITS],
            format.extension()
        );
        let path = self.dir.join(&name);
        if let Some(file) = accepted(&path, &stamp, format) {
            return Ok(Cached { path, file, state: CacheState::Hit, build_seconds: None });
        }
        let lock_path = self.dir.join(format!("{name}.lock"));
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|error| self.unwritable(&error))?;
        // SAFETY: a descriptor this process holds open; the lock is released
        // when `lock` is closed at the end of this function.
        if unsafe { flock(lock.as_raw_fd(), LOCK_EX) } != 0 {
            let error = std::io::Error::last_os_error();
            return Err(Error::io(format!("the cache lock could not be taken: {error}")).in_file(&lock_path));
        }
        if let Some(file) = accepted(&path, &stamp, format) {
            return Ok(Cached { path, file, state: CacheState::Hit, build_seconds: None });
        }
        admit()?;
        let started = Instant::now();
        self.remove_partials(&name)?;
        let free = (self.free_space)(&self.dir)?;
        if free < stamp.total_bytes {
            return Err(Error::io(format!(
                "the cache directory has {free} bytes free and {name} takes {}",
                stamp.total_bytes
            ))
            .in_file(&self.dir));
        }
        let partial = self.dir.join(format!("{name}.partial-{}", std::process::id()));
        if let Err(error) = self.build(&partial, &stamp, format) {
            // The partial is never accepted, and is removed so the disk is left as it was.
            let _ = fs::remove_file(&partial);
            return Err(error);
        }
        fs::rename(&partial, &path).map_err(|error| {
            let _ = fs::remove_file(&partial);
            Error::io(format!("{name} could not be moved into place: {error}")).in_file(&self.dir)
        })?;
        sync_path(&self.dir)?;
        let build_seconds = started.elapsed().as_secs_f64();
        let file = File::open(&path).map_err(|error| Error::io(error.to_string()).in_file(&path))?;
        drop(lock);
        Ok(Cached { path, file, state: CacheState::Built, build_seconds: Some(build_seconds) })
    }

    /// The length the file `request` names will have, before its source is
    /// hashed: the stamp with a placeholder of the hash's 64 digits, which
    /// the file carries as a string of fixed length, so the length is the
    /// built file's. The budget's weight term of a load is read from it
    /// before anything is hashed, built or loaded.
    pub fn expected_len(request: &Request<'_>, format: &dyn CachedFormat) -> Result<u64, Error> {
        let mut stamp = Stamp {
            source_sha256: "0".repeat(64),
            source_files: request
                .source_files
                .iter()
                .map(|path| path.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default())
                .collect(),
            weights: request.weights.to_owned(),
            format_version: format.format_version(),
            quantiser_version: format.quantiser_version(),
            total_bytes: 0,
        };
        stamp.total_bytes = format.total_len(&stamp)?;
        Ok(stamp.total_bytes)
    }

    /// A directory is named and is one.
    fn check_dir(&self) -> Result<(), Error> {
        if self.dir.as_os_str().is_empty() {
            return Err(Error::argument("no cache directory is named, and this configuration needs a cached file"));
        }
        match fs::metadata(&self.dir) {
            Ok(metadata) if metadata.is_dir() => Ok(()),
            Ok(_) => Err(Error::argument("the cache directory is not a directory").in_file(&self.dir)),
            Err(error) => {
                Err(Error::argument(format!("the cache directory cannot be used: {error}")).in_file(&self.dir))
            }
        }
    }

    fn unwritable(&self, error: &std::io::Error) -> Error {
        Error::io(format!("the cache directory cannot be written, and the file is not cached yet: {error}"))
            .in_file(&self.dir)
    }

    /// Removes the partials of `name` a killed build left; the caller holds
    /// the lock.
    fn remove_partials(&self, name: &str) -> Result<(), Error> {
        let prefix = format!("{name}.partial-");
        let entries = fs::read_dir(&self.dir).map_err(|error| Error::io(error.to_string()).in_file(&self.dir))?;
        for entry in entries {
            let entry = entry.map_err(|error| Error::io(error.to_string()).in_file(&self.dir))?;
            if entry.file_name().as_bytes().starts_with(prefix.as_bytes()) {
                fs::remove_file(entry.path()).map_err(|error| {
                    Error::io(format!("a stale partial could not be removed: {error}")).in_file(&entry.path())
                })?;
            }
        }
        Ok(())
    }

    /// Writes the file into `partial` and syncs it.
    fn build(&self, partial: &Path, stamp: &Stamp, format: &dyn CachedFormat) -> Result<(), Error> {
        let file =
            OpenOptions::new().write(true).create_new(true).open(partial).map_err(|error| self.unwritable(&error))?;
        let mut watched = Watched { inner: BufWriter::with_capacity(8 << 20, file), os_error: None };
        let result = format
            .write(stamp, &mut watched)
            .and_then(|()| watched.flush().map_err(|error| Error::io(format!("the write failed: {error}"))));
        if let Err(error) = result {
            if watched.os_error == Some(ENOSPC) {
                return Err(Error::io(format!(
                    "the disk holding the cache directory is full (ENOSPC) while {} was written",
                    partial.display()
                ))
                .in_file(&self.dir));
            }
            return Err(error);
        }
        let file = watched.inner.into_inner().map_err(|error| Error::io(error.to_string()).in_file(partial))?;
        let written = file.metadata().map_err(|error| Error::io(error.to_string()).in_file(partial))?.len();
        if written != stamp.total_bytes {
            return Err(Error::internal(format!(
                "the writer wrote {written} bytes and the file declares {}",
                stamp.total_bytes
            ))
            .in_file(partial));
        }
        sync_file(&file, partial)
    }
}

/// The file at `path`, open, where it carries `stamp` and its length is
/// the stamped one; `None` for a missing file and for one not accepted.
fn accepted(path: &Path, stamp: &Stamp, format: &dyn CachedFormat) -> Option<File> {
    let file = File::open(path).ok()?;
    let length = file.metadata().ok()?.len();
    if length != stamp.total_bytes {
        return None;
    }
    (format.read_stamp(path).ok()? == *stamp).then_some(file)
}

/// The SHA-256 of the files' bytes concatenated in order.
pub fn hash_sources(files: &[PathBuf]) -> Result<String, Error> {
    let mut hash = Sha256::new();
    let mut buffer = vec![0u8; HASH_CHUNK];
    for path in files {
        let mut file = File::open(path).map_err(|error| Error::io(error.to_string()).in_file(path))?;
        loop {
            let read = file.read(&mut buffer).map_err(|error| Error::io(error.to_string()).in_file(path))?;
            if read == 0 {
                break;
            }
            hash.update(&buffer[..read]);
        }
    }
    Ok(hash.finish_hex())
}

/// The bytes available to an unprivileged writer on the file system of
/// `dir`, by `statvfs`.
pub fn available_bytes(dir: &Path) -> Result<u64, Error> {
    let path = CString::new(dir.as_os_str().as_bytes())
        .map_err(|_| Error::argument("the cache directory's path holds a NUL byte").in_file(dir))?;
    let mut stats = StatVfs::default();
    // SAFETY: a NUL-terminated path and a struct of the system's layout.
    if unsafe { statvfs(path.as_ptr(), &raw mut stats) } != 0 {
        let error = std::io::Error::last_os_error();
        return Err(Error::io(format!("statvfs failed: {error}")).in_file(dir));
    }
    Ok(u64::from(stats.f_bavail) * stats.f_frsize)
}

fn sync_file(file: &File, path: &Path) -> Result<(), Error> {
    // SAFETY: a descriptor this process holds open.
    if unsafe { fsync(file.as_raw_fd()) } != 0 {
        let error = std::io::Error::last_os_error();
        return Err(Error::io(format!("fsync failed: {error}")).in_file(path));
    }
    Ok(())
}

/// Syncs a directory, so that a rename in it is durable.
fn sync_path(dir: &Path) -> Result<(), Error> {
    let handle = File::open(dir).map_err(|error| Error::io(error.to_string()).in_file(dir))?;
    sync_file(&handle, dir)
}

/// A writer that keeps the system's error number of a failed write, which
/// the format's error does not carry.
struct Watched<W: Write> {
    inner: W,
    os_error: Option<i32>,
}

impl<W: Write> Write for Watched<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.inner.write(buf).inspect_err(|error| self.os_error = error.raw_os_error())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush().inspect_err(|error| self.os_error = error.raw_os_error())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_states_carry_the_interface_numbers() {
        assert_eq!(CacheState::Unused.number(), 0);
        assert_eq!(CacheState::Hit.number(), 1);
        assert_eq!(CacheState::Built.number(), 2);
    }

    #[test]
    fn statvfs_reports_free_space_of_the_temp_directory() {
        assert!(available_bytes(&std::env::temp_dir()).unwrap() > 0);
    }
}

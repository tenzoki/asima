//! The child of the mapped-buffer probe (`bench/harness/probes/mapped_buffer_probe.py`).
//!
//!     mapped_buffer_probe <file> <gpu-buffer-bytes>
//!
//! It serves one stage per command line on its standard input and answers
//! each with one line: `ok`, then tab-separated `key=value` fields, or `error`,
//! a tab and the message. The parent takes the memory readings between the
//! stages, which is why the program does nothing on its own.
//!
//! Stages, in the order the parent sends them:
//!
//!     open             open the device
//!     map              map <file> read-only, touch no page
//!     wrap             wrap the mapping as a GPU buffer without a copy
//!     gpu_read_mapping a shader reads every word of the mapping
//!     cpu_read_mapping the CPU reads every word of the mapping
//!     alloc            a Metal buffer of <gpu-buffer-bytes> in shared storage
//!     gpu_fill         a shader writes every word of that buffer
//!     cpu_read_alloc   the CPU reads every word of that buffer
//!     quit             end with exit status 0
//!
//! A stage that fails answers `error` and the program goes on, so the parent
//! records the failure and takes the readings it still can; a stage whose
//! precondition failed answers `error` as well. `wrap` is the stage the plan
//! names as the one whose failure is a finding in its own right.

use std::ffi::{c_int, c_void};
use std::fs::File;
use std::io::{self, BufRead, Write};
use std::os::fd::AsRawFd;
use std::process::ExitCode;

use asirl::gpu::{Buffer, Constant, Device, Error, Library, SELFTEST_SOURCE, page_size};

const WORDS_PER_THREAD: u32 = 256;
const THREADGROUP: u32 = 256;
const FILL_STRIDE: u32 = 2_654_435_761;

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

/// A read-only private mapping of a whole file.
struct Mapping {
    address: *mut u8,
    length: usize,
    _file: File,
}

impl Mapping {
    fn open(path: &str) -> io::Result<Mapping> {
        let file = File::open(path)?;
        let length = usize::try_from(file.metadata()?.len()).map_err(|_| io::Error::other("the file is too large"))?;
        if length == 0 {
            return Err(io::Error::other("the file is empty"));
        }
        // SAFETY: a fresh mapping of a file we hold open; the kernel chooses the address.
        let address = unsafe { mmap(std::ptr::null_mut(), length, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        if address == MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Mapping { address: address.cast::<u8>(), length, _file: file })
    }

    /// The length rounded up to whole pages, which is what the mapping covers.
    fn page_length(&self) -> usize {
        self.length.div_ceil(page_size()) * page_size()
    }

    // The address is page aligned, which `mmap` guarantees, so the cast holds.
    #[allow(clippy::cast_ptr_alignment)]
    fn words(&self) -> &[u32] {
        // SAFETY: the mapping is readable for `length` bytes while it lives.
        unsafe { std::slice::from_raw_parts(self.address.cast::<u32>(), self.length / 4) }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: the address and length are those `mmap` returned.
        unsafe { munmap(self.address.cast::<c_void>(), self.length) };
    }
}

/// Reads every word of `buffer` on the GPU and returns the wrapping sum.
fn gpu_sum(device: &Device, library: &Library, buffer: &Buffer, words: u32) -> Result<(u32, f64), Error> {
    let threads = words.div_ceil(WORDS_PER_THREAD).max(1);
    let partials = device.new_buffer(threads as usize * 4)?;
    let pipeline = library.pipeline("sum_u32", &[Constant::U32(1, WORDS_PER_THREAD)])?;
    let mut pass = device.begin_pass()?;
    pass.set_pipeline(pipeline)?;
    pass.set_buffer(0, buffer, 0)?;
    pass.set_buffer(1, &partials, 0)?;
    pass.set_bytes(2, &words)?;
    pass.dispatch_threads((threads, 1, 1), (THREADGROUP.min(threads), 1, 1))?;
    let gpu_seconds = pass.commit()?.wait()?;
    // SAFETY: the pass that wrote the partials has completed.
    let bytes = unsafe { partials.bytes() };
    Ok((cpu_sum_bytes(bytes), gpu_seconds))
}

/// Writes word i of `buffer` as i * `FILL_STRIDE` on the GPU.
fn gpu_fill(device: &Device, library: &Library, buffer: &Buffer, words: u32) -> Result<f64, Error> {
    let pipeline = library.pipeline("fill_u32", &[Constant::U32(0, FILL_STRIDE)])?;
    let mut pass = device.begin_pass()?;
    pass.set_pipeline(pipeline)?;
    pass.set_buffer(0, buffer, 0)?;
    pass.set_bytes(1, &0u32)?;
    pass.set_bytes(2, &words)?;
    pass.dispatch_threads((words, 1, 1), (THREADGROUP, 1, 1))?;
    pass.commit()?.wait()
}

fn cpu_sum(words: &[u32]) -> u32 {
    words.iter().fold(0u32, |sum, word| sum.wrapping_add(*word))
}

fn cpu_sum_bytes(bytes: &[u8]) -> u32 {
    bytes
        .chunks_exact(4)
        .map(|word| u32::from_ne_bytes(word.try_into().expect("four bytes")))
        .fold(0, u32::wrapping_add)
}

fn expected_fill_sum(words: u32) -> u32 {
    (0..words).fold(0u32, |sum, i| sum.wrapping_add(i.wrapping_mul(FILL_STRIDE)))
}

/// What the stages hold between commands.
#[derive(Default)]
struct State {
    device: Option<Device>,
    library: Option<Library>,
    mapping: Option<Mapping>,
    mapped_buffer: Option<Buffer>,
    gpu_checksum_of_mapping: Option<u32>,
    allocated: Option<Buffer>,
}

impl State {
    fn device(&self) -> Result<(&Device, &Library), String> {
        match (&self.device, &self.library) {
            (Some(device), Some(library)) => Ok((device, library)),
            _ => Err("the device is not open".to_string()),
        }
    }

    fn mapping(&self) -> Result<&Mapping, String> {
        self.mapping.as_ref().ok_or_else(|| "the file is not mapped".to_string())
    }

    fn mapping_words(&self) -> Result<u32, String> {
        u32::try_from(self.mapping()?.length / 4).map_err(|_| "the mapping holds more than 2^32 words".to_string())
    }

    fn run(&mut self, stage: &str, path: &str, gpu_buffer_bytes: usize) -> Result<Vec<(String, String)>, String> {
        match stage {
            "open" => {
                let device = Device::open().map_err(|error| error.to_string())?;
                let library = device.compile(SELFTEST_SOURCE).map_err(|error| error.to_string())?;
                let fields = vec![
                    ("device".to_string(), device.name()),
                    ("gpu_family".to_string(), device.gpu_family().to_string()),
                    ("page_size".to_string(), page_size().to_string()),
                ];
                self.device = Some(device);
                self.library = Some(library);
                Ok(fields)
            }
            "map" => {
                let mapping = Mapping::open(path).map_err(|error| format!("mapping {path}: {error}"))?;
                let fields = vec![("bytes".to_string(), mapping.length.to_string())];
                self.mapping = Some(mapping);
                Ok(fields)
            }
            "wrap" => {
                let (device, _) = self.device()?;
                let mapping = self.mapping()?;
                // SAFETY: the mapping outlives the buffer: both live in this
                // state, and the mapping is never dropped before the buffer.
                // The memory is read-only and only read by the GPU.
                let buffer = unsafe { device.wrap_buffer(mapping.address, mapping.page_length()) }
                    .map_err(|error| error.to_string())?;
                let fields = vec![("bytes".to_string(), buffer.len().to_string())];
                self.mapped_buffer = Some(buffer);
                Ok(fields)
            }
            "gpu_read_mapping" => {
                let (device, library) = self.device()?;
                let words = self.mapping_words()?;
                let buffer = self.mapped_buffer.as_ref().ok_or("the mapping is not wrapped")?;
                let (checksum, gpu_seconds) =
                    gpu_sum(device, library, buffer, words).map_err(|error| error.to_string())?;
                self.gpu_checksum_of_mapping = Some(checksum);
                Ok(vec![
                    ("checksum".to_string(), checksum.to_string()),
                    ("gpu_seconds".to_string(), gpu_seconds.to_string()),
                ])
            }
            "cpu_read_mapping" => {
                let checksum = cpu_sum(self.mapping()?.words());
                let mut fields = vec![("checksum".to_string(), checksum.to_string())];
                if let Some(gpu) = self.gpu_checksum_of_mapping {
                    fields.push(("matches_gpu".to_string(), (gpu == checksum).to_string()));
                }
                Ok(fields)
            }
            "alloc" => {
                let (device, _) = self.device()?;
                let buffer = device.new_buffer(gpu_buffer_bytes).map_err(|error| error.to_string())?;
                let fields = vec![("bytes".to_string(), buffer.len().to_string())];
                self.allocated = Some(buffer);
                Ok(fields)
            }
            "gpu_fill" => {
                let (device, library) = self.device()?;
                let buffer = self.allocated.as_ref().ok_or("no buffer is allocated")?;
                let words = u32::try_from(buffer.len() / 4).map_err(|_| "the buffer holds more than 2^32 words")?;
                let gpu_seconds = gpu_fill(device, library, buffer, words).map_err(|error| error.to_string())?;
                Ok(vec![("gpu_seconds".to_string(), gpu_seconds.to_string())])
            }
            "cpu_read_alloc" => {
                let buffer = self.allocated.as_ref().ok_or("no buffer is allocated")?;
                // SAFETY: the fill pass has completed and no other pass runs.
                let checksum = cpu_sum_bytes(unsafe { buffer.bytes() });
                let expected = expected_fill_sum(u32::try_from(buffer.len() / 4).map_err(|_| "too many words")?);
                Ok(vec![
                    ("checksum".to_string(), checksum.to_string()),
                    ("expected".to_string(), expected.to_string()),
                    ("matches_gpu".to_string(), (checksum == expected).to_string()),
                ])
            }
            other => Err(format!("unknown stage {other}")),
        }
    }
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().collect();
    let (path, gpu_buffer_bytes) = match arguments.as_slice() {
        [_, path, bytes] => match bytes.parse::<usize>() {
            Ok(bytes) => (path.clone(), bytes),
            Err(_) => return usage(),
        },
        _ => return usage(),
    };
    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();
    let mut state = State::default();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let command = line.trim();
        if command == "quit" {
            let _ = writeln!(stdout, "ok");
            let _ = stdout.flush();
            break;
        }
        let reply = match state.run(command, &path, gpu_buffer_bytes) {
            Ok(fields) => {
                let mut text = "ok".to_string();
                for (key, value) in fields {
                    text.push('\t');
                    text.push_str(&key);
                    text.push('=');
                    text.push_str(&value);
                }
                text
            }
            Err(message) => format!("error\t{}", message.replace(['\t', '\n'], " ")),
        };
        if writeln!(stdout, "{reply}").and_then(|()| stdout.flush()).is_err() {
            return ExitCode::from(2);
        }
    }
    ExitCode::SUCCESS
}

fn usage() -> ExitCode {
    eprintln!("usage: mapped_buffer_probe <file> <gpu-buffer-bytes>");
    ExitCode::from(2)
}

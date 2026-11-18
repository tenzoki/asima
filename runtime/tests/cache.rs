//! The cache's properties (`asirl::cache`, plan step 10), held with a
//! synthetic format so that no model is needed: a second load is a hit; a
//! changed source byte rebuilds; another `weights` value is another file; a
//! stamp of another version under the same name is rebuilt; a child process
//! killed while it writes leaves a partial that the next load does not
//! accept and replaces; two threads and two processes loading at once build
//! once; a missing directory, no directory named, a read-only directory on
//! a miss, a free-space check that fails (an injected figure) and a writer
//! that fails each return the error naming the location, with no partial
//! left and nothing written outside the directory; a read-only directory on
//! a hit loads.
//!
//! Every test writes into a scratch directory of its own under the system's
//! temporary directory and removes it at the end. The cross-process tests
//! run this binary again as the child: `child_process` does nothing unless
//! `ASIRL_CACHE_CHILD` names its mode.
//!
//! ```text
//! cargo test --offline --release --test cache
//! ```

use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use asirl::Code;
use asirl::cache::{Cache, CacheState, CachedFormat, Request, Stamp};
use asirl::error::Error;

/// The synthetic file: a header of [`HEADER`] bytes holding the stamp as
/// `key=value` lines, then [`PAYLOAD`] bytes.
const HEADER: usize = 1024;
const PAYLOAD: usize = 64 * 1024;
const PIECE: usize = 4096;

/// A synthetic format: counts its builds, may sleep between pieces, may
/// stop half way (to be killed there) or fail half way.
#[derive(Default)]
struct Synthetic {
    builds: AtomicUsize,
    /// Sleep this long after each piece.
    piece_delay: Duration,
    /// After half the payload: create this file and wait to be killed.
    hang_marker: Option<PathBuf>,
    /// After half the payload: fail.
    fail: bool,
    /// Append one line per build to this file (the processes' counter).
    build_log: Option<PathBuf>,
    format_version: u32,
}

impl CachedFormat for Synthetic {
    fn extension(&self) -> &'static str {
        "synth"
    }

    fn format_version(&self) -> u32 {
        self.format_version
    }

    fn quantiser_version(&self) -> u32 {
        7
    }

    fn total_len(&self, _stamp: &Stamp) -> Result<u64, Error> {
        Ok((HEADER + PAYLOAD) as u64)
    }

    fn write(&self, stamp: &Stamp, out: &mut dyn Write) -> Result<(), Error> {
        self.builds.fetch_add(1, Ordering::SeqCst);
        if let Some(log) = &self.build_log {
            let mut file = OpenOptions::new().append(true).create(true).open(log).unwrap();
            writeln!(file, "build {}", std::process::id()).unwrap();
        }
        let io = |error: std::io::Error| Error::io(error.to_string());
        let mut header = format!(
            "SYNTH\nsha={}\nfiles={}\nweights={}\nformat={}\nquantiser={}\ntotal={:020}\n",
            stamp.source_sha256,
            stamp.source_files.join("|"),
            stamp.weights,
            stamp.format_version,
            stamp.quantiser_version,
            stamp.total_bytes
        )
        .into_bytes();
        assert!(header.len() <= HEADER);
        header.resize(HEADER, b'\n');
        out.write_all(&header).map_err(io)?;
        let piece = vec![stamp.source_sha256.as_bytes()[0]; PIECE];
        for index in 0..PAYLOAD / PIECE {
            if index == PAYLOAD / PIECE / 2 {
                if self.fail {
                    return Err(Error::io("the synthetic writer fails half way"));
                }
                if let Some(marker) = &self.hang_marker {
                    out.flush().map_err(io)?;
                    File::create(marker).unwrap();
                    std::thread::sleep(Duration::from_mins(2));
                }
            }
            out.write_all(&piece).map_err(io)?;
            std::thread::sleep(self.piece_delay);
        }
        Ok(())
    }

    fn read_stamp(&self, path: &Path) -> Result<Stamp, Error> {
        let mut header = vec![0u8; HEADER];
        File::open(path)
            .and_then(|mut file| file.read_exact(&mut header))
            .map_err(|error| Error::io(error.to_string()))?;
        let text = String::from_utf8_lossy(&header);
        let mut lines = text.lines();
        if lines.next() != Some("SYNTH") {
            return Err(Error::format("not a synthetic file"));
        }
        let mut field = |key: &str| -> Result<String, Error> {
            let line = lines.next().ok_or_else(|| Error::format("short header"))?;
            line.strip_prefix(&format!("{key}=")).map(str::to_owned).ok_or_else(|| Error::format("bad header"))
        };
        let number = |text: String| text.parse::<u64>().map_err(|_| Error::format("bad number"));
        Ok(Stamp {
            source_sha256: field("sha")?,
            source_files: field("files")?.split('|').map(str::to_owned).collect(),
            weights: field("weights")?,
            format_version: number(field("format")?)? as u32,
            quantiser_version: number(field("quantiser")?)? as u32,
            total_bytes: number(field("total")?)?,
        })
    }
}

/// A scratch directory holding a source file `source.bin` and a cache
/// directory `cache/`; removed, permissions restored, when dropped.
struct Scratch {
    root: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Scratch {
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("asirl-cache-test-{name}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(root.join("cache")).unwrap();
        fs::write(root.join("source.bin"), (0..10_000u32).map(|i| (i % 251) as u8).collect::<Vec<u8>>()).unwrap();
        Scratch { root }
    }

    fn cache_dir(&self) -> PathBuf {
        self.root.join("cache")
    }

    fn sources(&self) -> Vec<PathBuf> {
        vec![self.root.join("source.bin")]
    }

    /// The names of the cache directory's entries.
    fn entries(&self) -> BTreeSet<String> {
        names(&self.cache_dir())
    }

    fn set_read_only(&self, read_only: bool) {
        let mode = if read_only { 0o555 } else { 0o755 };
        fs::set_permissions(self.cache_dir(), fs::Permissions::from_mode(mode)).unwrap();
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        self.set_read_only(false);
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// Whether a file name ends in `.<extension>`; the cache writes the
/// extensions in lower case.
fn has_extension(name: &str, extension: &str) -> bool {
    Path::new(name).extension().is_some_and(|known| known == extension)
}

fn names(dir: &Path) -> BTreeSet<String> {
    fs::read_dir(dir).unwrap().map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned()).collect()
}

fn request<'a>(sources: &'a [PathBuf], weights: &'a str) -> Request<'a> {
    Request { model_name: "synthetic-model", weights, source_files: sources }
}

fn load(cache: &Cache, sources: &[PathBuf], weights: &str, format: &Synthetic) -> Result<(PathBuf, CacheState), Error> {
    cache.open_or_build(&request(sources, weights), format).map(|cached| (cached.path, cached.state))
}

fn partials(scratch: &Scratch) -> Vec<String> {
    scratch.entries().into_iter().filter(|name| name.contains(".partial-")).collect()
}

#[test]
fn a_second_load_is_a_hit() {
    let scratch = Scratch::new("hit");
    let cache = Cache::new(&scratch.cache_dir());
    let format = Synthetic::default();
    let (path, state) = load(&cache, &scratch.sources(), "f16", &format).unwrap();
    assert_eq!(state, CacheState::Built);
    assert_eq!(fs::metadata(&path).unwrap().len(), (HEADER + PAYLOAD) as u64);
    let name = path.file_name().unwrap().to_string_lossy().into_owned();
    assert!(name.starts_with("synthetic-model-f16-") && has_extension(&name, "synth"), "{name}");
    let (again, state) = load(&cache, &scratch.sources(), "f16", &format).unwrap();
    assert_eq!((again, state), (path, CacheState::Hit));
    assert_eq!(format.builds.load(Ordering::SeqCst), 1);
    assert!(partials(&scratch).is_empty());
}

#[test]
fn a_changed_source_byte_rebuilds() {
    let scratch = Scratch::new("changed");
    let cache = Cache::new(&scratch.cache_dir());
    let format = Synthetic::default();
    let (first, _) = load(&cache, &scratch.sources(), "f16", &format).unwrap();
    let source = scratch.root.join("source.bin");
    let mut bytes = fs::read(&source).unwrap();
    bytes[5_000] ^= 1;
    fs::write(&source, bytes).unwrap();
    let (second, state) = load(&cache, &scratch.sources(), "f16", &format).unwrap();
    assert_eq!(state, CacheState::Built);
    assert_ne!(first, second);
    assert_eq!(format.builds.load(Ordering::SeqCst), 2);
}

#[test]
fn another_weights_value_is_another_file() {
    let scratch = Scratch::new("weights");
    let cache = Cache::new(&scratch.cache_dir());
    let format = Synthetic::default();
    let (f16, _) = load(&cache, &scratch.sources(), "f16", &format).unwrap();
    let (q8, state) = load(&cache, &scratch.sources(), "q8_0", &format).unwrap();
    assert_eq!(state, CacheState::Built);
    assert_ne!(f16, q8);
    assert_eq!(load(&cache, &scratch.sources(), "f16", &format).unwrap().1, CacheState::Hit);
}

#[test]
fn a_stamp_of_another_version_under_the_same_name_is_rebuilt() {
    let scratch = Scratch::new("version");
    let cache = Cache::new(&scratch.cache_dir());
    let (old, _) = load(&cache, &scratch.sources(), "f16", &Synthetic::default()).unwrap();
    let newer = Synthetic { format_version: 1, ..Synthetic::default() };
    let (path, state) = load(&cache, &scratch.sources(), "f16", &newer).unwrap();
    assert_eq!((path.clone(), state), (old, CacheState::Built));
    assert_eq!(newer.read_stamp(&path).unwrap().format_version, 1);
}

#[test]
fn a_truncated_file_under_the_final_name_is_not_accepted() {
    let scratch = Scratch::new("truncated");
    let cache = Cache::new(&scratch.cache_dir());
    let format = Synthetic::default();
    let (path, _) = load(&cache, &scratch.sources(), "f16", &format).unwrap();
    let file = OpenOptions::new().write(true).open(&path).unwrap();
    file.set_len((HEADER + PAYLOAD / 2) as u64).unwrap();
    drop(file);
    assert_eq!(load(&cache, &scratch.sources(), "f16", &format).unwrap().1, CacheState::Built);
    assert_eq!(fs::metadata(&path).unwrap().len(), (HEADER + PAYLOAD) as u64);
}

/// The child of the cross-process tests. Modes: `hang` builds and stops
/// half way, `build` builds slowly and prints its state.
#[test]
fn child_process() {
    let Ok(mode) = std::env::var("ASIRL_CACHE_CHILD") else {
        return;
    };
    let dir = PathBuf::from(std::env::var("ASIRL_CACHE_DIR").unwrap());
    let sources = vec![PathBuf::from(std::env::var("ASIRL_CACHE_SOURCE").unwrap())];
    let format = match mode.as_str() {
        "hang" => Synthetic {
            hang_marker: Some(PathBuf::from(std::env::var("ASIRL_CACHE_MARKER").unwrap())),
            ..Synthetic::default()
        },
        "build" => Synthetic {
            piece_delay: Duration::from_millis(20),
            build_log: Some(PathBuf::from(std::env::var("ASIRL_CACHE_LOG").unwrap())),
            ..Synthetic::default()
        },
        other => panic!("unknown child mode {other}"),
    };
    let (_, state) = load(&Cache::new(&dir), &sources, "f16", &format).unwrap();
    println!("ASIRL_CACHE_STATE={state:?}");
}

fn child(scratch: &Scratch, mode: &str) -> Command {
    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args(["--exact", "child_process", "--nocapture", "--test-threads", "1"])
        .env("ASIRL_CACHE_CHILD", mode)
        .env("ASIRL_CACHE_DIR", scratch.cache_dir())
        .env("ASIRL_CACHE_SOURCE", &scratch.sources()[0])
        .env("ASIRL_CACHE_MARKER", scratch.root.join("hanging"))
        .env("ASIRL_CACHE_LOG", scratch.root.join("builds.log"))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    command
}

#[test]
fn a_killed_build_leaves_a_partial_the_next_load_replaces() {
    let scratch = Scratch::new("killed");
    let mut process = child(&scratch, "hang").spawn().unwrap();
    let marker = scratch.root.join("hanging");
    let started = Instant::now();
    while !marker.exists() {
        assert!(started.elapsed() < Duration::from_mins(1), "the child never reached half way");
        std::thread::sleep(Duration::from_millis(10));
    }
    let left = partials(&scratch);
    assert_eq!(left.len(), 1, "{:?}", scratch.entries());
    assert!(!scratch.entries().iter().any(|name| has_extension(name, "synth")), "{:?}", scratch.entries());
    process.kill().unwrap();
    process.wait().unwrap();
    assert_eq!(partials(&scratch), left, "the kill leaves the partial in place");

    let cache = Cache::new(&scratch.cache_dir());
    let format = Synthetic::default();
    let (path, state) = load(&cache, &scratch.sources(), "f16", &format).unwrap();
    assert_eq!(state, CacheState::Built);
    assert!(partials(&scratch).is_empty(), "{:?}", scratch.entries());
    assert_eq!(fs::metadata(&path).unwrap().len(), (HEADER + PAYLOAD) as u64);
    assert_eq!(load(&cache, &scratch.sources(), "f16", &format).unwrap().1, CacheState::Hit);
}

#[test]
fn two_threads_loading_at_once_build_once() {
    let scratch = Scratch::new("threads");
    let format = Arc::new(Synthetic { piece_delay: Duration::from_millis(10), ..Synthetic::default() });
    let barrier = Arc::new(Barrier::new(2));
    let handles: Vec<_> = (0..2)
        .map(|_| {
            let (format, barrier, dir, sources) =
                (Arc::clone(&format), Arc::clone(&barrier), scratch.cache_dir(), scratch.sources());
            std::thread::spawn(move || {
                barrier.wait();
                load(&Cache::new(&dir), &sources, "f16", &format).unwrap()
            })
        })
        .collect();
    let results: Vec<(PathBuf, CacheState)> = handles.into_iter().map(|handle| handle.join().unwrap()).collect();
    assert_eq!(format.builds.load(Ordering::SeqCst), 1);
    let states: BTreeSet<String> = results.iter().map(|(_, state)| format!("{state:?}")).collect();
    assert_eq!(states, BTreeSet::from(["Built".to_owned(), "Hit".to_owned()]));
    assert_eq!(results[0].0, results[1].0);
}

#[test]
fn two_processes_loading_at_once_build_once() {
    let scratch = Scratch::new("processes");
    let processes: Vec<_> = (0..2).map(|_| child(&scratch, "build").spawn().unwrap()).collect();
    let mut states = Vec::new();
    for process in processes {
        let output = process.wait_with_output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success(), "{stdout}\n{}", String::from_utf8_lossy(&output.stderr));
        // libtest prints the line after the test's name, so it is found inside a line.
        let state = stdout.lines().find_map(|line| line.split("ASIRL_CACHE_STATE=").nth(1)).unwrap().trim().to_owned();
        states.push(state);
    }
    states.sort();
    assert_eq!(states, ["Built", "Hit"]);
    let log = fs::read_to_string(scratch.root.join("builds.log")).unwrap();
    assert_eq!(log.lines().count(), 1, "{log}");
}

/// The error names the directory, and neither the directory nor its
/// parent holds a new entry other than the lock file.
fn assert_refused(error: &Error, code: Code, dir: &Path, before: &BTreeSet<String>, scratch: &Scratch) {
    assert_eq!(error.code(), code, "{}", error.reason());
    assert_eq!(error.file(), Some(dir), "{}", error.reason());
    assert_eq!(names(&scratch.root), BTreeSet::from(["cache".to_owned(), "source.bin".to_owned()]));
    let after: BTreeSet<String> = scratch.entries().into_iter().filter(|name| !has_extension(name, "lock")).collect();
    assert_eq!(&after, before);
}

#[test]
fn a_missing_directory_is_refused_naming_it() {
    let scratch = Scratch::new("missing");
    let dir = scratch.root.join("absent");
    let error = load(&Cache::new(&dir), &scratch.sources(), "f16", &Synthetic::default()).unwrap_err();
    assert_refused(&error, Code::Argument, &dir, &BTreeSet::new(), &scratch);
    assert!(!dir.exists());
}

#[test]
fn no_directory_named_is_refused() {
    let scratch = Scratch::new("unnamed");
    let error = load(&Cache::new(Path::new("")), &scratch.sources(), "f16", &Synthetic::default()).unwrap_err();
    assert_eq!(error.code(), Code::Argument);
    assert!(error.reason().contains("no cache directory"), "{}", error.reason());
}

#[test]
fn a_read_only_directory_on_a_miss_is_refused_naming_it() {
    let scratch = Scratch::new("readonly-miss");
    scratch.set_read_only(true);
    let error = load(&Cache::new(&scratch.cache_dir()), &scratch.sources(), "f16", &Synthetic::default()).unwrap_err();
    assert_refused(&error, Code::Io, &scratch.cache_dir(), &BTreeSet::new(), &scratch);
    assert!(error.reason().contains("cannot be written"), "{}", error.reason());
    assert!(scratch.entries().is_empty());
}

#[test]
fn a_read_only_directory_on_a_hit_loads() {
    let scratch = Scratch::new("readonly-hit");
    let format = Synthetic::default();
    load(&Cache::new(&scratch.cache_dir()), &scratch.sources(), "f16", &format).unwrap();
    scratch.set_read_only(true);
    let (_, state) = load(&Cache::new(&scratch.cache_dir()), &scratch.sources(), "f16", &format).unwrap();
    assert_eq!(state, CacheState::Hit);
}

#[test]
fn too_little_free_space_is_refused_naming_the_directory() {
    let scratch = Scratch::new("space");
    let cache = Cache::new(&scratch.cache_dir()).with_free_space(|_| Ok(1000));
    let format = Synthetic::default();
    let error = load(&cache, &scratch.sources(), "f16", &format).unwrap_err();
    assert_refused(&error, Code::Io, &scratch.cache_dir(), &BTreeSet::new(), &scratch);
    assert!(error.reason().contains("1000 bytes free"), "{}", error.reason());
    assert_eq!(format.builds.load(Ordering::SeqCst), 0, "nothing is built");
}

#[test]
fn a_failed_write_leaves_no_partial() {
    let scratch = Scratch::new("fail");
    let format = Synthetic { fail: true, ..Synthetic::default() };
    let error = load(&Cache::new(&scratch.cache_dir()), &scratch.sources(), "f16", &format).unwrap_err();
    assert!(error.reason().contains("half way"), "{}", error.reason());
    assert!(partials(&scratch).is_empty(), "{:?}", scratch.entries());
    assert!(!scratch.entries().iter().any(|name| has_extension(name, "synth")));
}

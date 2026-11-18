//! The checkpoint-archive reader (plan step 36) on archives the test writes
//! and, ignored unless `ASIRL_MODELS` names the models directory, on the two
//! archives of the model set:
//!
//!     ASIRL_MODELS=models cargo test --offline --test weights_torch -- --ignored --nocapture
//!
//! The test has its own writer for both layers: a ZIP writer of stored
//! entries, in the plain form (sizes in the local header, no ZIP64 record)
//! and in the form `torch.save` writes (the data-descriptor flag with zero
//! sizes in the local header, an alignment extra field padding every storage
//! to 64 bytes, a ZIP64 end record and locator), and a pickle writer that
//! emits the opcode sequence `torch.save` emits for a state dictionary, read
//! off the two real files on 2026-11-13 (`pickle.rs`, module header). Each
//! refusal case changes one thing in a well-formed archive and checks the
//! code, the file and the reason.
//!
//! The files go under `CARGO_TARGET_TMPDIR` (`target/tmp`), one directory
//! per test, removed when the test ends.

use std::fs;
use std::path::{Path, PathBuf};

use asirl::config::{Architecture, ModelConfig};
use asirl::error::Code;
use asirl::gpu::{Constant, Device, SELFTEST_SOURCE};
use asirl::weights::budget::{Budget, Need, gib};
use asirl::weights::pickle::StorageType;
use asirl::weights::safetensors::Dtype;
use asirl::weights::{TORCH_FILE, Weights};

/// A scratch directory for one test, empty.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Scratch {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("weights_torch").join(name);
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("the scratch directory");
        Scratch(dir)
    }

    fn archive(&self) -> PathBuf {
        self.0.join(TORCH_FILE)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------
// The pickle writer: protocol 2, the opcodes of a state dictionary.

/// One tensor of the dictionary to write.
#[derive(Clone)]
struct TensorSpec {
    name: String,
    storage: StorageType,
    key: String,
    /// The storage's element count.
    elements: usize,
    offset: usize,
    shape: Vec<usize>,
    stride: Vec<usize>,
    /// Whether the tensor is wrapped in `_rebuild_parameter`.
    parameter: bool,
}

/// Row-major strides of a shape.
fn contiguous(shape: &[usize]) -> Vec<usize> {
    let mut stride = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        stride[i] = stride[i + 1] * shape[i + 1];
    }
    stride
}

fn tensor(name: &str, storage: StorageType, key: &str, shape: &[usize]) -> TensorSpec {
    TensorSpec {
        name: name.to_string(),
        storage,
        key: key.to_string(),
        elements: shape.iter().product(),
        offset: 0,
        shape: shape.to_vec(),
        stride: contiguous(shape),
        parameter: false,
    }
}

struct Pickler {
    bytes: Vec<u8>,
    memo: u32,
}

impl Pickler {
    fn new() -> Pickler {
        Pickler { bytes: vec![0x80, 2], memo: 0 }
    }

    fn op(&mut self, opcode: u8) {
        self.bytes.push(opcode);
    }

    /// `BINPUT` or `LONG_BINPUT`, as the index requires, the way the
    /// reference pickler memoises every value it may refer to again.
    fn put(&mut self) {
        if self.memo < 256 {
            self.bytes.push(b'q');
            self.bytes.push(self.memo as u8);
        } else {
            self.bytes.push(b'r');
            self.bytes.extend_from_slice(&self.memo.to_le_bytes());
        }
        self.memo += 1;
    }

    /// `BINGET` or `LONG_BINGET` of memo `index`.
    fn get(&mut self, index: u32) {
        if index < 256 {
            self.bytes.push(b'h');
            self.bytes.push(index as u8);
        } else {
            self.bytes.push(b'j');
            self.bytes.extend_from_slice(&index.to_le_bytes());
        }
    }

    fn unicode(&mut self, text: &str) {
        self.bytes.push(b'X');
        self.bytes.extend_from_slice(&(text.len() as u32).to_le_bytes());
        self.bytes.extend_from_slice(text.as_bytes());
    }

    fn global(&mut self, module: &str, name: &str) {
        self.bytes.push(b'c');
        self.bytes.extend_from_slice(module.as_bytes());
        self.bytes.push(b'\n');
        self.bytes.extend_from_slice(name.as_bytes());
        self.bytes.push(b'\n');
    }

    /// The smallest integer opcode that holds `value`, as the reference
    /// pickler chooses it.
    fn int(&mut self, value: usize) {
        if value < 256 {
            self.bytes.push(b'K');
            self.bytes.push(value as u8);
        } else if value < 65_536 {
            self.bytes.push(b'M');
            self.bytes.extend_from_slice(&(value as u16).to_le_bytes());
        } else {
            self.bytes.push(b'J');
            self.bytes.extend_from_slice(&i32::try_from(value).expect("a count below 2^31").to_le_bytes());
        }
    }

    /// A value the stream refers to again: emitted and memoised the first
    /// time, fetched from the memo (`BINGET`) after that, as the reference
    /// pickler does with a global or a string it has seen.
    fn memoised(&mut self, memo: &mut Option<u32>, emit: impl FnOnce(&mut Pickler)) {
        if let Some(index) = *memo {
            self.get(index);
        } else {
            emit(self);
            *memo = Some(self.memo);
            self.put();
        }
    }

    /// A tuple of integers: `TUPLE1`–`TUPLE3` for short ones, `MARK` ...
    /// `TUPLE` otherwise, as the reference pickler does.
    fn int_tuple(&mut self, values: &[usize]) {
        match values.len() {
            0 => self.op(b')'),
            n @ 1..=3 => {
                for &value in values {
                    self.int(value);
                }
                self.op(0x84 + n as u8);
            }
            _ => {
                self.op(b'(');
                for &value in values {
                    self.int(value);
                }
                self.op(b't');
            }
        }
        self.put();
    }

    /// The whole state dictionary of `tensors`, in `torch.save`'s shape.
    fn state_dict(tensors: &[TensorSpec]) -> Vec<u8> {
        let mut p = Pickler::new();
        p.op(b'}');
        p.put();
        p.op(b'(');
        let mut rebuild_memo = None;
        let mut ordered_dict_memo = None;
        let mut storage_tag_memo = None;
        for tensor in tensors {
            p.unicode(&tensor.name);
            p.put();
            if tensor.parameter {
                p.global("torch._utils", "_rebuild_parameter");
                p.put();
                p.op(b'(');
            }
            p.memoised(&mut rebuild_memo, |p| p.global("torch._utils", "_rebuild_tensor_v2"));
            p.op(b'(');
            p.op(b'(');
            p.memoised(&mut storage_tag_memo, |p| p.unicode("storage"));
            p.global("torch", tensor.storage.name());
            p.put();
            p.unicode(&tensor.key);
            p.put();
            p.unicode("cpu");
            p.put();
            p.int(tensor.elements);
            p.op(b't');
            p.put();
            p.op(b'Q');
            p.int(tensor.offset);
            p.int_tuple(&tensor.shape);
            p.int_tuple(&tensor.stride);
            p.op(0x89);
            p.memoised(&mut ordered_dict_memo, |p| p.global("collections", "OrderedDict"));
            p.op(b')');
            p.op(b'R');
            p.put();
            p.op(b't');
            p.put();
            p.op(b'R');
            p.put();
            if tensor.parameter {
                p.op(0x89);
                p.op(b'}');
                p.put();
                p.op(b't');
                p.put();
                p.op(b'R');
                p.put();
            }
        }
        p.op(b'u');
        p.op(b'.');
        p.bytes
    }
}

// ---------------------------------------------------------------------------
// The ZIP writer: stored entries, plain or as `torch.save` writes them.

/// How the archive is laid out.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    /// Sizes in the local headers, no extra fields, no ZIP64 record.
    Plain,
    /// The data-descriptor flag with zero sizes in the local header, an
    /// extra field of id `0x4246` padding every entry's data to 64 bytes,
    /// a ZIP64 end record and locator.
    Torch,
}

struct ZipWriter {
    file: Vec<u8>,
    central: Vec<u8>,
    count: u64,
    layout: Layout,
}

impl ZipWriter {
    fn new(layout: Layout) -> ZipWriter {
        ZipWriter { file: Vec::new(), central: Vec::new(), count: 0, layout }
    }

    /// Adds a stored entry; `method` is the compression method the
    /// central directory states (0 for a stored entry), `cd_size` the size
    /// the central directory states where it is to differ from the data.
    fn add_with(&mut self, name: &str, data: &[u8], method: u16, cd_size: Option<u32>) {
        let local_at = self.file.len();
        let torch = self.layout == Layout::Torch;
        // The extra field that pads the data to a multiple of 64 bytes:
        // id 0x4246, length n, n bytes of padding (at least 4 + 0).
        let extra: Vec<u8> = if torch {
            let header_end = local_at + 30 + name.len();
            let mut pad = (64 - (header_end + 4) % 64) % 64;
            let mut extra = Vec::with_capacity(4 + pad);
            extra.extend_from_slice(&0x4246u16.to_le_bytes());
            extra.extend_from_slice(&(pad as u16).to_le_bytes());
            while pad > 0 {
                extra.push(b'F');
                pad -= 1;
            }
            extra
        } else {
            Vec::new()
        };
        let flags: u16 = if torch { 0x0808 } else { 0 };
        let (local_comp, local_uncomp) = if torch { (0u32, 0u32) } else { (data.len() as u32, data.len() as u32) };

        self.file.extend_from_slice(b"PK\x03\x04");
        self.file.extend_from_slice(&[20, 0]);
        self.file.extend_from_slice(&flags.to_le_bytes());
        self.file.extend_from_slice(&method.to_le_bytes());
        self.file.extend_from_slice(&[0, 0, 0, 0]);
        self.file.extend_from_slice(&0u32.to_le_bytes());
        self.file.extend_from_slice(&local_comp.to_le_bytes());
        self.file.extend_from_slice(&local_uncomp.to_le_bytes());
        self.file.extend_from_slice(&(name.len() as u16).to_le_bytes());
        self.file.extend_from_slice(&(extra.len() as u16).to_le_bytes());
        self.file.extend_from_slice(name.as_bytes());
        self.file.extend_from_slice(&extra);
        if torch {
            assert_eq!(self.file.len() % 64, 0, "the writer pads the data to 64 bytes");
        }
        self.file.extend_from_slice(data);
        if torch {
            // The data descriptor the flag announces.
            self.file.extend_from_slice(b"PK\x07\x08");
            self.file.extend_from_slice(&0u32.to_le_bytes());
            self.file.extend_from_slice(&(data.len() as u32).to_le_bytes());
            self.file.extend_from_slice(&(data.len() as u32).to_le_bytes());
        }

        let size = cd_size.unwrap_or(data.len() as u32);
        self.central.extend_from_slice(b"PK\x01\x02");
        self.central.extend_from_slice(&[20, 0, 20, 0]);
        self.central.extend_from_slice(&flags.to_le_bytes());
        self.central.extend_from_slice(&method.to_le_bytes());
        self.central.extend_from_slice(&[0, 0, 0, 0]);
        self.central.extend_from_slice(&0u32.to_le_bytes());
        self.central.extend_from_slice(&size.to_le_bytes());
        self.central.extend_from_slice(&size.to_le_bytes());
        self.central.extend_from_slice(&(name.len() as u16).to_le_bytes());
        self.central.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        self.central.extend_from_slice(&(local_at as u32).to_le_bytes());
        self.central.extend_from_slice(name.as_bytes());
        self.count += 1;
    }

    fn add(&mut self, name: &str, data: &[u8]) {
        self.add_with(name, data, 0, None);
    }

    fn finish(mut self) -> Vec<u8> {
        let directory_at = self.file.len();
        let directory_len = self.central.len();
        self.file.extend_from_slice(&self.central);
        if self.layout == Layout::Torch {
            let record_at = self.file.len();
            self.file.extend_from_slice(b"PK\x06\x06");
            self.file.extend_from_slice(&44u64.to_le_bytes());
            self.file.extend_from_slice(&[45, 0, 45, 0]);
            self.file.extend_from_slice(&0u32.to_le_bytes());
            self.file.extend_from_slice(&0u32.to_le_bytes());
            self.file.extend_from_slice(&self.count.to_le_bytes());
            self.file.extend_from_slice(&self.count.to_le_bytes());
            self.file.extend_from_slice(&(directory_len as u64).to_le_bytes());
            self.file.extend_from_slice(&(directory_at as u64).to_le_bytes());
            self.file.extend_from_slice(b"PK\x06\x07");
            self.file.extend_from_slice(&0u32.to_le_bytes());
            self.file.extend_from_slice(&(record_at as u64).to_le_bytes());
            self.file.extend_from_slice(&1u32.to_le_bytes());
        }
        self.file.extend_from_slice(b"PK\x05\x06");
        self.file.extend_from_slice(&[0, 0, 0, 0]);
        // torch's writer saturates the 16-bit count and the 32-bit fields
        // of the end record when it writes a ZIP64 record; the reader must
        // not read them then.
        let (count, len, at) = if self.layout == Layout::Torch {
            (u16::MAX, u32::MAX, u32::MAX)
        } else {
            (self.count as u16, directory_len as u32, directory_at as u32)
        };
        self.file.extend_from_slice(&count.to_le_bytes());
        self.file.extend_from_slice(&count.to_le_bytes());
        self.file.extend_from_slice(&len.to_le_bytes());
        self.file.extend_from_slice(&at.to_le_bytes());
        self.file.extend_from_slice(&0u16.to_le_bytes());
        self.file
    }
}

/// The bytes of a storage of `elements` elements of `storage`'s type: a
/// counting pattern, so that a tensor's bytes identify it.
fn storage_bytes(storage: StorageType, elements: usize, seed: u8) -> Vec<u8> {
    (0..elements * storage.dtype().element_size()).map(|i| (i as u8).wrapping_mul(7).wrapping_add(seed)).collect()
}

/// A checkpoint archive of `tensors`, with `prefix` as its directory, one
/// storage entry per distinct key, `version` and, for the torch layout,
/// `byteorder`.
fn checkpoint(prefix: &str, tensors: &[TensorSpec], layout: Layout) -> Vec<u8> {
    let mut zip = ZipWriter::new(layout);
    zip.add(&format!("{prefix}/data.pkl"), &Pickler::state_dict(tensors));
    if layout == Layout::Torch {
        zip.add(&format!("{prefix}/byteorder"), b"little");
    }
    let mut written: Vec<&str> = Vec::new();
    for (index, tensor) in tensors.iter().enumerate() {
        if written.contains(&tensor.key.as_str()) {
            continue;
        }
        written.push(&tensor.key);
        zip.add(&format!("{prefix}/data/{}", tensor.key), &storage_bytes(tensor.storage, tensor.elements, index as u8));
    }
    zip.add(&format!("{prefix}/version"), b"3\n");
    zip.finish()
}

fn open(scratch: &Scratch, bytes: &[u8]) -> Weights {
    fs::write(scratch.archive(), bytes).expect("the archive is written");
    Weights::open(&scratch.0).unwrap_or_else(|error| panic!("{error}"))
}

fn refuse(scratch: &Scratch, bytes: &[u8]) -> asirl::Error {
    fs::write(scratch.archive(), bytes).expect("the archive is written");
    match Weights::open(&scratch.0) {
        Ok(weights) => panic!("accepted {} tensors", weights.len()),
        Err(error) => {
            assert_eq!(error.file(), Some(scratch.archive().as_path()), "{error}");
            error
        }
    }
}

/// Two tensors in each of the four dtypes the runtime meets, a scalar and
/// a parameter among them.
fn the_eight() -> Vec<TensorSpec> {
    let mut specs = vec![
        tensor("a.f32", StorageType::Float, "0", &[2, 3]),
        tensor("b.f32", StorageType::Float, "1", &[]),
        tensor("a.f16", StorageType::Half, "2", &[4]),
        tensor("b.f16", StorageType::Half, "3", &[1, 2, 2]),
        tensor("a.bf16", StorageType::BFloat16, "4", &[3, 1]),
        tensor("b.bf16", StorageType::BFloat16, "5", &[5]),
        tensor("a.i64", StorageType::Long, "6", &[1, 7]),
        tensor("b.i64", StorageType::Long, "7", &[2, 2, 2, 2]),
    ];
    specs[0].parameter = true;
    specs
}

#[test]
fn a_state_dictionary_is_read_in_both_layouts_with_every_dtype() {
    for (layout, name) in [(Layout::Plain, "plain"), (Layout::Torch, "torch")] {
        let scratch = Scratch::new(name);
        let specs = the_eight();
        let bytes = checkpoint("pytorch_model", &specs, layout);
        let weights = open(&scratch, &bytes);
        assert_eq!(weights.len(), 8, "{name}");
        assert_eq!(weights.file_bytes(), bytes.len() as u64, "{name}: the archive counts in full");
        assert_eq!(weights.files().collect::<Vec<_>>(), [scratch.archive().as_path()]);
        let metadata: Vec<_> = weights.metadata().collect();
        assert_eq!(metadata.len(), 1);
        let expected: Vec<(String, String)> = match layout {
            Layout::Plain => vec![("version".into(), "3".into())],
            Layout::Torch => vec![("version".into(), "3".into()), ("byteorder".into(), "little".into())],
        };
        assert_eq!(metadata[0].1, expected, "{name}");
        let mut names: Vec<&str> = specs.iter().map(|spec| spec.name.as_str()).collect();
        names.sort_unstable();
        assert_eq!(weights.names().collect::<Vec<_>>(), names, "{name}");

        for (index, spec) in specs.iter().enumerate() {
            let info = weights.describe(&spec.name).expect("described");
            assert_eq!(info.dtype, spec.storage.dtype(), "{name}: {}", spec.name);
            assert_eq!(info.shape, spec.shape, "{name}: {}", spec.name);
            let expected = storage_bytes(spec.storage, spec.elements, index as u8);
            match weights.tensor(&spec.name) {
                Ok(tensor) => {
                    assert_eq!(tensor.bytes(), expected, "{name}: {}", spec.name);
                    assert_eq!(tensor.elements(), spec.elements);
                    assert_eq!(&bytes[tensor.offset()..tensor.offset() + expected.len()], expected);
                    if layout == Layout::Torch {
                        assert_eq!(tensor.offset() % 64, 0, "{name}: {} is 64-byte aligned", spec.name);
                    }
                }
                Err(error) => {
                    assert_eq!(spec.storage, StorageType::Long, "{name}: only I64 is refused as a weight");
                    assert_eq!(error.code(), Code::Unsupported);
                    assert!(error.reason().contains("I64"), "{error}");
                    assert_eq!(&bytes[info.begin..info.end], expected, "{name}: the range is right all the same");
                }
            }
        }
        let error = weights.tensor("absent").unwrap_err();
        assert_eq!(error.code(), Code::Missing);
        assert_eq!(error.file(), Some(scratch.archive().as_path()));
    }
}

#[test]
fn a_storage_offset_and_a_shared_storage_are_byte_ranges() {
    let scratch = Scratch::new("shared");
    let mut first = tensor("first", StorageType::Float, "0", &[2]);
    first.elements = 6;
    let mut second = tensor("second", StorageType::Float, "0", &[3]);
    second.elements = 6;
    second.offset = 2;
    let mut tail = tensor("tail", StorageType::Float, "0", &[1]);
    tail.elements = 6;
    tail.offset = 5;
    let bytes = checkpoint("m", &[first, second, tail], Layout::Plain);
    let weights = open(&scratch, &bytes);
    let storage = storage_bytes(StorageType::Float, 6, 0);
    assert_eq!(weights.tensor("first").expect("first").bytes(), &storage[..8]);
    assert_eq!(weights.tensor("second").expect("second").bytes(), &storage[8..20]);
    assert_eq!(weights.tensor("tail").expect("tail").bytes(), &storage[20..24]);
    assert_eq!(
        weights.tensor("second").expect("second").offset(),
        weights.tensor("first").expect("first").offset() + 8
    );

    let mut over = tensor("over", StorageType::Float, "0", &[4]);
    over.elements = 6;
    over.offset = 3;
    let error = refuse(&scratch, &checkpoint("m", &[over], Layout::Plain));
    assert_eq!(error.code(), Code::Format);
    assert_eq!(error.reason(), "tensor \"over\" spans elements [3, 3 + 4) of a storage of 6 elements");
}

#[test]
fn what_the_reader_does_not_interpret_is_refused_by_name() {
    let scratch = Scratch::new("refused");
    let good = the_eight();

    // A compressed entry.
    let mut zip = ZipWriter::new(Layout::Plain);
    zip.add("m/data.pkl", &Pickler::state_dict(&good[..1]));
    zip.add_with("m/data/0", &storage_bytes(StorageType::Float, 6, 0), 8, None);
    let error = refuse(&scratch, &zip.finish());
    assert_eq!(error.code(), Code::Unsupported);
    assert_eq!(
        error.reason(),
        "zip: the entry \"m/data/0\" is compressed (method 8); the reader takes stored entries only, as torch writes them"
    );

    // A global outside the set, where _rebuild_tensor_v2 stands.
    let pickle = Pickler::state_dict(&good[1..2]);
    let needle = b"torch._utils\n_rebuild_tensor_v2\n";
    let at = pickle.windows(needle.len()).position(|window| window == needle).expect("the global");
    let mut altered = pickle[..at].to_vec();
    altered.extend_from_slice(b"torch._utils\n_rebuild_tensor_v3\n");
    altered.extend_from_slice(&pickle[at + needle.len()..]);
    let mut zip = ZipWriter::new(Layout::Plain);
    zip.add("m/data.pkl", &altered);
    zip.add("m/data/1", &storage_bytes(StorageType::Float, 1, 1));
    let error = refuse(&scratch, &zip.finish());
    assert_eq!(error.code(), Code::Format);
    assert!(
        error.reason().starts_with(&format!(
            "pickle: GLOBAL at byte {} names torch._utils._rebuild_tensor_v3, which a state dictionary does not use",
            at - 1
        )),
        "{error}"
    );

    // An opcode outside the set: EMPTY_LIST where EMPTY_DICT stands.
    let mut altered = Pickler::state_dict(&good[1..2]);
    assert_eq!(altered[2], b'}');
    altered[2] = b']';
    let mut zip = ZipWriter::new(Layout::Plain);
    zip.add("m/data.pkl", &altered);
    zip.add("m/data/1", &storage_bytes(StorageType::Float, 1, 1));
    let error = refuse(&scratch, &zip.finish());
    assert_eq!(error.code(), Code::Format);
    assert_eq!(error.reason(), "pickle: opcode 0x5d (EMPTY_LIST) at byte 2 is outside the set a state dictionary uses");

    // A storage key with no entry.
    let mut zip = ZipWriter::new(Layout::Plain);
    zip.add("m/data.pkl", &Pickler::state_dict(&good[1..2]));
    zip.add("m/data/9", &storage_bytes(StorageType::Float, 1, 1));
    let error = refuse(&scratch, &zip.finish());
    assert_eq!(error.code(), Code::Missing);
    assert_eq!(
        error.reason(),
        "tensor \"b.f32\" names the storage key \"1\", and the archive has no entry \"m/data/1\""
    );

    // A shape whose product exceeds the storage.
    let mut wide = tensor("wide", StorageType::Half, "0", &[3, 3]);
    wide.elements = 4;
    let error = refuse(&scratch, &checkpoint("m", &[wide], Layout::Plain));
    assert_eq!(error.code(), Code::Format);
    assert_eq!(error.reason(), "tensor \"wide\" spans elements [0, 0 + 9) of a storage of 4 elements");

    // A storage entry whose length is not the pickle's element count.
    let mut zip = ZipWriter::new(Layout::Plain);
    zip.add("m/data.pkl", &Pickler::state_dict(&good[2..3]));
    zip.add("m/data/2", &[0u8; 6]);
    let error = refuse(&scratch, &zip.finish());
    assert_eq!(error.code(), Code::Format);
    assert_eq!(
        error.reason(),
        "tensor \"a.f16\": the entry \"m/data/2\" holds 6 bytes, and the pickle states 4 elements of F16 (8 bytes)"
    );

    // A non-contiguous stride.
    let mut transposed = tensor("t", StorageType::Float, "0", &[2, 3]);
    transposed.stride = vec![1, 2];
    let error = refuse(&scratch, &checkpoint("m", &[transposed], Layout::Plain));
    assert_eq!(error.code(), Code::Unsupported);
    assert_eq!(
        error.reason(),
        "tensor \"t\" has shape [2, 3] with stride [1, 2], not the row-major stride; the runtime reads a tensor as one contiguous run"
    );

    // A truncated archive: the end record is gone.
    let whole = checkpoint("m", &good, Layout::Torch);
    let error = refuse(&scratch, &whole[..whole.len() - 10]);
    assert_eq!(error.code(), Code::Format);
    assert!(error.reason().contains("no end-of-central-directory record"), "{error}");

    // A central directory that states more bytes than the entry has.
    let mut zip = ZipWriter::new(Layout::Plain);
    zip.add("m/data.pkl", &Pickler::state_dict(&good[1..2]));
    zip.add_with("m/data/1", &storage_bytes(StorageType::Float, 1, 1), 0, Some(1 << 20));
    let error = refuse(&scratch, &zip.finish());
    assert_eq!(error.code(), Code::Format);
    assert!(error.reason().starts_with("zip: the entry \"m/data/1\" spans bytes"), "{error}");

    // No pickle at all, and an empty file.
    let mut zip = ZipWriter::new(Layout::Plain);
    zip.add("m/version", b"3\n");
    let error = refuse(&scratch, &zip.finish());
    assert_eq!(error.code(), Code::Missing);
    assert_eq!(error.reason(), "the archive has no entry \"*/data.pkl\"");
    let error = refuse(&scratch, b"");
    assert_eq!(error.code(), Code::Format);
    assert_eq!(error.reason(), "the file is empty");
}

#[test]
fn a_directory_with_no_weight_file_names_all_three() {
    let scratch = Scratch::new("none");
    let error = Weights::open(&scratch.0).unwrap_err();
    assert_eq!(error.code(), Code::Missing);
    assert_eq!(
        error.reason(),
        "the directory holds none of model.safetensors, model.safetensors.index.json and pytorch_model.bin"
    );
}

// ---------------------------------------------------------------------------
// The two archives of the model set.

/// The models directory `ASIRL_MODELS` names, read from the workspace root.
fn models_root() -> PathBuf {
    let root = PathBuf::from(std::env::var_os("ASIRL_MODELS").expect("ASIRL_MODELS names the models directory"));
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("the crate lies in the workspace").join(root)
}

/// The two models that publish a checkpoint archive, with the prefix their
/// tensor names carry and the dtype of their tables.
const ARCHIVE_MODELS: [(&str, &str, Dtype); 2] =
    [("bge-m3", "", Dtype::F32), ("xlm-roberta-base-mapa_coarse-ner", "roberta.", Dtype::BF16)];

#[test]
#[ignore = "needs the downloaded models; run with ASIRL_MODELS=models and --ignored"]
fn the_two_archives_of_the_model_set_are_read_against_their_configuration() {
    const GIB: u64 = 1 << 30;
    let device = Device::open().expect("a Metal device");
    let library = device.compile(SELFTEST_SOURCE).expect("the self-test shaders");
    let machine = Budget::of_machine().unwrap_or_else(|error| panic!("{error}"));
    for (model, prefix, table_dtype) in ARCHIVE_MODELS {
        let dir = models_root().join(model);
        assert!(dir.join(TORCH_FILE).is_file(), "{}: no {TORCH_FILE}", dir.display());
        let started = std::time::Instant::now();
        let mut weights = Weights::open(&dir).unwrap_or_else(|error| panic!("{error}"));
        let opened = started.elapsed();
        let config = ModelConfig::read(&dir).unwrap_or_else(|error| panic!("{error}"));
        let Architecture::XlmRoberta(encoder) = &config.architecture else {
            panic!("{model}: not XLM-RoBERTa");
        };

        // Shapes against config.json.
        let describe = |name: &str| {
            weights.describe(&format!("{prefix}{name}")).unwrap_or_else(|| panic!("{model}: no tensor {prefix}{name}"))
        };
        let word = describe("embeddings.word_embeddings.weight");
        assert_eq!(word.shape, [encoder.vocab_size, encoder.hidden_size], "{model}");
        assert_eq!(word.dtype, table_dtype, "{model}");
        let position = describe("embeddings.position_embeddings.weight");
        assert_eq!(position.shape, [encoder.max_position_embeddings, encoder.hidden_size], "{model}");
        let types = describe("embeddings.token_type_embeddings.weight");
        assert_eq!(types.shape, [encoder.type_vocab_size, encoder.hidden_size], "{model}");
        for layer in 0..encoder.num_hidden_layers {
            let at = |suffix: &str| describe(&format!("encoder.layer.{layer}.{suffix}"));
            assert_eq!(at("attention.self.query.weight").shape, [encoder.hidden_size, encoder.hidden_size]);
            assert_eq!(at("intermediate.dense.weight").shape, [encoder.intermediate_size, encoder.hidden_size]);
            assert_eq!(at("output.dense.weight").shape, [encoder.hidden_size, encoder.intermediate_size]);
            assert_eq!(at("output.LayerNorm.weight").shape, [encoder.hidden_size]);
            assert_eq!(at("output.LayerNorm.weight").dtype, table_dtype, "{model}: norms share the table dtype");
        }
        assert!(
            weights
                .describe(&format!("{prefix}encoder.layer.{}.output.dense.weight", encoder.num_hidden_layers))
                .is_none(),
            "{model}: no layer beyond the configuration's"
        );

        // Every tensor: dtype, alignment, element size.
        let mut dtypes: Vec<Dtype> = Vec::new();
        let (mut aligned_16, mut aligned_64, mut weights_taken, mut other) = (0usize, 0usize, 0usize, Vec::new());
        for name in weights.names() {
            let info = weights.describe(name).expect("listed");
            if !dtypes.contains(&info.dtype) {
                dtypes.push(info.dtype);
            }
            assert_eq!(info.byte_len(), info.elements() * info.dtype.element_size(), "{model}: {name}");
            match weights.tensor(name) {
                Ok(tensor) => {
                    weights_taken += 1;
                    assert_eq!(tensor.offset() % tensor.dtype().element_size(), 0, "{model}: {name}");
                    aligned_16 += usize::from(tensor.offset() % 16 == 0);
                    aligned_64 += usize::from(tensor.offset() % 64 == 0);
                }
                Err(error) => {
                    assert_eq!(error.code(), Code::Unsupported, "{error}");
                    other.push(format!("{name} ({})", info.dtype));
                }
            }
        }
        let metadata: Vec<_> = weights.metadata().map(|(_, pairs)| pairs.to_vec()).collect();
        println!(
            "{model}: {} tensors ({weights_taken} weights, {aligned_16} at 16-byte offsets, {aligned_64} at 64-byte offsets, {} other: {}), dtypes {:?}, metadata {:?}, directory and pickle read in {:.1} ms",
            weights.len(),
            other.len(),
            other.join(", "),
            dtypes.iter().map(ToString::to_string).collect::<Vec<_>>(),
            metadata,
            opened.as_secs_f64() * 1000.0
        );
        assert_eq!(aligned_16, weights_taken, "{model}: every weight at a 16-byte offset");

        // The budget counts the archive in full.
        let need = Need::estimate(&config, weights.file_bytes(), encoder.max_position_embeddings).expect("an encoder");
        assert_eq!(need.weights, fs::metadata(dir.join(TORCH_FILE)).expect("the archive").len());
        machine.admit(&need).unwrap_or_else(|error| panic!("{model}: {error}"));
        // The 8 GiB cap admits or refuses by the figure: both archives are
        // under it since plan step 44, when the batch gained its token bound
        // (step 43's unbounded batch of sixteen sequences of 8 194 tokens put
        // bge-m3 over it).
        let at_8_gib = machine.cap(8 * GIB).admit(&need);
        assert_eq!(at_8_gib.is_ok(), need.total() <= 8 * GIB, "{model}: {at_8_gib:?}");
        assert!(at_8_gib.is_ok(), "{model}: admitted at 8 GiB");
        println!(
            "  need {} = {} of the archive + {} of copies + {} of tables + {} of activations for a batch of up to {} tokens in up to {} sequences, the longest of {} tokens; {} at 8 GiB",
            gib(need.total()),
            gib(need.weights),
            gib(need.copies),
            gib(need.tables),
            gib(need.activations),
            need.batch_tokens,
            need.sequences,
            need.max_length,
            if at_8_gib.is_ok() { "admitted" } else { "refused" }
        );

        // One small tensor summed on the GPU through the no-copy buffer.
        weights.wrap(&device).unwrap_or_else(|error| panic!("{error}"));
        let name = format!("{prefix}embeddings.LayerNorm.weight");
        let tensor = weights.tensor(&name).expect("the embedding norm");
        let (sum, expected) = sum_on_gpu(&device, &library, &tensor);
        assert_eq!(sum, expected, "{model}: {name} read on the GPU");
        println!(
            "  {name} ({} {}) at offset {} summed on the GPU: 0x{sum:08x}",
            tensor.bytes().len(),
            tensor.dtype(),
            tensor.offset()
        );
    }
}

/// The wrapping sum of a tensor's 32-bit words on the GPU, through its
/// file's no-copy buffer at the tensor's offset, beside the CPU's sum of the
/// same bytes through the mapping (`weights_synthetic.rs` does the same).
fn sum_on_gpu(device: &Device, library: &asirl::gpu::Library, tensor: &asirl::weights::Tensor<'_>) -> (u32, u32) {
    let bytes = tensor.bytes();
    let words = u32::try_from(bytes.len() / 4).expect("fits");
    let expected = bytes
        .chunks_exact(4)
        .map(|word| u32::from_ne_bytes(word.try_into().expect("four bytes")))
        .fold(0u32, u32::wrapping_add);
    let operand = tensor.operand().expect("on the GPU");
    let threads = words.div_ceil(64).max(1);
    let partials = device.new_buffer(threads as usize * 4).expect("partials");
    let pipeline = library.pipeline("sum_u32", &[Constant::U32(1, 64)]).expect("sum_u32");
    let mut pass = device.begin_pass().expect("a pass");
    pass.set_pipeline(pipeline).expect("pipeline");
    pass.set_buffer(0, operand.buffer, operand.offset).expect("the tensor");
    pass.set_buffer(1, &partials, 0).expect("partials");
    pass.set_bytes(2, &words).expect("count");
    pass.dispatch_threads((threads, 1, 1), (256u32.min(threads), 1, 1)).expect("dispatch");
    pass.commit().expect("commit").wait().expect("the pass completes");
    // SAFETY: the pass that wrote the partials has completed.
    let sum = unsafe { partials.bytes() }
        .chunks_exact(4)
        .map(|word| u32::from_ne_bytes(word.try_into().expect("four bytes")))
        .fold(0u32, u32::wrapping_add);
    (sum, expected)
}

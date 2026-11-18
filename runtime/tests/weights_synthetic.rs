//! The weight readers on files the test writes: a single file and a sharded
//! set, every dtype, and the damaged cases, each refused by name; the
//! budget on stated figures; and the GPU reading a mapped tensor through
//! the no-copy buffer at an offset that is not page aligned.
//!
//! The files go under `CARGO_TARGET_TMPDIR` (`target/tmp`), one directory
//! per test, removed when the test ends.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use asirl::config::ModelConfig;
use asirl::error::Code;
use asirl::gpu::{Constant, Device, SELFTEST_SOURCE, page_size};
use asirl::json::Value;
use asirl::pipeline::BATCH_TOKENS;
use asirl::weights::budget::{Budget, Need, machine_memory};
use asirl::weights::safetensors::{Dtype, MAX_HEADER_BYTES, PREFIX_BYTES};
use asirl::weights::{INDEX_FILE, SINGLE_FILE, Weights};

/// A scratch directory for one test, empty.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Scratch {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("weights_synthetic").join(name);
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("the scratch directory");
        Scratch(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// One tensor to write: name, dtype, shape and bytes.
struct Spec<'a> {
    name: &'a str,
    dtype: &'a str,
    shape: &'a [usize],
    bytes: Vec<u8>,
}

fn spec<'a>(name: &'a str, dtype: &'a str, shape: &'a [usize], bytes: Vec<u8>) -> Spec<'a> {
    Spec { name, dtype, shape, bytes }
}

/// Little-endian f32 values.
fn f32s(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_le_bytes()).collect()
}

/// The header text for `tensors` laid out back to back, with `metadata`
/// where given. `pad` appends spaces, as the publishers' writers do to
/// align the data section.
fn header(tensors: &[Spec<'_>], metadata: Option<&str>, pad: usize) -> String {
    let mut text = String::from("{");
    if let Some(metadata) = metadata {
        write!(text, "\"__metadata__\": {metadata}, ").expect("a string takes the write");
    }
    let mut offset = 0;
    for (index, tensor) in tensors.iter().enumerate() {
        let end = offset + tensor.bytes.len();
        let shape: Vec<String> = tensor.shape.iter().map(ToString::to_string).collect();
        write!(
            text,
            "\"{}\": {{\"dtype\": \"{}\", \"shape\": [{}], \"data_offsets\": [{offset}, {end}]}}",
            tensor.name,
            tensor.dtype,
            shape.join(", ")
        )
        .expect("a string takes the write");
        if index + 1 < tensors.len() {
            text.push_str(", ");
        }
        offset = end;
    }
    text.push('}');
    text.push_str(&" ".repeat(pad));
    text
}

/// Writes a file with the given header text and the tensors' bytes.
fn write_raw(path: &Path, header: &str, tensors: &[Spec<'_>]) {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    for tensor in tensors {
        bytes.extend_from_slice(&tensor.bytes);
    }
    fs::write(path, bytes).expect("the file is written");
}

/// Writes a well-formed file of `tensors`.
fn write(path: &Path, tensors: &[Spec<'_>], metadata: Option<&str>) {
    write_raw(path, &header(tensors, metadata, 0), tensors);
}

/// Writes a well-formed file whose data section starts at a multiple of 8
/// bytes, as the publishers' writers pad their headers.
fn write_padded(path: &Path, tensors: &[Spec<'_>]) {
    let unpadded = header(tensors, None, 0).len();
    let pad = (8 - (PREFIX_BYTES + unpadded) % 8) % 8;
    write_raw(path, &header(tensors, None, pad), tensors);
}

fn open(dir: &Path) -> Weights {
    Weights::open(dir).unwrap_or_else(|error| panic!("{error}"))
}

#[test]
fn a_single_file_is_read_with_its_tensors_and_metadata() {
    let scratch = Scratch::new("single");
    let tensors = [
        spec("layer.weight", "F32", &[2, 3], f32s(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
        spec("layer.bias", "F16", &[3], vec![0x00, 0x3C, 0x00, 0x40, 0x00, 0x42]),
        spec("norm", "BF16", &[2], vec![0x80, 0x3F, 0x00, 0x40]),
        spec("scalar", "F32", &[], f32s(&[7.5])),
    ];
    write(&scratch.path(SINGLE_FILE), &tensors, Some(r#"{"format": "pt", "note": "x"}"#));

    let weights = open(&scratch.0);
    assert_eq!(weights.len(), 4);
    assert!(!weights.is_empty());
    assert_eq!(weights.names().collect::<Vec<_>>(), ["layer.bias", "layer.weight", "norm", "scalar"]);
    assert_eq!(weights.file_bytes(), fs::metadata(scratch.path(SINGLE_FILE)).expect("metadata").len());
    assert_eq!(weights.files().collect::<Vec<_>>(), [scratch.path(SINGLE_FILE).as_path()]);
    let metadata: Vec<_> = weights.metadata().collect();
    assert_eq!(metadata.len(), 1);
    assert_eq!(metadata[0].1, [("format".to_string(), "pt".to_string()), ("note".to_string(), "x".to_string())]);

    let weight = weights.tensor("layer.weight").unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(weight.name(), "layer.weight");
    assert_eq!(weight.dtype(), Dtype::F32);
    assert_eq!(weight.shape(), [2, 3]);
    assert_eq!(weight.elements(), 6);
    assert_eq!(weight.bytes(), tensors[0].bytes);
    assert_eq!(weight.file(), scratch.path(SINGLE_FILE));
    assert_eq!(weight.offset(), PREFIX_BYTES + header(&tensors, Some(r#"{"format": "pt", "note": "x"}"#), 0).len());
    assert!(!weights.is_wrapped());
    let error = weight.operand().unwrap_err();
    assert_eq!(error.code(), Code::Io);
    assert!(error.reason().contains("not wrapped"), "{error}");

    let bias = weights.tensor("layer.bias").expect("the bias");
    assert_eq!(bias.bytes(), tensors[1].bytes);
    assert_eq!(bias.offset(), weight.offset() + 24);
    let norm = weights.tensor("norm").expect("the norm");
    assert_eq!(norm.dtype(), Dtype::BF16);
    assert_eq!(norm.bytes(), tensors[2].bytes);
    let scalar = weights.tensor("scalar").expect("the scalar");
    assert_eq!(scalar.shape(), [] as [usize; 0]);
    assert_eq!(scalar.elements(), 1);
    assert_eq!(scalar.bytes(), 7.5f32.to_le_bytes());

    let error = weights.tensor("absent").unwrap_err();
    assert_eq!(error.code(), Code::Missing);
    assert_eq!(error.file(), Some(scratch.path(SINGLE_FILE).as_path()));
    assert_eq!(error.reason(), "tensor \"absent\" is in no weight file");
    assert!(weights.describe("absent").is_none());
}

#[test]
fn every_dtype_of_the_format_validates_and_only_three_are_weights() {
    let scratch = Scratch::new("dtypes");
    let names: Vec<String> = Dtype::ALL.iter().map(|dtype| format!("t.{}", dtype.name())).collect();
    let tensors: Vec<Spec<'_>> = Dtype::ALL
        .iter()
        .zip(&names)
        .map(|(dtype, name)| spec(name, dtype.name(), &[3], vec![1u8; 3 * dtype.element_size()]))
        .collect();
    write(&scratch.path(SINGLE_FILE), &tensors, None);

    let weights = open(&scratch.0);
    assert_eq!(weights.len(), Dtype::ALL.len());
    for (dtype, name) in Dtype::ALL.iter().zip(&names) {
        let info = weights.describe(name).expect("every tensor is described");
        assert_eq!(info.dtype, *dtype);
        assert_eq!(info.byte_len(), 3 * dtype.element_size());
        if let Some(weight) = dtype.weight() {
            let tensor = weights.tensor(name).unwrap_or_else(|error| panic!("{error}"));
            assert_eq!(tensor.weight_dtype(), weight);
        } else {
            let error = weights.tensor(name).unwrap_err();
            assert_eq!(error.code(), Code::Unsupported);
            assert_eq!(
                error.reason(),
                format!(
                    "tensor \"{name}\" has dtype {dtype}, which the runtime does not compute on (F32, F16 and BF16)"
                )
            );
            assert_eq!(error.file(), Some(scratch.path(SINGLE_FILE).as_path()));
        }
    }
}

#[test]
fn a_sharded_set_is_read_across_its_shards() {
    let scratch = Scratch::new("sharded");
    let first = [spec("a", "F32", &[2], f32s(&[1.0, 2.0])), spec("c", "BF16", &[1], vec![0x80, 0x3F])];
    let second = [spec("b", "F16", &[2], vec![0, 0x3C, 0, 0x40])];
    write(&scratch.path("s1.safetensors"), &first, Some(r#"{"shard": "1"}"#));
    write(&scratch.path("s2.safetensors"), &second, Some(r#"{"shard": "2"}"#));
    fs::write(
        scratch.path(INDEX_FILE),
        r#"{"metadata": {"total_size": 14}, "weight_map": {"a": "s1.safetensors", "b": "s2.safetensors", "c": "s1.safetensors"}}"#,
    )
    .expect("the index");

    let weights = open(&scratch.0);
    assert_eq!(weights.names().collect::<Vec<_>>(), ["a", "b", "c"]);
    assert_eq!(weights.files().count(), 2);
    assert_eq!(
        weights.file_bytes(),
        fs::metadata(scratch.path("s1.safetensors")).expect("s1").len()
            + fs::metadata(scratch.path("s2.safetensors")).expect("s2").len()
    );
    assert_eq!(weights.tensor("b").expect("b").file(), scratch.path("s2.safetensors"));
    assert_eq!(weights.tensor("b").expect("b").bytes(), second[0].bytes);
    assert_eq!(weights.tensor("c").expect("c").file(), scratch.path("s1.safetensors"));
    let metadata: Vec<_> = weights.metadata().map(|(_, pairs)| pairs[0].1.clone()).collect();
    assert_eq!(metadata, ["1", "2"]);
    let error = weights.tensor("d").unwrap_err();
    assert_eq!(error.file(), Some(scratch.path(INDEX_FILE).as_path()));
}

#[test]
fn a_damaged_single_file_is_refused_naming_file_and_reason() {
    let scratch = Scratch::new("damaged");
    let path = scratch.path(SINGLE_FILE);
    let refuse = |label: &str, text: &str, tensors: &[Spec<'_>]| -> asirl::Error {
        write_raw(&path, text, tensors);
        let error = Weights::open(&scratch.0).unwrap_err_or_else(label);
        assert_eq!(error.file(), Some(path.as_path()), "{label}");
        error
    };
    let good = [spec("a", "F32", &[2], f32s(&[1.0, 2.0])), spec("b", "F32", &[1], f32s(&[3.0]))];

    let text = header(&good, None, 0).replace("[8, 12]", "[8, 16]");
    let error = refuse("out of bounds", &text, &good);
    assert_eq!(error.code(), Code::Format);
    assert_eq!(error.reason(), "tensor \"b\" spans bytes [8, 16) of a data section of 12 bytes");

    let text = header(&good, None, 0).replace("[8, 12]", "[4, 8]");
    let error = refuse("overlap", &text, &good);
    assert_eq!(error.code(), Code::Format);
    assert!(error.reason().contains("overlaps tensor \"a\""), "{error}");

    let text = header(&good, None, 0).replace("\"shape\": [1]", "\"shape\": [2]");
    let error = refuse("wrong length", &text, &good);
    assert_eq!(error.reason(), "tensor \"b\" spans 4 bytes, and its shape [2] of F32 needs 8");

    let text =
        header(&good, None, 0).replace("\"dtype\": \"F32\", \"shape\": [1]", "\"dtype\": \"Q4\", \"shape\": [1]");
    let error = refuse("unknown dtype", &text, &good);
    assert_eq!(error.reason(), "tensor \"b\" has the unknown dtype \"Q4\"");

    let truncated = [spec("a", "F32", &[2], f32s(&[1.0, 2.0])), spec("b", "F32", &[1], Vec::new())];
    let error = refuse("truncated data", &header(&good, None, 0), &truncated);
    assert_eq!(error.reason(), "tensor \"b\" spans bytes [8, 12) of a data section of 8 bytes");

    let mut bytes = (200u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(b"{}");
    fs::write(&path, bytes).expect("written");
    let error = Weights::open(&scratch.0).unwrap_err_or_else("truncated header");
    assert_eq!(error.code(), Code::Format);
    assert!(error.reason().contains("reaches past the end of the file"), "{error}");

    fs::write(&path, b"").expect("written");
    let error = Weights::open(&scratch.0).unwrap_err_or_else("empty");
    assert_eq!(error.code(), Code::Format);
    assert_eq!(error.reason(), "the file is empty");

    let text = header(&good, None, 0).replace("{\"a\"", "{\"a\": 1, \"a\"");
    let error = refuse("duplicate key", &text, &good);
    assert!(error.reason().contains("duplicate key \"a\""), "{error}");

    let error = refuse("not json", "{\"a\": ", &good);
    assert!(error.reason().starts_with("header: line 1, column"), "{error}");
    assert!(MAX_HEADER_BYTES > "{\"a\": ".len());
}

#[test]
fn a_damaged_sharded_set_is_refused_naming_the_index_or_the_shard() {
    let scratch = Scratch::new("damaged-sharded");
    let one = [spec("a", "F32", &[1], f32s(&[1.0]))];
    write(&scratch.path("s1.safetensors"), &one, None);
    let index = scratch.path(INDEX_FILE);

    fs::write(&index, r#"{"weight_map": {"a": "s1.safetensors", "b": "s2.safetensors"}}"#).expect("index");
    let error = Weights::open(&scratch.0).unwrap_err_or_else("missing shard");
    assert_eq!(error.code(), Code::Missing);
    assert_eq!(error.file(), Some(index.as_path()));
    assert_eq!(error.reason(), "the index names the shard s2.safetensors, which is not in the directory");

    fs::write(&index, r#"{"weight_map": {"a": "s1.safetensors", "b": "s1.safetensors"}}"#).expect("index");
    let error = Weights::open(&scratch.0).unwrap_err_or_else("tensor not in shard");
    assert_eq!(error.code(), Code::Missing);
    assert_eq!(error.reason(), "the index places tensor \"b\" in s1.safetensors, which does not hold it");

    write(&scratch.path("s2.safetensors"), &one, None);
    fs::write(&index, r#"{"weight_map": {"a": "s1.safetensors", "b": "s2.safetensors"}}"#).expect("index");
    let error = Weights::open(&scratch.0).unwrap_err_or_else("tensor b missing from s2");
    assert_eq!(error.code(), Code::Missing);
    fs::write(&index, r#"{"weight_map": {"a": "s1.safetensors", "x": "s2.safetensors"}}"#).expect("index");
    let error = Weights::open(&scratch.0).unwrap_err_or_else("tensor in two shards");
    assert_eq!(error.code(), Code::Missing, "the map check runs first: {error}");

    let both = [spec("x", "F32", &[1], f32s(&[2.0]))];
    write(&scratch.path("s2.safetensors"), &[spec("a", "F32", &[1], f32s(&[1.0])), both[0].clone_spec()], None);
    let error = Weights::open(&scratch.0).unwrap_err_or_else("one tensor twice");
    assert_eq!(error.code(), Code::Format);
    assert_eq!(error.file(), Some(index.as_path()));
    assert!(error.reason().starts_with("tensor \"a\" is in both"), "{error}");

    let text = header(&one, None, 0).replace("[0, 4]", "[0, 8]");
    write_raw(&scratch.path("s1.safetensors"), &text, &one);
    let error = Weights::open(&scratch.0).unwrap_err_or_else("damaged shard");
    assert_eq!(error.code(), Code::Format);
    assert_eq!(error.file(), Some(scratch.path("s1.safetensors").as_path()));

    fs::write(&index, "{}").expect("index");
    let error = Weights::open(&scratch.0).unwrap_err_or_else("no weight map");
    assert_eq!(error.code(), Code::Missing);
    assert_eq!(error.file(), Some(index.as_path()));
}

#[test]
fn a_directory_without_weights_is_refused() {
    let scratch = Scratch::new("nothing");
    let error = Weights::open(&scratch.0).unwrap_err_or_else("empty directory");
    assert_eq!(error.code(), Code::Missing);
    assert_eq!(error.file(), Some(scratch.0.as_path()));
    assert_eq!(
        error.reason(),
        "the directory holds none of model.safetensors, model.safetensors.index.json and pytorch_model.bin"
    );
    let error = Weights::open(&scratch.path("absent")).unwrap_err_or_else("absent directory");
    assert_eq!(error.code(), Code::Missing);
}

#[test]
fn the_budget_is_checked_before_anything_is_computed() {
    const GIB: u64 = 1 << 30;
    let text = r#"{"architectures": ["BertModel"], "model_type": "bert", "hidden_size": 768,
        "num_hidden_layers": 12, "num_attention_heads": 12, "intermediate_size": 3072, "vocab_size": 30522,
        "max_position_embeddings": 512, "layer_norm_eps": 1e-12, "hidden_act": "gelu", "pad_token_id": 0}"#;
    let config = ModelConfig::from_value(&Value::parse(text.as_bytes()).expect("json")).expect("bert");
    let need = Need::estimate(&config, 420 * 1024 * 1024, 512).expect("an encoder");
    // The largest batch the pipeline packs, BATCH_TOKENS rows of 512-token
    // sequences, one word of ids per token (the header of
    // runtime/src/weights/budget.rs).
    assert_eq!(need.activations, BATCH_TOKENS as u64 * (8 * 768 + 3072 + 1) * 4);
    Budget::over(16 * GIB).admit(&need).unwrap_or_else(|error| panic!("{error}"));
    Budget::over(16 * GIB).cap(5 * GIB).admit(&need).unwrap_or_else(|error| panic!("{error}"));
    let error = Budget::over(16 * GIB).cap(256 * 1024 * 1024).admit(&need).unwrap_err();
    assert_eq!(error.code(), Code::Memory);
    assert_eq!(error.file(), None);
    assert!(error.reason().contains("0.41 GiB of weight files"), "{error}");
    assert!(error.reason().contains("limited by the caller to 0.25 GiB"), "{error}");
    assert!(machine_memory().expect("the machine's memory") >= Budget::of_machine().expect("a budget").available());
}

/// The GPU reads a mapped tensor through the file's buffer at the tensor's
/// offset, which is neither page aligned nor a multiple of 16 bytes.
#[test]
fn the_gpu_reads_a_mapped_tensor_without_a_copy() {
    const WORDS_PER_THREAD: u32 = 64;
    const THREADGROUP: u32 = 256;
    let scratch = Scratch::new("gpu");
    let words: u32 = 1_000_003;
    let data: Vec<u32> = (0..words).map(|i| i.wrapping_mul(2_654_435_761)).collect();
    let expected = data.iter().fold(0u32, |sum, word| sum.wrapping_add(*word));
    let bytes: Vec<u8> = data.iter().flat_map(|word| word.to_le_bytes()).collect();
    // A three-element tensor first, so the big one starts at a 4-byte offset.
    let shape = [words as usize];
    let tensors = [spec("first", "F32", &[3], f32s(&[1.0, 2.0, 3.0])), spec("big", "F32", &shape, bytes)];
    write_padded(&scratch.path(SINGLE_FILE), &tensors);

    let mut weights = open(&scratch.0);
    let device = Device::open().expect("a Metal device");
    weights.wrap(&device).unwrap_or_else(|error| panic!("{error}"));
    assert!(weights.is_wrapped());
    weights.wrap(&device).expect("a second wrap keeps the buffer");
    let buffers: Vec<_> = weights.buffers().collect();
    assert_eq!(buffers.len(), 1);
    let buffer = buffers[0].expect("wrapped");
    let page = page_size();
    assert_eq!(buffer.len() % page, 0, "the buffer covers whole pages");
    assert!(buffer.len() >= weights.file_bytes() as usize && buffer.len() < weights.file_bytes() as usize + page);

    let big = weights.tensor("big").expect("the big tensor");
    let operand = big.operand().unwrap_or_else(|error| panic!("{error}"));
    assert!(std::ptr::eq(operand.buffer, buffer));
    assert_eq!(operand.offset, big.offset());
    assert_ne!(big.offset() % page, 0, "the tensor does not start on a page");
    assert_eq!(big.offset() % 4, 0);
    assert_ne!(big.offset() % 16, 0, "the offset exercises the unaligned path");
    assert_eq!(big.bytes(), tensors[1].bytes, "the CPU reads the tensor through the mapping");
    // SAFETY: no pass runs; the buffer's bytes are the mapping's.
    assert_eq!(unsafe { buffer.bytes() }[big.offset()..big.offset() + 8], tensors[1].bytes[..8]);

    let library = device.compile(SELFTEST_SOURCE).expect("the self-test shaders");
    let threads = words.div_ceil(WORDS_PER_THREAD);
    let partials = device.new_buffer(threads as usize * 4).expect("partials");
    let pipeline = library.pipeline("sum_u32", &[Constant::U32(1, WORDS_PER_THREAD)]).expect("sum_u32");
    let mut pass = device.begin_pass().expect("a pass");
    pass.set_pipeline(pipeline).expect("pipeline");
    pass.set_buffer(0, operand.buffer, operand.offset).expect("the tensor at its offset");
    pass.set_buffer(1, &partials, 0).expect("partials");
    pass.set_bytes(2, &words).expect("count");
    pass.dispatch_threads((threads, 1, 1), (THREADGROUP.min(threads), 1, 1)).expect("dispatch");
    pass.commit().expect("commit").wait().expect("the sum pass completes");
    // SAFETY: the pass that wrote the partials has completed.
    let sum = unsafe { partials.bytes() }
        .chunks_exact(4)
        .map(|word| u32::from_ne_bytes(word.try_into().expect("four bytes")))
        .fold(0u32, u32::wrapping_add);
    assert_eq!(sum, expected, "the GPU reads every word of the mapped tensor");
    drop(weights);
}

/// `unwrap_err` with the label of the case, for a result whose `Ok` has no
/// `Debug`.
trait UnwrapErrOrElse {
    fn unwrap_err_or_else(self, label: &str) -> asirl::Error;
}

impl UnwrapErrOrElse for Result<Weights, asirl::Error> {
    fn unwrap_err_or_else(self, label: &str) -> asirl::Error {
        match self {
            Ok(weights) => panic!("{label}: accepted {} tensors", weights.len()),
            Err(error) => error,
        }
    }
}

impl Spec<'_> {
    fn clone_spec(&self) -> Spec<'_> {
        Spec { name: self.name, dtype: self.dtype, shape: self.shape, bytes: self.bytes.clone() }
    }
}

//! The GGUF converter for `qwen3` against the file the Python converter
//! wrote at the pinned llama.cpp commit (plan step 10), and the quantising
//! converter for `mistral3` against the files `llama-quantize` wrote from
//! the Python converter's bf16 file at that commit (layer plan
//! `261115-1524-…`, step 22).
//!
//! The ignored test converts `models/Qwen3-Embedding-0.6B` through the
//! cache module into a scratch cache directory of its own under the
//! system's temporary directory, loads it a second time (a hit), and
//! compares the file with `bench/vendor/gguf/Qwen3-Embedding-0.6B-f16.gguf`:
//! every metadata key the Python file holds is present with the same value,
//! except the keys of [`EXPECTED_DIFFERENCES`], which it lists; and every
//! tensor has the same name, shape, type and bytes, in the same order. It
//! also times the runtime's SHA-256 over the model's 1.19 GB weight file,
//! the hash every load of a cached configuration pays once, and projects
//! the figure to the 17 GB of the 9B's shards.
//!
//! ```text
//! cargo test --offline --release --test gguf -- --ignored --nocapture
//! ```
//!
//! The test needs the fetched model under `models/` and the Python
//! converter's file under `bench/vendor/gguf/` (`make gguf-check`). The unit
//! tests of `runtime/src/gguf/mod.rs` hold the writer and the reader to
//! each other on a synthetic file and need neither.
//!
//! The two ignored tests of `mistral3` hold asirl's quantised GGUF of
//! `models/ministral-3-14b` to `bench/vendor/gguf/ministral-3-14b-<rung>.gguf`,
//! the harness's rung of the same file type: every metadata key with its
//! value (the differences of [`EXPECTED_DIFFERENCES`] listed), and every
//! tensor by name with its shape, its type (each must be equal: the recipe,
//! `runtime/src/gguf/recipe.rs`, against `llama-quantize`'s choice) and its
//! bytes, whose share of equal tensors is printed with each differing
//! tensor listed. `q8_0`, the M2 class's routed weights, is converted
//! through the load into the cache `ASIRL_CACHE_DIR` names (the workspace's
//! `build/asirl-cache` unless set), the file the next-token check
//! (`make next-token-check MODEL=ministral-3-14b`) then hits, and is loaded
//! over the decoder path, which scores a short prompt. `q5_k_m`, the 16 GB
//! evidence's, is converted tensor by tensor into memory and compared as it
//! goes, so that no second 10 GB file is written.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use asirl::cache::{Cache, CacheState, Request, Stamp, hash_sources};
use asirl::gguf::Value;
use asirl::gguf::mistral3::Mistral3Gguf;
use asirl::gguf::qwen3::Qwen3Gguf;
use asirl::gguf::read::GgufFile;
use asirl::gguf::recipe::FileType;
use asirl::gpu::Device;
use asirl::model::{Backend, LoadOptions, Model};
use asirl::sha256::Sha256;
use asirl::weights::mmap::MappedFile;

/// The model directory's name under `models/`.
const MODEL: &str = "Qwen3-Embedding-0.6B";

/// The keys on which the two files may differ, and why. `general.name`,
/// `general.basename` and `general.size_label` are provenance the Python
/// converter derives from its model-card heuristics and llama.cpp's loader
/// does not read; the `asirl.` keys are the cache's stamp.
const EXPECTED_DIFFERENCES: [(&str, &str); 9] = [
    ("general.name", "provenance: the directory's name against the model card's"),
    ("general.basename", "provenance, written by the Python converter alone"),
    ("general.size_label", "provenance, written by the Python converter alone"),
    ("asirl.source_sha256", "the cache's stamp"),
    ("asirl.source_files", "the cache's stamp"),
    ("asirl.weights", "the cache's stamp"),
    ("asirl.format_version", "the cache's stamp"),
    ("asirl.quantiser_version", "the cache's stamp"),
    ("asirl.total_bytes", "the cache's stamp"),
];

/// The 9B's published shards, in bytes, for the projection of the hash.
const SHARDS_9B_BYTES: f64 = 17.0e9;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("the runtime lies in the workspace").to_path_buf()
}

fn short(value: &Value) -> String {
    match value {
        Value::Array(ty, items) => format!("{ty:?} array of {}", items.len()),
        Value::String(text) if text.len() > 80 => format!("string of {} bytes", text.len()),
        other => format!("{other:?}"),
    }
}

/// A scratch cache directory, removed when dropped.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
#[ignore = "needs models/Qwen3-Embedding-0.6B and bench/vendor/gguf/; run by make gguf-check"]
fn qwen3_converts_to_the_python_converters_file() {
    let model_dir = root().join("models").join(MODEL);
    let reference_path = root().join("bench/vendor/gguf").join(format!("{MODEL}-f16.gguf"));
    assert!(model_dir.is_dir(), "{} is not fetched", model_dir.display());
    assert!(reference_path.is_file(), "{} is missing", reference_path.display());

    // The hash every load of a cached configuration pays.
    let weight_file = model_dir.join("model.safetensors");
    let bytes = std::fs::metadata(&weight_file).unwrap().len() as f64;
    let _ = hash_sources(std::slice::from_ref(&weight_file)).unwrap();
    let started = Instant::now();
    let hash = hash_sources(std::slice::from_ref(&weight_file)).unwrap();
    let seconds = started.elapsed().as_secs_f64();
    println!(
        "sha256 over {} ({:.2} GB, page cache warm): {seconds:.3} s, {:.2} GB/s, SHA-2 instructions: {}; projected over the 9B's 17 GB: {:.1} s",
        weight_file.display(),
        bytes / 1e9,
        bytes / seconds / 1e9,
        Sha256::new().is_accelerated(),
        SHARDS_9B_BYTES / (bytes / seconds)
    );
    println!("source sha256 {hash}");

    // The conversion through the cache, then a hit.
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let scratch = Scratch(std::env::temp_dir().join(format!("asirl-gguf-test-{}-{nanos}", std::process::id())));
    std::fs::create_dir_all(&scratch.0).unwrap();
    let converter = Qwen3Gguf::open(&model_dir).unwrap();
    let sources: Vec<PathBuf> = converter.weights().files().map(Path::to_path_buf).collect();
    let request = Request { model_name: MODEL, weights: "f16", source_files: &sources };
    let cache = Cache::new(&scratch.0);
    let built = cache.open_or_build(&request, &converter).unwrap();
    assert_eq!(built.state, CacheState::Built);
    println!("built {} in {:.1} s", built.path.display(), built.build_seconds.unwrap());
    let hit = cache.open_or_build(&request, &converter).unwrap();
    assert_eq!(hit.state, CacheState::Hit);
    assert_eq!(hit.path, built.path);

    let ours = GgufFile::read(&built.path).unwrap();
    let reference = GgufFile::read(&reference_path).unwrap();
    assert_eq!(asirl::gguf::read_stamp(&built.path).unwrap().source_sha256, hash);

    // The metadata.
    let ours_map: BTreeMap<&str, &Value> = ours.metadata().iter().map(|(key, value)| (key.as_str(), value)).collect();
    let reference_map: BTreeMap<&str, &Value> =
        reference.metadata().iter().map(|(key, value)| (key.as_str(), value)).collect();
    let mut differences = Vec::new();
    for (key, value) in &reference_map {
        match ours_map.get(key) {
            Some(mine) if mine == value => {}
            Some(mine) => differences.push((*key, format!("ours {}, Python's {}", short(mine), short(value)))),
            None => differences.push((*key, format!("absent from ours; Python's {}", short(value)))),
        }
    }
    for (key, value) in &ours_map {
        if !reference_map.contains_key(key) {
            differences.push((*key, format!("ours alone: {}", short(value))));
        }
    }
    println!(
        "metadata: {} keys in Python's file, {} in ours, {} differences:",
        reference_map.len(),
        ours_map.len(),
        differences.len()
    );
    let mut unexpected = Vec::new();
    for (key, what) in &differences {
        if let Some((_, why)) = EXPECTED_DIFFERENCES.iter().find(|(known, _)| known == key) {
            println!("  expected  {key}: {what} ({why})");
        } else {
            println!("  UNEXPECTED {key}: {what}");
            unexpected.push(*key);
        }
    }
    assert!(Stamp::KEYS.iter().all(|key| ours_map.contains_key(key)), "the stamp is in the file");

    // The tensors: name, shape, type, order and bytes.
    let ours_bytes = MappedFile::open(&built.path).unwrap();
    let reference_bytes = MappedFile::open(&reference_path).unwrap();
    assert_eq!(ours.tensors().len(), reference.tensors().len(), "tensor count");
    let mut differing = Vec::new();
    for (index, (mine, theirs)) in ours.tensors().iter().zip(reference.tensors()).enumerate() {
        let same_info = mine.name == theirs.name && mine.dims == theirs.dims && mine.ty == theirs.ty;
        let same_bytes = same_info
            && ours.tensor_bytes(ours_bytes.bytes(), index).unwrap()
                == reference.tensor_bytes(reference_bytes.bytes(), index).unwrap();
        if !same_bytes {
            differing.push(format!(
                "{} {:?} {} against {} {:?} {}",
                mine.name, mine.dims, mine.ty, theirs.name, theirs.dims, theirs.ty
            ));
        }
    }
    println!("tensors: {} compared, {} differing", reference.tensors().len(), differing.len());
    for line in &differing {
        println!("  DIFFERING {line}");
    }
    assert!(differing.is_empty(), "{} tensors differ", differing.len());
    assert!(unexpected.is_empty(), "unexpected metadata differences: {unexpected:?}");
}

/// The generative model's directory name under `models/`.
const MINISTRAL: &str = "ministral-3-14b";

/// The metadata keys `llama-quantize`'s file and ours differ on, past
/// [`EXPECTED_DIFFERENCES`], each listed.
fn metadata_differences(ours: &[(String, Value)], reference: &[(String, Value)]) -> Vec<String> {
    let ours_map: BTreeMap<&str, &Value> = ours.iter().map(|(key, value)| (key.as_str(), value)).collect();
    let reference_map: BTreeMap<&str, &Value> = reference.iter().map(|(key, value)| (key.as_str(), value)).collect();
    let mut unexpected = Vec::new();
    let mut note = |key: &str, what: String| {
        if let Some((_, why)) = EXPECTED_DIFFERENCES.iter().find(|(known, _)| *known == key) {
            println!("  expected  {key}: {what} ({why})");
        } else {
            println!("  UNEXPECTED {key}: {what}");
            unexpected.push(key.to_string());
        }
    };
    for (key, value) in &reference_map {
        match ours_map.get(key) {
            Some(mine) if mine == value => {}
            Some(mine) => note(key, format!("ours {}, llama-quantize's {}", short(mine), short(value))),
            None => note(key, format!("absent from ours; llama-quantize's {}", short(value))),
        }
    }
    for (key, value) in &ours_map {
        if !reference_map.contains_key(key) {
            note(key, format!("ours alone: {}", short(value)));
        }
    }
    println!("metadata: {} keys in llama-quantize's file, {} in ours", reference_map.len(), ours_map.len());
    unexpected
}

/// What the comparison of the tensors found.
#[derive(Debug, Default)]
struct TensorComparison {
    compared: usize,
    types_equal: usize,
    bytes_equal: usize,
    /// Tensors whose name, shape or type differ, listed.
    mismatched: Vec<String>,
}

/// Compares tensor `index` of ours, named `name` with `dims`, type `ty` and
/// `bytes`, with the reference's tensor of that name and its position.
fn compare_tensor(
    found: &mut TensorComparison,
    reference: &GgufFile,
    reference_bytes: &[u8],
    index: usize,
    (name, dims, ty): (&str, &[u64], u32),
    bytes: &[u8],
) {
    found.compared += 1;
    let Some(position) = reference.tensors().iter().position(|tensor| tensor.name == name) else {
        found.mismatched.push(format!("{name}: absent from llama-quantize's file"));
        return;
    };
    let theirs = &reference.tensors()[position];
    if position != index {
        found.mismatched.push(format!("{name}: at {index} in ours, at {position} in llama-quantize's"));
    }
    if theirs.dims != dims {
        found.mismatched.push(format!("{name}: shape {dims:?} against {:?}", theirs.dims));
        return;
    }
    if theirs.ty != ty {
        found.mismatched.push(format!("{name}: type {ty} against {}", theirs.ty));
        return;
    }
    found.types_equal += 1;
    let reference_tensor = reference.tensor_bytes(reference_bytes, position).unwrap();
    if reference_tensor == bytes {
        found.bytes_equal += 1;
    } else {
        let first = reference_tensor.iter().zip(bytes).position(|(a, b)| a != b).unwrap_or(0);
        let differing = reference_tensor.iter().zip(bytes).filter(|(a, b)| a != b).count();
        println!("  BYTES DIFFER {name} (type {ty}): {differing} of {} bytes, the first at {first}", bytes.len());
    }
}

/// Prints the comparison and holds the types: every tensor of the
/// reference compared, every type equal.
fn report(found: &TensorComparison, reference: &GgufFile, rung: &str) {
    println!(
        "{rung}: {} tensors compared, types equal {} of {}, bytes equal {} of {} ({:.4} of the tensors)",
        found.compared,
        found.types_equal,
        reference.tensors().len(),
        found.bytes_equal,
        reference.tensors().len(),
        found.bytes_equal as f64 / reference.tensors().len() as f64
    );
    for line in &found.mismatched {
        println!("  MISMATCH {line}");
    }
    assert_eq!(found.compared, reference.tensors().len(), "{rung}: tensor count");
    assert!(
        found.mismatched.is_empty(),
        "{rung}: {} tensors differ in name, place, shape or type",
        found.mismatched.len()
    );
}

fn ministral_paths(rung: &str) -> (PathBuf, PathBuf) {
    let model_dir = root().join("models").join(MINISTRAL);
    let reference_path = root().join("bench/vendor/gguf").join(format!("{MINISTRAL}-{rung}.gguf"));
    assert!(model_dir.is_dir(), "{} is not fetched", model_dir.display());
    assert!(reference_path.is_file(), "{} is missing", reference_path.display());
    (model_dir, reference_path)
}

#[test]
#[ignore = "needs models/ministral-3-14b and bench/vendor/gguf/; builds a 14 GB file into the cache; run by make gguf-check"]
fn mistral3_q8_0_converts_to_llama_quantizes_file_and_loads_over_the_decoder_path() {
    let (model_dir, reference_path) = ministral_paths("q8_0");
    let cache_dir = std::env::var_os("ASIRL_CACHE_DIR")
        .map(PathBuf::from)
        .map_or_else(|| root().join("build/asirl-cache"), |dir| if dir.is_absolute() { dir } else { root().join(dir) });
    let options = LoadOptions {
        backend: Some(Backend::LlamaCpp),
        weights: Some("q8_0".to_string()),
        cache_dir: Some(cache_dir.clone()),
        ..LoadOptions::default()
    };
    let started = Instant::now();
    let model = Model::load(&model_dir, Device::open().expect("a Metal device"), &options).unwrap();
    println!(
        "q8_0: loaded over {} in {:.1} s, cache {:?}{}",
        model.backend().name(),
        started.elapsed().as_secs_f64(),
        model.cache_state(),
        model.cache_build_seconds().map_or(String::new(), |seconds| format!(", built in {seconds:.1} s"))
    );
    assert_eq!((model.backend(), model.weights_name()), (Backend::LlamaCpp, "q8_0"));
    assert_ne!(model.cache_state(), CacheState::Unused);

    // The decoder path scores a short prompt: one most likely token per id,
    // and the step's scores finite over the vocabulary.
    let decoder = model.decoder().expect("a generative model has the decoder's calls");
    let ids = [1u32, 1091, 6928, 1307, 1278, 1268, 1032];
    let picks = decoder.prompt(&ids).unwrap();
    assert_eq!(picks.len(), ids.len());
    let scores = decoder.step(picks[picks.len() - 1]).unwrap();
    assert_eq!(scores.len(), 131_072);
    assert!(scores.iter().all(|score| score.is_finite()), "the step's scores are finite");
    println!("q8_0: the decoder path picks {picks:?} after {ids:?}");

    // The cached file against llama-quantize's.
    let converter = Mistral3Gguf::open(&model_dir, FileType::Q8_0).unwrap();
    let sources: Vec<PathBuf> = converter.weights().files().map(Path::to_path_buf).collect();
    let request = Request { model_name: MINISTRAL, weights: "q8_0", source_files: &sources };
    let cached = Cache::new(&cache_dir).open_or_build(&request, &converter).unwrap();
    assert_eq!(cached.state, CacheState::Hit, "the load built the file this opens");
    println!("q8_0: {} against {}", cached.path.display(), reference_path.display());
    let ours = GgufFile::read(&cached.path).unwrap();
    let reference = GgufFile::read(&reference_path).unwrap();
    let unexpected = metadata_differences(ours.metadata(), reference.metadata());
    let ours_bytes = MappedFile::open(&cached.path).unwrap();
    let reference_bytes = MappedFile::open(&reference_path).unwrap();
    let mut found = TensorComparison::default();
    for (index, tensor) in ours.tensors().iter().enumerate() {
        let bytes = ours.tensor_bytes(ours_bytes.bytes(), index).unwrap();
        compare_tensor(
            &mut found,
            &reference,
            reference_bytes.bytes(),
            index,
            (&tensor.name, &tensor.dims, tensor.ty),
            bytes,
        );
    }
    report(&found, &reference, "q8_0");
    assert!(unexpected.is_empty(), "unexpected metadata differences: {unexpected:?}");
}

#[test]
#[ignore = "needs models/ministral-3-14b and bench/vendor/gguf/; run by make gguf-check"]
fn mistral3_q5_k_m_converts_to_llama_quantizes_file_tensor_by_tensor() {
    let (model_dir, reference_path) = ministral_paths("q5_k_m");
    let converter = Mistral3Gguf::open(&model_dir, FileType::Q5KM).unwrap();
    let reference = GgufFile::read(&reference_path).unwrap();
    println!("q5_k_m: converted in memory against {}", reference_path.display());
    let unexpected = metadata_differences(converter.metadata(), reference.metadata());
    let reference_bytes = MappedFile::open(&reference_path).unwrap();
    let started = Instant::now();
    let mut found = TensorComparison::default();
    let mut bytes = Vec::new();
    for (index, spec) in converter.tensors().iter().enumerate() {
        bytes.clear();
        converter.write_tensor(index, &mut bytes).unwrap();
        compare_tensor(
            &mut found,
            &reference,
            reference_bytes.bytes(),
            index,
            (&spec.name, &spec.dims, spec.ty.id()),
            &bytes,
        );
    }
    println!("q5_k_m: converted in {:.1} s", started.elapsed().as_secs_f64());
    report(&found, &reference, "q5_k_m");
    assert!(unexpected.is_empty(), "unexpected metadata differences: {unexpected:?}");
}

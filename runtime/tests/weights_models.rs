//! The weight readers on the downloaded models. Ignored unless `ASIRL_MODELS`
//! names the models directory:
//!
//!     ASIRL_MODELS=models cargo test --offline --test weights_models -- --ignored
//!
//! What the tests touch, per model: the header of every weight file (the
//! 14B model's six shards are mapped in full and 26 GiB of data pages stay
//! on disk), `config.json`, and, on the GPU, the pages of one small weight
//! tensor, read through the no-copy buffer and compared with the CPU's
//! reading. The own path's budget estimate refuses the Qwen3 embedder and
//! the two generative models (layer plan step 15); for every other model it
//! is checked against the file sizes on disk and against two amounts: the
//! machine's and a cap of 8 GiB, which both admit it.

use std::path::{Path, PathBuf};

use asirl::config::{Architecture, ModelConfig};
use asirl::error::Code;
use asirl::gpu::{Constant, Device, SELFTEST_SOURCE};
use asirl::weights::budget::{Budget, Need, gib};
use asirl::weights::safetensors::Dtype;
use asirl::weights::{INDEX_FILE, SINGLE_FILE, Weights};

const GIB: u64 = 1 << 30;
/// The context ax-k2-1 runs the generative models under, the maximum length
/// their budget is estimated at; an encoder's is its position table.
const GENERATIVE_MAX_LENGTH: usize = 32_768;

/// The model directories under `$ASIRL_MODELS` that hold a safetensors
/// file or an index, sorted. A relative value is read from the workspace
/// root, where `make` runs.
fn model_dirs() -> Vec<PathBuf> {
    let root = PathBuf::from(std::env::var_os("ASIRL_MODELS").expect("ASIRL_MODELS names the models directory"));
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("the crate lies in the workspace").join(root);
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&root)
        .expect("the models directory is listed")
        .map(|entry| entry.expect("an entry").path())
        .filter(|dir| dir.join(SINGLE_FILE).is_file() || dir.join(INDEX_FILE).is_file())
        .collect();
    dirs.sort();
    assert!(!dirs.is_empty(), "no model directory with weights under {}", root.display());
    dirs
}

/// The maximum length a model's budget is estimated at.
fn max_length(config: &ModelConfig) -> usize {
    match &config.architecture {
        Architecture::Bert(encoder) | Architecture::XlmRoberta(encoder) => encoder.max_position_embeddings,
        Architecture::Gte(gte) => gte.encoder.max_position_embeddings,
        // A caller's GGUF is no model of the set and never listed here.
        Architecture::Qwen3(_) | Architecture::Mistral3(_) | Architecture::Qwen3_5(_) | Architecture::Gguf(_) => {
            GENERATIVE_MAX_LENGTH
        }
    }
}

/// Whether the own path's budget refuses the model: the Qwen3 embedder and
/// the generative models, since layer plan step 15.
fn off_the_own_path(config: &ModelConfig) -> bool {
    matches!(
        config.architecture,
        Architecture::Qwen3(_) | Architecture::Mistral3(_) | Architecture::Qwen3_5(_) | Architecture::Gguf(_)
    )
}

/// The bytes of every weight file on disk: the single file, or the shards
/// the index names.
fn file_bytes_on_disk(weights: &Weights) -> u64 {
    weights.files().map(|path| std::fs::metadata(path).expect("the file exists").len()).sum()
}

#[test]
#[ignore = "needs the downloaded models; run with ASIRL_MODELS=models and --ignored"]
fn every_model_of_the_set_maps_validates_and_fits_the_machine() {
    let machine = Budget::of_machine().unwrap_or_else(|error| panic!("{error}"));
    let capped = machine.cap(8 * GIB);
    println!("machine: {}, cap: {}", gib(machine.available()), gib(capped.available()));
    for dir in model_dirs() {
        let started = std::time::Instant::now();
        let weights = Weights::open(&dir).unwrap_or_else(|error| panic!("{error}"));
        let opened = started.elapsed();
        let config = ModelConfig::read(&dir).unwrap_or_else(|error| panic!("{error}"));
        let estimate = Need::estimate(&config, weights.file_bytes(), max_length(&config));

        let on_disk = file_bytes_on_disk(&weights);
        let mut dtypes: Vec<Dtype> = Vec::new();
        let mut taken = 0usize;
        let mut aligned_16 = 0usize;
        let mut other: Vec<String> = Vec::new();
        for name in weights.names() {
            let info = weights.describe(name).expect("listed");
            if !dtypes.contains(&info.dtype) {
                dtypes.push(info.dtype);
            }
            match weights.tensor(name) {
                Ok(tensor) => {
                    taken += 1;
                    assert_eq!(tensor.offset() % tensor.dtype().element_size(), 0, "{name}");
                    if tensor.offset() % 16 == 0 {
                        aligned_16 += 1;
                    }
                }
                Err(error) => {
                    assert_eq!(error.code(), Code::Unsupported, "{error}");
                    other.push(format!("{name} ({})", info.dtype));
                }
            }
        }
        println!(
            "{}: {} files, {} tensors ({} weights, {} of them at 16-byte offsets, {} other: {}), dtypes {:?}, headers read in {:.1} ms",
            dir.display(),
            weights.files().count(),
            weights.len(),
            taken,
            aligned_16,
            other.len(),
            other.join(", "),
            dtypes.iter().map(ToString::to_string).collect::<Vec<_>>(),
            opened.as_secs_f64() * 1000.0
        );
        assert!(taken > 0, "{}: no tensor the runtime computes on", dir.display());

        // Since layer plan step 15 the own path serves the encoders alone,
        // and its budget refuses the Qwen3 embedder and the generative
        // models, which the other paths' estimates cover.
        let need = match estimate {
            Ok(need) => need,
            Err(error) => {
                assert_eq!(error.code(), Code::Unsupported, "{}: {error}", dir.display());
                assert!(off_the_own_path(&config), "{}: an encoder is refused: {error}", dir.display());
                println!("  own path: refused, {}", error.reason());
                continue;
            }
        };
        assert_eq!(need.weights, on_disk, "{}: the estimate counts the files in full", dir.display());
        println!(
            "  need {} = {} of files + {} of copies + {} of tables + {} of activations for a batch of up to {} tokens in up to {} sequences, the longest of {} tokens ({} bytes: {} + {} + {} + {})",
            gib(need.total()),
            gib(need.weights),
            gib(need.copies),
            gib(need.tables),
            gib(need.activations),
            need.batch_tokens,
            need.sequences,
            need.max_length,
            need.total(),
            need.weights,
            need.copies,
            need.tables,
            need.activations
        );

        machine.admit(&need).unwrap_or_else(|error| panic!("{}: {error}", dir.display()));
        // Since plan step 44 the figure of an encoder model holds the
        // largest batch the pipeline packs, bounded by BATCH_TOKENS tokens
        // unless one sequence is longer, and every encoder model the own
        // path serves is under the cap of 8 GiB by that figure (bge-m3
        // among them, which the unbounded batch of step 43 put over it);
        // the assertion is by the figure.
        let verdict = capped.admit(&need);
        assert_eq!(verdict.is_ok(), need.total() <= 8 * GIB, "{}: {verdict:?}", dir.display());
        assert!(need.total() <= 8 * GIB, "{}: an encoder model is under the 8 GiB cap", dir.display());
        match verdict {
            Ok(()) => println!("  8 GiB: admitted"),
            Err(error) => println!("  8 GiB: refused, {}", error.reason()),
        }
    }
}

/// Wraps every file of every model and reads the smallest weight tensor of
/// each on the GPU, comparing with the CPU's reading of the same bytes.
#[test]
#[ignore = "needs the downloaded models; run with ASIRL_MODELS=models and --ignored"]
fn the_gpu_reads_one_tensor_of_every_model_through_the_no_copy_buffer() {
    const WORDS_PER_THREAD: u32 = 64;
    let device = Device::open().expect("a Metal device");
    let library = device.compile(SELFTEST_SOURCE).expect("the self-test shaders");
    for dir in model_dirs() {
        let mut weights = Weights::open(&dir).unwrap_or_else(|error| panic!("{error}"));
        let started = std::time::Instant::now();
        weights.wrap(&device).unwrap_or_else(|error| panic!("{error}"));
        let wrapped = started.elapsed();
        assert!(weights.is_wrapped());
        let wrapped_bytes: usize = weights.buffers().map(|buffer| buffer.expect("wrapped").len()).sum();
        assert!(wrapped_bytes as u64 >= weights.file_bytes());

        // The smallest weight tensor of at least four bytes at a word offset.
        let name = weights
            .names()
            .filter(|name| {
                weights.tensor(name).is_ok_and(|tensor| tensor.bytes().len() >= 4 && tensor.offset() % 4 == 0)
            })
            .min_by_key(|name| weights.describe(name).expect("listed").byte_len())
            .expect("a word-aligned weight tensor");
        let tensor = weights.tensor(name).expect("chosen");
        let bytes = tensor.bytes();
        let words = u32::try_from(bytes.len() / 4).expect("fits");
        let expected = bytes[..words as usize * 4]
            .chunks_exact(4)
            .map(|word| u32::from_ne_bytes(word.try_into().expect("four bytes")))
            .fold(0u32, u32::wrapping_add);

        let operand = tensor.operand().expect("on the GPU");
        let threads = words.div_ceil(WORDS_PER_THREAD).max(1);
        let partials = device.new_buffer(threads as usize * 4).expect("partials");
        let pipeline = library.pipeline("sum_u32", &[Constant::U32(1, WORDS_PER_THREAD)]).expect("sum_u32");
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
        assert_eq!(sum, expected, "{}: {name}", dir.display());
        println!(
            "{}: {} wrapped in {:.1} ms; read {name} ({} {} at offset {} of {}) on the GPU",
            dir.display(),
            gib(wrapped_bytes as u64),
            wrapped.as_secs_f64() * 1000.0,
            tensor.shape().iter().map(ToString::to_string).collect::<Vec<_>>().join("x"),
            tensor.dtype(),
            tensor.offset(),
            tensor.file().file_name().expect("a file").to_string_lossy()
        );
    }
}

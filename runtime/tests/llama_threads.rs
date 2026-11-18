//! The thread test of the llama.cpp path (layer plan `261115-1524-…`, step
//! 11): a llama.cpp context is not thread-safe, and the C interface promises
//! its caller no thread, so the path serialises every call into the context
//! by its own lock (`asirl::llama::embedder`, `# Threads`). The test loads
//! Qwen3-Embedding-0.6B over the llama.cpp backend, embeds one set of texts
//! on one thread, then the same set on sixteen threads at once, and holds
//! every thread's vectors to the bytes of the one thread's.
//!
//! The load uses the cache directory `build/asirl-cache/` (git-ignored),
//! made where missing; the first load of a fresh checkout builds the GGUF
//! file there, every later one hits it. The test prints the cache state and
//! the buffers llama.cpp reported against the budget's estimate of them, and
//! fails where a reported buffer exceeds its estimate
//! (`asirl::weights::budget`, `# The llama.cpp path`). It needs the model
//! under `ASIRL_MODELS` and skips, naming the reason, when the variable is
//! unset or the model is not fetched; it runs in release for the load's
//! sake:
//!
//!     ASIRL_MODELS=models cargo test --offline --release --test llama_threads -- --nocapture

use std::path::{Path, PathBuf};
use std::thread;

use asirl::gpu::Device;
use asirl::model::{Backend, LoadOptions, Model, ModelPath};
use asirl::pipeline::EmbedOptions;
use asirl::weights::budget::Need;

const MODEL: &str = "Qwen3-Embedding-0.6B";
const THREADS: usize = 16;

/// The workspace root, where `make` runs and the relative paths start.
fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("the crate lies in the workspace").to_path_buf()
}

/// The texts: short and long, in several scripts, so that a call packs
/// sequences of different lengths into more than one batch.
fn texts() -> Vec<String> {
    let base = [
        "The quick brown fox jumps over the lazy dog.",
        "Der Zug nach Hamburg fährt heute von Gleis sieben ab.",
        "東京は日本の首都であり、世界最大の都市圏の一つです。",
        "What is the capital of Australia?",
        "Las bibliotecas públicas ofrecen acceso gratuito a libros y revistas.",
        "Photosynthesis converts light energy into chemical energy stored in glucose.",
    ];
    let mut texts: Vec<String> = base.iter().map(|text| (*text).to_owned()).collect();
    for (index, text) in base.iter().enumerate() {
        texts.push(text.repeat(index * 30 + 5));
    }
    texts
}

fn embed(model: &Model, texts: &[&str]) -> Vec<Vec<u32>> {
    let result = model.embed(texts, &EmbedOptions::default()).unwrap_or_else(|error| panic!("{error}"));
    result.embeddings.iter().map(|embedding| embedding.vector.iter().map(|value| value.to_bits()).collect()).collect()
}

#[test]
fn sixteen_threads_hold_the_bytes_of_one() {
    let Some(models) = std::env::var_os("ASIRL_MODELS") else {
        println!("llama_threads: skipped, ASIRL_MODELS is unset");
        return;
    };
    let dir = workspace_root().join(models).join(MODEL);
    if !dir.join("config.json").is_file() {
        println!("llama_threads: skipped, {} is not fetched", dir.display());
        return;
    }
    let cache_dir = workspace_root().join("build/asirl-cache");
    std::fs::create_dir_all(&cache_dir).unwrap_or_else(|error| panic!("{}: {error}", cache_dir.display()));
    let options =
        LoadOptions { backend: Some(Backend::LlamaCpp), cache_dir: Some(cache_dir), ..LoadOptions::default() };
    let model =
        Model::load(&dir, Device::open().expect("a Metal device"), &options).unwrap_or_else(|error| panic!("{error}"));
    let ModelPath::EmbedderLlama(path) = model.path() else {
        panic!("the load took another path than llama.cpp's");
    };
    let settings = path.settings();
    let reported = path.buffers();
    println!(
        "llama_threads: loaded in {:.3} s, cache {:?}{}; n_ctx {} n_ubatch {} n_seq_max {}",
        model.load_seconds(),
        model.cache_state(),
        model.cache_build_seconds().map(|seconds| format!(" in {seconds:.3} s")).unwrap_or_default(),
        settings.rows,
        settings.ubatch,
        settings.sequences
    );
    let estimate =
        Need::estimate_llama(model.config(), reported.model, model.positions(), u64::from(settings.ubatch)).unwrap();
    let reported_activations = reported.kv + reported.compute + reported.output;
    println!(
        "llama_threads: reported model {} KV {} compute {} output {} bytes; the estimate's activation term {} bytes, runtime {} bytes",
        reported.model, reported.kv, reported.compute, reported.output, estimate.activations, estimate.runtime
    );
    assert!(
        reported_activations <= estimate.activations,
        "llama.cpp reported {reported_activations} bytes of context buffers, above the estimate's {}",
        estimate.activations
    );

    let owned = texts();
    let texts: Vec<&str> = owned.iter().map(String::as_str).collect();
    let one = embed(&model, &texts);
    assert_eq!(one.len(), texts.len());
    let model = &model;
    let texts = &texts;
    let all: Vec<Vec<Vec<u32>>> = thread::scope(|scope| {
        let handles: Vec<_> = (0..THREADS).map(|_| scope.spawn(move || embed(model, texts))).collect();
        handles.into_iter().map(|handle| handle.join().expect("a thread panicked")).collect()
    });
    for (index, vectors) in all.iter().enumerate() {
        assert_eq!(vectors, &one, "thread {index} returned other bytes than the single thread");
    }
    println!(
        "llama_threads: {THREADS} threads returned the bytes of one thread for {} texts of {} dimensions",
        texts.len(),
        one[0].len()
    );
}

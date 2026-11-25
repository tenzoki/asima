//! The harness's copy of the budget held to the runtime's own estimates
//! (issue `261122-1600-…`). `bench/harness/memory.py` transcribes the
//! formulas of `crate::weights::budget` for its memory records, because the
//! library publishes no accessor for its figure; a second copy of a formula
//! is what let the two drift once (the MLX path's head term, added to
//! `budget.rs` alone). This test computes, for every encoder model of the
//! set that is fetched (`CLOSENESS_ENCODERS` of the Makefile, read from
//! `ASIRL_MODELS` or `models/`, a model not fetched skipped by name), every
//! estimate the runtime makes for it, and the transcription's for the same
//! `config.json`, through `python3 -B` from the workspace root, and holds
//! the two equal term by term:
//!
//! - the own path's, `Need::estimate`, for the families it serves;
//! - the MLX path's, `Need::estimate_mlx`, for the BERT family, under the
//!   cache rule of a load and the measurement rules 0x, 2x and none;
//! - the llama.cpp path's, `Need::estimate_llama` with the physical batch of
//!   a load, and the build term, `Need::estimate_build`, for Qwen3.
//!
//! - for the two generative models (plan step 55), the MLX path's load,
//!   `Need::estimate_mlx_generate`, the llama.cpp path's load and build,
//!   `Need::estimate_llama_generate` and `Need::estimate_quantise_build`,
//!   for Ministral 3, and, where `build/asirl-cache/` holds the model's
//!   quantised MLX file, `Need::estimate_mlx_build` over the recipe's build
//!   terms against the transcription's reading of that file.
//!
//! Each at the length the load estimates at (`asirl::model::positions_of`,
//! and `generate_context` for a generative load).
//! The file bytes are a stand-in both sides take as given. The test reads
//! `config.json` alone, needs no GPU and runs in `make test`.

use std::path::{Path, PathBuf};
use std::process::Command;

use asirl::config::{Architecture, ModelConfig};
use asirl::gguf::quantise::buffer_bytes;
use asirl::json::Value;
use asirl::llama::decoder::BATCH as DECODER_BATCH;
use asirl::llama::embedder::{ContextSettings, UBATCH};
use asirl::mlx::recipe::Recipe;
use asirl::model::{generate_context, positions_of};
use asirl::weights::Weights;
use asirl::weights::budget::{CacheRule, Need};

/// A stand-in for the bytes of the weight files or the cached GGUF.
const FILE_BYTES: u64 = 1_234_567_891;
/// The memory limit the MLX estimate's unlimited cache fills.
const MEMORY_LIMIT: u64 = 64 << 30;

/// The workspace root, where `make` runs and `bench/` lies.
fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

/// The models directory: `ASIRL_MODELS` where set, else `models/`.
fn models_root() -> PathBuf {
    match std::env::var_os("ASIRL_MODELS") {
        Some(root) if Path::new(&root).is_absolute() => PathBuf::from(root),
        Some(root) => workspace().join(root),
        None => workspace().join("models"),
    }
}

/// `CLOSENESS_ENCODERS` of the Makefile, as `capi_models.rs` reads it.
fn encoder_models() -> Vec<String> {
    let makefile = workspace().join("Makefile");
    let text = std::fs::read_to_string(&makefile).unwrap_or_else(|error| panic!("{}: {error}", makefile.display()));
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix("CLOSENESS_ENCODERS ="))
        .expect("the Makefile holds a CLOSENESS_ENCODERS line");
    line.split_whitespace().map(str::to_owned).collect()
}

/// The transcription's estimates for the model in `dir`, by the names below;
/// `null` where the transcription refuses the family.
const TRANSCRIPTION: &str = r#"
import json, sys
from pathlib import Path
from bench.harness import memory

directory, file_bytes, memory_limit = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
config = memory.read_config(directory)
model_type = config.get("model_type")
out = {}
if model_type in memory.ENCODER_TYPES:
    out["own"] = memory.estimate(config, file_bytes)
if model_type in memory.BERT_TYPES:
    for name, multiple in (("mlx-0x", 0), ("mlx-1x", memory.MLX_CACHE_RULE), ("mlx-2x", 2), ("mlx-none", None)):
        out[name] = memory.mlx_estimate(config, multiple, memory_limit)
if model_type == memory.QWEN3_TYPE:
    out["llama"] = memory.llama_estimate(config, file_bytes)
    out["build"] = memory.build_estimate(config)
if model_type in memory.GENERATIVE_TYPES:
    out["mlx-generate"] = memory.mlx_generate_estimate(config, file_bytes, int(sys.argv[4]))
if model_type == memory.MISTRAL3_TYPE:
    out["llama-generate"] = memory.llama_generate_estimate(config, file_bytes)
    out["quantise-build"] = memory.quantise_build_estimate(config)
if len(sys.argv) > 5:
    cached = memory.safetensors_tensors(Path(sys.argv[5]))
    vocab = memory._decoder(config)["vocab"]
    terms = memory.mlx_build_terms(cached, memory.source_tensors(directory), int(sys.argv[6]), vocab)
    out["mlx-build"] = memory.mlx_build_estimate(terms)
print(json.dumps(out))
"#;

/// The transcription's estimates for the model in `dir`; `extra` are the
/// generative arguments: the largest tensor's stand-in, then, where a
/// cached MLX file is held against the recipe, its path and the page size.
fn transcription(dir: &Path, extra: &[String]) -> Value {
    let output = Command::new("python3")
        .args(["-B", "-c", TRANSCRIPTION])
        .arg(dir)
        .arg(FILE_BYTES.to_string())
        .arg(MEMORY_LIMIT.to_string())
        .args(extra)
        .current_dir(workspace())
        .output()
        .unwrap_or_else(|error| panic!("python3 could not be started: {error}"));
    assert!(
        output.status.success(),
        "the transcription failed on {}: {}",
        dir.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    Value::parse(&output.stdout).unwrap_or_else(|error| panic!("the transcription's output is not JSON: {error}"))
}

/// The transcription's figure `key` of the estimate `name`.
fn figure(estimates: &Value, name: &str, key: &str) -> u64 {
    estimates
        .get(name)
        .unwrap_or_else(|| panic!("the transcription has no estimate {name}"))
        .get(key)
        .and_then(Value::as_u64)
        .unwrap_or_else(|| panic!("the transcription's estimate {name} has no figure {key}"))
}

/// Holds the transcription's estimate `name` equal to `need`, term by term,
/// with the terms the record of that estimate carries.
fn hold(model: &str, estimates: &Value, name: &str, need: &Need, terms: &[(&str, u64)]) {
    for (key, value) in terms {
        assert_eq!(figure(estimates, name, key), *value, "{model}: {name} {key}");
    }
    assert_eq!(figure(estimates, name, "bytes"), need.total(), "{model}: {name} bytes");
}

/// The terms of a load's estimate as a memory record names them.
fn load_terms(need: &Need) -> Vec<(&'static str, u64)> {
    vec![
        ("max_length", need.max_length as u64),
        ("sequences", need.sequences as u64),
        ("batch_tokens", need.batch_tokens as u64),
        ("weight_bytes", need.weights),
        ("copy_bytes", need.copies),
        ("table_bytes", need.tables),
        ("activation_bytes", need.activations),
    ]
}

#[test]
fn the_harness_transcription_equals_the_runtime_estimates_on_every_fetched_model() {
    let root = models_root();
    let mut held = 0;
    for model in encoder_models() {
        let dir = root.join(&model);
        if !dir.join("config.json").is_file() {
            println!("{model}: skipped, {} is not fetched (no config.json)", dir.display());
            continue;
        }
        let config = ModelConfig::read(&dir).unwrap_or_else(|error| panic!("{model}: {error}"));
        let (length, _) = positions_of(&config).unwrap_or_else(|error| panic!("{model}: {error}"));
        let estimates = transcription(&dir, &[]);
        let mut names = Vec::new();
        if matches!(config.architecture, Architecture::Bert(_) | Architecture::XlmRoberta(_) | Architecture::Gte(_)) {
            let need = Need::estimate(&config, FILE_BYTES, length).unwrap_or_else(|error| panic!("{model}: {error}"));
            hold(&model, &estimates, "own", &need, &load_terms(&need));
            names.push("own");
        }
        if matches!(config.architecture, Architecture::Bert(_) | Architecture::XlmRoberta(_)) {
            for (name, rule) in [
                ("mlx-0x", CacheRule::Multiple(0)),
                ("mlx-1x", CacheRule::RULE),
                ("mlx-2x", CacheRule::Multiple(2)),
                ("mlx-none", CacheRule::Unlimited),
            ] {
                let (need, _) = Need::estimate_mlx(&config, length, rule, MEMORY_LIMIT)
                    .unwrap_or_else(|error| panic!("{model}: {error}"));
                let mut terms = load_terms(&need);
                terms.extend([
                    ("staging_bytes", need.staging),
                    ("runtime_bytes", need.runtime),
                    ("cache_bytes", need.cache),
                ]);
                hold(&model, &estimates, name, &need, &terms);
                names.push(name);
            }
        }
        if matches!(config.architecture, Architecture::Qwen3(_)) {
            // The physical batch a load takes, from the context it makes.
            let settings = ContextSettings::for_length(length, UBATCH).expect("the context's settings");
            let need = Need::estimate_llama(&config, FILE_BYTES, length, u64::from(settings.ubatch))
                .unwrap_or_else(|error| panic!("{model}: {error}"));
            assert_eq!(need.batch_tokens, settings.rows as usize, "{model}: the estimate's cells are n_ctx");
            let mut terms = load_terms(&need);
            terms.push(("runtime_bytes", need.runtime));
            hold(&model, &estimates, "llama", &need, &terms);
            let build = Need::estimate_build(&config).unwrap_or_else(|error| panic!("{model}: {error}"));
            hold(
                &model,
                &estimates,
                "build",
                &build,
                &[("table_bytes", build.tables), ("activation_bytes", build.activations)],
            );
            names.extend(["llama", "build"]);
        }
        let transcribed = estimates.as_object().map_or(0, <[(String, Value)]>::len);
        assert_eq!(transcribed, names.len(), "{model}: the transcription and the runtime estimate the same paths");
        println!("{model}: the transcription equals the runtime's {}", names.join(", "));
        held += 1;
    }
    println!("{held} models held");
}

/// The generative models of the set (plan step 55), each held where it is
/// fetched; a model not fetched is skipped by name.
const GENERATIVE_MODELS: [&str; 2] = ["qwen3.5-9b", "ministral-3-14b"];

/// A stand-in for the largest tensor of the cached file.
const LARGEST_TENSOR: u64 = 987_654_321;

/// The quantised MLX file of `model` in the harness's cache directory
/// `build/asirl-cache/` with the weights it was built for, where one was
/// built: `<model>-<weights>-<hash>.safetensors`.
fn cached_mlx_file(model: &str) -> Option<(PathBuf, String)> {
    let dir = workspace().join("build/asirl-cache");
    let prefix = format!("{model}-");
    let entries = std::fs::read_dir(&dir).ok()?;
    entries.filter_map(Result::ok).map(|entry| entry.path()).find_map(|path| {
        let name = path.file_name()?.to_str()?.strip_suffix(".safetensors")?.strip_prefix(&prefix)?.to_owned();
        let (weights, _) = name.rsplit_once('-')?;
        Some((path.clone(), weights.to_owned()))
    })
}

/// The generative estimates (module header of `budget.rs`, `# The
/// generative MLX path`, `# The llama.cpp path`, `# The build`): the MLX
/// load's of both families at the context a load makes, the llama.cpp
/// load's and the quantised GGUF's build term of Ministral 3, and, where
/// the harness's cache holds a quantised MLX file of the model, the MLX
/// build term of the recipe against the transcription's reading of that
/// file and the published headers, the reading `bench/harness/memory.py`
/// makes for its record.
#[test]
fn the_harness_transcription_equals_the_runtime_generative_estimates_on_every_fetched_model() {
    let root = models_root();
    for model in GENERATIVE_MODELS {
        let dir = root.join(model);
        if !dir.join("config.json").is_file() {
            println!("{model}: skipped, {} is not fetched (no config.json)", dir.display());
            continue;
        }
        let config = ModelConfig::read(&dir).unwrap_or_else(|error| panic!("{model}: {error}"));
        let (positions, _) = positions_of(&config).unwrap_or_else(|error| panic!("{model}: {error}"));
        let context = generate_context(positions);
        let page = asirl::gpu::page_size() as u64;
        let mut extra = vec![LARGEST_TENSOR.to_string()];
        let cached = cached_mlx_file(model);
        if let Some((path, _)) = &cached {
            extra.extend([path.display().to_string(), page.to_string()]);
        }
        let estimates = transcription(&dir, &extra);
        let mut names = vec!["mlx-generate"];

        let (need, limits) =
            Need::estimate_mlx_generate(&config, FILE_BYTES, LARGEST_TENSOR, context, CacheRule::RULE, MEMORY_LIMIT)
                .unwrap_or_else(|error| panic!("{model}: {error}"));
        assert_eq!(limits.cache, need.cache, "{model}: the cache limit a load applies is the cache term");
        let mut terms = load_terms(&need);
        terms.extend([("staging_bytes", need.staging), ("runtime_bytes", need.runtime), ("cache_bytes", need.cache)]);
        hold(model, &estimates, "mlx-generate", &need, &terms);

        if matches!(config.architecture, Architecture::Mistral3(_)) {
            let need = Need::estimate_llama_generate(&config, FILE_BYTES, context, u64::from(DECODER_BATCH))
                .unwrap_or_else(|error| panic!("{model}: {error}"));
            let mut terms = load_terms(&need);
            terms.push(("runtime_bytes", need.runtime));
            hold(model, &estimates, "llama-generate", &need, &terms);
            let build = Need::estimate_quantise_build(&config, buffer_bytes())
                .unwrap_or_else(|error| panic!("{model}: {error}"));
            hold(
                model,
                &estimates,
                "quantise-build",
                &build,
                &[("table_bytes", build.tables), ("activation_bytes", build.activations)],
            );
            names.extend(["llama-generate", "quantise-build"]);
        }
        if let Some((path, weights_name)) = &cached {
            let weights = Weights::open(&dir).unwrap_or_else(|error| panic!("{model}: {error}"));
            let recipe = Recipe::for_model(&config, weights_name, &weights)
                .unwrap_or_else(|error| panic!("{model}: {weights_name}: {error}"));
            let vocab = match &config.architecture {
                Architecture::Qwen3_5(qwen) => qwen.decoder.vocab_size,
                Architecture::Mistral3(mistral) => mistral.decoder.vocab_size,
                _ => unreachable!("a generative model"),
            };
            let build = Need::estimate_mlx_build(&recipe.build_terms(page, vocab as u64));
            hold(
                model,
                &estimates,
                "mlx-build",
                &build,
                &[
                    ("weight_bytes", build.weights),
                    ("copy_bytes", build.copies),
                    ("staging_bytes", build.staging),
                    ("table_bytes", build.tables),
                    ("activation_bytes", build.activations),
                    ("runtime_bytes", build.runtime),
                ],
            );
            println!("{model}: the MLX build term held against {}", path.display());
            names.push("mlx-build");
        }
        let transcribed = estimates.as_object().map_or(0, <[(String, Value)]>::len);
        assert_eq!(transcribed, names.len(), "{model}: the transcription and the runtime estimate the same paths");
        println!("{model}: the transcription equals the runtime's {}", names.join(", "));
    }
}

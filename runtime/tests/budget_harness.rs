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
//! Each at the length the load estimates at (`asirl::model::positions_of`).
//! The file bytes are a stand-in both sides take as given. The test reads
//! `config.json` alone, needs no GPU and runs in `make test`.

use std::path::{Path, PathBuf};
use std::process::Command;

use asirl::config::{Architecture, ModelConfig};
use asirl::json::Value;
use asirl::llama::embedder::{ContextSettings, UBATCH};
use asirl::model::positions_of;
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
print(json.dumps(out))
"#;

fn transcription(dir: &Path) -> Value {
    let output = Command::new("python3")
        .args(["-B", "-c", TRANSCRIPTION])
        .arg(dir)
        .arg(FILE_BYTES.to_string())
        .arg(MEMORY_LIMIT.to_string())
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
        let estimates = transcription(&dir);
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

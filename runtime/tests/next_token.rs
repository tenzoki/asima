//! The next-token check of layer plan steps 21 and 22, an engineering check
//! and not the C7 criterion: a generative model over the backend its routing
//! entry names (MLX, step 21, or llama.cpp, step 22), loaded from its cached
//! quantised file, scores every prompt of its generation
//! reference (`bench/reference/<model>/generation.json`, plan step 11) with
//! the reference continuation fed in (teacher forcing), and its most likely
//! token after every fed position is written to the picks file
//! `ASIRL_NEXT_TOKEN_PICKS` names.
//!
//! The verdict is not this test's: `bench/harness/next_token.py` holds the
//! picks to the step's two bars (revision of 2026-11-25), (a) the harness's
//! most likely token over the same quantised configuration (`mlx_lm`'s on
//! MLX, the llama.cpp comparison runner's on llama.cpp) at 99 percent of the
//! continuation positions or more, read from the raw results of the
//! harness's closeness record of that configuration, and (b) the
//! original's at no fewer positions than the model's P54 generative
//! closeness bar, which `bench/harness/closeness_generation.py` holds. Both
//! bars live in the harness so that each is written once; `make
//! next-token-check MODEL=<m>` runs this test, then that module, and fails
//! where either bar fails. The reference's `bf16_tie_positions` are counted
//! apart there. This test prints, per prompt and over all of them, how many
//! positions equal the reference continuation, as a diagnostic that
//! decides nothing.
//!
//! The ignored test reads `ASIRL_MODELS` (the models directory), `ASIRL_MODEL`
//! (the model's directory name), `ASIRL_CACHE_DIR` (the cache) and
//! `ASIRL_NEXT_TOKEN_PICKS` (the picks file), each relative to the workspace
//! unless absolute; `make next-token-check MODEL=<m>` sets them. The
//! configuration is the routing entry of the device's chip class. Where
//! `ASIRL_NEXT_TOKEN_BACKEND` names a backend (`make next-token-check
//! MODEL=<m> BACKEND=<b>`), it is the first entry of the device's class and
//! then of the other class that names that backend, run through the load
//! options `backend` and `weights` where it is the other class's (the 14B's
//! M3-class `mlx` entry on an M2-class machine, step 21's check). The test
//! prints the configuration, how the load used the cache (with the build's
//! seconds and the file's bytes where it built), the load's seconds and the
//! load average at the start.
//!
//! The test that runs by default holds the embedded routing table to the
//! predicates for the generative members: every `mlx` and every `llamacpp`
//! entry names a configuration its backend offers the family in.

use std::ffi::c_int;
use std::path::{Path, PathBuf};
use std::time::Instant;

use asirl::cache::CacheState;
use asirl::config::ModelConfig;
use asirl::device::{ChipClass, chip_class};
use asirl::gpu::Device;
use asirl::json::Value;
use asirl::model::{Backend, Decoder, LoadOptions, Model, is_generative};
use asirl::route::{config_key, embedded};

unsafe extern "C" {
    /// `getloadavg(3)` of the C library.
    fn getloadavg(loadavg: *mut f64, nelem: c_int) -> c_int;
}

fn workspace() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().expect("the crate lies in the workspace").to_path_buf()
}

/// The path a variable names, relative to the workspace unless absolute.
fn variable_path(name: &str) -> Option<PathBuf> {
    let value = PathBuf::from(std::env::var_os(name)?);
    Some(if value.is_absolute() { value } else { workspace().join(value) })
}

fn load_average() -> f64 {
    let mut loads = [0.0f64; 3];
    // SAFETY: the buffer holds the three values asked for.
    let count = unsafe { getloadavg(loads.as_mut_ptr(), 3) };
    if count < 1 { f64::NAN } else { loads[0] }
}

fn ids(value: &Value, key: &str) -> Vec<u32> {
    value
        .get(key)
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("the prompt's {key}"))
        .iter()
        .map(|id| u32::try_from(id.as_u64().expect("an id")).expect("an id of 32 bits"))
        .collect()
}

#[test]
fn the_generative_entries_of_the_embedded_table_name_their_familys_weights() {
    let table = embedded().unwrap_or_else(|error| panic!("{error}"));
    let (mut mlx, mut llama) = (0, 0);
    for class in [ChipClass::M2, ChipClass::M3] {
        for member in table.class(class).members.values() {
            if !matches!(member.model_type.as_str(), "qwen3_5" | "mistral3") {
                continue;
            }
            let offered = member.backend.weights_of(&member.model_type);
            match member.backend {
                Backend::Mlx => {
                    assert_eq!(offered, [member.weights.as_str()], "{} on {}", member.name, class.name());
                    mlx += 1;
                }
                Backend::LlamaCpp => {
                    assert!(offered.contains(&member.weights.as_str()), "{} on {}", member.name, class.name());
                    llama += 1;
                }
                Backend::Own => panic!("{} on {} names the own backend", member.name, class.name()),
            }
        }
    }
    // The 9B on both classes and the 14B on the M3 class over MLX, the 14B
    // on the M2 class over llama.cpp (layer step 20).
    assert_eq!((mlx, llama), (3, 1), "the generative entries that name mlx and llamacpp");
}

/// The load options of the check, the backend they run, and the words that
/// say which entry they follow (module header).
fn configuration(dir: &Path, config: &ModelConfig, cache_dir: PathBuf) -> (LoadOptions, Backend, String) {
    let class = chip_class().unwrap_or_else(|error| panic!("{error}"));
    let other = match class {
        ChipClass::M2 => ChipClass::M3,
        ChipClass::M3 => ChipClass::M2,
    };
    let table = embedded().unwrap_or_else(|error| panic!("{error}"));
    let key = config_key(dir).unwrap_or_else(|error| panic!("{error}"));
    let entry = |class: ChipClass| table.class(class).members.get(&key);
    let base = LoadOptions { cache_dir: Some(cache_dir), ..LoadOptions::default() };
    let wanted = std::env::var("ASIRL_NEXT_TOKEN_BACKEND")
        .ok()
        .filter(|word| !word.is_empty())
        .map(|word| Backend::parse(&word).unwrap_or_else(|error| panic!("ASIRL_NEXT_TOKEN_BACKEND: {error}")));
    let fits = |backend: Backend| wanted.is_none_or(|wanted| wanted == backend);
    match (entry(class), entry(other)) {
        (Some(own), _) if fits(own.backend) => {
            let words = format!(
                "{} on chip class {}: the class's own entry, {} {}",
                own.name,
                class.name(),
                own.backend.name(),
                own.weights
            );
            (base, own.backend, words)
        }
        (own, Some(theirs)) if wanted == Some(theirs.backend) => {
            let words = format!(
                "{} on chip class {}: the {} class's entry, {} {}, by the load option backend (this class's entry names {})",
                theirs.name,
                class.name(),
                other.name(),
                theirs.backend.name(),
                theirs.weights,
                own.map_or("nothing", |own| own.backend.name())
            );
            let options = LoadOptions { backend: Some(theirs.backend), weights: Some(theirs.weights.clone()), ..base };
            (options, theirs.backend, words)
        }
        _ => panic!(
            "{}: no routing entry of either class names {}",
            config.model_type,
            wanted.map_or("anything", Backend::name)
        ),
    }
}

/// The bytes of the cached file the load opened: the one file of the cache
/// whose name starts with the model's and the weights'.
fn cached_bytes(cache_dir: &Path, model: &str, weights: &str) -> Option<u64> {
    let prefix = format!("{model}-{weights}-");
    std::fs::read_dir(cache_dir)
        .ok()?
        .filter_map(Result::ok)
        .find(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            let extension = Path::new(&name).extension().and_then(|extension| extension.to_str());
            name.starts_with(&prefix) && matches!(extension, Some("safetensors" | "gguf"))
        })
        .and_then(|entry| entry.metadata().ok())
        .map(|metadata| metadata.len())
}

/// Writes the picks file `bench/harness/next_token.py` reads (its module
/// header states the layout): the model directory, the backend and weights
/// the load used, and per prompt the most likely token after every fed id.
/// Diagnostic output under `build/`, never a record.
fn write_picks(path: &Path, model: &str, backend: &str, weights: &str, picks: &[(String, Vec<u32>)]) {
    let prompts: Vec<String> = picks
        .iter()
        .map(|(id, ids)| {
            let ids: Vec<String> = ids.iter().map(u32::to_string).collect();
            format!("{{\"id\": \"{id}\", \"most_likely\": [{}]}}", ids.join(", "))
        })
        .collect();
    let text = format!(
        "{{\"schema\": 1, \"model\": \"{model}\", \"backend\": \"{backend}\", \"weights\": \"{weights}\", \"prompts\": [\n{}\n]}}\n",
        prompts.join(",\n")
    );
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap_or_else(|error| panic!("{}: {error}", parent.display()));
    }
    std::fs::write(path, text).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
}

/// The step call over the first 16 continuation tokens of `prompt`, after
/// the prompt less its last token: every score must be finite, and the
/// count of steps whose most likely token is the reference's is returned
/// with the count of steps.
fn step_agreement(decoder: &dyn Decoder, prompt: &Value) -> (usize, usize) {
    let prompt_ids = ids(prompt, "prompt_ids");
    let continuation = ids(prompt, "continuation_ids");
    let steps = 16.min(continuation.len());
    decoder.prompt(&prompt_ids[..prompt_ids.len() - 1]).unwrap_or_else(|error| panic!("{error}"));
    let mut agree = 0;
    let mut previous = prompt_ids[prompt_ids.len() - 1];
    for &expected in &continuation[..steps] {
        let scores = decoder.step(previous).unwrap_or_else(|error| panic!("{error}"));
        assert!(scores.iter().all(|score| score.is_finite()), "the step's scores are finite");
        let best = scores
            .iter()
            .enumerate()
            .fold(
                (0usize, f32::NEG_INFINITY),
                |best, (index, &score)| if score > best.1 { (index, score) } else { best },
            )
            .0;
        agree += usize::from(best == expected as usize);
        previous = expected;
    }
    (agree, steps)
}

#[test]
#[ignore = "needs the model under ASIRL_MODELS and its generation reference; make next-token-check MODEL=<m>"]
fn the_routed_path_writes_its_most_likely_tokens_over_the_generation_reference() {
    let models = variable_path("ASIRL_MODELS").expect("ASIRL_MODELS names the models directory");
    let model = std::env::var("ASIRL_MODEL").expect("ASIRL_MODEL names the model's directory");
    let cache_dir = variable_path("ASIRL_CACHE_DIR").unwrap_or_else(|| workspace().join("build/asirl-cache"));
    let picks_path = variable_path("ASIRL_NEXT_TOKEN_PICKS").expect("ASIRL_NEXT_TOKEN_PICKS names the picks file");
    let dir = models.join(&model);
    let config = ModelConfig::read(&dir).unwrap_or_else(|error| panic!("{error}"));
    assert!(is_generative(&config), "{model} is no generative model");
    let reference_path = workspace().join("bench/reference").join(&model).join("generation.json");
    let reference = Value::read_file(&reference_path).unwrap_or_else(|error| panic!("{error}"));
    let prompts = reference.get("prompts").and_then(Value::as_array).expect("the reference's prompts");

    let (options, backend, words) = configuration(&dir, &config, cache_dir.clone());
    println!("next-token {model}: {words}");
    println!("next-token {model}: load average at the start {:.2}", load_average());
    let started = Instant::now();
    let loaded = Model::load(&dir, Device::open().expect("a Metal device"), &options);
    let loaded = loaded.unwrap_or_else(|error| panic!("{error}"));
    let load_seconds = started.elapsed().as_secs_f64();
    let state = match loaded.cache_state() {
        CacheState::Hit => "hit".to_string(),
        CacheState::Built => format!(
            "built in {:.1} s, {} bytes",
            loaded.cache_build_seconds().unwrap_or(f64::NAN),
            cached_bytes(&cache_dir, &model, loaded.weights_name()).map_or("?".to_string(), |bytes| bytes.to_string())
        ),
        CacheState::Unused => "unused".to_string(),
    };
    println!(
        "next-token {model}: backend {}, weights {}, route {}, cache {state}, file {} bytes, load {load_seconds:.1} s",
        loaded.backend().name(),
        loaded.weights_name(),
        loaded.reason().map_or("none", |reason| reason.name()),
        cached_bytes(&cache_dir, &model, loaded.weights_name()).map_or("?".to_string(), |bytes| bytes.to_string()),
    );
    assert_eq!(loaded.backend(), backend, "the check runs the entry's backend");
    let decoder = loaded.decoder().expect("a generative model has the decoder's calls");

    let (mut total, mut agree) = (0usize, 0usize);
    let clock = Instant::now();
    let mut tokens = 0usize;
    let mut dumped = Vec::with_capacity(prompts.len());
    for prompt in prompts {
        let id = prompt.get("id").and_then(Value::as_str).unwrap_or("?").to_string();
        let prompt_ids = ids(prompt, "prompt_ids");
        let continuation = ids(prompt, "continuation_ids");
        // The prompt, then every continuation token but the last: the
        // prediction at the prompt's last token is the continuation's first.
        let mut fed = prompt_ids.clone();
        fed.extend_from_slice(&continuation[..continuation.len() - 1]);
        tokens += fed.len();
        let picks = decoder.prompt(&fed).unwrap_or_else(|error| panic!("{id}: {error}"));
        assert_eq!(picks.len(), fed.len(), "{id}: one most likely token per fed id");
        let start = prompt_ids.len() - 1;
        let prompt_agree = continuation.iter().zip(&picks[start..]).filter(|(expected, got)| expected == got).count();
        total += continuation.len();
        agree += prompt_agree;
        println!(
            "next-token {model}: {id}: {} prompt tokens, {prompt_agree} of {} positions equal the reference",
            prompt_ids.len(),
            continuation.len()
        );
        dumped.push((id, picks));
    }
    let seconds = clock.elapsed().as_secs_f64();
    write_picks(&picks_path, &model, loaded.backend().name(), loaded.weights_name(), &dumped);

    let first = &prompts[0];
    let (step_agree, steps) = step_agreement(decoder, first);
    println!(
        "next-token {model}: {agree} of {total} positions equal the reference (diagnostic; the verdict is bench/harness/next_token.py's)"
    );
    println!(
        "next-token {model}: {tokens} tokens scored in {seconds:.1} s; the step call agrees at {step_agree} of {steps} steps of {}",
        first.get("id").and_then(Value::as_str).unwrap_or("?")
    );
    println!("next-token {model}: picks written to {}", picks_path.display());
}

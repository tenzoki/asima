//! The C7 test of plan steps 30 and 37 over the full check set of a model:
//! every text or pair of `bench/checksets/closeness/<model>.jsonl` runs
//! through the pipeline its kind names, under the prefixes, the token limit
//! and the window settings the reference record of step 10 states for
//! itself (`bench/reference/<model>/closeness.json`, `producer`), and is
//! compared with the record. The figures are the harness's
//! (`bench/harness/closeness.py`), computed here in the same way, and the
//! thresholds are the spec's C7:
//!
//! - `embed`: the cosine in f64 over the reference's and asirl's vectors; a
//!   text the reference did not answer in full (its state `shortened`)
//!   stays out of the figures and is printed beside them; the pass is every
//!   compared cosine at least 0.999. The test prints the minimum, the first
//!   percentile (the value at index ⌈n / 100⌉ − 1 of the ascending cosines)
//!   and the mean. Where the record carries cut vectors (`cut_dimensions`
//!   of its producer, the optional shortening of C2: snowflake-arctic-embed-m-v2.0
//!   at 256 of its 768 dimensions, step 38), the check set runs once more
//!   per cut with the embedding call's `dimensions`, and the cosines
//!   against the record's cut vectors are held to the same bar and printed
//!   apart. The record cut the normalised vector and normalised again
//!   (`cut_rule`); asirl cuts the pooled row and scales it to unit length,
//!   which is the same vector, because a cut commutes with a uniform
//!   scaling.
//! - `label_tokens`: the share of identical labels over all tokens of the
//!   compared texts, labels compared by index where asirl's token ids
//!   equal the reference's, a text whose ids differ counting with all its
//!   tokens as differing and listed; the pass is a share of at least 0.999.
//!   The window settings are the record's: `stride` and `block_size`
//!   where the reference ran windows (wtpsplit, whose record lists the
//!   text's own tokens without the special positions), the token limit
//!   alone where it shortened (the reference library's token classifier,
//!   whose record keeps them), and `threshold` for a head with one score.
//! - `label_pairs`: the share of pairs with the identical label and the
//!   mean absolute difference of the class probabilities over the compared
//!   pairs and their classes; the pass is a share of at least 0.995 and a
//!   mean difference of at most 0.01.
//!
//! The test records nothing: the harness's `configurations` target writes
//! the closeness record later. Ignored unless `ASIRL_MODELS` names the
//! models directory; `make closeness MODEL=<name>` runs it for one model:
//!
//!     ASIRL_MODELS=models ASIRL_MODEL=all-MiniLM-L6-v2 cargo test --offline --release --test closeness -- --ignored --nocapture every_text
//!
//! `ASIRL_MODEL` names one model directory under `ASIRL_MODELS`, under
//! `bench/checksets/closeness` and under `bench/reference`; without it the
//! test takes every closeness record whose model the runtime can load and
//! says which it skipped and why: an architecture without a path yet
//! (`Unsupported`), or a directory without a weight file the runtime reads
//! (`Missing`).
//!
//! Qwen3-Embedding-0.6B (step 41) runs through the same embedding call
//! with the record's query prefix (`Instruct: Given a web search query,
//! retrieve relevant passages that answer the query\nQuery:`, no space
//! after the colon) and no passage prefix, and its token limit of 32 768;
//! the check set holds a text of exactly 32 768 tokens and one over it,
//! which the record lists as shortened and the test leaves out as the
//! harness does. A batch with such a sequence runs as one command buffer
//! per dispatch with its attention split over threadgroups by key chunk
//! (`OnePass` of `runtime/src/model/encoder_bert.rs`, which carries the
//! runs of 2026-11-13 in which the system ended the longer command buffers
//! and threadgroups).
//!
//! With `ASIRL_BACKEND=mlx` set (the backend variable of
//! `runtime/src/model/mod.rs`; the shader library is the one `make` places
//! beside the test binary), both tests run the
//! MLX path of `runtime/src/mlx/encoder_bert_mlx.rs` in place of the own
//! path, and `every_text` gates on C7 through it as it does through the own
//! path; `ASIRL_MLX_MASK_FORM` selects the attention's mask form for the
//! wall-time measurement of the two forms, which that module's header
//! records. Since layer plan step 9 that holds for the label models too: the
//! two label calls run the MLX path's heads (`# The heads` there) and are
//! held to the token-label and pair-label bars above. Measured through the
//! MLX path on 2026-11-18 on the reference machine: bge-m3 cosine minimum
//! 0.999638 over 254 texts; sat-3l-sm 28 467 of 28 468 token labels
//! identical (share 0.999965); xlm-roberta-base-mapa_coarse-ner 27 953 of
//! 27 953 (share 1.0); bge-m3-zeroshot-v2.0-c 999 of 1 000 pair labels
//! identical, mean absolute probability difference 0.000467.
//!
//! # The llama.cpp path
//!
//! With `ASIRL_BACKEND=llamacpp` (layer plan step 11) both tests run
//! Qwen3-Embedding-0.6B over llama.cpp (`runtime/src/llama/embedder.rs`)
//! from an f16 GGUF the load builds into a scratch cache directory under the
//! system's temporary directory, removed afterwards, never `models/`: the
//! test loads twice, holds the first load to the cache state `Built` and
//! the second to `Hit`, prints both with the build's duration, and runs the
//! check set on the second. `every_text` gates on C7 through that path as
//! through the others.
//!
//! The second test, `the_wall_time_over_the_frozen_request_set`, is a
//! measurement and not a check: it runs the model's frozen request set
//! (`bench/requests/<model>/requests.jsonl`, one call per request, as the
//! protocol runs a project) once to warm up and five times timed, and
//! prints the median wall time beside the kernel bound of step 23
//! (`bench/results/kernel-bounds/encoders.json`) and the fastest baseline
//! that record names. `make closeness` does not run it; it runs with the
//! filter `wall_time` in place of `every_text`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use asirl::cache::CacheState;
use asirl::error::Code;
use asirl::gpu::Device;
use asirl::json::Value;
use asirl::model::encoder_bert::PathOptions;
use asirl::model::{Backend, LoadOptions, Model};
use asirl::pipeline::timers::Timers;
use asirl::pipeline::{EmbedOptions, LabelOptions};

/// Spec C7: every cosine at least this.
const COSINE_MINIMUM: f64 = 0.999;
/// Spec C7: identical token labels for at least this share of the tokens.
const TOKEN_LABEL_SHARE_MINIMUM: f64 = 0.999;
/// Spec C7: identical pair labels for at least this share of the pairs.
const PAIR_LABEL_SHARE_MINIMUM: f64 = 0.995;
/// Spec C7: a mean absolute probability difference of at most this.
const PAIR_PROBABILITY_DIFFERENCE_MAXIMUM: f64 = 0.01;

/// The workspace root, where `make` runs and the relative paths start.
fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("the crate lies in the workspace").to_path_buf()
}

/// The models directory `ASIRL_MODELS` names, read from the workspace root.
fn models_root() -> PathBuf {
    let root = PathBuf::from(std::env::var_os("ASIRL_MODELS").expect("ASIRL_MODELS names the models directory"));
    workspace_root().join(root)
}

/// The model directories to check: `ASIRL_MODEL`, or every directory under
/// `bench/reference` with a closeness record.
fn model_dirs(reference: &Path) -> (Vec<String>, bool) {
    if let Some(model) = std::env::var_os("ASIRL_MODEL") {
        return (vec![model.to_string_lossy().into_owned()], true);
    }
    let mut dirs: Vec<String> = std::fs::read_dir(reference)
        .unwrap_or_else(|error| panic!("{}: {error}", reference.display()))
        .map(|entry| entry.expect("an entry").path())
        .filter(|dir| dir.join("closeness.json").is_file())
        .map(|dir| dir.file_name().expect("a name").to_string_lossy().into_owned())
        .collect();
    dirs.sort();
    (dirs, false)
}

/// One request of a request file or a check set, of any encoder kind.
struct Request {
    id: String,
    kind: String,
    role: String,
    texts: Vec<String>,
    pairs: Vec<(String, String)>,
}

/// Reads the lines of a request file (`## Data Structures` of the plan: one
/// JSON object per line, `id`, `kind`, `role` and `texts`, or `pairs`).
fn read_requests(path: &Path) -> Vec<Request> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    text.lines()
        .filter(|line| !line.is_empty())
        .enumerate()
        .map(|(number, line)| {
            let value = Value::parse(line.as_bytes())
                .unwrap_or_else(|error| panic!("{}:{}: {error}", path.display(), number + 1));
            let string = |key: &str| value.get(key).and_then(Value::as_str).unwrap_or("").to_owned();
            let kind = string("kind");
            let strings = |key: &str| -> Vec<String> {
                value
                    .get(key)
                    .and_then(Value::as_array)
                    .map(|items| items.iter().map(|item| item.as_str().expect("a text").to_owned()).collect())
                    .unwrap_or_default()
            };
            let pairs: Vec<(String, String)> = value
                .get("pairs")
                .and_then(Value::as_array)
                .map(|pairs| {
                    pairs
                        .iter()
                        .map(|pair| {
                            let pair = pair.as_array().expect("a pair");
                            (pair[0].as_str().expect("a text").to_owned(), pair[1].as_str().expect("a text").to_owned())
                        })
                        .collect()
                })
                .unwrap_or_default();
            assert!(
                ["embed", "label_tokens", "label_pairs"].contains(&kind.as_str()),
                "{}:{}: an encoder line, not {kind:?}",
                path.display(),
                number + 1
            );
            Request { id: string("id"), kind, role: string("role"), texts: strings("texts"), pairs }
        })
        .collect()
}

/// One result of the reference record, of any encoder kind.
struct RecordResult {
    request: String,
    index: u64,
    state: String,
    vector: Vec<f64>,
    /// The record's vectors at each cut dimension, in the order of
    /// `Reference::cut_dimensions`.
    cut_vectors: Vec<Vec<f64>>,
    ids: Vec<u32>,
    labels: Vec<u32>,
    label: Option<u64>,
    probabilities: Vec<f64>,
}

/// What the reference record states about its own run and the results it
/// holds.
struct Reference {
    kind: String,
    library: String,
    query_prefix: String,
    passage_prefix: String,
    token_limit: usize,
    stride: Option<usize>,
    threshold: Option<f64>,
    /// The cut dimensions the record carries vectors for (module header).
    cut_dimensions: Vec<usize>,
    /// Per text or pair in check-set order.
    results: Vec<RecordResult>,
}

fn read_reference(path: &Path) -> Reference {
    let record = Value::read_file(path).unwrap_or_else(|error| panic!("{error}"));
    let producer = record.get("producer").unwrap_or_else(|| panic!("{}: no `producer`", path.display()));
    let string = |key: &str| producer.get(key).and_then(Value::as_str).unwrap_or("").to_owned();
    let count = |key: &str| producer.get(key).and_then(Value::as_u64).and_then(|value| usize::try_from(value).ok());
    let cut_dimensions: Vec<usize> = producer
        .get("cut_dimensions")
        .and_then(Value::as_array)
        .map(|cuts| {
            cuts.iter().map(|cut| cut.as_u64().and_then(|cut| usize::try_from(cut).ok()).expect("a cut")).collect()
        })
        .unwrap_or_default();
    let numbers = |result: &Value, key: &str| -> Vec<f64> {
        result
            .get(key)
            .and_then(Value::as_array)
            .map(|values| values.iter().map(|value| value.as_f64().expect("a number")).collect())
            .unwrap_or_default()
    };
    let integers = |result: &Value, key: &str| -> Vec<u32> {
        result
            .get(key)
            .and_then(Value::as_array)
            .map(|values| {
                values.iter().map(|value| u32::try_from(value.as_u64().expect("an integer")).expect("a u32")).collect()
            })
            .unwrap_or_default()
    };
    let results = record
        .get("results")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{}: no `results`", path.display()))
        .iter()
        .map(|result| RecordResult {
            request: result.get("request").and_then(Value::as_str).expect("a request id").to_owned(),
            index: result.get("index").and_then(Value::as_u64).expect("an index"),
            state: result.get("state").and_then(Value::as_str).expect("a state").to_owned(),
            vector: numbers(result, "vector"),
            cut_vectors: cut_dimensions
                .iter()
                .map(|cut| {
                    result
                        .get("cut_vectors")
                        .and_then(|cuts| cuts.get(&cut.to_string()))
                        .map(|vector| {
                            vector.as_array().expect("a vector").iter().map(|v| v.as_f64().expect("a number")).collect()
                        })
                        .unwrap_or_default()
                })
                .collect(),
            ids: integers(result, "ids"),
            labels: integers(result, "labels"),
            label: result.get("label").and_then(Value::as_u64),
            probabilities: numbers(result, "probabilities"),
        })
        .collect();
    Reference {
        kind: record.get("kind").and_then(Value::as_str).unwrap_or("embed").to_owned(),
        library: string("library"),
        query_prefix: string("query_prefix"),
        passage_prefix: string("passage_prefix"),
        token_limit: count("token_limit").unwrap_or_else(|| panic!("{}: no `token_limit`", path.display())),
        stride: count("stride"),
        threshold: producer.get("threshold").and_then(Value::as_f64),
        cut_dimensions,
        results,
    }
}

/// The embedding options of one request under the reference's conditions,
/// cut to `dimensions` where the cut is checked.
fn embed_options_for(reference: &Reference, role: &str, dimensions: Option<usize>) -> EmbedOptions {
    let prefix = match role {
        "query" => &reference.query_prefix,
        "passage" => &reference.passage_prefix,
        other => panic!("a role of {other}"),
    };
    EmbedOptions {
        prefix: (!prefix.is_empty()).then(|| prefix.clone()),
        dimensions,
        token_limit: Some(reference.token_limit),
        refuse_over_limit: false,
    }
}

/// The label options under the reference's conditions (module header).
fn label_options_for(reference: &Reference) -> LabelOptions {
    LabelOptions {
        token_limit: Some(reference.token_limit),
        stride: reference.stride,
        last_window_remainder: false,
        drop_special_positions: reference.library == "wtpsplit",
        threshold: reference.threshold.map(|threshold| threshold as f32),
        refuse_over_limit: false,
    }
}

/// The cosine similarity as `bench/harness/closeness.py` takes it, in f64.
fn cosine(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "vectors of one length");
    let dot: f64 = a.iter().zip(b).map(|(&x, &y)| f64::from(x) * y).sum();
    let norm_a: f64 = a.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
    let norm_b: f64 = b.iter().map(|&y| y * y).sum::<f64>().sqrt();
    assert!(norm_a > 0.0 && norm_b > 0.0, "a zero vector has no cosine similarity");
    dot / (norm_a * norm_b)
}

/// The value at index ⌈n / 100⌉ − 1 of the ascending values, at least 0.
fn first_percentile(values: &[f64]) -> f64 {
    let mut ascending = values.to_vec();
    ascending.sort_by(f64::total_cmp);
    ascending[(values.len().div_ceil(100)).saturating_sub(1)]
}

/// The path options `ASIRL_PATH` names, if set.
fn path_from_env() -> Option<PathOptions> {
    std::env::var("ASIRL_PATH").ok().map(|spec| PathOptions::parse(&spec).unwrap_or_else(|error| panic!("{error}")))
}

/// The path in words for the report line: the options, and on the MLX path
/// (`ASIRL_BACKEND=mlx`) its mask form and the linked MLX's version.
fn describe(model: &Model) -> String {
    let path = model.path();
    if let asirl::model::ModelPath::EmbedderLlama(llama) = path {
        let settings = llama.settings();
        return format!(
            "llama.cpp, n_ctx {} n_ubatch {} n_seq_max {}",
            settings.rows, settings.ubatch, settings.sequences
        );
    }
    if let asirl::model::ModelPath::EncoderBertMlx(mlx) = path {
        return format!(
            "{} over MLX {}, mask form {}",
            path.options().describe(),
            asirl::mlx::version().unwrap_or_else(|error| error.to_string()),
            mlx.mask_form().name()
        );
    }
    path.options().describe()
}

/// A scratch cache directory, removed when dropped (module header, `# The
/// llama.cpp path`).
struct ScratchCache(PathBuf);

impl ScratchCache {
    fn new() -> ScratchCache {
        let dir = std::env::temp_dir().join(format!("asirl-closeness-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap_or_else(|error| panic!("{}: {error}", dir.display()));
        ScratchCache(dir)
    }
}

impl Drop for ScratchCache {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Whether `ASIRL_BACKEND` selects the llama.cpp path.
fn llamacpp_selected() -> bool {
    std::env::var(Backend::VARIABLE).is_ok_and(|value| value == Backend::LlamaCpp.name())
}

/// The llama.cpp path's two loads into an empty scratch cache (module
/// header, `# The llama.cpp path`): the first builds, the second hits, and
/// the second is the model the test runs.
fn load_llamacpp(models: &Path, dir: &str, selected: bool, cache: &ScratchCache) -> Option<Model> {
    let options = LoadOptions { path: path_from_env(), cache_dir: Some(cache.0.clone()), ..LoadOptions::default() };
    let mut loaded = None;
    for (attempt, expected) in [(1, CacheState::Built), (2, CacheState::Hit)] {
        let device = Device::open().expect("a Metal device");
        // The first model is released before the second loads, so that two
        // contexts are never held at once.
        drop(loaded.take());
        match Model::load(&models.join(dir), device, &options) {
            Ok(model) => {
                println!(
                    "closeness {dir}: load {attempt} over llama.cpp in {:.3} s, cache state {:?} ({}){}",
                    model.load_seconds(),
                    model.cache_state(),
                    model.cache_state().number(),
                    model.cache_build_seconds().map(|seconds| format!(", built in {seconds:.3} s")).unwrap_or_default()
                );
                assert_eq!(model.cache_state(), expected, "load {attempt} into the scratch cache");
                loaded = Some(model);
            }
            Err(error) if !selected && matches!(error.code(), Code::Unsupported | Code::Missing) => {
                println!("closeness {dir}: skipped, {error}");
                return None;
            }
            Err(error) => panic!("{error}"),
        }
    }
    loaded
}

/// Loads `dir` with the options `ASIRL_PATH` names and on the backend
/// `ASIRL_BACKEND` selects (`Model::load` reads it; unset is the own path).
fn load(models: &Path, dir: &str, selected: bool) -> Option<Model> {
    if llamacpp_selected() {
        let cache = ScratchCache::new();
        return load_llamacpp(models, dir, selected, &cache);
    }
    let device = Device::open().expect("a Metal device");
    let options = LoadOptions { path: path_from_env(), ..LoadOptions::default() };
    match Model::load(&models.join(dir), device, &options) {
        Ok(model) => {
            println!(
                "closeness {dir}: loaded in {:.3} s with {}; weight copy {} bytes",
                model.load_seconds(),
                describe(&model),
                model.path().own_weight_bytes()
            );
            Some(model)
        }
        Err(error) if !selected && matches!(error.code(), Code::Unsupported | Code::Missing) => {
            println!("closeness {dir}: skipped, {error}");
            None
        }
        Err(error) => panic!("{error}"),
    }
}

/// What asirl answered for one text or pair, in the record's terms.
struct Answer {
    request: String,
    index: u64,
    shortened: bool,
    tokens: usize,
    vector: Vec<f32>,
    ids: Vec<u32>,
    labels: Vec<u32>,
    label: Option<u64>,
    probabilities: Vec<f32>,
}

/// Runs every request of `requests` through the pipeline of its kind, the
/// embedding call cut to `dimensions` where given.
fn answer(model: &Model, reference: &Reference, requests: &[Request], dimensions: Option<usize>) -> Vec<Answer> {
    let mut answers = Vec::with_capacity(reference.results.len());
    for request in requests {
        match request.kind.as_str() {
            "embed" => {
                let texts: Vec<&str> = request.texts.iter().map(String::as_str).collect();
                let result = model
                    .embed(&texts, &embed_options_for(reference, &request.role, dimensions))
                    .unwrap_or_else(|error| panic!("{error}"));
                for (index, embedding) in result.embeddings.into_iter().enumerate() {
                    answers.push(Answer {
                        request: request.id.clone(),
                        index: index as u64,
                        shortened: embedding.shortened,
                        tokens: embedding.tokens,
                        vector: embedding.vector,
                        ids: Vec::new(),
                        labels: Vec::new(),
                        label: None,
                        probabilities: Vec::new(),
                    });
                }
            }
            "label_tokens" => {
                let texts: Vec<&str> = request.texts.iter().map(String::as_str).collect();
                let result =
                    model.label_tokens(&texts, &label_options_for(reference)).unwrap_or_else(|error| panic!("{error}"));
                for (index, text) in result.texts.into_iter().enumerate() {
                    answers.push(Answer {
                        request: request.id.clone(),
                        index: index as u64,
                        shortened: text.shortened,
                        tokens: text.ids.len(),
                        vector: Vec::new(),
                        ids: text.ids,
                        labels: text.labels,
                        label: None,
                        probabilities: Vec::new(),
                    });
                }
            }
            "label_pairs" => {
                let pairs: Vec<(&str, &str)> =
                    request.pairs.iter().map(|(first, second)| (first.as_str(), second.as_str())).collect();
                let result =
                    model.label_pairs(&pairs, &label_options_for(reference)).unwrap_or_else(|error| panic!("{error}"));
                for (index, pair) in result.pairs.into_iter().enumerate() {
                    answers.push(Answer {
                        request: request.id.clone(),
                        index: index as u64,
                        shortened: pair.shortened,
                        tokens: pair.tokens,
                        vector: Vec::new(),
                        ids: Vec::new(),
                        labels: Vec::new(),
                        label: Some(u64::from(pair.label)),
                        probabilities: pair.probabilities,
                    });
                }
            }
            other => panic!("a request of kind {other}"),
        }
    }
    answers
}

/// The embedding figures over the compared texts (module header), and the
/// failures; `what` names the vectors compared (the full vector, or a cut).
fn compare_embeddings(dir: &str, what: &str, cosines: &[f64], seconds: f64, failures: &mut Vec<String>) {
    let minimum = cosines.iter().copied().fold(f64::INFINITY, f64::min);
    let mean = cosines.iter().sum::<f64>() / cosines.len() as f64;
    let below = cosines.iter().filter(|&&value| value < COSINE_MINIMUM).count();
    println!(
        "closeness {dir}: {what}: {} texts compared in {seconds:.3} s; cosine minimum {minimum:.9} (1 − minimum {:.1e}), first percentile {:.9}, mean {mean:.9}; {below} below {COSINE_MINIMUM}",
        cosines.len(),
        1.0 - minimum,
        first_percentile(cosines),
    );
    if below > 0 {
        failures.push(format!(
            "{dir}: {what}: {below} of {} texts below {COSINE_MINIMUM}, the minimum is {minimum:.9}",
            cosines.len()
        ));
    }
}

/// The cut vectors of the record against asirl's embedding cut to each of
/// the record's dimensions (module header): one more pass over the check
/// set per cut, the texts the full comparison compared.
fn compare_cuts(
    dir: &str,
    model: &Model,
    reference: &Reference,
    requests: &[Request],
    compared_indices: &[usize],
    failures: &mut Vec<String>,
) {
    for (position, &cut) in reference.cut_dimensions.iter().enumerate() {
        let started = Instant::now();
        let answers = answer(model, reference, requests, Some(cut));
        let seconds = started.elapsed().as_secs_f64();
        assert_eq!(answers.len(), reference.results.len(), "{dir}: as many cut results as the record");
        let cosines: Vec<f64> = compared_indices
            .iter()
            .map(|&index| {
                let (answer, record) = (&answers[index], &reference.results[index]);
                assert_eq!(answer.vector.len(), cut, "{dir}: asirl's vector is cut to {cut}");
                assert_eq!(record.cut_vectors[position].len(), cut, "{dir}: the record's vector is cut to {cut}");
                cosine(&answer.vector, &record.cut_vectors[position])
            })
            .collect();
        compare_embeddings(dir, &format!("cut to {cut} dimensions"), &cosines, seconds, failures);
    }
}

/// The token-label figures over the compared texts (module header), and
/// the failures.
fn compare_token_labels(dir: &str, compared: &[(&Answer, &RecordResult)], seconds: f64, failures: &mut Vec<String>) {
    let mut total = 0usize;
    let mut identical = 0usize;
    let mut ids_differ = Vec::new();
    let mut differing_texts = 0usize;
    for (answer, record) in compared {
        total += record.labels.len();
        if answer.ids != record.ids {
            ids_differ.push(format!(
                "{} {} (reference {} tokens, asirl {})",
                record.request,
                record.index,
                record.ids.len(),
                answer.ids.len()
            ));
            continue;
        }
        let same = answer.labels.iter().zip(&record.labels).filter(|(a, b)| a == b).count();
        identical += same;
        if same != record.labels.len() {
            differing_texts += 1;
        }
    }
    let share = identical as f64 / total as f64;
    println!(
        "closeness {dir}: {} texts compared in {seconds:.3} s; {total} tokens, {identical} identical labels, share {share:.6} (bar {TOKEN_LABEL_SHARE_MINIMUM}); {differing_texts} texts with a differing label; ids differ on: {}",
        compared.len(),
        if ids_differ.is_empty() { "none".to_string() } else { ids_differ.join("; ") }
    );
    if share < TOKEN_LABEL_SHARE_MINIMUM {
        failures.push(format!(
            "{dir}: {identical} of {total} token labels identical, share {share:.6} below {TOKEN_LABEL_SHARE_MINIMUM}"
        ));
    }
}

/// The pair-label figures over the compared pairs (module header), and the
/// failures.
fn compare_pair_labels(dir: &str, compared: &[(&Answer, &RecordResult)], seconds: f64, failures: &mut Vec<String>) {
    let mut identical = 0usize;
    let mut differences = Vec::new();
    let mut largest = 0.0f64;
    for (answer, record) in compared {
        assert_eq!(
            answer.probabilities.len(),
            record.probabilities.len(),
            "{dir}: {} {}: as many classes as the record",
            record.request,
            record.index
        );
        if answer.label == record.label {
            identical += 1;
        }
        for (a, b) in answer.probabilities.iter().zip(&record.probabilities) {
            let difference = (f64::from(*a) - b).abs();
            largest = largest.max(difference);
            differences.push(difference);
        }
    }
    let share = identical as f64 / compared.len() as f64;
    let mean = differences.iter().sum::<f64>() / differences.len() as f64;
    println!(
        "closeness {dir}: {} pairs compared in {seconds:.3} s; {identical} identical labels, share {share:.4} (bar {PAIR_LABEL_SHARE_MINIMUM}); mean absolute probability difference {mean:.6} (bar {PAIR_PROBABILITY_DIFFERENCE_MAXIMUM}), largest {largest:.6}",
        compared.len()
    );
    if share < PAIR_LABEL_SHARE_MINIMUM {
        failures.push(format!(
            "{dir}: {identical} of {} pair labels identical, share {share:.4} below {PAIR_LABEL_SHARE_MINIMUM}",
            compared.len()
        ));
    }
    if mean > PAIR_PROBABILITY_DIFFERENCE_MAXIMUM {
        failures.push(format!(
            "{dir}: the mean absolute probability difference {mean:.6} is above {PAIR_PROBABILITY_DIFFERENCE_MAXIMUM}"
        ));
    }
}

#[test]
#[ignore = "needs the downloaded models: ASIRL_MODELS=models cargo test --offline --release --test closeness -- --ignored every_text"]
fn every_text_of_the_check_set_reaches_the_bar() {
    let models = models_root();
    let root = workspace_root();
    let reference_root = root.join("bench").join("reference");
    let (dirs, selected) = model_dirs(&reference_root);
    assert!(!dirs.is_empty(), "no closeness record under {}", reference_root.display());
    let mut failures = Vec::new();
    let mut compared_models = 0usize;
    for dir in &dirs {
        let Some(model) = load(&models, dir, selected) else { continue };
        let reference = read_reference(&reference_root.join(dir).join("closeness.json"));
        let requests =
            read_requests(&root.join("bench").join("checksets").join("closeness").join(format!("{dir}.jsonl")));
        let started = Instant::now();
        let answers = answer(&model, &reference, &requests, None);
        let seconds = started.elapsed().as_secs_f64();
        assert_eq!(answers.len(), reference.results.len(), "{dir}: as many results as the record");

        let mut compared = Vec::new();
        let mut compared_indices = Vec::new();
        let mut excluded = Vec::new();
        let mut flags_differing = Vec::new();
        for (index, (answer, record)) in answers.iter().zip(&reference.results).enumerate() {
            assert!(
                answer.request == record.request && answer.index == record.index,
                "{dir}: {} {} stands where the record has {} {}",
                answer.request,
                answer.index,
                record.request,
                record.index
            );
            let shortened_by_reference = record.state == "shortened";
            if answer.shortened != shortened_by_reference {
                flags_differing.push(format!(
                    "{} {}: asirl {}, the reference {}",
                    record.request,
                    record.index,
                    if answer.shortened { "shortened" } else { "ok" },
                    record.state
                ));
            }
            if record.state == "ok" {
                compared.push((answer, record));
                compared_indices.push(index);
            } else {
                excluded.push(format!(
                    "{} {} ({}, asirl {} tokens{})",
                    record.request,
                    record.index,
                    record.state,
                    answer.tokens,
                    if answer.shortened { ", shortened" } else { "" }
                ));
            }
        }
        match reference.kind.as_str() {
            "embed" => {
                let cosines: Vec<f64> =
                    compared.iter().map(|(answer, record)| cosine(&answer.vector, &record.vector)).collect();
                compare_embeddings(dir, "the full vector", &cosines, seconds, &mut failures);
                compare_cuts(dir, &model, &reference, &requests, &compared_indices, &mut failures);
            }
            "label_tokens" => compare_token_labels(dir, &compared, seconds, &mut failures),
            "label_pairs" => compare_pair_labels(dir, &compared, seconds, &mut failures),
            other => panic!("{dir}: a record of kind {other}"),
        }
        println!(
            "closeness {dir}: excluded as the harness excludes them: {}",
            if excluded.is_empty() { "none".to_string() } else { excluded.join("; ") }
        );
        compared_models += 1;
        if !flags_differing.is_empty() {
            failures.push(format!(
                "{dir}: the shortened flag differs from the record's state: {}",
                flags_differing.join("; ")
            ));
        }
    }
    assert!(compared_models > 0, "no model could be loaded");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// What the kernel-bound record holds for a model, for the line beside the
/// wall time: the fp32 bound, the measured path's bound where the record
/// carries one (plan step 44), and the fastest competitor, the interim
/// session's where recorded and the baseline's otherwise.
struct Beside {
    bound: f64,
    bound_measured: Option<f64>,
    competitor: String,
    competitor_median: f64,
}

/// The bounds and the fastest competitor of a model, from
/// `bench/results/kernel-bounds/encoders.json`.
fn bound_and_baseline(root: &Path, dir: &str) -> Option<Beside> {
    let path = root.join("bench").join("results").join("kernel-bounds").join("encoders.json");
    let record = Value::read_file(&path).ok()?;
    let entry = record
        .get("models")?
        .as_array()?
        .iter()
        .find(|entry| entry.get("model").and_then(Value::as_str) == Some(dir))?;
    let bound = entry.get("bound")?.get("median_seconds")?.as_f64()?;
    let bound_measured =
        entry.get("bound_measured").and_then(|bound| bound.get("median_seconds")).and_then(Value::as_f64);
    let (competitor, source) = match entry.get("interim_fastest").filter(|value| value.as_str().is_none()) {
        Some(interim) if interim.get("project").is_some() => (interim, "interim"),
        _ => (entry.get("baseline_fastest")?, "baseline"),
    };
    Some(Beside {
        bound,
        bound_measured,
        competitor: format!("{} ({source})", competitor.get("project")?.as_str()?),
        competitor_median: competitor.get("median_seconds")?.as_f64()?,
    })
}

#[test]
#[ignore = "a measurement: ASIRL_MODELS=models cargo test --offline --release --test closeness -- --ignored --nocapture wall_time"]
fn the_wall_time_over_the_frozen_request_set() {
    let models = models_root();
    let root = workspace_root();
    let reference_root = root.join("bench").join("reference");
    let (dirs, selected) = model_dirs(&reference_root);
    for dir in &dirs {
        let Some(model) = load(&models, dir, selected) else { continue };
        let reference = read_reference(&reference_root.join(dir).join("closeness.json"));
        let requests = read_requests(&root.join("bench").join("requests").join(dir).join("requests.jsonl"));
        let run = || {
            let started = Instant::now();
            let answers = answer(&model, &reference, &requests, None);
            let tokens = answers.iter().map(|answer| answer.tokens).sum::<usize>();
            (started.elapsed().as_secs_f64(), answers.len(), tokens)
        };
        let (warm_up, items, tokens) = run();
        let mut passes: Vec<f64> = (0..5).map(|_| run().0).collect();
        passes.sort_by(f64::total_cmp);
        let median = passes[2];
        let spread = passes[4] - passes[0];
        let beside = match bound_and_baseline(&root, dir) {
            Some(Beside { bound, bound_measured, competitor, competitor_median }) => {
                let measured = bound_measured.map_or(String::new(), |measured| {
                    format!(", measured-path bound {measured:.3} s ({:.2} × it)", median / measured)
                });
                format!(
                    "fp32 kernel bound {bound:.3} s ({:.2} × the bound){measured}, fastest competitor {competitor} {competitor_median:.3} s ({:.2} × the competitor)",
                    median / bound,
                    median / competitor_median
                )
            }
            None => "no kernel bound recorded".to_string(),
        };
        println!(
            "wall time {dir}: {} requests, {items} texts or pairs, {tokens} tokens; warm-up {warm_up:.3} s, timed passes {passes:?}; median {median:.3} s, spread {spread:.3} s; {beside}",
            requests.len()
        );
        if std::env::var_os("ASIRL_TIMERS").is_some() {
            let mut timers = Timers::new();
            for request in &requests {
                match reference.kind.as_str() {
                    "embed" => {
                        let texts: Vec<&str> = request.texts.iter().map(String::as_str).collect();
                        model
                            .embed_timed(&texts, &embed_options_for(&reference, &request.role, None), &mut timers)
                            .unwrap_or_else(|error| panic!("{error}"));
                    }
                    "label_tokens" => {
                        let texts: Vec<&str> = request.texts.iter().map(String::as_str).collect();
                        model
                            .label_tokens_timed(&texts, &label_options_for(&reference), &mut timers)
                            .unwrap_or_else(|error| panic!("{error}"));
                    }
                    "label_pairs" => {
                        let pairs: Vec<(&str, &str)> =
                            request.pairs.iter().map(|(first, second)| (first.as_str(), second.as_str())).collect();
                        model
                            .label_pairs_timed(&pairs, &label_options_for(&reference), &mut timers)
                            .unwrap_or_else(|error| panic!("{error}"));
                    }
                    other => panic!("a record of kind {other}"),
                }
            }
            println!("stage {dir}: one pass with a command buffer per dispatch\n{timers}");
        }
    }
}

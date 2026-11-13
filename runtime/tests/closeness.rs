//! The C7 test of plan step 30 over the full check set of a model: every
//! text of `bench/checksets/closeness/<model>.jsonl` is embedded through
//! the pipeline, under the prefixes and the token limit the reference
//! record of step 10 states for itself (`bench/reference/<model>/closeness.json`,
//! `producer`), and compared with the recorded vector by cosine similarity.
//! The figures are the harness's (`bench/harness/closeness.py`): the
//! cosine is taken in f64 over the reference's and asima's vectors, a text
//! the reference did not answer in full (its state `shortened`) stays out
//! of the figures and is printed beside them, and the pass is every
//! compared cosine at least 0.999 (spec `## Closeness`). The test prints
//! the minimum, the first percentile (the value at index ⌈n / 100⌉ − 1 of
//! the ascending cosines) and the mean, and it records nothing: the
//! harness's `configurations` target writes the closeness record later.
//! Ignored unless `ASIMA_MODELS` names the models directory; `make closeness
//! MODEL=<name>` runs it for one model:
//!
//!     ASIMA_MODELS=models ASIMA_MODEL=all-MiniLM-L6-v2 cargo test --offline --release --test closeness -- --ignored --nocapture every_text
//!
//! `ASIMA_MODEL` names one model directory under `ASIMA_MODELS`, under
//! `bench/checksets/closeness` and under `bench/reference`; without it the
//! test takes every closeness record whose model the runtime can load and
//! says which it skipped and why: an architecture without a path yet
//! (`Unsupported`), or a directory without a weight file the runtime reads
//! (`Missing`; since step 36 the reader takes `pytorch_model.bin` as well,
//! so bge-m3 is no longer skipped).
//!
//! The second test, `the_wall_time_over_the_frozen_request_set`, is a
//! measurement and not a check: it embeds the model's frozen request set
//! (`bench/requests/<model>/requests.jsonl`, one call per request, as the
//! protocol runs a project) once to warm up and five times timed, and
//! prints the median wall time beside the kernel bound of step 23
//! (`bench/results/kernel-bounds/encoders.json`) and the fastest baseline
//! that record names. `make closeness` does not run it; it runs with the
//! filter `wall_time` in place of `every_text`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use asima::error::Code;
use asima::gpu::Device;
use asima::json::Value;
use asima::model::encoder_bert::PathOptions;
use asima::model::{LoadOptions, Model, ModelPath};
use asima::pipeline::EmbedOptions;
use asima::pipeline::timers::Timers;

/// Spec C7: every cosine at least this.
const COSINE_MINIMUM: f64 = 0.999;

/// The workspace root, where `make` runs and the relative paths start.
fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("the crate lies in the workspace").to_path_buf()
}

/// The models directory `ASIMA_MODELS` names, read from the workspace root.
fn models_root() -> PathBuf {
    let root = PathBuf::from(std::env::var_os("ASIMA_MODELS").expect("ASIMA_MODELS names the models directory"));
    workspace_root().join(root)
}

/// The model directories to check: `ASIMA_MODEL`, or every directory under
/// `bench/reference` with a closeness record.
fn model_dirs(reference: &Path) -> (Vec<String>, bool) {
    if let Some(model) = std::env::var_os("ASIMA_MODEL") {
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

/// One embedding request of a request file or a check set.
struct Request {
    id: String,
    role: String,
    texts: Vec<String>,
}

/// Reads the `embed` lines of a request file (`## Data Structures` of the
/// plan: one JSON object per line, `id`, `kind`, `role`, `texts`).
fn read_requests(path: &Path) -> Vec<Request> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    text.lines()
        .filter(|line| !line.is_empty())
        .enumerate()
        .map(|(number, line)| {
            let value = Value::parse(line.as_bytes())
                .unwrap_or_else(|error| panic!("{}:{}: {error}", path.display(), number + 1));
            let string = |key: &str| {
                value
                    .get(key)
                    .and_then(Value::as_str)
                    .map_or_else(|| panic!("{}:{}: no `{key}`", path.display(), number + 1), str::to_owned)
            };
            assert_eq!(string("kind"), "embed", "{}:{}: an embed line", path.display(), number + 1);
            let texts = value
                .get("texts")
                .and_then(Value::as_array)
                .unwrap_or_else(|| panic!("{}:{}: no `texts`", path.display(), number + 1))
                .iter()
                .map(|text| text.as_str().expect("a text").to_owned())
                .collect();
            Request { id: string("id"), role: string("role"), texts }
        })
        .collect()
}

/// What the reference record states about its own run and the vectors it
/// holds.
struct Reference {
    query_prefix: String,
    passage_prefix: String,
    token_limit: usize,
    /// Per text in check-set order: request, index, state, vector.
    results: Vec<(String, u64, String, Vec<f64>)>,
}

fn read_reference(path: &Path) -> Reference {
    let record = Value::read_file(path).unwrap_or_else(|error| panic!("{error}"));
    let producer = record.get("producer").unwrap_or_else(|| panic!("{}: no `producer`", path.display()));
    let string = |key: &str| producer.get(key).and_then(Value::as_str).unwrap_or("").to_owned();
    let cuts = producer.get("cut_dimensions").and_then(Value::as_array).map_or(0, <[Value]>::len);
    assert_eq!(cuts, 0, "{}: the record's vectors are at the full dimension", path.display());
    let results = record
        .get("results")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{}: no `results`", path.display()))
        .iter()
        .map(|result| {
            let vector = result
                .get("vector")
                .and_then(Value::as_array)
                .map(|vector| vector.iter().map(|value| value.as_f64().expect("a number")).collect())
                .unwrap_or_default();
            (
                result.get("request").and_then(Value::as_str).expect("a request id").to_owned(),
                result.get("index").and_then(Value::as_u64).expect("an index"),
                result.get("state").and_then(Value::as_str).expect("a state").to_owned(),
                vector,
            )
        })
        .collect();
    Reference {
        query_prefix: string("query_prefix"),
        passage_prefix: string("passage_prefix"),
        token_limit: producer
            .get("token_limit")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .unwrap_or_else(|| panic!("{}: no `token_limit`", path.display())),
        results,
    }
}

/// The options of one request under the reference's conditions.
fn options_for(reference: &Reference, role: &str) -> EmbedOptions {
    let prefix = match role {
        "query" => &reference.query_prefix,
        "passage" => &reference.passage_prefix,
        other => panic!("a role of {other}"),
    };
    EmbedOptions {
        prefix: (!prefix.is_empty()).then(|| prefix.clone()),
        dimensions: None,
        token_limit: Some(reference.token_limit),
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

/// The path options `ASIMA_PATH` names, if set.
fn path_from_env() -> Option<PathOptions> {
    std::env::var("ASIMA_PATH").ok().map(|spec| PathOptions::parse(&spec).unwrap_or_else(|error| panic!("{error}")))
}

fn load(models: &Path, dir: &str, selected: bool) -> Option<Model> {
    let device = Device::open().expect("a Metal device");
    let options = LoadOptions { path: path_from_env(), ..LoadOptions::default() };
    match Model::load(&models.join(dir), device, &options) {
        Ok(model) => {
            let ModelPath::EncoderBert(path) = model.path();
            println!(
                "closeness {dir}: loaded in {:.3} s with {}; weight copy {} bytes",
                model.load_seconds(),
                path.options().describe(),
                path.own_weight_bytes()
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

#[test]
#[ignore = "needs the downloaded models: ASIMA_MODELS=models cargo test --offline --release --test closeness -- --ignored every_text"]
fn every_text_of_the_check_set_reaches_the_cosine_bar() {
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
        let mut results = Vec::with_capacity(reference.results.len());
        for request in &requests {
            let texts: Vec<&str> = request.texts.iter().map(String::as_str).collect();
            let result =
                model.embed(&texts, &options_for(&reference, &request.role)).unwrap_or_else(|error| panic!("{error}"));
            for (index, embedding) in result.embeddings.into_iter().enumerate() {
                results.push((request.id.clone(), index as u64, embedding));
            }
        }
        let seconds = started.elapsed().as_secs_f64();
        assert_eq!(results.len(), reference.results.len(), "{dir}: as many texts as the record");

        let mut cosines = Vec::new();
        let mut excluded = Vec::new();
        let mut flags_differing = Vec::new();
        for ((request, index, embedding), (want_request, want_index, state, vector)) in
            results.iter().zip(&reference.results)
        {
            assert!(
                request == want_request && index == want_index,
                "{dir}: {request} {index} stands where the record has {want_request} {want_index}"
            );
            let similarity = cosine(&embedding.vector, vector);
            let shortened_by_reference = state == "shortened";
            if embedding.shortened != shortened_by_reference {
                flags_differing.push(format!(
                    "{request} {index}: asima {}, the reference {state}",
                    if embedding.shortened { "shortened" } else { "ok" }
                ));
            }
            if state == "ok" {
                cosines.push(similarity);
            } else {
                excluded
                    .push(format!("{request} {index} ({state}, {} tokens): cosine {similarity:.9}", embedding.tokens));
            }
        }
        let minimum = cosines.iter().copied().fold(f64::INFINITY, f64::min);
        let mean = cosines.iter().sum::<f64>() / cosines.len() as f64;
        let below = cosines.iter().filter(|&&value| value < COSINE_MINIMUM).count();
        println!(
            "closeness {dir}: {} texts compared in {seconds:.3} s; cosine minimum {minimum:.9} (1 − minimum {:.1e}), first percentile {:.9}, mean {mean:.9}; {below} below {COSINE_MINIMUM}; excluded as the harness excludes them: {}",
            cosines.len(),
            1.0 - minimum,
            first_percentile(&cosines),
            if excluded.is_empty() { "none".to_string() } else { excluded.join("; ") }
        );
        compared_models += 1;
        if below > 0 {
            failures.push(format!(
                "{dir}: {below} of {} texts below {COSINE_MINIMUM}, the minimum is {minimum:.9}",
                cosines.len()
            ));
        }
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

/// The kernel bound and the fastest baseline of a model, from
/// `bench/results/kernel-bounds/encoders.json`.
fn bound_and_baseline(root: &Path, dir: &str) -> Option<(f64, String, f64)> {
    let path = root.join("bench").join("results").join("kernel-bounds").join("encoders.json");
    let record = Value::read_file(&path).ok()?;
    let entry = record
        .get("models")?
        .as_array()?
        .iter()
        .find(|entry| entry.get("model").and_then(Value::as_str) == Some(dir))?;
    let bound = entry.get("bound")?.get("median_seconds")?.as_f64()?;
    let baseline = entry.get("baseline_fastest")?;
    Some((bound, baseline.get("project")?.as_str()?.to_owned(), baseline.get("median_seconds")?.as_f64()?))
}

#[test]
#[ignore = "a measurement: ASIMA_MODELS=models cargo test --offline --release --test closeness -- --ignored --nocapture wall_time"]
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
            let mut texts_embedded = 0usize;
            let mut tokens = 0usize;
            for request in &requests {
                let texts: Vec<&str> = request.texts.iter().map(String::as_str).collect();
                let result = model
                    .embed(&texts, &options_for(&reference, &request.role))
                    .unwrap_or_else(|error| panic!("{error}"));
                texts_embedded += result.embeddings.len();
                tokens += result.embeddings.iter().map(|embedding| embedding.tokens).sum::<usize>();
            }
            (started.elapsed().as_secs_f64(), texts_embedded, tokens)
        };
        let (warm_up, texts, tokens) = run();
        let mut passes: Vec<f64> = (0..5).map(|_| run().0).collect();
        passes.sort_by(f64::total_cmp);
        let median = passes[2];
        let spread = passes[4] - passes[0];
        let beside = match bound_and_baseline(&root, dir) {
            Some((bound, project, baseline)) => {
                format!(
                    "kernel bound {bound:.3} s ({:.2} × the bound), fastest baseline {project} {baseline:.3} s ({:.2} × the baseline)",
                    median / bound,
                    median / baseline
                )
            }
            None => "no kernel bound recorded".to_string(),
        };
        println!(
            "wall time {dir}: {} requests, {texts} texts, {tokens} tokens; warm-up {warm_up:.3} s, timed passes {passes:?}; median {median:.3} s, spread {spread:.3} s; {beside}",
            requests.len()
        );
        if std::env::var_os("ASIMA_TIMERS").is_some() {
            let mut timers = Timers::new();
            for request in &requests {
                let texts: Vec<&str> = request.texts.iter().map(String::as_str).collect();
                model
                    .embed_timed(&texts, &options_for(&reference, &request.role), &mut timers)
                    .unwrap_or_else(|error| panic!("{error}"));
            }
            println!("stage {dir}: one pass with a command buffer per dispatch\n{timers}");
        }
    }
}

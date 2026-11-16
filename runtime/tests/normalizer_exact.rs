//! The normaliser stage alone against the reference records of plan step
//! 10, `bench/reference/<model>/tokenizer.json`: for every text of the
//! check set, the text through the file's normaliser must equal the
//! record's `normalized`. The stage is read through
//! `TokenizerFile::read_normalizer_stage`, which passes over the model and
//! the pre-tokeniser, so a model whose tokenizer does not load as a whole
//! yet (the XLM-R family before plan step 34) is still checked. Ignored
//! unless `ASIRL_MODELS` names the models directory:
//!
//!     ASIRL_MODELS=models cargo test --offline --test normalizer_exact -- --ignored --nocapture
//!
//! `ASIRL_TOK_MODEL` restricts the run to one model directory, as in
//! `tok_exact`; a normaliser that does not load then fails the test.
//! Without it the test takes every reference record whose normaliser the
//! runtime can read, says which it skipped and why, and prints, per model,
//! how many texts it compared and how many differ. It fails naming the
//! first differing text with both forms. A model whose file has no
//! normaliser is compared too: its record's `normalized` must equal the
//! text.

use std::path::{Path, PathBuf};

use asirl::error::Code;
use asirl::json::Value;
use asirl::tokenizer::TokenizerFile;

/// The workspace root, where `make` runs and the relative paths start.
fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("the crate lies in the workspace").to_path_buf()
}

/// The models directory `ASIRL_MODELS` names, read from the workspace root.
fn models_root() -> PathBuf {
    let root = PathBuf::from(std::env::var_os("ASIRL_MODELS").expect("ASIRL_MODELS names the models directory"));
    workspace_root().join(root)
}

/// The model directories to check: `ASIRL_TOK_MODEL`, or every directory
/// under `bench/reference` with a tokenizer record.
fn model_dirs(reference: &Path) -> (Vec<String>, bool) {
    if let Some(model) = std::env::var_os("ASIRL_TOK_MODEL") {
        return (vec![model.to_string_lossy().into_owned()], true);
    }
    let mut dirs: Vec<String> = std::fs::read_dir(reference)
        .unwrap_or_else(|error| panic!("{}: {error}", reference.display()))
        .map(|entry| entry.expect("an entry").path())
        .filter(|dir| dir.join("tokenizer.json").is_file())
        .map(|dir| dir.file_name().expect("a name").to_string_lossy().into_owned())
        .collect();
    dirs.sort();
    (dirs, false)
}

/// One text of the record: the input and the normalised form.
struct Entry {
    id: String,
    text: String,
    normalized: String,
}

fn read_record(path: &Path) -> Vec<Entry> {
    let record = Value::read_file(path).unwrap_or_else(|error| panic!("{error}"));
    let texts =
        record.get("texts").and_then(Value::as_array).unwrap_or_else(|| panic!("{}: no `texts`", path.display()));
    texts
        .iter()
        .map(|text| {
            let string = |key: &str| {
                text.get(key)
                    .and_then(Value::as_str)
                    .map_or_else(|| panic!("{}: a text lacks `{key}`", path.display()), str::to_owned)
            };
            Entry { id: string("id"), text: string("text"), normalized: string("normalized") }
        })
        .collect()
}

#[test]
#[ignore = "needs the downloaded models: ASIRL_MODELS=models cargo test --offline --test normalizer_exact -- --ignored"]
fn the_normalised_forms_equal_the_reference_record() {
    let models = models_root();
    let reference = workspace_root().join("bench").join("reference");
    let (dirs, selected) = model_dirs(&reference);
    assert!(!dirs.is_empty(), "no tokenizer record under {}", reference.display());
    let mut failures = Vec::new();
    let mut compared_models = 0usize;
    for dir in &dirs {
        let tokenizer_path = models.join(dir).join("tokenizer.json");
        let normalizer = match TokenizerFile::read_normalizer_stage(&tokenizer_path) {
            Ok(normalizer) => normalizer,
            Err(error) if !selected && error.code() == Code::Unsupported => {
                println!("normalizer-check {dir}: skipped, {error}");
                continue;
            }
            Err(error) => panic!("{error}"),
        };
        let stage = normalizer.as_ref().map_or_else(|| "no normaliser".to_owned(), |n| format!("{n:?}"));
        let texts = read_record(&reference.join(dir).join("tokenizer.json"));
        let mut differing = 0usize;
        let mut first = None;
        for text in &texts {
            let ours = normalizer.as_ref().map_or_else(|| text.text.clone(), |n| n.normalize(&text.text));
            if ours != text.normalized {
                differing += 1;
                if first.is_none() {
                    first = Some(format!(
                        "text {} differs:\n  text:       {:?}\n  normalised: asirl     {:?}\n              reference {:?}",
                        text.id, text.text, ours, text.normalized
                    ));
                }
            }
        }
        println!("normalizer-check {dir}: {} texts compared, {differing} differing ({stage})", texts.len());
        compared_models += 1;
        if let Some(first) = first {
            failures.push(format!("{dir}: {first}"));
        }
    }
    assert!(compared_models > 0, "no model's normaliser could be read");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

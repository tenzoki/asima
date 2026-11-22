//! The tokenizers against the reference records of plan step 10,
//! `bench/reference/<model>/tokenizer.json`: for every text of the check
//! set, the ids asirl produces must equal the record's, and the whole text
//! through the normaliser must equal the record's `normalized`. Ignored
//! unless `ASIRL_MODELS` names the models directory; `make tok-check
//! MODEL=<name>` runs it for one model:
//!
//!     ASIRL_MODELS=models ASIRL_TOK_MODEL=all-MiniLM-L6-v2 cargo test --offline --test tok_exact -- --ignored --nocapture
//!
//! `ASIRL_TOK_MODEL` names the model's directory under `ASIRL_MODELS` and
//! under `bench/reference`. Without it the test takes every reference
//! record whose tokenizer the runtime can load, and says which it skipped
//! and why; with it, a tokenizer that does not load fails the test. The
//! record carries the input beside the output, so no check set is parsed
//! here. The test prints, per model, how many texts it compared and how
//! many differ, and fails naming the first differing text with both id
//! sequences and both normalised forms.
//!
//! For a tokenizer with a byte-level decoder the test also decodes, twice:
//! all ids at once, and one id at a time through a `DecodeStream`, the
//! pieces joined, which is how generation returns its text (plan step 46).
//! Where the model has a decoding record, `bench/reference/<model>/decoded.json`
//! (the two generative models), the ids are the record's, the special
//! tokens are kept as the record's rule states, and both texts must equal
//! the record's `decoded`, never the input text: for qwen3.5-9b NFC changes
//! two texts and the reference decodes to the normalised form. Without
//! that record (Qwen3-Embedding-0.6B) the ids are the tokenizer record's,
//! the special tokens are skipped, and both texts must equal the record's
//! `normalized`: the reference gives that equality for every text of both
//! Qwen check sets (measured 2026-11-13 in `bench/.venv`).

use std::path::{Path, PathBuf};

use asirl::error::Code;
use asirl::json::Value;
use asirl::tokenizer::{DecodeStream, Decoder, Tokenizer};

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

/// One text of the record.
struct Entry {
    id: String,
    text: String,
    normalized: String,
    ids: Vec<u32>,
    tokens: Vec<String>,
}

fn read_record(path: &Path) -> Vec<Entry> {
    let record = Value::read_file(path).unwrap_or_else(|error| panic!("{error}"));
    let texts =
        record.get("texts").and_then(Value::as_array).unwrap_or_else(|| panic!("{}: no `texts`", path.display()));
    texts
        .iter()
        .map(|text| {
            let string = |key: &str| string_of(text, key, path);
            let ids = ids_of(text, path);
            let tokens = text
                .get("tokens")
                .and_then(Value::as_array)
                .map(|tokens| tokens.iter().map(|token| token.as_str().expect("a token").to_owned()).collect())
                .unwrap_or_default();
            Entry { id: string("id"), text: string("text"), normalized: string("normalized"), ids, tokens }
        })
        .collect()
}

/// One text of a decoding record: the ids and the text the reference
/// decodes them to.
struct DecodeCase {
    id: String,
    ids: Vec<u32>,
    decoded: String,
}

fn ids_of(text: &Value, path: &Path) -> Vec<u32> {
    text.get("ids").and_then(Value::as_array).map_or_else(
        || panic!("{}: a text lacks `ids`", path.display()),
        |ids| ids.iter().map(|id| id.as_u64().and_then(|id| u32::try_from(id).ok()).expect("an id")).collect(),
    )
}

fn string_of(text: &Value, key: &str, path: &Path) -> String {
    text.get(key)
        .and_then(Value::as_str)
        .map_or_else(|| panic!("{}: a text lacks `{key}`", path.display()), str::to_owned)
}

fn read_decoded(path: &Path) -> Vec<DecodeCase> {
    let record = Value::read_file(path).unwrap_or_else(|error| panic!("{error}"));
    let texts =
        record.get("texts").and_then(Value::as_array).unwrap_or_else(|| panic!("{}: no `texts`", path.display()));
    texts
        .iter()
        .map(|text| DecodeCase {
            id: string_of(text, "id", path),
            ids: ids_of(text, path),
            decoded: string_of(text, "decoded", path),
        })
        .collect()
}

/// The text of `ids` one id at a time, the pieces joined with what the
/// stream holds at the end.
fn decode_streamed(tokenizer: &Tokenizer, ids: &[u32], skip_special_tokens: bool) -> String {
    let mut stream = DecodeStream::new(skip_special_tokens);
    let mut text = String::new();
    for &id in ids {
        text.push_str(&tokenizer.decode_piece(&mut stream, &[id]).unwrap_or_else(|error| panic!("{error}")));
    }
    text + &stream.finish()
}

/// The first differing text of a model, described.
fn describe(text: &Entry, ours: &[u32], normalized: &str) -> String {
    let first_differing_id =
        ours.iter().zip(&text.ids).position(|(a, b)| a != b).unwrap_or(ours.len().min(text.ids.len()));
    format!(
        "text {} differs:\n  text:       {:?}\n  normalised: asirl     {:?}\n              reference {:?}\n  ids differ at index {first_differing_id} (asirl {} ids, reference {} ids):\n              asirl     {:?}\n              reference {:?}\n              reference tokens {:?}",
        text.id,
        text.text,
        normalized,
        text.normalized,
        ours.len(),
        text.ids.len(),
        ours,
        text.ids,
        text.tokens
    )
}

#[test]
#[ignore = "needs the downloaded models: ASIRL_MODELS=models cargo test --offline --test tok_exact -- --ignored"]
fn the_ids_and_normalised_forms_equal_the_reference_record() {
    let models = models_root();
    let reference = workspace_root().join("bench").join("reference");
    let (dirs, selected) = model_dirs(&reference);
    assert!(!dirs.is_empty(), "no tokenizer record under {}", reference.display());
    let mut failures = Vec::new();
    let mut compared_models = 0usize;
    for dir in &dirs {
        let tokenizer_path = models.join(dir).join("tokenizer.json");
        let tokenizer = match Tokenizer::load(&tokenizer_path) {
            Ok(tokenizer) => tokenizer,
            Err(error) if !selected && error.code() == Code::Unsupported => {
                println!("tok-check {dir}: skipped, {error}");
                continue;
            }
            Err(error) => panic!("{error}"),
        };
        let texts = read_record(&reference.join(dir).join("tokenizer.json"));
        let byte_level = matches!(tokenizer.decoder(), Some(Decoder::ByteLevel(_)));
        let mut ids_differing = 0usize;
        let mut normalized_differing = 0usize;
        let mut decoded_differing = 0usize;
        let mut first = None;
        for text in &texts {
            let encoding = tokenizer.encode(&text.text, None);
            let normalized = tokenizer.normalize(&text.text);
            let ids_differ = encoding.ids != text.ids;
            let normalized_differs = normalized != text.normalized;
            ids_differing += usize::from(ids_differ);
            normalized_differing += usize::from(normalized_differs);
            if (ids_differ || normalized_differs) && first.is_none() {
                first = Some(describe(text, &encoding.ids, &normalized));
            }
        }
        if byte_level {
            let decoded_path = reference.join(dir).join("decoded.json");
            let (cases, skip_special_tokens): (Vec<DecodeCase>, bool) = if decoded_path.is_file() {
                (read_decoded(&decoded_path), false)
            } else {
                let cases = texts
                    .iter()
                    .map(|text| DecodeCase {
                        id: text.id.clone(),
                        ids: text.ids.clone(),
                        decoded: text.normalized.clone(),
                    })
                    .collect();
                (cases, true)
            };
            assert_eq!(cases.len(), texts.len(), "{dir}: the decoding record holds another number of texts");
            for case in &cases {
                let whole = tokenizer.decode(&case.ids, skip_special_tokens).unwrap_or_else(|error| panic!("{error}"));
                let streamed = decode_streamed(&tokenizer, &case.ids, skip_special_tokens);
                if whole != case.decoded || streamed != case.decoded {
                    decoded_differing += 1;
                    if first.is_none() {
                        first = Some(format!(
                            "text {} decodes differently:\n  asirl     {whole:?}\n  streamed  {streamed:?}\n  reference {:?}",
                            case.id, case.decoded
                        ));
                    }
                }
            }
        }
        let decoded_report =
            if byte_level { format!(", {decoded_differing} differing in decoded text") } else { String::new() };
        println!(
            "tok-check {dir}: {} texts compared, {ids_differing} differing in ids, {normalized_differing} differing in normalised form{decoded_report}",
            texts.len()
        );
        compared_models += 1;
        if let Some(first) = first {
            failures.push(format!("{dir}: {first}"));
        }
    }
    assert!(compared_models > 0, "no model's tokenizer could be loaded");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

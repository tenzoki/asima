//! The chat-template interpreter against the reference records of plan
//! step 11, `bench/reference/<model>/chat.json` (plan step 48): every
//! conversation of the record rendered through the model's
//! `chat_template.jinja` must give the record's rendered prompt character
//! for character. Ignored unless `ASIRL_MODELS` names the models directory;
//! `make template-check MODEL=<name>` runs it for one model:
//!
//!     ASIRL_MODELS=models ASIRL_TEMPLATE_MODEL=qwen3.5-9b cargo test --offline --test template_exact -- --ignored --nocapture
//!
//! `ASIRL_TEMPLATE_MODEL` names the model's directory under `ASIRL_MODELS`
//! and under `bench/reference`; without it the test takes every model that
//! has a chat record. The template file must be the one the record was
//! rendered from (its `template.sha256`).
//!
//! The record carries the input beside the output, so no check set is
//! parsed here. Per conversation the renderer gets the record's `messages`,
//! its `add_generation_prompt`, and as template variables the special
//! tokens the reference passed (`producer.special_tokens`) followed by the
//! conversation's `template_vars`, which is the order in which
//! `apply_chat_template` merges them. A conversation the reference refused
//! carries its `error` and no prompt; the interpreter must refuse it too.
//! The test prints, per model, how many conversations it compared and how
//! many are identical, and fails naming the first that differs with the
//! character offset and both texts around it.

use std::path::{Path, PathBuf};

use asirl::json::Value as Json;
use asirl::template::{Message, Template, Value};

/// The workspace root, where `make` runs and the relative paths start.
fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("the crate lies in the workspace").to_path_buf()
}

/// The models directory `ASIRL_MODELS` names, read from the workspace root.
fn models_root() -> PathBuf {
    let root = PathBuf::from(std::env::var_os("ASIRL_MODELS").expect("ASIRL_MODELS names the models directory"));
    workspace_root().join(root)
}

/// The models with a chat record, or the one `ASIRL_TEMPLATE_MODEL` names.
fn models() -> Vec<String> {
    if let Some(model) = std::env::var_os("ASIRL_TEMPLATE_MODEL") {
        return vec![model.to_string_lossy().into_owned()];
    }
    let reference = workspace_root().join("bench/reference");
    let mut found: Vec<String> = std::fs::read_dir(&reference)
        .unwrap_or_else(|error| panic!("{}: {error}", reference.display()))
        .filter_map(Result::ok)
        .filter(|entry| entry.path().join("chat.json").is_file())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    found.sort();
    found
}

/// A string member of a JSON object.
fn text<'a>(value: &'a Json, key: &str) -> &'a str {
    value.get(key).and_then(Json::as_str).unwrap_or_else(|| panic!("`{key}` is not a string in {value:?}"))
}

/// A message of the record as the interpreter's message: `role`,
/// `content` and the optional `reasoning_content`, nothing else.
fn message(value: &Json) -> Message {
    for (key, _) in value.as_object().expect("a message is an object") {
        assert!(
            matches!(key.as_str(), "role" | "content" | "reasoning_content"),
            "a message carries `{key}`, which version 1 does not render"
        );
    }
    Message {
        role: text(value, "role").to_owned(),
        content: text(value, "content").to_owned(),
        reasoning_content: value.get("reasoning_content").map(|r| r.as_str().expect("a string").to_owned()),
    }
}

/// The character offset of the first difference, and the two texts from a
/// little before it.
fn first_difference(expected: &str, actual: &str) -> String {
    let at = expected.chars().zip(actual.chars()).take_while(|(a, b)| a == b).count();
    let around = |text: &str| text.chars().skip(at.saturating_sub(40)).take(120).collect::<String>();
    format!(
        "first difference at character {at} (lengths {} and {})\n  record: {:?}\n  asirl:  {:?}",
        expected.chars().count(),
        actual.chars().count(),
        around(expected),
        around(actual)
    )
}

/// Renders every conversation of the model's record; the number compared
/// and identical, and the report of the first that differs.
fn check(model: &str) -> (usize, usize, Option<String>) {
    let record_path = workspace_root().join("bench/reference").join(model).join("chat.json");
    let record = Json::read_file(&record_path).unwrap_or_else(|error| panic!("{error}"));
    let template_path = models_root().join(model).join("chat_template.jinja");
    let bytes = std::fs::read(&template_path).unwrap_or_else(|error| panic!("{}: {error}", template_path.display()));
    let expected_sha = record.get("template").and_then(|t| t.get("sha256")).and_then(Json::as_str).expect("sha256");
    assert_eq!(
        asirl::sha256::hex(&bytes),
        expected_sha,
        "{} is not the file the record was rendered from",
        template_path.display()
    );
    let template = Template::load(&template_path).unwrap_or_else(|error| panic!("{error}"));

    let special: Vec<(String, Value)> = record
        .get("producer")
        .and_then(|p| p.get("special_tokens"))
        .and_then(Json::as_object)
        .expect("producer.special_tokens")
        .iter()
        .map(|(name, value)| (name.clone(), Value::from_json(value)))
        .collect();

    let conversations = record.get("conversations").and_then(Json::as_array).expect("conversations");
    let (mut identical, mut first) = (0, None);
    for conversation in conversations {
        let id = text(conversation, "id");
        let messages: Vec<Message> =
            conversation.get("messages").and_then(Json::as_array).expect("messages").iter().map(message).collect();
        let add_generation_prompt =
            conversation.get("add_generation_prompt").and_then(Json::as_bool).expect("add_generation_prompt");
        let mut variables = special.clone();
        for (name, value) in conversation.get("template_vars").and_then(Json::as_object).expect("template_vars") {
            variables.push((name.clone(), Value::from_json(value)));
        }
        let rendered = template.render(&messages, add_generation_prompt, &variables);
        let verdict = match (conversation.get("rendered").and_then(Json::as_str), &rendered) {
            (Some(expected), Ok(actual)) if expected == actual => None,
            (Some(expected), Ok(actual)) => Some(first_difference(expected, actual)),
            (Some(_), Err(error)) => Some(format!("the reference rendered it, asirl refused: {error}")),
            (None, Err(_)) => None,
            (None, Ok(_)) => {
                Some(format!("the reference refused it ({:?}), asirl rendered it", conversation.get("error")))
            }
        };
        match verdict {
            None => identical += 1,
            Some(report) => {
                println!("{model} {id}: differs; {report}");
                first.get_or_insert_with(|| format!("{model} {id}: {report}"));
            }
        }
    }
    (conversations.len(), identical, first)
}

#[test]
#[ignore = "needs the downloaded models; run with ASIRL_MODELS=models and --ignored"]
fn every_rendered_prompt_equals_the_reference() {
    let models = models();
    assert!(!models.is_empty(), "no chat record under bench/reference");
    let mut failures = Vec::new();
    for model in &models {
        let (compared, identical, first) = check(model);
        println!("{model}: {compared} conversations compared, {identical} identical");
        assert!(compared > 0, "{model}: the record holds no conversation");
        failures.extend(first);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

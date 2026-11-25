//! The input of the generation loop against the generation reference (plan
//! step 53): every check prompt of `bench/checksets/generation/<model>.jsonl`
//! rendered through the model's `chat_template.jinja` by asirl's own
//! interpreter, with the special tokens of `tokenizer_config.json` and the
//! prompt's template variables, and tokenised by asirl's own tokenizer with
//! no special token added, must give exactly the prompt ids of the
//! reference record `bench/reference/<model>/generation.json` (plan step
//! 11). The end ids asirl reads must be the record's `end_token_ids`.
//!
//! The test reads `ASIRL_MODELS` (the models directory, relative to the
//! workspace unless absolute) and skips a generative model that is not
//! fetched by name; without the variable it skips every model. It needs no
//! GPU: nothing is loaded but the tokenizer and the template. `make test`
//! runs it beside `capi_models.rs`.

use std::path::{Path, PathBuf};

use asirl::json::Value as Json;
use asirl::pipeline::generate::{Chat, chat_prompt_ids};
use asirl::template::{Message, Value};
use asirl::tokenizer::Tokenizer;

/// The generative models of the set, by their directory names.
const MODELS: [&str; 2] = ["qwen3.5-9b", "ministral-3-14b"];

fn workspace() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().expect("the crate lies in the workspace").to_path_buf()
}

fn models_root() -> Option<PathBuf> {
    let value = PathBuf::from(std::env::var_os("ASIRL_MODELS")?);
    Some(if value.is_absolute() { value } else { workspace().join(value) })
}

fn ids(value: &Json, key: &str) -> Vec<u32> {
    value
        .get(key)
        .and_then(Json::as_array)
        .unwrap_or_else(|| panic!("`{key}` is not an array"))
        .iter()
        .map(|id| u32::try_from(id.as_u64().expect("an id")).expect("an id of 32 bits"))
        .collect()
}

fn text<'a>(value: &'a Json, key: &str) -> &'a str {
    value.get(key).and_then(Json::as_str).unwrap_or_else(|| panic!("`{key}` is not a string"))
}

/// Checks one model and returns the number of prompts compared.
fn check(dir: &Path, model: &str) -> usize {
    let tokenizer = Tokenizer::load(&dir.join("tokenizer.json")).unwrap_or_else(|error| panic!("{error}"));
    let chat = Chat::read(dir, &tokenizer).unwrap_or_else(|error| panic!("{error}"));
    let reference_path = workspace().join("bench/reference").join(model).join("generation.json");
    let reference = Json::read_file(&reference_path).unwrap_or_else(|error| panic!("{error}"));
    let end_ids = ids(reference.get("producer").expect("producer"), "end_token_ids");
    assert_eq!(chat.end_ids(), end_ids.as_slice(), "{model}: the end ids differ from the reference's");
    let prompts = reference.get("prompts").and_then(Json::as_array).expect("prompts");
    let check_set_path = workspace().join(text(reference.get("check_set").expect("check_set"), "path"));
    let lines = std::fs::read_to_string(&check_set_path)
        .unwrap_or_else(|error| panic!("{}: {error}", check_set_path.display()));
    let mut compared = 0;
    for (line, prompt) in lines.lines().zip(prompts) {
        let request = Json::parse(line.as_bytes()).unwrap_or_else(|error| panic!("{error}"));
        let id = text(&request, "id");
        assert_eq!(id, text(prompt, "id"), "{model}: the check set and the record are in another order");
        let messages: Vec<Message> = request
            .get("messages")
            .and_then(Json::as_array)
            .expect("messages")
            .iter()
            .map(|message| Message::new(text(message, "role"), text(message, "content")))
            .collect();
        let variables: Vec<(String, Value)> = request
            .get("template_vars")
            .and_then(Json::as_object)
            .expect("template_vars")
            .iter()
            .map(|(name, value)| (name.clone(), Value::from_json(value)))
            .collect();
        let actual =
            chat_prompt_ids(&chat, &tokenizer, &messages, &variables).unwrap_or_else(|error| panic!("{error}"));
        let expected = ids(prompt, "prompt_ids");
        if actual != expected {
            let at = actual.iter().zip(&expected).take_while(|(a, b)| a == b).count();
            panic!(
                "{model} {id}: asirl's prompt ids differ from the reference's at position {at} (lengths {} and {})",
                actual.len(),
                expected.len()
            );
        }
        compared += 1;
    }
    assert_eq!(compared, prompts.len(), "{model}: the check set holds fewer prompts than the record");
    compared
}

#[test]
fn every_check_prompt_gives_the_reference_prompt_ids_and_the_end_ids() {
    let Some(root) = models_root() else {
        println!("skipped: ASIRL_MODELS is not set");
        return;
    };
    for model in MODELS {
        let dir = root.join(model);
        if !dir.join("config.json").is_file() {
            println!("{model}: skipped, {} is not fetched", dir.display());
            continue;
        }
        let compared = check(&dir, model);
        println!("{model}: {compared} prompts, every one with the reference's prompt ids");
    }
}

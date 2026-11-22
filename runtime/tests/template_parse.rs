//! The chat templates of the two generative models read completely (plan
//! step 47). Ignored unless `ASIRL_MODELS` names the models directory:
//!
//!     ASIRL_MODELS=models cargo test --offline --test template_parse -- --ignored
//!
//! Each model's `chat_template.jinja` must be the file the reference record
//! of plan step 11, `bench/reference/<model>/chat.json`, was rendered from
//! (its `template.sha256`), and must parse without an error. The test then
//! checks the tree against what the template's text holds: the one macro
//! `render_content`, the statements the renderer of step 48 needs, and for
//! ministral-3-14b the default system message, whose string literal, its
//! escapes decoded, must equal the record's `default_system_message.text`.
//! The test without `--ignored` checks that a load error names the file.

use std::path::{Path, PathBuf};

use asirl::error::Code;
use asirl::json::Value;
use asirl::template::Template;
use asirl::template::ast::{ExprKind, Literal, Node, SetTarget};

/// The workspace root, where `make` runs and the relative paths start.
fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("the crate lies in the workspace").to_path_buf()
}

/// The models directory `ASIRL_MODELS` names, read from the workspace root.
fn models_root() -> PathBuf {
    let root = PathBuf::from(std::env::var_os("ASIRL_MODELS").expect("ASIRL_MODELS names the models directory"));
    workspace_root().join(root)
}

/// The chat record of plan step 11 for `model`.
fn chat_record(model: &str) -> Value {
    let path = workspace_root().join("bench/reference").join(model).join("chat.json");
    Value::read_file(&path).unwrap_or_else(|error| panic!("{error}"))
}

/// The model's template, checked against the record's digest, and parsed.
fn load(model: &str) -> (Template, Value) {
    let path = models_root().join(model).join("chat_template.jinja");
    let bytes = std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let record = chat_record(model);
    let expected =
        record.get("template").and_then(|t| t.get("sha256")).and_then(Value::as_str).expect("template.sha256");
    assert_eq!(asirl::sha256::hex(&bytes), expected, "{} is not the file the record was rendered from", path.display());
    let template = Template::load(&path).unwrap_or_else(|error| panic!("{error}"));
    (template, record)
}

/// How many statements of each kind the tree holds, at any depth:
/// text, output, if, for, set, macro.
fn census(body: &[Node], counts: &mut [usize; 6]) {
    for node in body {
        match node {
            Node::Text(_) => counts[0] += 1,
            Node::Output(_) => counts[1] += 1,
            Node::If(statement) => {
                counts[2] += 1;
                for branch in &statement.branches {
                    census(&branch.body, counts);
                }
                census(&statement.otherwise, counts);
            }
            Node::For(statement) => {
                counts[3] += 1;
                census(&statement.body, counts);
            }
            Node::Set(_) => counts[4] += 1,
            Node::Macro(statement) => {
                counts[5] += 1;
                census(&statement.body, counts);
            }
        }
    }
}

/// The names of the top-level macros.
fn macro_names(template: &Template) -> Vec<&str> {
    template
        .body
        .iter()
        .filter_map(|node| if let Node::Macro(m) = node { Some(m.name.as_str()) } else { None })
        .collect()
}

/// Prints what was read, so that a run with `--nocapture` shows it.
fn report(model: &str, template: &Template) -> [usize; 6] {
    let mut counts = [0; 6];
    census(&template.body, &mut counts);
    println!(
        "{model}: parsed; {} text, {} output, {} if, {} for, {} set, {} macro",
        counts[0], counts[1], counts[2], counts[3], counts[4], counts[5]
    );
    counts
}

#[test]
#[ignore = "needs the downloaded models; run with ASIRL_MODELS=models and --ignored"]
fn the_qwen_chat_template_parses_completely() {
    let (template, _) = load("qwen3.5-9b");
    let counts = report("qwen3.5-9b", &template);
    assert_eq!(macro_names(&template), vec!["render_content"]);
    assert!(counts[1] > 0 && counts[2] > 0 && counts[3] > 0 && counts[4] > 0, "{counts:?}");
}

#[test]
#[ignore = "needs the downloaded models; run with ASIRL_MODELS=models and --ignored"]
fn the_ministral_chat_template_parses_completely() {
    let (template, record) = load("ministral-3-14b");
    let counts = report("ministral-3-14b", &template);
    assert_eq!(macro_names(&template), vec!["render_content"]);
    assert!(counts[1] > 0 && counts[2] > 0 && counts[3] > 0 && counts[4] > 0, "{counts:?}");

    // The default system message is the template's first statement, and
    // the renderer takes it from there and from nowhere else (step 48).
    let Some(Node::Set(set)) = template.body.first() else {
        panic!("the template does not begin with a `set`: {:?}", template.body.first());
    };
    assert_eq!(set.target, SetTarget::Name("default_system_message".to_owned()));
    let ExprKind::Literal(Literal::String(text)) = &set.value.kind else {
        panic!("the default system message is not a string literal: {:?}", set.value);
    };
    let expected =
        record.get("default_system_message").and_then(|d| d.get("text")).and_then(Value::as_str).expect("the text");
    assert_eq!(text, expected);
}

#[test]
fn a_template_load_error_names_the_file() {
    let dir = std::env::temp_dir().join(format!("asirl-template-parse-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a temporary directory");
    let path = dir.join("chat_template.jinja");
    std::fs::write(&path, "{% if x %}\n  {% include 'other' %}\n{% endif %}").expect("the file is written");
    let error = Template::load(&path).expect_err("`include` is refused");
    std::fs::remove_dir_all(&dir).expect("the temporary directory is removed");
    assert_eq!(error.code(), Code::Unsupported);
    assert_eq!(error.file(), Some(path.as_path()));
    assert_eq!(
        error.reason(),
        "line 2, column 6: the statement `{% include %}` is not supported by the template interpreter"
    );
}

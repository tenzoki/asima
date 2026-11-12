//! Conformance of the JSON reader: a corpus of documents it must accept, with
//! the tree each yields, and a corpus it must refuse, with the words its
//! message must carry. The corpus is this project's own and covers string
//! escapes, surrogates, numbers, nesting, whitespace, trailing content and
//! invalid UTF-8. The two modes of the reader are held to the same answer:
//! every accepted document is also walked as an event stream and rebuilt
//! from the events, and every refused document is refused by the stream too.
//!
//! With `ASIMA_MODELS` set to the models directory, the ignored tests read
//! the real files: every `config.json` as a tree and every `tokenizer.json`
//! both as a tree and as a stream that counts the vocabulary without building
//! it. Run them with `ASIMA_MODELS=models cargo test --offline --test
//! json_conformance -- --ignored`.

use std::path::{Path, PathBuf};

use asima::json::{Event, MAX_DEPTH, Number, Parser, Value};
use asima::{Code, Error};

fn integer(value: i64) -> Value {
    Value::Number(Number::Integer(value))
}

fn float(value: f64) -> Value {
    Value::Number(Number::Float(value))
}

fn string(text: &str) -> Value {
    Value::String(text.to_string())
}

fn object(members: &[(&str, Value)]) -> Value {
    Value::Object(members.iter().map(|(key, value)| ((*key).to_string(), value.clone())).collect())
}

/// Rebuilds the tree from the event stream, so that the stream is held to
/// the tree's answer on every accepted document.
fn rebuild(bytes: &[u8]) -> Result<Value, Error> {
    /// A container still open while the stream runs.
    enum Open {
        Object { members: Vec<(String, Value)>, key: Option<String> },
        Array { items: Vec<Value> },
    }
    let mut parser = Parser::new(bytes);
    let mut stack: Vec<Open> = Vec::new();
    let mut result = None;
    while let Some(event) = parser.next_event()? {
        let leaf = match event {
            Event::Null => Some(Value::Null),
            Event::Bool(value) => Some(Value::Bool(value)),
            Event::Number(number) => Some(Value::Number(number)),
            Event::String(text) => Some(Value::String(text.into_owned())),
            Event::BeginObject => {
                stack.push(Open::Object { members: Vec::new(), key: None });
                None
            }
            Event::BeginArray => {
                stack.push(Open::Array { items: Vec::new() });
                None
            }
            Event::Key(name) => {
                match stack.last_mut() {
                    Some(Open::Object { key, .. }) => *key = Some(name.into_owned()),
                    _ => panic!("a key stands inside an object"),
                }
                None
            }
            Event::EndObject => match stack.pop() {
                Some(Open::Object { members, .. }) => Some(Value::Object(members)),
                _ => panic!("the end of an object closes an object"),
            },
            Event::EndArray => match stack.pop() {
                Some(Open::Array { items }) => Some(Value::Array(items)),
                _ => panic!("the end of an array closes an array"),
            },
        };
        if let Some(value) = leaf {
            match stack.last_mut() {
                Some(Open::Object { members, key }) => {
                    members.push((key.take().expect("a key precedes a member"), value));
                }
                Some(Open::Array { items }) => items.push(value),
                None => result = Some(value),
            }
        }
    }
    Ok(result.expect("a complete document yields a value"))
}

#[test]
fn accepted_documents_yield_their_trees_in_both_modes() {
    let deep_open = "[".repeat(MAX_DEPTH);
    let deep_close = "]".repeat(MAX_DEPTH);
    let deepest = format!("{deep_open}{deep_close}");
    let mut deep_value = Value::Array(Vec::new());
    for _ in 1..MAX_DEPTH {
        deep_value = Value::Array(vec![deep_value]);
    }
    let cases: Vec<(&str, Value)> = vec![
        // Literals and whitespace.
        ("null", Value::Null),
        ("true", Value::Bool(true)),
        ("false", Value::Bool(false)),
        (" \t\r\n[ \t\r\n] \t\r\n", Value::Array(Vec::new())),
        ("{ }", Value::Object(Vec::new())),
        ("{\"a\"\n:\n1\n,\n\"b\":2}", object(&[("a", integer(1)), ("b", integer(2))])),
        // Strings: escapes, raw non-ASCII, the separators U+2028 and U+2029.
        (r#""""#, string("")),
        (r#""\"\\\/\b\f\n\r\t""#, string("\"\\/\u{8}\u{C}\n\r\t")),
        (r#""\u0000\u001f\u007F""#, string("\0\u{1f}\u{7f}")),
        (r#""\u00e9\u00C9""#, string("éÉ")),
        (r#""\ud83d\ude00""#, string("\u{1F600}")),
        (r#""\uD83D\uDE00\uD83D\uDE01""#, string("\u{1F600}\u{1F601}")),
        (r#""\uDBFF\uDFFF""#, string("\u{10FFFF}")),
        ("\"é日本語🎉\"", string("é日本語🎉")),
        ("\"\u{2028}\u{2029}\"", string("\u{2028}\u{2029}")),
        ("\"\u{FEFF}\"", string("\u{FEFF}")),
        (r#""▁token""#, string("▁token")),
        (r#""a\\u0041""#, string("a\\u0041")),
        // Numbers.
        ("0", integer(0)),
        ("-0", float(-0.0)),
        ("1", integer(1)),
        ("-1", integer(-1)),
        ("30522", integer(30522)),
        ("1.5", float(1.5)),
        ("-1.5", float(-1.5)),
        ("0.1", float(0.1)),
        ("1e5", float(1e5)),
        ("1E+5", float(1e5)),
        ("1e-5", float(1e-5)),
        ("1.25e2", float(125.0)),
        ("1e-12", float(1e-12)),
        ("1000000000.0", float(1e9)),
        ("0.0", float(0.0)),
        ("-9223372036854775808", integer(i64::MIN)),
        ("9223372036854775807", integer(i64::MAX)),
        ("9223372036854775808", float(9_223_372_036_854_775_808.0)),
        ("18446744073709551616", float(18_446_744_073_709_551_616.0)),
        ("1.7976931348623157e308", float(f64::MAX)),
        ("5e-324", float(5e-324)),
        ("-12.34", float(-12.34)),
        // Nesting.
        ("[[]]", Value::Array(vec![Value::Array(Vec::new())])),
        ("[{}]", Value::Array(vec![Value::Object(Vec::new())])),
        ("{\"a\":{\"b\":{\"c\":[1,[2,[3]]]}}}", {
            let c = Value::Array(vec![integer(1), Value::Array(vec![integer(2), Value::Array(vec![integer(3)])])]);
            object(&[("a", object(&[("b", object(&[("c", c)]))]))])
        }),
        (&deepest, deep_value),
        // Mixed.
        (
            r#"{"id": 0, "content": "<s>", "single_word": false, "lstrip": null, "score": -12.34}"#,
            object(&[
                ("id", integer(0)),
                ("content", string("<s>")),
                ("single_word", Value::Bool(false)),
                ("lstrip", Value::Null),
                ("score", float(-12.34)),
            ]),
        ),
        (r#"[["▁the", -3.5], ["▁of", -4.25]]"#, {
            Value::Array(vec![
                Value::Array(vec![string("▁the"), float(-3.5)]),
                Value::Array(vec![string("▁of"), float(-4.25)]),
            ])
        }),
        // Keys that are empty or escaped.
        (r#"{"": 1, "\n": 2}"#, object(&[("", integer(1)), ("\n", integer(2))])),
    ];
    for (text, expected) in &cases {
        let tree = Value::parse(text.as_bytes()).unwrap_or_else(|error| panic!("{text:?}: {error}"));
        assert_eq!(&tree, expected, "tree of {text:?}");
        let rebuilt = rebuild(text.as_bytes()).unwrap_or_else(|error| panic!("{text:?} as a stream: {error}"));
        assert_eq!(&rebuilt, expected, "stream of {text:?}");
    }
    // `-0` keeps its sign, which `PartialEq` on floats does not see.
    assert!(Value::parse(b"-0").expect("-0").as_f64().expect("a number").is_sign_negative());
}

#[test]
fn refused_documents_are_refused_in_both_modes_with_a_named_reason() {
    let too_deep = format!("{}{}", "[".repeat(MAX_DEPTH + 1), "]".repeat(MAX_DEPTH + 1));
    let cases: Vec<(&[u8], &str)> = vec![
        // Nothing, or whitespace only.
        (b"", "unexpected end of input"),
        (b"   \n", "unexpected end of input"),
        // Trailing content and trailing commas.
        (b"[1] 2", "content after the end of the document"),
        (b"{} {}", "content after the end of the document"),
        (b"nulll", "content after the end of the document"),
        (b"1 2", "content after the end of the document"),
        (b"[1,]", "expected a value, found ']'"),
        (b"{\"a\":1,}", "expected a key, found '}'"),
        (b"[,1]", "expected a value, found ','"),
        (b"[1 2]", "expected ',' or ']', found '2'"),
        (b"{\"a\":1 \"b\":2}", "expected ',' or '}', found '\"'"),
        // Unterminated containers and stray closers.
        (b"[", "unexpected end of input"),
        (b"[1", "expected ',' or ']', found the end of input"),
        (b"{\"a\"", "expected ':', found the end of input"),
        (b"{\"a\":", "unexpected end of input"),
        (b"]", "expected a value, found ']'"),
        (b"}", "expected a value, found '}'"),
        (b"[1}", "expected ',' or ']', found '}'"),
        (b"{\"a\":1]", "expected ',' or '}', found ']'"),
        // Keys and separators.
        (b"{a:1}", "expected a key, found 'a'"),
        (b"{1:1}", "expected a key, found '1'"),
        (b"{\"a\" 1}", "expected ':', found '1'"),
        (b"{'a':1}", "expected a key, found '''"),
        (b"['a']", "expected a value, found '''"),
        // Literals.
        (b"tru", "expected a value, found 't'"),
        (b"True", "expected a value, found 'T'"),
        (b"NaN", "expected a value, found 'N'"),
        (b"Infinity", "expected a value, found 'I'"),
        (b"-Infinity", "expected a digit, found 'I'"),
        (b"undefined", "expected a value, found 'u'"),
        // Numbers.
        (b"01", "leading zero"),
        (b"-01", "leading zero"),
        (b"+1", "expected a value, found '+'"),
        (b".5", "expected a value, found '.'"),
        (b"1.", "expected a digit after the decimal point, found the end of input"),
        (b"1.e5", "expected a digit after the decimal point, found 'e'"),
        (b"-", "expected a digit, found the end of input"),
        (b"1e", "expected a digit in the exponent, found the end of input"),
        (b"1e+", "expected a digit in the exponent, found the end of input"),
        (b"1e999", "the number 1e999 is out of range"),
        (b"-1e999", "the number -1e999 is out of range"),
        (b"0x10", "content after the end of the document"),
        (b"1_000", "content after the end of the document"),
        // Strings.
        (b"\"abc", "unterminated string"),
        (b"\"abc\\", "unterminated escape"),
        (b"\"\\x41\"", "invalid escape \\x"),
        (b"\"\\'\"", "invalid escape \\'"),
        (b"\"\\u12\"", "unterminated \\u escape"),
        (b"\"\\u12\"  ", "a \\u escape needs four hex digits"),
        (b"\"\\u12G4\"", "a \\u escape needs four hex digits"),
        (b"\"\\u\"", "unterminated \\u escape"),
        (b"\"\\u\"    ", "a \\u escape needs four hex digits"),
        (b"\"a\nb\"", "control character U+000A in a string must be escaped"),
        (b"\"a\tb\"", "control character U+0009 in a string must be escaped"),
        (b"\"a\x00b\"", "control character U+0000 in a string must be escaped"),
        // Surrogates.
        (b"\"\\uD800\"", "lone surrogate \\uD800"),
        (b"\"\\uDBFF\"", "lone surrogate \\uDBFF"),
        (b"\"\\uDC00\"", "lone surrogate \\uDC00"),
        (b"\"\\uDFFF\"", "lone surrogate \\uDFFF"),
        (b"\"\\uD800\\uD800\"", "lone surrogate \\uD800: \\uD800 is not a low surrogate"),
        (b"\"\\uD800\\u0041\"", "lone surrogate \\uD800: \\u0041 is not a low surrogate"),
        (b"\"\\uD800x\"", "lone surrogate \\uD800"),
        (b"\"\\uDE00\\uD83D\"", "lone surrogate \\uDE00"),
        (b"\"\\uD800\\n\"", "lone surrogate \\uD800"),
        // Invalid UTF-8: a lone continuation byte, a truncated sequence, an
        // overlong encoding, a surrogate encoded directly, a byte outside a
        // string.
        (b"\"\x80\"", "invalid UTF-8 in a string"),
        (b"\"\xC3\"", "invalid UTF-8 in a string"),
        (b"\"\xE2\x82\"", "invalid UTF-8 in a string"),
        (b"\"\xC0\xAF\"", "invalid UTF-8 in a string"),
        (b"\"\xED\xA0\x80\"", "invalid UTF-8 in a string"),
        (b"\"\xF4\x90\x80\x80\"", "invalid UTF-8 in a string"),
        (b"\"ab\xFFcd\"", "invalid UTF-8 in a string"),
        (b"\xC3\xA9", "expected a value, found byte 0xC3"),
        (b"[1]\xC3\xA9", "content after the end of the document"),
        // A byte-order mark is not whitespace.
        (b"\xEF\xBB\xBF{}", "expected a value, found byte 0xEF"),
        // Comments.
        (b"// c\n1", "expected a value, found '/'"),
        (b"[1 /* c */]", "expected ',' or ']', found '/'"),
        // Duplicate keys and nesting.
        (b"{\"a\":1,\"a\":2}", "duplicate key \"a\""),
        (b"{\"a\":{\"b\":1,\"c\":2,\"b\":3}}", "duplicate key \"b\""),
        (too_deep.as_bytes(), "nesting deeper than 128 levels"),
    ];
    for (bytes, words) in &cases {
        let shown = String::from_utf8_lossy(bytes);
        let error = match Value::parse(bytes) {
            Ok(value) => panic!("{shown:?} was accepted as {value:?}"),
            Err(error) => error,
        };
        assert_eq!(error.code(), Code::Format, "{shown:?}: {error}");
        assert!(error.reason().contains(words), "{shown:?}: expected {words:?} in {:?}", error.reason());
        assert!(error.reason().starts_with("line "), "{shown:?}: {error}");
        // The stream refuses the same documents; a duplicate key is the one
        // case it reports rather than refuses, by design.
        let streamed = rebuild(bytes);
        if words.starts_with("duplicate key") {
            assert!(streamed.is_ok(), "{shown:?}: the stream reports a duplicate key and refuses nothing");
        } else {
            let error = streamed.err().unwrap_or_else(|| panic!("{shown:?} was accepted by the stream"));
            assert!(error.reason().contains(words), "{shown:?} as a stream: {:?}", error.reason());
        }
    }
}

#[test]
fn an_error_names_line_and_column_of_the_offending_place() {
    let text = "{\n  \"architectures\": [\"BertModel\"],\n  \"hidden_size\": 384,,\n}";
    let error = Value::parse(text.as_bytes()).unwrap_err();
    assert_eq!(error.reason(), "line 3, column 22: expected a key, found ','");
    assert_eq!(error.file(), None);

    let error = Value::read_file(Path::new("/nonexistent/config.json")).unwrap_err();
    assert_eq!(error.code(), Code::Io);
    assert_eq!(error.file(), Some(Path::new("/nonexistent/config.json")));
}

#[test]
fn a_walk_over_a_tokenizer_shaped_document_counts_the_vocabulary_without_building_it() {
    let text = r#"{"version": "1.0", "added_tokens": [{"id": 0, "content": "<s>"}],
        "normalizer": null, "model": {"type": "Unigram", "unk_id": 3,
        "vocab": [["<s>", 0.0], ["<pad>", 0.0], ["▁the", -3.5]], "byte_fallback": false}}"#;
    let counted = count_vocabulary(text.as_bytes()).expect("a tokenizer-shaped document");
    assert_eq!(counted, (Some("Unigram".to_string()), 3));

    let text = r#"{"model": {"vocab": {"[PAD]": 0, "[UNK]": 100, "the": 1996}, "type": "WordPiece"}}"#;
    let counted = count_vocabulary(text.as_bytes()).expect("a tokenizer-shaped document");
    assert_eq!(counted, (Some("WordPiece".to_string()), 3));

    let text = r#"{"model": {"vocab": [["<s>", 0.0]], "unk_id": 3}}"#;
    assert_eq!(count_vocabulary(text.as_bytes()).expect("no type key"), (None, 1));
}

/// Walks a `tokenizer.json`: the `type` of the model object (absent in one
/// file of the model set) and the number of vocabulary entries, read from
/// the stream without the vocabulary as a tree.
fn count_vocabulary(bytes: &[u8]) -> Result<(Option<String>, usize), Error> {
    let mut parser = Parser::new(bytes);
    let mut model_type = None;
    let mut entries = 0usize;
    parser.begin_object()?;
    while let Some(key) = parser.next_key()? {
        if &*key != "model" {
            parser.skip_value()?;
            continue;
        }
        parser.begin_object()?;
        while let Some(key) = parser.next_key()? {
            match &*key {
                "type" => model_type = Some(parser.read_string()?.into_owned()),
                "vocab" => {
                    // A WordPiece or BPE vocabulary is an object of token to
                    // id; a Unigram vocabulary an array of [token, score].
                    match parser.next_event()? {
                        Some(Event::BeginObject) => {
                            while let Some(_token) = parser.next_key()? {
                                parser.read_number()?;
                                entries += 1;
                            }
                        }
                        Some(Event::BeginArray) => {
                            while parser.array_continues()? {
                                parser.begin_array()?;
                                parser.read_string()?;
                                parser.read_number()?;
                                assert!(!parser.array_continues()?, "a Unigram entry has two elements");
                                entries += 1;
                            }
                        }
                        other => panic!("the vocabulary is an object or an array, found {other:?}"),
                    }
                }
                _ => parser.skip_value()?,
            }
        }
    }
    parser.finish()?;
    Ok((model_type, entries))
}

/// The model directories under `$ASIMA_MODELS` that hold `file`. A relative
/// value is read from the workspace root, where `make` runs, not from the
/// crate directory cargo runs the tests in.
fn model_dirs_with(file: &str) -> Vec<PathBuf> {
    let root = PathBuf::from(std::env::var_os("ASIMA_MODELS").expect("ASIMA_MODELS names the models directory"));
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("the crate lies in the workspace").join(root);
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&root)
        .expect("the models directory is listed")
        .map(|entry| entry.expect("an entry").path())
        .filter(|dir| dir.join(file).is_file())
        .collect();
    dirs.sort();
    assert!(!dirs.is_empty(), "no model directory with {file} under {}", root.display());
    dirs
}

#[test]
#[ignore = "needs the downloaded models; run with ASIMA_MODELS=models and --ignored"]
fn every_config_of_the_model_set_is_an_object_naming_its_model_type() {
    for dir in model_dirs_with("config.json") {
        let path = dir.join("config.json");
        let value = Value::read_file(&path).unwrap_or_else(|error| panic!("{error}"));
        let model_type = value.get("model_type").and_then(Value::as_str);
        assert!(model_type.is_some(), "{}: no model_type", path.display());
        println!("{}: {}", path.display(), model_type.expect("checked"));
    }
}

#[test]
#[ignore = "needs the downloaded models; run with ASIMA_MODELS=models and --ignored"]
fn every_tokenizer_of_the_model_set_reads_as_a_stream_and_as_a_tree() {
    for dir in model_dirs_with("tokenizer.json") {
        let path = dir.join("tokenizer.json");
        let bytes = std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        let started = std::time::Instant::now();
        let (model_type, entries) =
            count_vocabulary(&bytes).unwrap_or_else(|error| panic!("{}: {}", path.display(), error));
        let streamed = started.elapsed();
        assert!(entries > 0, "{}: an empty vocabulary", path.display());

        let started = std::time::Instant::now();
        let tree = Value::parse(&bytes).unwrap_or_else(|error| panic!("{}: {}", path.display(), error));
        let built = started.elapsed();
        let vocab = tree.get("model").and_then(|model| model.get("vocab")).expect("model.vocab");
        let tree_entries = match vocab {
            Value::Object(members) => members.len(),
            Value::Array(items) => items.len(),
            other => panic!("{}: the vocabulary is {}", path.display(), other.kind()),
        };
        assert_eq!(entries, tree_entries, "{}: the stream and the tree disagree", path.display());
        println!(
            "{}: {} bytes, model type {}, {entries} vocabulary entries; stream {:.3} s, tree {:.3} s",
            path.display(),
            bytes.len(),
            model_type.as_deref().unwrap_or("(none)"),
            streamed.as_secs_f64(),
            built.as_secs_f64()
        );
    }
}

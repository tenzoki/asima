//! Holds `runtime/src/llama/ffi.rs` to the llama.cpp headers it was written
//! from (layer plan `261115-1524-…`, step 11): every function the Rust side
//! declares is declared in `llama.h` with the same name, the same parameters
//! (count, names and type spelling) and the same return type; every struct
//! with fields has the header's fields in the header's order with the same
//! types; every opaque struct is a struct the headers name; every type alias
//! is the header's typedef (an integer typedef, a pointer typedef, or a
//! function-pointer typedef by return and parameter types); every constant
//! carries the value the header's enum gives its enumerator; and none of the
//! symbols `runtime/foreign-libraries.json` forbids is declared. The headers
//! are read from the include directory beside the library build the list
//! names for llama.cpp (`build_dir`, `bench/vendor/llama.cpp/install-lib/lib`),
//! the one the archives are linked from; the test fails, naming `make
//! llamacpp`, when they are absent, since the build links those archives.
//!
//! # The parser, and what it asks of the two sides
//!
//! - A header is read with its `/* */` and `//` comments and its preprocessor
//!   lines removed, its blanks collapsed, and cut into statements at `;`
//!   outside braces. A statement that starts with `LLAMA_API` or, in
//!   `ggml.h`, `GGML_API` (the converter's quantiser, layer step 22) and holds a
//!   parameter list is a function, `<return type> <name>(<parameters>)`, the
//!   parameters split at commas outside parentheses, `(void)` none. A struct
//!   body is the text between `struct <name> {` and its closing brace, its
//!   fields cut at `;`. An enum body is cut at commas, an enumerator without
//!   `=` one above the previous. A typedef is `typedef <type> <name>` or
//!   `typedef <return> (*<name>)(<parameters>)`.
//! - In a C type the keywords `struct` and `enum` are dropped (the Rust side
//!   names the type alone), and a `const` on a by-value type, which says
//!   nothing about the ABI, too; a `const` under a pointer is kept. Both
//!   spellings are compared with every blank removed.
//! - In `ffi.rs`, comment lines are dropped; a function is `pub fn
//!   <name>(<parameters>) [-> <type>];` inside the `unsafe extern "C"` block,
//!   joined up to its `;`, a raw parameter name `r#type` read as `type`; a struct is `pub struct <name> {` up to its `}`,
//!   with `pub <field>: <type>,` lines, or `_opaque` for an opaque one, which
//!   the headers need only name after `struct`; an
//!   alias is `pub type <name> = <type>;` and a constant `pub const <NAME>:
//!   <alias> = <n>;`.
//!
//! A Rust type is spelled in C through one table ([`c_spelling`]): `i32` as
//! `int32_t`, `i64` as `int64_t`, `u32` as `uint32_t`, `i8` as `int8_t`, `f32` as `float`, `usize`
//! as `size_t`, `bool` as `bool`, `c_int` as `int`, `c_char` as `char`,
//! `c_void` as `void`, every other name as itself, `*mut T` as `T*` and
//! `*const T` as `const T*`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use asirl::json::Value;

fn workspace_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().expect("the crate lies in the workspace").to_path_buf()
}

fn foreign_list() -> Value {
    Value::read_file(&workspace_dir().join("runtime/foreign-libraries.json")).expect("the list of foreign libraries")
}

/// The include directory beside the llama.cpp library build the list names.
fn headers_dir() -> PathBuf {
    let list = foreign_list();
    let projects = list.get("projects").and_then(Value::as_array).expect("the list's projects");
    let llama = projects
        .iter()
        .find(|project| project.get("name").and_then(Value::as_str) == Some("llama.cpp"))
        .expect("the list's llama.cpp entry");
    let build_dir = llama.get("build_dir").and_then(Value::as_str).expect("llama.cpp's build_dir in the list");
    let headers = workspace_dir().join(build_dir).parent().expect("the build directory has a parent").join("include");
    assert!(
        headers.join("llama.h").is_file(),
        "the llama.cpp headers are absent at {} (run `make llamacpp`)",
        headers.display()
    );
    headers
}

fn read(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

fn squeeze(text: &str) -> String {
    text.chars().filter(|character| !character.is_whitespace()).collect()
}

// --- The headers ----------------------------------------------------------------

#[derive(Debug, PartialEq, Eq)]
struct Function {
    returns: String,
    /// `(name, type)` per parameter, the type without blanks.
    parameters: Vec<(String, String)>,
}

#[derive(Debug, Default)]
struct Headers {
    functions: BTreeMap<String, Function>,
    /// Struct name to its fields, `(name, type)`; empty for a declaration.
    structs: BTreeMap<String, Vec<(String, String)>>,
    /// Enumerator to its value.
    enumerators: BTreeMap<String, i64>,
    /// Typedef name to its type, a function pointer as `R(*)(T,…)`.
    typedefs: BTreeMap<String, String>,
    /// Every name a statement spells after `struct`, defined or not.
    named_structs: std::collections::BTreeSet<String>,
}

fn without_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("/*") {
        out.push_str(&rest[..start]);
        let end = rest[start..].find("*/").expect("a comment ends") + start + 2;
        rest = &rest[end..];
    }
    out.push_str(rest);
    out.lines()
        .map(|line| line.split("//").next().unwrap_or(""))
        .filter(|line| !line.trim_start().starts_with('#'))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The type text with `struct` and `enum` dropped, blanks kept between words.
fn without_tags(text: &str) -> String {
    text.split_whitespace().filter(|word| *word != "struct" && *word != "enum").collect::<Vec<_>>().join(" ")
}

/// Splits `const char * path` into (`path`, `constchar*`), the `const` of a
/// by-value type dropped.
fn split_declaration(text: &str) -> (String, String) {
    let text = without_tags(text.trim());
    let name_start =
        text.rfind(|character: char| !(character.is_alphanumeric() || character == '_')).map_or(0, |index| index + 1);
    let mut spelled = squeeze(&text[..name_start]);
    if !spelled.contains('*') && spelled.starts_with("const") {
        spelled = spelled["const".len()..].to_string();
    }
    (text[name_start..].to_string(), spelled)
}

/// Splits at commas outside parentheses and angle brackets.
fn split_top_level(text: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut current = String::new();
    let mut depth = 0i32;
    for character in text.chars() {
        match character {
            '(' | '<' => depth += 1,
            ')' | '>' => depth -= 1,
            ',' if depth == 0 => {
                parts.push(current.trim().to_string());
                current.clear();
                continue;
            }
            _ => {}
        }
        current.push(character);
    }
    if !current.trim().is_empty() {
        parts.push(current.trim().to_string());
    }
    parts
}

fn c_parameters(text: &str) -> Vec<(String, String)> {
    let text = text.trim();
    if text.is_empty() || text == "void" {
        return Vec::new();
    }
    split_top_level(text).iter().map(|parameter| split_declaration(parameter)).collect()
}

/// The statements of a header, cut at `;` outside braces, a brace block kept
/// within its statement.
fn statements(text: &str) -> Vec<String> {
    let text = without_comments(text).replace("extern \"C\" {", "");
    let mut statements = Vec::new();
    let mut current = String::new();
    let mut depth = 0usize;
    for character in text.chars() {
        match character {
            '{' => {
                depth += 1;
                current.push(character);
            }
            '}' if depth == 0 => {}
            '}' => {
                depth -= 1;
                current.push(character);
            }
            ';' if depth == 0 => {
                statements.push(current.split_whitespace().collect::<Vec<_>>().join(" "));
                current.clear();
            }
            _ => current.push(character),
        }
    }
    statements
}

fn parse_headers(dir: &Path) -> Headers {
    let mut headers = Headers::default();
    for file in ["llama.h", "ggml.h", "ggml-backend.h"] {
        for statement in statements(&read(&dir.join(file))) {
            parse_statement(&statement, &mut headers);
        }
    }
    headers
}

fn parse_statement(statement: &str, headers: &mut Headers) {
    let words: Vec<&str> = statement.split_whitespace().collect();
    for pair in words.windows(2) {
        if pair[0] == "struct" {
            let name: String = pair[1].chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
            headers.named_structs.insert(name);
        }
    }
    // A struct or enum body, possibly under a typedef.
    if let Some(open) = statement.find('{') {
        let head = statement[..open].trim();
        let close = statement.rfind('}').expect("a body closes");
        let body = &statement[open + 1..close];
        let head = head.strip_prefix("typedef ").unwrap_or(head);
        if let Some(name) = head.strip_prefix("struct ") {
            let fields =
                body.split(';').map(str::trim).filter(|field| !field.is_empty()).map(split_declaration).collect();
            headers.structs.insert(name.trim().to_string(), fields);
        } else if head.starts_with("enum ") {
            let mut next = 0i64;
            for entry in body.split(',').map(str::trim).filter(|entry| !entry.is_empty()) {
                let (name, value) = match entry.split_once('=') {
                    Some((name, value)) => (name.trim(), value.trim().parse::<i64>().ok()),
                    None => (entry, Some(next)),
                };
                if let Some(value) = value {
                    headers.enumerators.insert(name.to_string(), value);
                    next = value + 1;
                }
            }
        }
        return;
    }
    if let Some(rest) = statement.strip_prefix("typedef ") {
        if let Some(open) = rest.find("(*") {
            let close = rest[open..].find(')').expect("the pointer name closes") + open;
            let name = rest[open + 2..close].trim().to_string();
            let returns = split_declaration(&format!("{} x", &rest[..open])).1;
            let parameters = rest[close + 1..].trim();
            let parameters = parameters.strip_prefix('(').and_then(|inner| inner.strip_suffix(')')).unwrap_or("");
            let types: Vec<String> = c_parameters(parameters).into_iter().map(|(_, spelled)| spelled).collect();
            headers.typedefs.insert(name, format!("{returns}(*)({})", types.join(",")));
        } else {
            let (name, spelled) = split_declaration(rest);
            headers.typedefs.insert(name, spelled);
        }
        return;
    }
    if let Some(name) = statement.strip_prefix("struct ")
        && !name.contains(' ')
    {
        headers.structs.entry(name.to_string()).or_default();
        return;
    }
    let Some(rest) = statement.strip_prefix("LLAMA_API ").or_else(|| statement.strip_prefix("GGML_API ")) else {
        return;
    };
    let Some(open) = rest.find('(') else {
        return;
    };
    let close = rest.rfind(')').expect("the parameter list closes");
    let (name, returns) = split_declaration(&rest[..open]);
    headers.functions.insert(name, Function { returns, parameters: c_parameters(&rest[open + 1..close]) });
}

// --- ffi.rs ---------------------------------------------------------------------

/// The C spelling of a Rust type of `ffi.rs` (module header).
fn c_spelling(rust: &str) -> String {
    let rust = rust.trim();
    if let Some(inner) = rust.strip_prefix("*mut ") {
        return format!("{}*", c_spelling(inner));
    }
    if let Some(inner) = rust.strip_prefix("*const ") {
        return format!("const{}*", c_spelling(inner));
    }
    match rust {
        "i32" => "int32_t",
        "i64" => "int64_t",
        "u32" => "uint32_t",
        "i8" => "int8_t",
        "f32" => "float",
        "f64" => "double",
        "usize" => "size_t",
        "bool" => "bool",
        "c_int" => "int",
        "c_char" => "char",
        "c_void" => "void",
        other => other,
    }
    .to_string()
}

#[derive(Debug, Default)]
struct Rust {
    functions: BTreeMap<String, Function>,
    /// Struct name to its fields; `None` for an opaque struct.
    structs: BTreeMap<String, Option<Vec<(String, String)>>>,
    /// Alias name to its Rust type.
    aliases: BTreeMap<String, String>,
    /// Constant to its value.
    constants: BTreeMap<String, i64>,
}

fn rust_parameters(text: &str) -> Vec<(String, String)> {
    split_top_level(text)
        .iter()
        .map(|parameter| {
            let (name, rust) = parameter.split_once(':').unwrap_or_else(|| panic!("a parameter {parameter:?}"));
            // A raw identifier (`r#type`) is the C name it spells.
            let name = name.trim();
            (name.strip_prefix("r#").unwrap_or(name).to_string(), squeeze(&c_spelling(rust)))
        })
        .collect()
}

/// The declaration that starts at `lines[*index]`, joined over lines up to
/// its `;`, which it drops; `*index` moves to its last line.
fn joined(lines: &[&str], index: &mut usize) -> String {
    let mut text = String::new();
    loop {
        text.push(' ');
        text.push_str(lines[*index]);
        if lines[*index].ends_with(';') {
            break;
        }
        *index += 1;
    }
    text.trim().trim_end_matches(';').to_string()
}

fn parse_rust(text: &str) -> Rust {
    let lines: Vec<&str> = text.lines().map(str::trim).filter(|line| !line.starts_with("//")).collect();
    let mut rust = Rust::default();
    let mut index = 0;
    while index < lines.len() {
        let line = lines[index];
        if line.starts_with("pub fn ") {
            let text = joined(&lines, &mut index);
            let text = text.strip_prefix("pub fn ").expect("a function");
            let open = text.find('(').expect("a parameter list");
            let close = text.rfind(')').expect("the parameter list closes");
            let returns = text[close + 1..].trim().strip_prefix("->").map_or_else(|| "void".to_string(), c_spelling);
            rust.functions.insert(
                text[..open].trim().to_string(),
                Function { returns: squeeze(&returns), parameters: rust_parameters(&text[open + 1..close]) },
            );
        } else if line.starts_with("pub type ") {
            let text = joined(&lines, &mut index);
            let (name, value) = text["pub type ".len()..].split_once('=').expect("an alias");
            rust.aliases.insert(name.trim().to_string(), value.trim().to_string());
        } else if line.starts_with("pub const ") {
            let text = joined(&lines, &mut index);
            let (name, value) = text["pub const ".len()..].split_once('=').expect("a constant");
            let name = name.split(':').next().expect("a name").trim().to_string();
            rust.constants.insert(name, value.trim().parse().unwrap_or_else(|_| panic!("the value of {text}")));
        } else if let Some(rest) = line.strip_prefix("pub struct ") {
            let name = rest.trim_end_matches('{').trim().to_string();
            let mut fields = Vec::new();
            let mut opaque = false;
            index += 1;
            while lines[index] != "}" {
                let field = lines[index].trim_end_matches(',');
                if field.starts_with("_opaque") {
                    opaque = true;
                } else if let Some(field) = field.strip_prefix("pub ") {
                    let (field_name, rust_type) = field.split_once(':').expect("a field");
                    fields.push((field_name.trim().to_string(), squeeze(&c_spelling(rust_type))));
                }
                index += 1;
            }
            rust.structs.insert(name, if opaque { None } else { Some(fields) });
        }
        index += 1;
    }
    rust
}

/// The C spelling of a Rust function-pointer alias, `R(*)(T,…)`.
fn callback_spelling(rust: &str) -> Option<String> {
    let inner = rust.strip_prefix("Option<")?.strip_suffix('>')?.trim();
    let inner = inner.strip_prefix("unsafe extern \"C\" fn")?.trim();
    let close = inner.rfind(')')?;
    let returns = inner[close + 1..].trim().strip_prefix("->").map_or_else(|| "void".to_string(), c_spelling);
    let types: Vec<String> = rust_parameters(&inner[1..close]).into_iter().map(|(_, spelled)| spelled).collect();
    Some(format!("{}(*)({})", squeeze(&returns), types.join(",")))
}

fn ffi() -> Rust {
    parse_rust(&read(&workspace_dir().join("runtime/src/llama/ffi.rs")))
}

// --- The tests ------------------------------------------------------------------

#[test]
fn every_function_is_the_header_declaration() {
    let headers = parse_headers(&headers_dir());
    let rust = ffi();
    assert!(!rust.functions.is_empty(), "ffi.rs declares no function");
    for (name, function) in &rust.functions {
        let declared = headers.functions.get(name).unwrap_or_else(|| panic!("llama.h declares no {name}"));
        assert_eq!(function, declared, "{name}: ffi.rs against llama.h");
    }
}

#[test]
fn every_struct_has_the_header_fields_in_order() {
    let headers = parse_headers(&headers_dir());
    for (name, fields) in &ffi().structs {
        if let Some(fields) = fields {
            let declared = headers.structs.get(name).unwrap_or_else(|| panic!("the headers define no struct {name}"));
            assert_eq!(fields, declared, "struct {name}: ffi.rs against the header");
        } else {
            assert!(headers.named_structs.contains(name), "the headers name no struct {name}");
        }
    }
}

#[test]
fn every_alias_is_the_header_typedef_and_every_constant_its_enumerator() {
    let headers = parse_headers(&headers_dir());
    let rust = ffi();
    for (name, value) in &rust.aliases {
        if let Some(spelled) = callback_spelling(value) {
            let declared = headers.typedefs.get(name).unwrap_or_else(|| panic!("the headers typedef no {name}"));
            assert_eq!(&squeeze(&spelled), declared, "the callback {name}");
        } else if value == "c_int" {
            // An enum, an int on the arm64 ABI (ffi.rs, module header).
            let probe = format!("enum {name} {{");
            let found = ["llama.h", "ggml.h"].iter().any(|file| read(&headers_dir().join(file)).contains(&probe));
            assert!(found, "the headers declare no enum {name}");
        } else {
            let declared = headers.typedefs.get(name).unwrap_or_else(|| panic!("the headers typedef no {name}"));
            assert_eq!(&squeeze(&c_spelling(value)), declared, "the alias {name}");
        }
    }
    assert!(!rust.constants.is_empty(), "ffi.rs declares no constant");
    for (name, value) in &rust.constants {
        let declared = headers.enumerators.get(name).unwrap_or_else(|| panic!("the headers enumerate no {name}"));
        assert_eq!(value, declared, "the constant {name}");
    }
}

#[test]
fn no_forbidden_symbol_is_declared() {
    let list = foreign_list();
    let forbidden =
        list.get("forbidden_symbols").and_then(Value::as_object).expect("the list's forbidden symbols, an object");
    assert!(!forbidden.is_empty());
    let rust = ffi();
    let text = read(&workspace_dir().join("runtime/src/llama/ffi.rs"));
    for (symbol, _) in forbidden {
        assert!(!rust.functions.contains_key(symbol.as_str()), "ffi.rs declares the forbidden {symbol}");
        assert!(!text.contains(&format!("fn {symbol}(")), "ffi.rs declares the forbidden {symbol}");
    }
}

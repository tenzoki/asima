//! Holds `runtime/include/asirl.h` and the Rust declarations of
//! `runtime/src/capi/` together (plan step 31): the same functions with
//! the same signatures, the same option structs with the same fields in
//! the same order, the same opaque handles, and the error constants with
//! the numbers of [`asirl::Code`].
//!
//! # The parser, and what it asks of the two sides
//!
//! The test reads both as text with a small parser of its own, written for
//! the two files' style and nothing more general:
//!
//! - In the header, a function is one line that ends in `);`, outside a
//!   struct, of the form `<return type> <name>(<parameters>);`; a constant
//!   is `#define ASIRL_<NAME> <integer>`; an opaque handle is
//!   `typedef struct <name> <name>;`; an option struct is
//!   `typedef struct <name> { <fields> } <name>;` with one field per line.
//!   Comments (`/* ... */`) are removed first.
//! - In the Rust sources, a function is `pub [unsafe] extern "C" fn
//!   <name>(<parameters>) [-> <type>]` up to its `{`; a struct is
//!   `pub struct <name>`, an option struct one with `#[repr(C)]` above it
//!   and `pub <field>: <type>` lines inside.
//!
//! A Rust type is spelled in C through one table ([`c_spelling`]): the
//! fixed-width integers, `usize` as `size_t`, `f64` as `double`, `c_char`
//! as `char`, `f32` as `float`, the handles and structs by name, and the
//! pointers from the inside out, so `*const *const c_char` reads
//! `const char *const *`. Both spellings are compared with every blank
//! removed, which is unambiguous because `*` separates the tokens.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use asirl::Code;

fn runtime_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

// --- The header ----------------------------------------------------------------

#[derive(Debug, PartialEq, Eq)]
struct Function {
    returns: String,
    /// `(name, type)` per parameter, the type without blanks.
    parameters: Vec<(String, String)>,
}

#[derive(Debug, Default)]
struct Header {
    constants: BTreeMap<String, i64>,
    opaque: Vec<String>,
    structs: BTreeMap<String, Vec<(String, String)>>,
    functions: BTreeMap<String, Function>,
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
    out
}

fn squeeze(text: &str) -> String {
    text.chars().filter(|character| !character.is_whitespace()).collect()
}

/// Splits `const char *dir` into (`dir`, `constchar*`): the name is the
/// last identifier, the type everything before it.
fn split_declaration(text: &str) -> (String, String) {
    let text = text.trim();
    let name_start =
        text.rfind(|character: char| !(character.is_alphanumeric() || character == '_')).map_or(0, |index| index + 1);
    (text[name_start..].to_string(), squeeze(&text[..name_start]))
}

fn parse_c_function(line: &str) -> (String, Function) {
    let open = line.find('(').expect("a parameter list");
    let close = line.rfind(')').expect("a parameter list ends");
    let (name, returns) = split_declaration(&line[..open]);
    let inside = line[open + 1..close].trim();
    let parameters = if inside == "void" || inside.is_empty() {
        Vec::new()
    } else {
        inside.split(',').map(split_declaration).collect()
    };
    (name, Function { returns, parameters })
}

fn parse_header(text: &str) -> Header {
    let text = without_comments(text);
    let mut header = Header::default();
    let mut lines = text.lines().map(str::trim).filter(|line| !line.is_empty());
    while let Some(line) = lines.next() {
        if let Some(rest) = line.strip_prefix("#define ") {
            let mut parts = rest.split_whitespace();
            let name = parts.next().expect("a name").to_string();
            let Some(value) = parts.next() else {
                assert_eq!(name, "ASIRL_H", "{line}: a define without a value is the include guard alone");
                continue;
            };
            let value = value.parse::<i64>().unwrap_or_else(|_| panic!("{line}: an integer"));
            assert!(parts.next().is_none(), "{line}: one value");
            header.constants.insert(name, value);
        } else if let Some(rest) = line.strip_prefix("typedef struct ") {
            if let Some(body_start) = rest.strip_suffix('{') {
                let name = body_start.trim().to_string();
                let mut fields = Vec::new();
                for field in lines.by_ref() {
                    if let Some(closing) = field.strip_prefix('}') {
                        assert_eq!(closing.trim(), format!("{name};"), "{line}: the typedef repeats the name");
                        break;
                    }
                    fields.push(split_declaration(field.strip_suffix(';').expect("a field ends")));
                }
                header.structs.insert(name, fields);
            } else {
                let names: Vec<&str> = rest.trim_end_matches(';').split_whitespace().collect();
                assert_eq!(names.len(), 2, "{line}: `typedef struct name name;`");
                assert_eq!(names[0], names[1], "{line}: the handle repeats its name");
                header.opaque.push(names[0].to_string());
            }
        } else if line.ends_with(");") {
            let (name, function) = parse_c_function(line.trim_end_matches(';'));
            assert!(header.functions.insert(name.clone(), function).is_none(), "{name} declared twice");
        } else {
            assert!(
                line.starts_with('#') || line.starts_with("extern \"C\"") || line == "}" || line.starts_with("#endif"),
                "the parser does not read this line: {line}"
            );
        }
    }
    header
}

// --- The Rust side ---------------------------------------------------------------

/// The C spelling of a Rust type of the boundary, with every blank
/// removed. Pointers are spelled from the inside out.
fn c_spelling(rust_type: &str) -> String {
    let mut pointers = Vec::new();
    let mut rest = rust_type.trim();
    loop {
        if let Some(inner) = rest.strip_prefix("*const ") {
            pointers.push(true);
            rest = inner.trim();
        } else if let Some(inner) = rest.strip_prefix("*mut ") {
            pointers.push(false);
            rest = inner.trim();
        } else {
            break;
        }
    }
    let base = match rest {
        "c_char" => "char",
        "f32" => "float",
        "f64" => "double",
        "usize" => "size_t",
        "i32" => "int32_t",
        "u32" => "uint32_t",
        "u64" => "uint64_t",
        "bool" => "bool",
        other => other,
    };
    let mut spelled = String::new();
    if let Some(&innermost) = pointers.last() {
        if innermost {
            spelled.push_str("const");
        }
        spelled.push_str(base);
        spelled.push('*');
        for &is_const in pointers.iter().rev().skip(1) {
            if is_const {
                spelled.push_str("const");
            }
            spelled.push('*');
        }
    } else {
        spelled.push_str(base);
    }
    spelled
}

#[derive(Debug, Default)]
struct RustSide {
    structs: Vec<String>,
    repr_c: BTreeMap<String, Vec<(String, String)>>,
    functions: BTreeMap<String, Function>,
}

fn parse_rust(text: &str, side: &mut RustSide) {
    let lines: Vec<&str> = text.lines().collect();
    let mut index = 0;
    while index < lines.len() {
        let line = lines[index].trim();
        if let Some(rest) = line.strip_prefix("pub struct ") {
            let name = rest.trim_end_matches('{').trim().trim_end_matches(';').to_string();
            side.structs.push(name.clone());
            let repr_c = (1..=4).any(|back| index >= back && lines[index - back].trim() == "#[repr(C)]");
            if repr_c {
                let mut fields = Vec::new();
                index += 1;
                while lines[index].trim() != "}" {
                    let field = lines[index].trim();
                    if let Some(declaration) = field.strip_prefix("pub ") {
                        let (name, rust_type) = declaration.trim_end_matches(',').split_once(':').expect("name: type");
                        fields.push((name.trim().to_string(), c_spelling(rust_type)));
                    }
                    index += 1;
                }
                side.repr_c.insert(name, fields);
            }
        } else if line.starts_with("pub extern \"C\" fn ") || line.starts_with("pub unsafe extern \"C\" fn ") {
            let mut signature = String::new();
            while !lines[index].contains('{') {
                signature.push_str(lines[index].trim());
                signature.push(' ');
                index += 1;
            }
            signature.push_str(lines[index].trim());
            let signature = signature[..signature.find('{').expect("a body")].trim();
            let name_start = signature.find("fn ").expect("fn") + 3;
            let open = signature.find('(').expect("parameters");
            let close = signature.rfind(')').expect("parameters end");
            let name = signature[name_start..open].trim().to_string();
            let parameters = signature[open + 1..close]
                .split(',')
                .map(str::trim)
                .filter(|parameter| !parameter.is_empty())
                .map(|parameter| {
                    let (name, rust_type) = parameter.split_once(':').expect("name: type");
                    (name.trim().to_string(), c_spelling(rust_type))
                })
                .collect();
            let returns =
                signature[close + 1..].trim().strip_prefix("->").map_or_else(|| "void".to_string(), c_spelling);
            assert!(side.functions.insert(name.clone(), Function { returns, parameters }).is_none(), "{name} twice");
        }
        index += 1;
    }
}

fn rust_side() -> RustSide {
    let capi = runtime_dir().join("src").join("capi");
    let mut side = RustSide::default();
    let mut paths: Vec<PathBuf> = fs::read_dir(&capi)
        .unwrap_or_else(|error| panic!("{}: {error}", capi.display()))
        .map(|entry| entry.expect("an entry").path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "rs"))
        .collect();
    paths.sort();
    for path in paths {
        parse_rust(&read(&path), &mut side);
    }
    side
}

fn header() -> Header {
    parse_header(&read(&runtime_dir().join("include").join("asirl.h")))
}

// --- The tests -------------------------------------------------------------------

/// The header's name of every code, which forces this list to grow with
/// `Code`: a variant without a name here does not compile.
fn header_name(code: Code) -> &'static str {
    match code {
        Code::Io => "ASIRL_ERROR_IO",
        Code::Format => "ASIRL_ERROR_FORMAT",
        Code::Missing => "ASIRL_ERROR_MISSING",
        Code::Unsupported => "ASIRL_ERROR_UNSUPPORTED",
        Code::Memory => "ASIRL_ERROR_MEMORY",
        Code::Gpu => "ASIRL_ERROR_GPU",
        Code::Argument => "ASIRL_ERROR_ARGUMENT",
        Code::Internal => "ASIRL_ERROR_INTERNAL",
    }
}

const CODES: [Code; 8] =
    [Code::Io, Code::Format, Code::Missing, Code::Unsupported, Code::Memory, Code::Gpu, Code::Argument, Code::Internal];

#[test]
fn the_constants_of_the_header_are_the_numbers_of_code_and_the_kinds() {
    let header = header();
    let mut expected = BTreeMap::new();
    expected.insert("ASIRL_OK".to_string(), i64::from(asirl::capi::ASIRL_OK));
    for code in CODES {
        expected.insert(header_name(code).to_string(), i64::from(code.number()));
    }
    // The kinds a model answers `asirl_model_kind` with (step 42).
    expected.insert("ASIRL_KIND_EMBED".to_string(), i64::from(asirl::capi::ASIRL_KIND_EMBED));
    expected.insert("ASIRL_KIND_LABEL_TOKENS".to_string(), i64::from(asirl::capi::ASIRL_KIND_LABEL_TOKENS));
    expected.insert("ASIRL_KIND_LABEL_PAIRS".to_string(), i64::from(asirl::capi::ASIRL_KIND_LABEL_PAIRS));
    // The generative kind, the end of a stream and the stop causes (step 53).
    expected.insert("ASIRL_KIND_GENERATE".to_string(), i64::from(asirl::capi::ASIRL_KIND_GENERATE));
    expected.insert("ASIRL_DONE".to_string(), i64::from(asirl::capi::generate::ASIRL_DONE));
    expected.insert("ASIRL_STOP_NONE".to_string(), i64::from(asirl::capi::generate::ASIRL_STOP_NONE));
    expected.insert("ASIRL_STOP_END_TOKEN".to_string(), i64::from(asirl::capi::generate::ASIRL_STOP_END_TOKEN));
    expected.insert("ASIRL_STOP_SEQUENCE".to_string(), i64::from(asirl::capi::generate::ASIRL_STOP_SEQUENCE));
    expected.insert("ASIRL_STOP_LIMIT".to_string(), i64::from(asirl::capi::generate::ASIRL_STOP_LIMIT));
    // The backends the load option `backend` takes (layer plan step 7).
    expected.insert("ASIRL_BACKEND_ROUTED".to_string(), i64::from(asirl::capi::ASIRL_BACKEND_ROUTED));
    expected.insert("ASIRL_BACKEND_OWN".to_string(), i64::from(asirl::capi::ASIRL_BACKEND_OWN));
    expected.insert("ASIRL_BACKEND_MLX".to_string(), i64::from(asirl::capi::ASIRL_BACKEND_MLX));
    expected.insert("ASIRL_BACKEND_LLAMACPP".to_string(), i64::from(asirl::capi::ASIRL_BACKEND_LLAMACPP));
    expected.insert("ASIRL_CHIP_CLASS_M2".to_string(), i64::from(asirl::capi::ASIRL_CHIP_CLASS_M2));
    expected.insert("ASIRL_CHIP_CLASS_M3".to_string(), i64::from(asirl::capi::ASIRL_CHIP_CLASS_M3));
    // The routes `asirl_model_backend` answers (layer plan step 12).
    expected.insert("ASIRL_ROUTE_NONE".to_string(), i64::from(asirl::capi::ASIRL_ROUTE_NONE));
    expected.insert("ASIRL_ROUTE_MEMBER".to_string(), i64::from(asirl::capi::ASIRL_ROUTE_MEMBER));
    expected.insert("ASIRL_ROUTE_FAMILY".to_string(), i64::from(asirl::capi::ASIRL_ROUTE_FAMILY));
    expected.insert("ASIRL_ROUTE_OVERRIDE".to_string(), i64::from(asirl::capi::ASIRL_ROUTE_OVERRIDE));
    expected.insert("ASIRL_ROUTE_FILE".to_string(), i64::from(asirl::capi::ASIRL_ROUTE_FILE));
    // The cache states `asirl_model_cache_state` answers (layer plan step 11).
    expected.insert("ASIRL_CACHE_UNUSED".to_string(), i64::from(asirl::capi::ASIRL_CACHE_UNUSED));
    expected.insert("ASIRL_CACHE_HIT".to_string(), i64::from(asirl::capi::ASIRL_CACHE_HIT));
    expected.insert("ASIRL_CACHE_BUILT".to_string(), i64::from(asirl::capi::ASIRL_CACHE_BUILT));
    assert_eq!(header.constants, expected, "the header's constants and the Rust side differ");
    // The numbers are the sequence 1.. with no gap, and 0 is never a code.
    let mut numbers: Vec<i32> = CODES.iter().map(|code| code.number()).collect();
    numbers.sort_unstable();
    let count = i32::try_from(CODES.len()).expect("a small count");
    assert_eq!(numbers, (1..=count).collect::<Vec<_>>());
}

#[test]
fn every_function_of_the_header_is_an_extern_c_function_with_the_same_signature() {
    let header = header();
    let rust = rust_side();
    let header_names: Vec<&String> = header.functions.keys().collect();
    let rust_names: Vec<&String> = rust.functions.keys().collect();
    assert_eq!(header_names, rust_names, "the header and src/capi declare different functions");
    for (name, declared) in &header.functions {
        let implemented = &rust.functions[name];
        assert_eq!(declared.returns, implemented.returns, "{name}: the return type differs");
        assert_eq!(declared.parameters, implemented.parameters, "{name}: the parameters differ");
    }
    // The functions of the encoder interface (plan steps 31, 37 and 42)
    // and of the generation interface and the scoring call (step 53), each
    // by name.
    for name in [
        "asirl_version",
        "asirl_build",
        "asirl_model_load",
        "asirl_model_release",
        "asirl_model_kind",
        "asirl_model_dimension",
        "asirl_model_token_limit",
        "asirl_model_load_seconds",
        "asirl_model_backend",
        "asirl_model_weights",
        "asirl_model_kernel_variants",
        "asirl_embed",
        "asirl_label_tokens",
        "asirl_label_pairs",
        "asirl_result_count",
        "asirl_result_dimension",
        "asirl_result_label_count",
        "asirl_result_label_name",
        "asirl_result_vector",
        "asirl_result_ids",
        "asirl_result_labels",
        "asirl_result_scores",
        "asirl_result_shortened",
        "asirl_result_tokens",
        "asirl_result_release",
        "asirl_error_code",
        "asirl_error_message",
        "asirl_error_free",
        "asirl_generate",
        "asirl_generate_start",
        "asirl_generate_next",
        "asirl_generation_text",
        "asirl_generation_prompt_tokens",
        "asirl_generation_token_count",
        "asirl_generation_stop_cause",
        "asirl_generation_release",
        "asirl_score",
    ] {
        assert!(header.functions.contains_key(name), "{name} is missing from the header");
    }
}

#[test]
fn every_handle_and_option_struct_of_the_header_has_its_rust_type() {
    let header = header();
    let rust = rust_side();
    for handle in &header.opaque {
        assert!(rust.structs.contains(handle), "the handle {handle} has no `pub struct {handle}` in src/capi");
        assert!(!rust.repr_c.contains_key(handle), "the handle {handle} is opaque and takes no #[repr(C)]");
    }
    assert_eq!(header.opaque, ["asirl_model", "asirl_result", "asirl_error", "asirl_generation"]);
    let header_structs: Vec<&String> = header.structs.keys().collect();
    let rust_structs: Vec<&String> = rust.repr_c.keys().collect();
    assert_eq!(header_structs, rust_structs, "the header's structs and the #[repr(C)] structs differ");
    assert_eq!(
        header_structs,
        [
            "asirl_embed_options",
            "asirl_generate_options",
            "asirl_label_options",
            "asirl_load_options",
            "asirl_message",
            "asirl_pair",
            "asirl_piece",
            "asirl_prompt",
            "asirl_template_variable"
        ],
        "the option structs and the pair of steps 31 and 37, and the generation's structs of step 53"
    );
    for (name, fields) in &header.structs {
        assert_eq!(fields, &rust.repr_c[name], "{name}: the fields differ");
    }
    // The load options of layer plan step 7: the backend override and the
    // shader library's location beside the memory limit; and the cache
    // directory of step 11; the weights of step 12; the kernel variants of
    // plan step 32 (`261116-2028`).
    let load_fields: Vec<(&str, &str)> =
        header.structs["asirl_load_options"].iter().map(|(name, kind)| (name.as_str(), kind.as_str())).collect();
    assert_eq!(
        load_fields,
        [
            ("memory_limit", "uint64_t"),
            ("backend", "int32_t"),
            ("shader_library", "constchar*"),
            ("cache_dir", "constchar*"),
            ("weights", "constchar*"),
            ("kernel_variants", "constchar*")
        ],
        "the fields of asirl_load_options"
    );
}

#[test]
fn the_spelling_table_reads_pointers_from_the_inside_out() {
    assert_eq!(c_spelling("*const c_char"), "constchar*");
    assert_eq!(c_spelling("*const *const c_char"), "constchar*const*");
    assert_eq!(c_spelling("*mut *mut asirl_error"), "asirl_error**");
    assert_eq!(c_spelling("*const asirl_load_options"), "constasirl_load_options*");
    assert_eq!(c_spelling("*mut asirl_model"), "asirl_model*");
    assert_eq!(c_spelling("*const f32"), "constfloat*");
    assert_eq!(c_spelling("*const u32"), "constuint32_t*");
    assert_eq!(c_spelling("*const asirl_pair"), "constasirl_pair*");
    assert_eq!(c_spelling("usize"), "size_t");
    assert_eq!(c_spelling(" i32"), "int32_t");
    assert_eq!(split_declaration("const char *const *texts"), ("texts".to_string(), "constchar*const*".to_string()));
    assert_eq!(split_declaration("size_t count"), ("count".to_string(), "size_t".to_string()));
    let (name, function) = parse_c_function("const char *asirl_version(void)");
    assert_eq!(name, "asirl_version");
    assert_eq!(function, Function { returns: "constchar*".to_string(), parameters: Vec::new() });
}

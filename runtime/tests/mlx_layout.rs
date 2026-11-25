//! Holds `runtime/src/mlx/ffi.rs` to the mlx-c headers it was written from
//! (experiment plan step 2): every function the Rust side declares is
//! declared in a header under `bench/vendor/mlx-c/mlx/c/` with the same name,
//! the same parameters (count, names and type spelling) and the same return
//! type; every `#[repr(C)]` handle struct is a header typedef around one
//! `void* ctx`, and the value structs, `mlx_optional_int`,
//! `mlx_optional_float` and `mlx_optional_dtype`, carry the header's fields
//! in the header's order; and every enumerator constant
//! carries the position the
//! header's enum gives it. The headers are read from the mlx-c checkout
//! `runtime/foreign-libraries.json` names, the one the archives were built
//! in; the test fails, naming `make mlxc`, when they are absent, since the
//! build links that checkout's archives.
//!
//! # The parser, and what it asks of the two sides
//!
//! The test reads both as text with a parser of its own, in the style of
//! `capi_layout.rs` but for mlx-c's spelling:
//!
//! - A header is read with its `/* */` and `//` comments and its preprocessor
//!   lines removed and `extern "C" {` unwrapped, then cut into statements at
//!   `;` outside braces. `typedef struct <name>_ { <fields> } <name>;` is a
//!   handle struct, `typedef enum <name>_ { <enumerators> } <name>;` an enum
//!   whose enumerators count from zero (none carries `=`), every other
//!   `typedef` and `static` statement is skipped, and a statement with a
//!   parameter list is a function: `<return type> <name>(<parameters>)`,
//!   the parameters split at commas outside parentheses. A parameter spelled
//!   `void (*dtor)(void*)` is a function pointer, read as the type
//!   `void(*)(void*)` and the name inside the parentheses.
//! - In `ffi.rs`, a function is `pub fn <name>(<parameters>) [-> <type>];`
//!   inside the `unsafe extern "C"` block, joined across lines up to its `;`;
//!   a handle struct is `pub struct <name>` under `#[repr(C)]` with `pub ctx:
//!   *mut c_void`; a constant is `pub const <NAME>: <enum alias> = <n>;`.
//!
//! A Rust type is spelled in C through one table ([`c_spelling`]): `c_int`
//! as `int`, `c_char` as `char`, `c_void` as `void`, `f32` as `float`, `f64`
//! as `double`, `usize` as `size_t`, `u16` as `uint16_t`, `u8` as
//! `uint8_t`, `u64` as `uint64_t`, the handles and
//! aliases by name, pointers from the inside out, and `Option<unsafe extern
//! "C" fn(<args>)>` as `void(*)(<args>)`. Both spellings are compared with
//! every blank removed. A header's `const` on a by-value parameter (`const
//! mlx_array a`) says nothing about the ABI and is dropped before the
//! comparison; a `const` under a pointer is kept. A Rust parameter named
//! with the raw prefix (`r#type`) is compared without it.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use asirl::json::Value;

fn workspace_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().expect("the crate lies in the workspace").to_path_buf()
}

/// A path of the mlx-c entry of `runtime/foreign-libraries.json` (`key`,
/// `build_dir` or `checkout`), the one place the build names it, joined to
/// the workspace.
fn mlxc_path(key: &str) -> PathBuf {
    let workspace = workspace_dir();
    let list =
        Value::read_file(&workspace.join("runtime/foreign-libraries.json")).expect("the list of foreign libraries");
    let projects = list.get("projects").and_then(Value::as_array).expect("the list's projects");
    let mlxc = projects
        .iter()
        .find(|project| project.get("name").and_then(Value::as_str) == Some("mlx-c"))
        .expect("the list's mlx-c entry");
    workspace.join(mlxc.get(key).and_then(Value::as_str).unwrap_or_else(|| panic!("mlx-c's {key} in the list")))
}

/// The directory of the headers, `mlx/c` of the checkout the list names.
fn headers_dir() -> PathBuf {
    let headers = mlxc_path("checkout").join("mlx").join("c");
    assert!(
        headers.join("array.h").is_file(),
        "the mlx-c headers are absent at {} (run `make mlxc`)",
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
    /// Handle struct name to its fields, `(name, type)`.
    structs: BTreeMap<String, Vec<(String, String)>>,
    /// Enum name to its enumerators in order.
    enums: BTreeMap<String, Vec<String>>,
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
    out.lines().map(|line| line.split("//").next().unwrap_or("")).collect::<Vec<_>>().join("\n")
}

/// The statements of a header: comments and preprocessor lines removed, the
/// `extern "C"` block unwrapped, cut at `;` outside braces.
fn statements(text: &str) -> Vec<String> {
    let text = without_comments(text);
    let text: String = text.lines().filter(|line| !line.trim_start().starts_with('#')).collect::<Vec<_>>().join("\n");
    let text = text.replace("extern \"C\" {", "");
    let mut statements = Vec::new();
    let mut current = String::new();
    let mut depth = 0usize;
    for character in text.chars() {
        match character {
            '{' => {
                depth += 1;
                current.push(character);
            }
            '}' if depth == 0 => {
                // The closing brace of the extern "C" block.
                assert!(current.trim().is_empty(), "a lone `}}` after {current:?}");
            }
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
    assert!(current.trim().is_empty(), "the header ends inside a statement: {current:?}");
    statements
}

/// Splits `const char *dir` into (`dir`, `constchar*`): the name is the last
/// identifier, the type everything before it.
fn split_declaration(text: &str) -> (String, String) {
    let text = text.trim();
    let name_start =
        text.rfind(|character: char| !(character.is_alphanumeric() || character == '_')).map_or(0, |index| index + 1);
    (text[name_start..].to_string(), squeeze(&text[..name_start]))
}

/// A header parameter as `(name, type)`: a function pointer by the name in
/// its parentheses, a by-value type without its ABI-less `const`.
fn parse_c_parameter(text: &str) -> (String, String) {
    let text = text.trim();
    if let Some(open) = text.find("(*") {
        let close = text[open..].find(')').expect("the pointer name closes") + open;
        let name = text[open + 2..close].trim().to_string();
        let spelled = format!("{}(*){}", squeeze(&text[..open]), squeeze(&text[close + 1..]));
        return (name, spelled);
    }
    let (name, mut spelled) = split_declaration(text);
    if !spelled.contains('*') && spelled.starts_with("const") {
        spelled = spelled["const".len()..].to_string();
    }
    (name, spelled)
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

fn parse_c_function(statement: &str) -> (String, Function) {
    let open = statement.find('(').expect("a parameter list");
    let close = statement.rfind(')').expect("a parameter list ends");
    let (name, returns) = split_declaration(&statement[..open]);
    let inside = statement[open + 1..close].trim();
    let parameters = if inside == "void" || inside.is_empty() {
        Vec::new()
    } else {
        split_top_level(inside).iter().map(|parameter| parse_c_parameter(parameter)).collect()
    };
    (name, Function { returns, parameters })
}

fn parse_header(text: &str, headers: &mut Headers) {
    for statement in statements(text) {
        if statement.is_empty() || statement.starts_with("static ") {
            continue;
        }
        if let Some(rest) = statement.strip_prefix("typedef struct ") {
            let Some(open) = rest.find('{') else { continue };
            let close = rest.rfind('}').expect("the struct closes");
            let name = rest[close + 1..].trim().to_string();
            let tag = rest[..open].trim();
            assert_eq!(tag, format!("{name}_"), "{statement}: the struct tag is the name with an underscore");
            let fields = rest[open + 1..close]
                .split(';')
                .map(str::trim)
                .filter(|field| !field.is_empty())
                .map(split_declaration)
                .collect();
            assert!(headers.structs.insert(name.clone(), fields).is_none(), "{name} declared twice");
        } else if let Some(rest) = statement.strip_prefix("typedef enum ") {
            let open = rest.find('{').expect("an enum body");
            let close = rest.rfind('}').expect("the enum closes");
            let name = rest[close + 1..].trim().to_string();
            let enumerators: Vec<String> = rest[open + 1..close]
                .split(',')
                .map(str::trim)
                .filter(|enumerator| !enumerator.is_empty())
                .map(|enumerator| {
                    assert!(
                        !enumerator.contains('='),
                        "{name}: the enumerators count from zero, {enumerator} does not"
                    );
                    enumerator.to_string()
                })
                .collect();
            assert!(headers.enums.insert(name.clone(), enumerators).is_none(), "{name} declared twice");
        } else if statement.starts_with("typedef ") {
            // A forward declaration or a function-pointer type.
        } else if statement.contains('(') {
            let (name, function) = parse_c_function(&statement);
            assert!(headers.functions.insert(name.clone(), function).is_none(), "{name} declared twice");
        } else {
            panic!("the parser does not read this statement: {statement}");
        }
    }
}

fn headers(dir: &Path) -> Headers {
    let mut headers = Headers::default();
    let mut paths: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|error| panic!("{}: {error}", dir.display()))
        .map(|entry| entry.expect("an entry").path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "h"))
        .collect();
    paths.sort();
    for path in paths {
        parse_header(&read(&path), &mut headers);
    }
    headers
}

// --- The Rust side -----------------------------------------------------------------

/// The C spelling of a Rust type of the boundary, every blank removed.
fn c_spelling(rust_type: &str) -> String {
    let rust_type = rust_type.trim();
    if let Some(inner) = rust_type.strip_prefix("Option<unsafe extern \"C\" fn(") {
        let close = inner.rfind(')').expect("the fn's parameters close");
        let arguments: Vec<String> = split_top_level(&inner[..close])
            .iter()
            .map(|argument| c_spelling(argument.split_once(':').map_or(argument.as_str(), |(_, rust_type)| rust_type)))
            .collect();
        let returns = inner[close + 1..]
            .trim_end_matches('>')
            .trim()
            .strip_prefix("->")
            .map_or_else(|| "void".to_string(), c_spelling);
        return format!("{returns}(*)({})", arguments.join(","));
    }
    let mut pointers = Vec::new();
    let mut rest = rust_type;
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
        "c_int" => "int",
        "c_char" => "char",
        "c_void" => "void",
        "f32" => "float",
        "f64" => "double",
        "usize" => "size_t",
        "u16" => "uint16_t",
        "u8" => "uint8_t",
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
    /// `#[repr(C)]` struct name to its fields, spelled in C.
    structs: BTreeMap<String, Vec<(String, String)>>,
    /// Constant name to `(alias, value)`.
    constants: BTreeMap<String, (String, usize)>,
    functions: BTreeMap<String, Function>,
}

fn parse_rust(text: &str) -> RustSide {
    let mut side = RustSide::default();
    let lines: Vec<&str> = text.lines().collect();
    let mut index = 0;
    while index < lines.len() {
        let line = lines[index].trim();
        if let Some(rest) = line.strip_prefix("pub struct ") {
            let name = rest.trim_end_matches('{').trim().to_string();
            let repr_c = (1..=4).any(|back| index >= back && lines[index - back].trim() == "#[repr(C)]");
            assert!(repr_c, "{name}: a struct of ffi.rs is #[repr(C)]");
            let mut fields = Vec::new();
            index += 1;
            while lines[index].trim() != "}" {
                if let Some(declaration) = lines[index].trim().strip_prefix("pub ") {
                    let (name, rust_type) = declaration.trim_end_matches(',').split_once(':').expect("name: type");
                    fields.push((name.trim().to_string(), c_spelling(rust_type)));
                }
                index += 1;
            }
            side.structs.insert(name, fields);
        } else if let Some(rest) = line.strip_prefix("pub const ") {
            let (name, rest) = rest.split_once(':').expect("NAME: alias = value;");
            let (alias, value) = rest.split_once('=').expect("alias = value;");
            let value = value.trim().trim_end_matches(';').parse::<usize>().expect("an enumerator position");
            side.constants.insert(name.trim().to_string(), (alias.trim().to_string(), value));
        } else if line.starts_with("pub fn ") {
            let mut signature = String::new();
            while !lines[index].contains(';') {
                signature.push_str(lines[index].trim());
                signature.push(' ');
                index += 1;
            }
            signature.push_str(lines[index].trim());
            let signature = signature[..signature.find(';').expect("a declaration ends")].trim();
            let name_start = signature.find("fn ").expect("fn") + 3;
            let open = signature.find('(').expect("parameters");
            let close = signature.rfind(')').expect("parameters end");
            let name = signature[name_start..open].trim().to_string();
            let parameters = split_top_level(&signature[open + 1..close])
                .iter()
                .map(|parameter| {
                    let (name, rust_type) = parameter.split_once(':').expect("name: type");
                    (name.trim().trim_start_matches("r#").to_string(), c_spelling(rust_type))
                })
                .collect();
            let returns =
                signature[close + 1..].trim().strip_prefix("->").map_or_else(|| "void".to_string(), c_spelling);
            assert!(side.functions.insert(name.clone(), Function { returns, parameters }).is_none(), "{name} twice");
        }
        index += 1;
    }
    side
}

fn rust_side() -> RustSide {
    parse_rust(&read(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src").join("mlx").join("ffi.rs")))
}

// --- The tests -------------------------------------------------------------------

#[test]
fn every_function_of_ffi_is_declared_in_the_headers_with_the_same_signature() {
    let dir = headers_dir();
    let headers = headers(&dir);
    let rust = rust_side();
    assert!(!rust.functions.is_empty(), "ffi.rs declares functions");
    for (name, declared) in &rust.functions {
        let header = headers.functions.get(name).unwrap_or_else(|| panic!("{name} is in ffi.rs and in no header"));
        assert_eq!(header.returns, declared.returns, "{name}: the return type differs (header, ffi.rs)");
        assert_eq!(
            header.parameters.len(),
            declared.parameters.len(),
            "{name}: the parameter count differs (header, ffi.rs)"
        );
        assert_eq!(header.parameters, declared.parameters, "{name}: the parameters differ (header, ffi.rs)");
    }
    // The set the plan names for the forward, each by name.
    for name in [
        "mlx_array_new_data",
        "mlx_array_free",
        "mlx_array_data_float32",
        "mlx_array_data_float16",
        "mlx_eval",
        "mlx_async_eval",
        "mlx_take",
        "mlx_take_along_axis",
        "mlx_matmul",
        "mlx_addmm",
        "mlx_fast_layer_norm",
        "mlx_fast_scaled_dot_product_attention",
        "mlx_astype",
        "mlx_erf",
        "mlx_where",
        "mlx_set_cache_limit",
        "mlx_set_memory_limit",
        "mlx_get_peak_memory",
        "mlx_clear_cache",
        "mlx_set_error_handler",
    ] {
        assert!(rust.functions.contains_key(name), "{name} is missing from ffi.rs");
    }
    // The pair head's activation (layer plan step 9). The heads end at the
    // scores, as the own heads do, and the pipelines take the sigmoid and the
    // softmax on the CPU for both backends, so `mlx_sigmoid` and the softmax
    // family are not declared (`runtime/src/mlx/encoder_bert_mlx.rs`,
    // `# The heads`).
    assert!(rust.functions.contains_key("mlx_tanh"), "mlx_tanh is missing from ffi.rs");
    // The cache build's quantiser of the mxfp8 and affine tensors and the
    // readback of its results (companion plan step 25).
    for name in
        ["mlx_quantize", "mlx_vector_array_size", "mlx_vector_array_get", "mlx_array_data_uint8", "mlx_array_nbytes"]
    {
        assert!(rust.functions.contains_key(name), "{name} is missing from ffi.rs");
    }
    println!(
        "mlx_layout: {} functions of ffi.rs held to {} declarations in {}",
        rust.functions.len(),
        headers.functions.len(),
        dir.display()
    );
}

#[test]
fn every_handle_struct_of_ffi_is_one_opaque_pointer_in_the_headers() {
    let dir = headers_dir();
    let headers = headers(&dir);
    let rust = rust_side();
    assert!(!rust.structs.is_empty(), "ffi.rs declares handle structs");
    for (name, fields) in &rust.structs {
        let header = headers.structs.get(name).unwrap_or_else(|| panic!("{name} is in ffi.rs and in no header"));
        assert_eq!(header, fields, "{name}: the fields differ (header, ffi.rs)");
        // The optionals of `optional.h` are value structs passed by value
        // (`mlx_quantize`'s group size and bits); every other struct is a
        // handle.
        if !name.starts_with("mlx_optional_") {
            assert_eq!(fields, &[("ctx".to_string(), "void*".to_string())], "{name}: one opaque pointer");
        }
    }
    assert_eq!(
        rust.structs.get("mlx_optional_int").map(Vec::as_slice),
        Some(&[("value".to_string(), "int".to_string()), ("has_value".to_string(), "bool".to_string())][..]),
        "mlx_optional_int is an int and a flag, in that order"
    );
    // The decoders' two (layer plan step 21): `mlx_fast_rope`'s base and
    // `mlx_dequantize`'s output type.
    assert_eq!(
        rust.structs.get("mlx_optional_float").map(Vec::as_slice),
        Some(&[("value".to_string(), "float".to_string()), ("has_value".to_string(), "bool".to_string())][..]),
        "mlx_optional_float is a float and a flag, in that order"
    );
    assert_eq!(
        rust.structs.get("mlx_optional_dtype").map(Vec::as_slice),
        Some(&[("value".to_string(), "mlx_dtype".to_string()), ("has_value".to_string(), "bool".to_string())][..]),
        "mlx_optional_dtype is a type and a flag, in that order"
    );
}

#[test]
fn the_decoders_functions_are_declared() {
    // Layer plan step 21: what the two MLX decoders call, each held to its
    // header by the test above.
    let rust = rust_side();
    for name in [
        "mlx_quantized_matmul",
        "mlx_dequantize",
        "mlx_fast_rms_norm",
        "mlx_fast_rope",
        "mlx_fast_gated_delta_update",
        "mlx_conv1d",
        "mlx_sigmoid",
        "mlx_exp",
        "mlx_logaddexp",
        "mlx_negative",
        "mlx_argmax_axis",
    ] {
        assert!(rust.functions.contains_key(name), "ffi.rs declares {name}");
    }
}

#[test]
fn every_enumerator_constant_of_ffi_has_the_headers_position() {
    let dir = headers_dir();
    let headers = headers(&dir);
    let rust = rust_side();
    assert!(!rust.constants.is_empty(), "ffi.rs declares enumerator constants");
    for (name, (alias, value)) in &rust.constants {
        let enumerators = headers.enums.get(alias).unwrap_or_else(|| panic!("{name}: no enum {alias} in the headers"));
        let position = enumerators.iter().position(|enumerator| enumerator == name);
        assert_eq!(position, Some(*value), "{name}: the position in {alias} differs (header, ffi.rs)");
    }
}

#[test]
fn the_spelling_table_reads_pointers_and_function_pointers() {
    assert_eq!(c_spelling("*const c_int"), "constint*");
    assert_eq!(c_spelling("*mut mlx_array"), "mlx_array*");
    assert_eq!(c_spelling("*const float16_t"), "constfloat16_t*");
    assert_eq!(c_spelling("*const c_void"), "constvoid*");
    assert_eq!(c_spelling("usize"), "size_t");
    assert_eq!(c_spelling("Option<unsafe extern \"C\" fn(*mut c_void)>"), "void(*)(void*)");
    assert_eq!(parse_c_parameter("const mlx_array a"), ("a".to_string(), "mlx_array".to_string()));
    assert_eq!(parse_c_parameter("const int* shape"), ("shape".to_string(), "constint*".to_string()));
    assert_eq!(parse_c_parameter("void (*dtor)(void*)"), ("dtor".to_string(), "void(*)(void*)".to_string()));
    let (name, function) = parse_c_function("const float* mlx_array_data_float32(const mlx_array arr)");
    assert_eq!(name, "mlx_array_data_float32");
    assert_eq!(
        function,
        Function { returns: "constfloat*".to_string(), parameters: vec![("arr".to_string(), "mlx_array".to_string())] }
    );
    let (name, function) = parse_c_function("int mlx_clear_cache(void)");
    assert_eq!(name, "mlx_clear_cache");
    assert_eq!(function, Function { returns: "int".to_string(), parameters: Vec::new() });
    let statements = statements(
        "#ifdef X\nextern \"C\" {\n#endif\ntypedef struct a_ {\n  void* ctx;\n} a;\nint f(\n  a* res, /* x */ const a b);\n}\n",
    );
    assert_eq!(statements, ["typedef struct a_ { void* ctx; } a", "int f( a* res, const a b)"]);
}

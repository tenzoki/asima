//! The C interface over the downloaded models (plan step 42): every
//! encoder model of the set loaded and called through the `extern "C"`
//! functions of `runtime/src/capi/`, the error paths that need a model
//! (the memory refusal, the refused over-long text), and one model called
//! from sixteen threads with the results held bit for bit to the
//! sequential ones.
//!
//! The tests read the models directory from `ASIRL_MODELS` (`make test`
//! sets it to `models/`) and skip, naming the reason, when it is unset or
//! a model is not fetched; they never write under it. The model list is
//! `CLOSENESS_ENCODERS` of the Makefile, read from the file so that the
//! list is spelled once: the step that brings up a model extends it there
//! and this walk follows.
//!
//! Why bit-identical from sixteen threads: a call packs its own texts into
//! its own batches, the GPU passes of one model run one after another
//! behind the model's lock on one workspace, and no routine reduces across
//! threads in an order the scheduler chooses (`runtime/gpu/kernels/` holds
//! no atomic; the reductions are simdgroup and threadgroup sums in a fixed
//! order), so the same texts give the same bytes whatever runs beside
//! them.

use std::ffi::{CStr, CString, c_char};
use std::path::{Path, PathBuf};
use std::ptr;
use std::thread;

use asirl::Code;
use asirl::capi::embed::{asirl_embed, asirl_embed_options};
use asirl::capi::labels::{asirl_label_options, asirl_label_pairs, asirl_label_tokens, asirl_pair};
use asirl::capi::result::{
    asirl_result, asirl_result_count, asirl_result_dimension, asirl_result_ids, asirl_result_label_count,
    asirl_result_label_name, asirl_result_labels, asirl_result_release, asirl_result_scores, asirl_result_shortened,
    asirl_result_tokens, asirl_result_vector,
};
use asirl::capi::{
    ASIRL_BACKEND_LLAMACPP, ASIRL_BACKEND_MLX, ASIRL_BACKEND_OWN, ASIRL_KIND_EMBED, ASIRL_KIND_LABEL_PAIRS,
    ASIRL_KIND_LABEL_TOKENS, ASIRL_OK, ASIRL_ROUTE_MEMBER, ASIRL_ROUTE_OVERRIDE, asirl_error, asirl_error_code,
    asirl_error_free, asirl_error_message, asirl_load_options, asirl_model, asirl_model_backend,
    asirl_model_chip_class, asirl_model_dimension, asirl_model_kind, asirl_model_load, asirl_model_release,
    asirl_model_token_limit, asirl_model_weights,
};
use asirl::config::ModelConfig;
use asirl::device::ChipClass;
use asirl::model::Backend;
use asirl::route::Member;

/// The models directory, when `ASIRL_MODELS` names one.
fn models_root() -> Option<PathBuf> {
    let root = std::env::var_os("ASIRL_MODELS")?;
    let root = PathBuf::from(root);
    Some(if root.is_absolute() { root } else { Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(root) })
}

/// `CLOSENESS_ENCODERS` of the Makefile (module header).
fn encoder_models() -> Vec<String> {
    let makefile = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("Makefile");
    let text = std::fs::read_to_string(&makefile).unwrap_or_else(|error| panic!("{}: {error}", makefile.display()));
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix("CLOSENESS_ENCODERS ="))
        .expect("the Makefile holds a CLOSENESS_ENCODERS line");
    let models: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
    assert!(!models.is_empty(), "CLOSENESS_ENCODERS names at least one model");
    models
}

/// The directory of `model`, when it is fetched; else the reason it is
/// skipped.
fn fetched(root: &Path, model: &str) -> Result<PathBuf, String> {
    let dir = root.join(model);
    if dir.join("config.json").is_file() {
        Ok(dir)
    } else {
        Err(format!("{} is not fetched (no config.json)", dir.display()))
    }
}

/// A loaded model behind the C interface, released on drop; shared across
/// threads as the header allows.
struct Loaded(*mut asirl_model);

// SAFETY: the header's contract: a loaded model may be used from several
// threads at once, and this handle is released by one thread after every
// call on it has returned.
unsafe impl Send for Loaded {}
unsafe impl Sync for Loaded {}

impl Drop for Loaded {
    fn drop(&mut self) {
        // SAFETY: the handle `asirl_model_load` handed out, released once.
        unsafe { asirl_model_release(self.0) };
    }
}

/// The code and message of an error the call handed out, freed.
///
/// # Safety
///
/// `error` is the error a failing call handed out.
unsafe fn take(error: *mut asirl_error) -> (i32, String) {
    assert!(!error.is_null(), "a failing call hands out an error");
    // SAFETY: the caller's contract.
    unsafe {
        let code = asirl_error_code(error);
        let message = CStr::from_ptr(asirl_error_message(error)).to_str().expect("UTF-8").to_owned();
        asirl_error_free(error);
        (code, message)
    }
}

/// Loads `dir` under `options`.
fn load(dir: &Path, options: Option<asirl_load_options>) -> Result<Loaded, (i32, String)> {
    let c_dir = CString::new(dir.to_str().expect("UTF-8")).expect("a C string");
    let mut model: *mut asirl_model = ptr::null_mut();
    let mut error: *mut asirl_error = ptr::null_mut();
    let options_pointer = options.as_ref().map_or(ptr::null(), ptr::from_ref);
    // SAFETY: valid pointers for every argument.
    let status = unsafe { asirl_model_load(c_dir.as_ptr(), options_pointer, &raw mut model, &raw mut error) };
    if status == ASIRL_OK {
        assert!(!model.is_null() && error.is_null());
        Ok(Loaded(model))
    } else {
        assert!(model.is_null());
        // SAFETY: the error the call handed out.
        let failure = unsafe { take(error) };
        assert_eq!(status, failure.0);
        Err(failure)
    }
}

/// A result handle, released on drop.
struct Returned(*mut asirl_result);

impl Drop for Returned {
    fn drop(&mut self) {
        // SAFETY: the handle an encoder call handed out, released once.
        unsafe { asirl_result_release(self.0) };
    }
}

fn c_strings(texts: &[&str]) -> (Vec<CString>, Vec<*const c_char>) {
    let owned: Vec<CString> = texts.iter().map(|text| CString::new(*text).expect("a C string")).collect();
    let pointers = owned.iter().map(|text| text.as_ptr()).collect();
    (owned, pointers)
}

fn embed(model: &Loaded, texts: &[&str], options: &asirl_embed_options) -> Result<Returned, (i32, String)> {
    let (_owned, pointers) = c_strings(texts);
    let mut out: *mut asirl_result = ptr::null_mut();
    let mut error: *mut asirl_error = ptr::null_mut();
    // SAFETY: a live model, `texts.len()` live C strings, valid pointers.
    let status = unsafe { asirl_embed(model.0, pointers.as_ptr(), texts.len(), options, &raw mut out, &raw mut error) };
    if status == ASIRL_OK {
        Ok(Returned(out))
    } else {
        // SAFETY: the error the call handed out.
        Err(unsafe { take(error) })
    }
}

fn label_tokens(model: &Loaded, texts: &[&str], options: &asirl_label_options) -> Result<Returned, (i32, String)> {
    let (_owned, pointers) = c_strings(texts);
    let mut out: *mut asirl_result = ptr::null_mut();
    let mut error: *mut asirl_error = ptr::null_mut();
    // SAFETY: a live model, `texts.len()` live C strings, valid pointers.
    let status =
        unsafe { asirl_label_tokens(model.0, pointers.as_ptr(), texts.len(), options, &raw mut out, &raw mut error) };
    if status == ASIRL_OK {
        Ok(Returned(out))
    } else {
        // SAFETY: the error the call handed out.
        Err(unsafe { take(error) })
    }
}

fn label_pairs(
    model: &Loaded,
    pairs: &[(&str, &str)],
    options: &asirl_label_options,
) -> Result<Returned, (i32, String)> {
    let owned: Vec<(CString, CString)> = pairs
        .iter()
        .map(|(first, second)| (CString::new(*first).expect("a C string"), CString::new(*second).expect("a C string")))
        .collect();
    let c_pairs: Vec<asirl_pair> =
        owned.iter().map(|(first, second)| asirl_pair { first: first.as_ptr(), second: second.as_ptr() }).collect();
    let mut out: *mut asirl_result = ptr::null_mut();
    let mut error: *mut asirl_error = ptr::null_mut();
    // SAFETY: a live model, `pairs.len()` live pairs, valid pointers.
    let status =
        unsafe { asirl_label_pairs(model.0, c_pairs.as_ptr(), pairs.len(), options, &raw mut out, &raw mut error) };
    if status == ASIRL_OK {
        Ok(Returned(out))
    } else {
        // SAFETY: the error the call handed out.
        Err(unsafe { take(error) })
    }
}

/// The vector of entry `index` as its bits.
fn vector_bits(result: &Returned, index: usize) -> Vec<u32> {
    // SAFETY: a live result; the pointer is valid until it is released.
    unsafe {
        let dimension = asirl_result_dimension(result.0);
        let row = asirl_result_vector(result.0, index);
        assert!(!row.is_null());
        std::slice::from_raw_parts(row, dimension).iter().map(|value| value.to_bits()).collect()
    }
}

const TEXTS: [&str; 3] = [
    "The Commission shall adopt implementing acts laying down the rules.",
    "Ein kurzer Satz. Und noch einer, der weitergeht.",
    "",
];

const PAIRS: [(&str, &str); 2] = [
    ("The Commission shall adopt implementing acts.", "This sentence imposes an obligation."),
    ("The weather was mild.", "This sentence describes a cybersecurity incident."),
];

/// What a load is held to report (module header).
struct Expected {
    /// The chip class of the device.
    class: ChipClass,
    /// `asirl_model_backend`'s answer and the route it writes.
    backend_and_route: (i32, i32),
}

/// The number of `ASIRL_BACKEND_*` of `backend`.
fn backend_number(backend: Backend) -> i32 {
    match backend {
        Backend::Own => ASIRL_BACKEND_OWN,
        Backend::Mlx => ASIRL_BACKEND_MLX,
        Backend::LlamaCpp => ASIRL_BACKEND_LLAMACPP,
    }
}

/// The routing entry of the device's chip class for the model in `dir`,
/// found by the SHA-256 of its `config.json` in the embedded table, held to
/// name the model `name` (module header).
fn class_entry(name: &str, dir: &Path) -> (ChipClass, Member) {
    let class = asirl::device::chip_class().unwrap_or_else(|error| panic!("the chip class: {error}"));
    let table = asirl::route::embedded().unwrap_or_else(|error| panic!("the routing table: {error}"));
    let key = asirl::route::config_key(dir).unwrap_or_else(|error| panic!("{error}"));
    let member = table
        .class(class)
        .members
        .get(&key)
        .unwrap_or_else(|| panic!("{name}: config.json (SHA-256 {key}) is no member of chip class {}", class.name()))
        .clone();
    assert_eq!(member.name, name, "{name}: the member its config.json is recognised as");
    (class, member)
}

/// The cache directory the loads over llama.cpp build into (module
/// header), made where missing.
fn cache_dir() -> CString {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("build").join("asirl-cache");
    std::fs::create_dir_all(&dir).unwrap_or_else(|error| panic!("{}: {error}", dir.display()));
    CString::new(dir.to_str().expect("UTF-8")).expect("a C string")
}

/// Calls `model` through the call its kind names and checks the shape of
/// what comes back, and the class, backend and route the load reports.
fn walk_one(name: &str, model: &Loaded, expected: &Expected) {
    // SAFETY: a live model.
    let (kind, dimension, limit) =
        unsafe { (asirl_model_kind(model.0), asirl_model_dimension(model.0), asirl_model_token_limit(model.0)) };
    assert!(dimension > 0 && limit > 0, "{name}: dimension {dimension}, token limit {limit}");
    // The chip class, the backend and the route the load reports, and the
    // weights it runs.
    let mut reason = -1;
    // SAFETY: a live model and a valid pointer to write.
    let backend = unsafe { asirl_model_backend(model.0, &raw mut reason) };
    assert_eq!((backend, reason), expected.backend_and_route, "{name}: the backend and the route");
    // SAFETY: a live model.
    assert_eq!(unsafe { asirl_model_chip_class(model.0) }, expected.class.number(), "{name}: the chip class");
    // SAFETY: a live model; the string belongs to it.
    assert_eq!(unsafe { CStr::from_ptr(asirl_model_weights(model.0)) }.to_str(), Ok("f16"), "{name}");
    match kind {
        ASIRL_KIND_EMBED => {
            let result = embed(model, &TEXTS, &asirl_embed_options::default())
                .unwrap_or_else(|(code, message)| panic!("{name}: asirl_embed failed with {code}: {message}"));
            // SAFETY: a live result.
            unsafe {
                assert_eq!(asirl_result_count(result.0), TEXTS.len());
                assert_eq!(asirl_result_dimension(result.0), dimension);
                assert_eq!(asirl_result_label_count(result.0), 0);
                for index in 0..TEXTS.len() {
                    assert!(!asirl_result_vector(result.0, index).is_null());
                    assert_eq!(asirl_result_shortened(result.0, index), 0);
                    assert!(asirl_result_tokens(result.0, index) >= 1, "{name}: text {index} has no token");
                    assert!(asirl_result_ids(result.0, index).is_null());
                }
            }
            let bits = vector_bits(&result, 0);
            let length: f64 = bits.iter().map(|&bit| f64::from(f32::from_bits(bit)).powi(2)).sum::<f64>().sqrt();
            assert!(length.is_finite() && length > 0.0, "{name}: a vector of length {length}");
            println!("walk {name}: embed, {dimension} dimensions, token limit {limit}");
        }
        ASIRL_KIND_LABEL_TOKENS => {
            let result = label_tokens(model, &TEXTS, &asirl_label_options::default())
                .unwrap_or_else(|(code, message)| panic!("{name}: asirl_label_tokens failed with {code}: {message}"));
            // SAFETY: a live result.
            unsafe {
                assert_eq!(asirl_result_count(result.0), TEXTS.len());
                assert_eq!(asirl_result_dimension(result.0), 0);
                let labels = asirl_result_label_count(result.0);
                assert!(labels >= 1, "{name}: no label names");
                assert!(!asirl_result_label_name(result.0, 0).is_null());
                for index in 0..TEXTS.len() {
                    let tokens = asirl_result_tokens(result.0, index);
                    assert!(tokens >= 2, "{name}: text {index} carries {tokens} ids, special tokens included");
                    let ids = asirl_result_ids(result.0, index);
                    let decided = asirl_result_labels(result.0, index);
                    let scores = asirl_result_scores(result.0, index);
                    assert!(!ids.is_null() && !decided.is_null() && !scores.is_null());
                    for position in 0..tokens {
                        let label = *decided.add(position) as usize;
                        assert!(label < labels, "{name}: label {label} of {labels} names");
                        assert!(!asirl_result_label_name(result.0, label).is_null(), "{name}: label {label} unnamed");
                        assert!((0.0..=1.0).contains(&*scores.add(position)), "{name}: a score outside 0 to 1");
                    }
                    assert_eq!(asirl_result_shortened(result.0, index), 0);
                }
            }
            println!("walk {name}: label_tokens, token limit {limit}");
        }
        ASIRL_KIND_LABEL_PAIRS => {
            let result = label_pairs(model, &PAIRS, &asirl_label_options::default())
                .unwrap_or_else(|(code, message)| panic!("{name}: asirl_label_pairs failed with {code}: {message}"));
            // SAFETY: a live result.
            unsafe {
                assert_eq!(asirl_result_count(result.0), PAIRS.len());
                let labels = asirl_result_label_count(result.0);
                assert!(labels >= 2, "{name}: {labels} label names");
                for index in 0..PAIRS.len() {
                    let label = *asirl_result_labels(result.0, index) as usize;
                    assert!(label < labels, "{name}: label {label} of {labels}");
                    let scores = std::slice::from_raw_parts(asirl_result_scores(result.0, index), labels);
                    let sum: f32 = scores.iter().sum();
                    assert!((sum - 1.0).abs() < 1e-3, "{name}: probabilities sum to {sum}");
                    assert_eq!(asirl_result_shortened(result.0, index), 0);
                    assert!(asirl_result_tokens(result.0, index) >= 4);
                }
            }
            println!("walk {name}: label_pairs, token limit {limit}");
        }
        other => panic!("{name}: asirl_model_kind answered {other}"),
    }
}

#[test]
fn every_encoder_model_of_the_set_loads_over_its_routed_backend_and_each_override_and_answers_its_call() {
    let Some(root) = models_root() else {
        println!("skipped: ASIRL_MODELS does not name the models directory");
        return;
    };
    let cache = cache_dir();
    let mut walked = 0usize;
    for name in encoder_models() {
        let dir = match fetched(&root, &name) {
            Err(reason) => {
                println!("walk {name}: skipped, {reason}");
                continue;
            }
            Ok(dir) => dir,
        };
        let (class, member) = class_entry(&name, &dir);
        let routed = asirl_load_options { cache_dir: cache.as_ptr(), ..asirl_load_options::default() };
        let model = load(&dir, Some(routed)).unwrap_or_else(|(code, message)| {
            panic!("{name}: the routed asirl_model_load failed with {code}: {message}")
        });
        let expected = Expected { class, backend_and_route: (backend_number(member.backend), ASIRL_ROUTE_MEMBER) };
        walk_one(&name, &model, &expected);
        drop(model);
        println!("walk {name}: routed over {} by the {} entry", member.backend.name(), class.name());

        let config = ModelConfig::read(&dir).unwrap_or_else(|error| panic!("{error}"));
        for backend in Backend::ALL {
            let overridden = asirl_load_options { backend: backend_number(backend), ..routed };
            if backend.serves(&config).is_err() {
                let (code, message) = load(&dir, Some(overridden)).err().unwrap_or_else(|| {
                    panic!("{name}: an override of {} without model code is refused", backend.name())
                });
                assert_eq!(code, asirl::Code::Unsupported.number(), "{name}: {message}");
                println!("walk {name}: override {} refused, {message}", backend.name());
                continue;
            }
            let model = load(&dir, Some(overridden)).unwrap_or_else(|(code, message)| {
                panic!("{name}: asirl_model_load over the override {} failed with {code}: {message}", backend.name())
            });
            let expected = Expected { class, backend_and_route: (backend_number(backend), ASIRL_ROUTE_OVERRIDE) };
            walk_one(&name, &model, &expected);
            println!("walk {name}: override {} answered", backend.name());
        }
        walked += 1;
    }
    println!("walked {walked} of {} models", encoder_models().len());
}

/// The first fetched model of the list with `kind`, loaded. The kind is
/// read off the class name in `config.json` before the load, so that no
/// model of another kind is loaded on the way, and `asirl_model_kind` is
/// held to that reading.
fn first_fetched(root: &Path, kind: i32) -> Option<(String, Loaded)> {
    for name in encoder_models() {
        let Ok(dir) = fetched(root, &name) else { continue };
        let config = std::fs::read_to_string(dir.join("config.json")).expect("config.json is read");
        let announced = if config.contains("ForTokenClassification") {
            ASIRL_KIND_LABEL_TOKENS
        } else if config.contains("ForSequenceClassification") {
            ASIRL_KIND_LABEL_PAIRS
        } else {
            ASIRL_KIND_EMBED
        };
        if announced != kind {
            continue;
        }
        let model = load(&dir, None)
            .unwrap_or_else(|(code, message)| panic!("{name}: asirl_model_load failed with {code}: {message}"));
        // SAFETY: a live model.
        assert_eq!(unsafe { asirl_model_kind(model.0) }, kind, "{name}: the kind and the class name differ");
        return Some((name, model));
    }
    None
}

#[test]
fn the_weights_option_is_held_to_what_the_backend_offers_and_an_override_is_reported() {
    let Some(root) = models_root() else {
        println!("skipped: ASIRL_MODELS does not name the models directory");
        return;
    };
    let Some(dir) = encoder_models().iter().find_map(|name| fetched(&root, name).ok()) else {
        println!("skipped: no encoder model of the set is fetched");
        return;
    };
    let other = c"q4_0";
    let (code, message) =
        load(&dir, Some(asirl_load_options { weights: other.as_ptr(), ..asirl_load_options::default() }))
            .err()
            .expect("weights no backend offers are refused");
    assert_eq!(code, Code::Argument.number(), "{message}");
    assert!(message.contains("\"q4_0\"") && message.contains("offers f16"), "{message}");
    let f16 = c"f16";
    let options =
        asirl_load_options { backend: ASIRL_BACKEND_OWN, weights: f16.as_ptr(), ..asirl_load_options::default() };
    let model = load(&dir, Some(options)).unwrap_or_else(|(code, message)| panic!("{code}: {message}"));
    let mut reason = -1;
    // SAFETY: a live model and a valid pointer to write.
    assert_eq!(unsafe { asirl_model_backend(model.0, &raw mut reason) }, ASIRL_BACKEND_OWN);
    assert_eq!(reason, ASIRL_ROUTE_OVERRIDE);
    println!("weights: {message}");
}

#[test]
fn a_memory_limit_the_model_does_not_fit_is_refused_with_the_memory_code() {
    let Some(root) = models_root() else {
        println!("skipped: ASIRL_MODELS does not name the models directory");
        return;
    };
    let Some(dir) = encoder_models().iter().find_map(|name| fetched(&root, name).ok()) else {
        println!("skipped: no encoder model of the set is fetched");
        return;
    };
    let (code, message) = load(&dir, Some(asirl_load_options { memory_limit: 1, ..asirl_load_options::default() }))
        .err()
        .expect("one byte is refused");
    assert_eq!(code, Code::Memory.number(), "{message}");
    assert!(message.contains("limited by the caller to"), "{message}");
    println!("memory: {message}");
}

#[test]
fn a_text_over_the_limit_is_shortened_by_default_and_refused_on_request() {
    let Some(root) = models_root() else {
        println!("skipped: ASIRL_MODELS does not name the models directory");
        return;
    };
    let long = "A sentence over the limit, which goes on and on. ".repeat(4);
    let mut checked = 0usize;

    if let Some((name, model)) = first_fetched(&root, ASIRL_KIND_EMBED) {
        let limited = asirl_embed_options { token_limit: 6, ..asirl_embed_options::default() };
        let result = embed(&model, &[long.as_str(), "short"], &limited).expect("shortened by default");
        // SAFETY: a live result.
        unsafe {
            assert_eq!(asirl_result_shortened(result.0, 0), 1);
            assert_eq!(asirl_result_tokens(result.0, 0), 6);
            assert_eq!(asirl_result_shortened(result.0, 1), 0);
        }
        let refusing = asirl_embed_options { refuse_over_limit: 1, ..limited };
        let (code, message) = embed(&model, &["short", long.as_str()], &refusing).err().expect("refused");
        assert_eq!(code, Code::Argument.number(), "{message}");
        assert!(message.starts_with("texts[1] has ") && message.contains("over the limit of 6"), "{message}");
        // A refusing call that holds every text within the limit computes.
        let result = embed(&model, &["short"], &refusing).expect("within the limit");
        // SAFETY: a live result.
        unsafe { assert_eq!(asirl_result_shortened(result.0, 0), 0) };
        println!("over-limit {name}: embed, {message}");
        checked += 1;
    }

    if let Some((name, model)) = first_fetched(&root, ASIRL_KIND_LABEL_TOKENS) {
        let limited = asirl_label_options { token_limit: 8, ..asirl_label_options::default() };
        let result = label_tokens(&model, &[long.as_str()], &limited).expect("shortened by default");
        // SAFETY: a live result.
        unsafe {
            assert_eq!(asirl_result_shortened(result.0, 0), 1);
            assert_eq!(asirl_result_tokens(result.0, 0), 8);
        }
        let refusing = asirl_label_options { refuse_over_limit: 1, ..limited };
        let (code, message) = label_tokens(&model, &[long.as_str()], &refusing).err().expect("refused");
        assert_eq!(code, Code::Argument.number(), "{message}");
        assert!(message.starts_with("texts[0] has ") && message.contains("over the limit of 8"), "{message}");
        // With a stride the text runs in windows and nothing is refused.
        let windowed = asirl_label_options { stride: 3, ..refusing };
        let result = label_tokens(&model, &[long.as_str()], &windowed).expect("windows shorten nothing");
        // SAFETY: a live result.
        unsafe {
            assert_eq!(asirl_result_shortened(result.0, 0), 0);
            assert!(asirl_result_tokens(result.0, 0) > 8);
        }
        println!("over-limit {name}: label_tokens, {message}");
        checked += 1;
    }

    if let Some((name, model)) = first_fetched(&root, ASIRL_KIND_LABEL_PAIRS) {
        let limited = asirl_label_options { token_limit: 8, ..asirl_label_options::default() };
        let result = label_pairs(&model, &[(long.as_str(), "short")], &limited).expect("shortened by default");
        // SAFETY: a live result.
        unsafe {
            assert_eq!(asirl_result_shortened(result.0, 0), 1);
            assert_eq!(asirl_result_tokens(result.0, 0), 8);
        }
        let refusing = asirl_label_options { refuse_over_limit: 1, ..limited };
        let (code, message) =
            label_pairs(&model, &[("short", "short"), (long.as_str(), "short")], &refusing).err().expect("refused");
        assert_eq!(code, Code::Argument.number(), "{message}");
        assert!(message.starts_with("pairs[1] has ") && message.contains("over the limit of 8"), "{message}");
        println!("over-limit {name}: label_pairs, {message}");
        checked += 1;
    }

    if checked == 0 {
        println!("skipped: no encoder model of the set is fetched");
    }
}

#[test]
fn sixteen_threads_on_one_model_give_the_sequential_bytes() {
    let Some(root) = models_root() else {
        println!("skipped: ASIRL_MODELS does not name the models directory");
        return;
    };
    let Some((name, model)) = first_fetched(&root, ASIRL_KIND_EMBED) else {
        println!("skipped: no embedder of the set is fetched");
        return;
    };
    let texts: Vec<String> = (0..24)
        .map(|index| format!("Text number {index} of the concurrency test, which says {} words.", index % 7 + 3))
        .collect();
    let borrowed: Vec<&str> = texts.iter().map(String::as_str).collect();
    let sequential = embed(&model, &borrowed, &asirl_embed_options::default()).expect("the sequential call");
    let expected: Vec<Vec<u32>> = (0..borrowed.len()).map(|index| vector_bits(&sequential, index)).collect();

    let model = &model;
    let borrowed = &borrowed;
    let expected = &expected;
    thread::scope(|scope| {
        let handles: Vec<_> = (0..16)
            .map(|thread| {
                scope.spawn(move || {
                    // Each thread takes its own slice of the texts, starting
                    // elsewhere, so the calls differ in packing while every
                    // vector has a sequential counterpart.
                    let start = thread % borrowed.len();
                    let rotated: Vec<&str> = borrowed[start..].iter().chain(&borrowed[..start]).copied().collect();
                    // The options are made on the thread: the struct holds a
                    // raw prefix pointer, which no thread boundary carries.
                    let result = embed(model, &rotated, &asirl_embed_options::default())
                        .unwrap_or_else(|(code, message)| panic!("thread {thread}: {code}: {message}"));
                    for (position, _) in rotated.iter().enumerate() {
                        let original = (start + position) % borrowed.len();
                        assert_eq!(
                            vector_bits(&result, position),
                            expected[original],
                            "thread {thread}: text {original} differs from the sequential bytes"
                        );
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().expect("a thread completes");
        }
    });
    println!("concurrency {name}: 16 threads × {} texts, bit-identical to the sequential call", borrowed.len());
}

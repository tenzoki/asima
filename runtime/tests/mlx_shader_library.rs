//! The shader library is asirl's on every load (layer plan step 7; spec C6,
//! C10; decision 6 of the plan's `## Approach`). The `CMake` build of MLX compiled a
//! default location into `libmlx.a`, the last place MLX's lookup tries, and
//! on the build machine a file lies there (the build records under
//! `bench/results/mlxc-build/` name it). These tests show that no load over
//! the MLX path reaches that file: every load sets the location before the
//! first MLX operation, a set location that is missing is refused before
//! MLX is called, and a set location MLX cannot load fails the load rather
//! than falling through to the compiled-in file.
//!
//! Each case reads the newest build record and first looks for the file its
//! `compiled_in_metallib_path` names, so that a fallback would find one. On
//! the build machine, whose mlx-c build directory holds the `CMake` tree
//! (`_deps/`), that file has to be present, and its absence fails the case.
//! A tree holding only the foreign bundle (`make foreign-unpack` on the
//! second measurement machine) carries the shipped `mlx.metallib` and no
//! `_deps/`, so the compiled-in location, an absolute path into the build
//! machine's tree, holds nothing there: the check of the compiled-in path is
//! skipped by name and the cases run against the shipped file, which every
//! tree has to hold. Case (ii) then shows only that MLX does not fall
//! through to the file beside the executable, since a compiled-in file to
//! fall through to is absent. MLX takes the location once per process, so each case runs in
//! a process of its own: [`each_case_runs_in_its_own_process`] starts this
//! test binary once per case with that case's ignored test alone and the
//! variable [`CASE_VARIABLE`] naming it, and a case test run any other way
//! returns at once, saying so.
//!
//! - (i) A load whose `shader_library` names a file that does not exist is
//!   `Code::Missing` naming the path and the option, and MLX has been handed
//!   no location.
//! - (ii) A load whose `shader_library` names an existing file that is no
//!   metallib (an empty file in a temporary directory) fails naming that
//!   path and returns no model: MLX used the set location and did not fall
//!   through to the compiled-in one.
//! - (iii) A load naming a copy of `mlx.metallib` in a temporary directory
//!   runs and returns embeddings, with the memory and cache limits the
//!   budget gives the model (layer plan step 8) and the copy term equal to
//!   the bytes the path copied; the same holds, with the same file, on each
//!   fetched label model of [`HEAD_MODELS`], whose head the path copies on
//!   top of the encoder (layer plan step 9).
//! - (iv) A second load in the same process naming the same file runs, and
//!   one naming a different file is `Code::Argument` naming both.
//!
//! - (v) A routed load (no backend named) of a model whose routing entry
//!   names MLX, with a `shader_library` that does not exist, fails with
//!   `Code::Missing` naming the backend `mlx`, the route and the chip class
//!   in front of the shader library's reason; no other backend is tried, so
//!   the load returns no model although the own path could load it (spec
//!   C9, layer plan step 14).
//!
//! Beside them, the override of the backend (spec C6): a backend without
//! model code for the configuration is refused as `Code::Unsupported`
//! naming the backend and the architecture, before MLX is touched.
//!
//! The model is all-MiniLM-L6-v2, the smallest embedder the MLX path serves,
//! under `ASIRL_MODELS` or the workspace's `models/`; a case that needs it
//! is skipped by name when it is not fetched, as the model walk skips. Needs
//! a Metal GPU and the build of `make mlxc`.

use std::path::{Path, PathBuf};
use std::process::Command;

use asirl::gpu::Device;
use asirl::json::Value;
use asirl::mlx;
use asirl::model::{Backend, LoadOptions, Model, route_of};
use asirl::pipeline::EmbedOptions;
use asirl::route::Reason;
use asirl::weights::budget::{CacheRule, Need, machine_memory};
use asirl::{Code, Error};

/// The variable that names the case a child process runs.
const CASE_VARIABLE: &str = "ASIRL_SHADER_LIBRARY_CASE";
/// The embedder the cases load over MLX.
const MODEL: &str = "all-MiniLM-L6-v2";
/// A model of an architecture the MLX path does not serve: GTE, which the
/// ruling keeps on the own path (the MLX path serves the BERT family with
/// every head kind since layer plan step 9).
const UNSERVED_MODEL: &str = "snowflake-arctic-embed-m-v2.0";
/// The label models the MLX path serves, a pair head and a token head, whose
/// copies case (iii) holds to the estimate; each is skipped by name when it
/// is not fetched.
const HEAD_MODELS: [&str; 2] = ["bge-m3-zeroshot-v2.0-c", "xlm-roberta-base-mapa_coarse-ner"];
/// The cases, by the names of their tests.
const CASES: [&str; 5] = [
    "case_i_a_missing_file_is_refused_before_mlx_is_called",
    "case_ii_a_file_that_is_no_metallib_fails_the_load_naming_it",
    "case_iii_a_copy_of_the_shader_library_runs",
    "case_iv_a_second_load_takes_the_same_file_and_refuses_another",
    "case_v_a_routed_load_whose_backend_fails_names_it_and_tries_no_other",
];
/// A model the routing table sends to MLX on both chip classes (layer plan
/// step 13), for the routed case (v).
const ROUTED_MLX_MODEL: &str = "multilingual-e5-base";

fn workspace() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().expect("the workspace").to_path_buf()
}

/// A path of the mlx-c entry of `runtime/foreign-libraries.json`, joined to
/// the workspace.
fn mlxc_path(key: &str) -> PathBuf {
    let list = Value::read_file(&workspace().join("runtime/foreign-libraries.json")).expect("the list");
    let projects = list.get("projects").and_then(Value::as_array).expect("the list's projects");
    let mlxc = projects
        .iter()
        .find(|project| project.get("name").and_then(Value::as_str) == Some("mlx-c"))
        .expect("the list's mlx-c entry");
    workspace().join(mlxc.get(key).and_then(Value::as_str).unwrap_or_else(|| panic!("mlx-c's {key} in the list")))
}

/// The shader library `make mlxc` placed in the build directory.
fn built_shader_library() -> PathBuf {
    mlxc_path("build_dir").join(mlx::SHADER_LIBRARY_FILE)
}

/// The location the newest build record says MLX compiled into `libmlx.a`
/// when it holds a file, `None` on a tree holding only the foreign bundle
/// (module header); a build tree whose compiled-in file is absent fails.
/// Either way the shipped shader library has to be present.
fn compiled_in_file_is_present() -> Option<PathBuf> {
    let shipped = built_shader_library();
    assert!(
        shipped.is_file(),
        "the shipped shader library {} is absent; run make mlxc or make foreign-unpack",
        shipped.display()
    );
    let records = mlxc_path("build_records");
    let mut names: Vec<PathBuf> = std::fs::read_dir(&records)
        .unwrap_or_else(|error| panic!("{}: {error}", records.display()))
        .map(|entry| entry.expect("a directory entry").path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "json"))
        .collect();
    names.sort();
    let newest = names.last().unwrap_or_else(|| panic!("no build record under {}", records.display()));
    let record = Value::read_file(newest).expect("the newest build record");
    let paths = record
        .get("compiled_in_metallib_path")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{} names no compiled_in_metallib_path", newest.display()));
    let path = paths
        .first()
        .and_then(|entry| entry.get("path"))
        .and_then(Value::as_str)
        .map_or_else(|| panic!("{} names no compiled-in path", newest.display()), PathBuf::from);
    if path.is_file() {
        return Some(path);
    }
    let build_tree = mlxc_path("build_dir").join("_deps");
    assert!(
        !build_tree.exists(),
        "the compiled-in shader library {} that {} names is absent although the build tree {} is present, so a fallback would find nothing and the cases prove nothing",
        path.display(),
        newest.display(),
        build_tree.display()
    );
    println!(
        "mlx_shader_library: the compiled-in path check is skipped: {} that {} names is absent and {} holds no build tree, a tree of the foreign bundle; the cases run against the shipped {}",
        path.display(),
        newest.display(),
        build_tree.display(),
        shipped.display()
    );
    None
}

/// The directory of `name` under `ASIRL_MODELS` or the workspace's
/// `models/`, `None` when it is not fetched.
fn model_dir(name: &str) -> Option<PathBuf> {
    let root = std::env::var_os("ASIRL_MODELS").map_or_else(|| workspace().join("models"), PathBuf::from);
    let root = if root.is_absolute() { root } else { workspace().join(root) };
    let dir = root.join(name);
    if dir.join("config.json").is_file() {
        Some(dir)
    } else {
        println!("mlx_shader_library: {} is not fetched (no config.json); the case is skipped", dir.display());
        None
    }
}

/// A fresh scratch directory of this process.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("asirl-shader-library-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch directory is made");
    dir
}

fn load(dir: &Path, backend: Backend, shader_library: Option<&Path>) -> Result<Model, Error> {
    let options = LoadOptions {
        backend: Some(backend),
        shader_library: shader_library.map(Path::to_path_buf),
        ..LoadOptions::default()
    };
    Model::load(dir, Device::open()?, &options)
}

/// Whether this process is the child that runs `case`; otherwise the case
/// says why it returns.
fn is_child(case: &str) -> bool {
    let child = std::env::var(CASE_VARIABLE).is_ok_and(|named| named == case);
    if !child {
        println!("{case}: runs only in its own process, started by each_case_runs_in_its_own_process");
    }
    child
}

fn embeds(model: &Model) {
    let result = model.embed(&["A sentence.", "Ein Satz."], &EmbedOptions::default()).expect("the embedding call");
    assert_eq!(result.embeddings.len(), 2);
    for embedding in &result.embeddings {
        assert_eq!(embedding.vector.len(), 384, "the model's width");
        assert!(embedding.vector.iter().all(|value| value.is_finite()), "finite values");
    }
}

#[test]
fn each_case_runs_in_its_own_process() {
    if let Some(compiled_in) = compiled_in_file_is_present() {
        println!("mlx_shader_library: the compiled-in shader library {} is present", compiled_in.display());
    }
    let executable = std::env::current_exe().expect("this test binary");
    for case in CASES {
        let output = Command::new(&executable)
            .args(["--exact", case, "--ignored", "--nocapture", "--test-threads=1"])
            .env(CASE_VARIABLE, case)
            .output()
            .unwrap_or_else(|error| panic!("{case}: the child process could not be started: {error}"));
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        println!("--- {case}\n{stdout}{stderr}");
        assert!(output.status.success(), "{case} failed in its own process ({})", output.status);
        assert!(stdout.contains("1 passed"), "{case} did not run in its own process");
    }
}

#[test]
#[ignore = "a case of each_case_runs_in_its_own_process, run in a process of its own"]
fn case_i_a_missing_file_is_refused_before_mlx_is_called() {
    if !is_child(CASES[0]) {
        return;
    }
    compiled_in_file_is_present();
    let Some(dir) = model_dir(MODEL) else { return };
    let missing = scratch("missing").join(mlx::SHADER_LIBRARY_FILE);
    let error = load(&dir, Backend::Mlx, Some(&missing)).expect_err("a missing shader library is refused");
    println!("case (i): {error}");
    assert_eq!(error.code(), Code::Missing, "{error}");
    let message = error.to_string();
    assert!(message.contains(&missing.display().to_string()), "the path tried: {message}");
    assert!(message.contains(mlx::SHADER_LIBRARY_OPTION), "the option that sets it: {message}");
    assert!(message.contains("mlx"), "the backend: {message}");
    assert_eq!(mlx::shader_library_in_force().expect("the location in force"), None, "MLX was handed no location");
    std::fs::remove_dir_all(missing.parent().expect("the scratch directory"))
        .expect("the scratch directory is removed");
}

#[test]
#[ignore = "a case of each_case_runs_in_its_own_process, run in a process of its own"]
fn case_ii_a_file_that_is_no_metallib_fails_the_load_naming_it() {
    if !is_child(CASES[1]) {
        return;
    }
    compiled_in_file_is_present();
    let Some(dir) = model_dir(MODEL) else { return };
    let empty = scratch("empty").join(mlx::SHADER_LIBRARY_FILE);
    std::fs::write(&empty, b"").expect("the empty file is written");
    let error = load(&dir, Backend::Mlx, Some(&empty)).expect_err("a file that is no metallib fails the load");
    println!("case (ii): {} {error}", error.code().number());
    assert!(error.to_string().contains(&empty.display().to_string()), "the set path: {error}");
    assert_eq!(mlx::shader_library_in_force().expect("the location in force"), Some(empty.clone()));
    std::fs::remove_dir_all(empty.parent().expect("the scratch directory")).expect("the scratch directory is removed");
}

#[test]
#[ignore = "a case of each_case_runs_in_its_own_process, run in a process of its own"]
fn case_iii_a_copy_of_the_shader_library_runs() {
    if !is_child(CASES[2]) {
        return;
    }
    compiled_in_file_is_present();
    let Some(dir) = model_dir(MODEL) else { return };
    let copy = scratch("copy").join(mlx::SHADER_LIBRARY_FILE);
    std::fs::copy(built_shader_library(), &copy).expect("the shader library is copied");
    let model = load(&dir, Backend::Mlx, Some(&copy)).expect("the MLX path with the copied shader library");
    embeds(&model);
    println!("case (iii): {MODEL} over MLX with {} returned embeddings", copy.display());
    holds_the_budget(MODEL, &model);
    assert_eq!(mlx::shader_library_in_force().expect("the location in force"), Some(copy.clone()));
    drop(model);
    // The copy term counts the label head the path copies on top of the
    // encoder (layer plan step 9): each head model, loaded in turn with the
    // same file, copies what its estimate counts.
    for name in HEAD_MODELS {
        let Some(dir) = model_dir(name) else { continue };
        let model = load(&dir, Backend::Mlx, Some(&copy)).unwrap_or_else(|error| panic!("{name} over MLX: {error}"));
        holds_the_budget(name, &model);
        drop(model);
    }
    std::fs::remove_dir_all(copy.parent().expect("the scratch directory")).expect("the scratch directory is removed");
}

/// The limits the load of `model` set are the budget's for it (layer plan
/// step 8): the machine's memory and the cache rule's multiple of the
/// model's activation term, and the path copied what the copy term counts.
fn holds_the_budget(name: &str, model: &Model) {
    let (need, limits) = Need::estimate_mlx(
        model.config(),
        model.path().shape().positions as usize,
        CacheRule::RULE,
        machine_memory().expect("hw.memsize"),
    )
    .expect("the MLX estimate");
    assert_eq!(model.backend_limits(), Some(limits), "{name}");
    let CacheRule::Multiple(multiple) = CacheRule::RULE else { panic!("the rule is a multiple") };
    assert_eq!(limits.cache, multiple * need.activations, "{name}");
    let copied = model.path().own_weight_bytes() as u64;
    println!("case (iii): {name} copied {copied} bytes, the copy term counts {}", need.copies);
    assert_eq!(copied, need.copies, "{name}: the copy term is every parameter the path copies");
}

#[test]
#[ignore = "a case of each_case_runs_in_its_own_process, run in a process of its own"]
fn case_iv_a_second_load_takes_the_same_file_and_refuses_another() {
    if !is_child(CASES[3]) {
        return;
    }
    compiled_in_file_is_present();
    let Some(dir) = model_dir(MODEL) else { return };
    let scratch = scratch("second");
    let copy = scratch.join(mlx::SHADER_LIBRARY_FILE);
    std::fs::copy(built_shader_library(), &copy).expect("the shader library is copied");
    let first = load(&dir, Backend::Mlx, Some(&copy)).expect("the first load");
    embeds(&first);
    let second = load(&dir, Backend::Mlx, Some(&copy)).expect("a second load naming the same file");
    embeds(&second);
    let other = scratch.join("other.metallib");
    std::os::unix::fs::symlink(&copy, &other).expect("a second name for the file");
    let error = load(&dir, Backend::Mlx, Some(&other)).expect_err("a different location is refused");
    println!("case (iv): {error}");
    assert_eq!(error.code(), Code::Argument, "{error}");
    let message = error.to_string();
    assert!(message.contains(&copy.display().to_string()), "the location in force: {message}");
    assert!(message.contains(&other.display().to_string()), "the location named: {message}");
    drop((first, second));
    std::fs::remove_dir_all(&scratch).expect("the scratch directory is removed");
}

#[test]
#[ignore = "a case of each_case_runs_in_its_own_process, run in a process of its own"]
fn case_v_a_routed_load_whose_backend_fails_names_it_and_tries_no_other() {
    if !is_child(CASES[4]) {
        return;
    }
    compiled_in_file_is_present();
    let Some(dir) = model_dir(ROUTED_MLX_MODEL) else { return };
    let missing = scratch("routed").join(mlx::SHADER_LIBRARY_FILE);
    let options = LoadOptions { shader_library: Some(missing.clone()), ..LoadOptions::default() };
    let route = route_of(&dir, &options).expect("the route");
    assert_eq!((route.backend, route.reason), (Backend::Mlx, Reason::Member), "{ROUTED_MLX_MODEL} routes to MLX");
    let class = asirl::device::chip_class().expect("the chip class");
    let error = Model::load(&dir, Device::open().expect("a Metal device"), &options)
        .expect_err("the routed backend fails and nothing else is tried");
    println!("case (v): {error}");
    assert_eq!(error.code(), Code::Missing, "the shader library's own code: {error}");
    let message = error.to_string();
    let front = format!(
        "the load over the backend mlx (the routing entry of {ROUTED_MLX_MODEL} for chip class {}, route member) failed, and no other backend is tried: ",
        class.name()
    );
    assert!(message.contains(&front), "the backend, the route and the class: {message}");
    assert!(message.contains(&missing.display().to_string()), "the path tried: {message}");
    assert!(message.contains(mlx::SHADER_LIBRARY_OPTION), "the option that sets it: {message}");
    assert_eq!(mlx::shader_library_in_force().expect("the location in force"), None, "MLX was handed no location");
    std::fs::remove_dir_all(missing.parent().expect("the scratch directory"))
        .expect("the scratch directory is removed");
}

#[test]
fn an_override_without_model_code_is_refused_naming_the_backend_and_the_architecture() {
    if let Some(dir) = model_dir(MODEL) {
        let error = load(&dir, Backend::LlamaCpp, None).expect_err("llama.cpp has no model code yet");
        assert_eq!(error.code(), Code::Unsupported, "{error}");
        assert!(error.to_string().contains("llamacpp") && error.to_string().contains("bert"), "{error}");
    }
    if let Some(dir) = model_dir(UNSERVED_MODEL) {
        let error = load(&dir, Backend::Mlx, None).expect_err("the MLX path serves no GTE model");
        assert_eq!(error.code(), Code::Unsupported, "{error}");
        assert!(error.to_string().contains("mlx") && error.to_string().contains("gte"), "{error}");
    }
}

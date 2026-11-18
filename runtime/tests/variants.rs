//! The kernel variants of the own path (`runtime/src/gpu/variants.rs`;
//! step 32 of the plan
//! `261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1`).
//!
//! - Selection over injected classes and entries: on the M3 class with the
//!   entry `{linear}` the linear kernel takes its Apple9 set and the rest
//!   the M2 defaults; with no entry, the case of a model outside the
//!   routing table, every kernel takes the M2 defaults; on the M2 class
//!   every kernel takes the M2 defaults.
//! - Two models with different sets in one process: the process answers
//!   for GPU family Apple9 (injected, as `tests/device.rs` does it, in a
//!   process of its own: [`each_case_runs_in_its_own_process`]), loads
//!   all-MiniLM-L6-v2 once with `apple9:linear` and once with `m2`, and
//!   finds each model reporting its own set, the host's library cache
//!   holding a linear library of each variant, and the two embeddings of a
//!   text equal, because the Apple9 sets are the M2 defaults until a sweep
//!   on an M3 measures them.
//! - The override naming an Apple9 kernel on this device, an M2 of family
//!   Apple8, is refused with `Code::Unsupported` naming the kernel and the
//!   family, before any file is read; `apple9:mlp` is refused because
//!   `gated_mlp` has no variant; the option on a load over MLX is an
//!   argument error.
//! - The report string of a routed load on this device, and "" for NULL in
//!   the C interface.
//!
//! The model is read from `ASIRL_MODELS`, or the workspace's `models/`;
//! a case whose model is not fetched says so and passes.

use std::ffi::CStr;
use std::path::PathBuf;
use std::process::Command;
use std::ptr;

use asirl::Code;
use asirl::capi::asirl_model_kernel_variants;
use asirl::device::{ChipClass, chip_class, inject_gpu_family_for_tests};
use asirl::gpu::variants::{Kernel, VariantSet, select};
use asirl::gpu::{Device, cached_library_keys};
use asirl::model::{Backend, LoadOptions, Model};
use asirl::pipeline::EmbedOptions;

/// The variable that names the case a child process runs.
const CASE_VARIABLE: &str = "ASIRL_VARIANTS_CASE";
/// The cases that need a process of their own, by the names of their tests.
const CASES: [&str; 1] = ["case_two_models_with_different_sets_in_one_apple9_process"];
/// The line a child prints after its last check.
const RAN_TO_THE_END: &str = "the case ran to its end";
/// The model the loads take: an own-path embedder on both chip classes.
const MODEL: &str = "all-MiniLM-L6-v2";
/// The report of an own-path embedder whose linear kernel takes Apple9.
const APPLE9_LINEAR: &str = "attention=m2,embed=m2,linear=apple9,norm=m2,pool=m2";
/// The report of an own-path embedder on the M2 defaults.
const M2_EVERYWHERE: &str = "attention=m2,embed=m2,linear=m2,norm=m2,pool=m2";

/// The model directory, or why it is not there.
fn model_dir(name: &str) -> Result<PathBuf, String> {
    let root = std::env::var_os("ASIRL_MODELS")
        .map_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../models"), PathBuf::from);
    let dir = root.join(name);
    if dir.join("config.json").is_file() { Ok(dir) } else { Err(format!("{} is not fetched", dir.display())) }
}

fn load(name: &str, options: &LoadOptions) -> Result<Model, asirl::Error> {
    let dir = model_dir(name).map_err(asirl::Error::missing)?;
    Model::load(&dir, Device::open().expect("a Metal device"), options)
}

fn requesting(text: &str) -> LoadOptions {
    LoadOptions { kernel_variants: Some(text.to_string()), ..LoadOptions::default() }
}

#[test]
fn selection_over_injected_classes_and_entries() {
    let linear = ["linear".to_string()];
    let on_m3 = select(ChipClass::M3, 9, &linear, None).expect("the entry {linear} on the M3 class");
    assert_eq!(on_m3, VariantSet::apple9(&[Kernel::Linear]));
    for kernel in Kernel::ALL {
        let want = if kernel == Kernel::Linear { "apple9" } else { "m2" };
        assert_eq!(on_m3.variant(kernel).name(), want, "{kernel} on the M3 class");
    }
    assert_eq!(select(ChipClass::M3, 9, &[], None).expect("outside the set"), VariantSet::M2);
    assert_eq!(select(ChipClass::M3, 10, &[], None).expect("a later family"), VariantSet::M2);
    assert_eq!(select(ChipClass::M2, 8, &[], None).expect("the M2 class"), VariantSet::M2);
    assert_eq!(select(ChipClass::M3, 9, &linear, Some("m2")).expect("the override"), VariantSet::M2);
    let both = select(ChipClass::M3, 9, &[], Some("apple9:norm,linear")).expect("two kernels");
    assert_eq!(both.apple9_kernels(), [Kernel::Linear, Kernel::Norm]);
}

#[test]
fn the_override_naming_an_apple9_kernel_is_refused_on_this_device() {
    let class = chip_class().expect("the device is at or above the floor");
    if class != ChipClass::M2 {
        println!("skipped: this device is of the {} class; the refusal is the M2 class's", class.name());
        return;
    }
    // The refusal comes before any file is read: a directory without a
    // model would fail with Code::Io otherwise. It needs the route, which
    // reads config.json, so a fetched model is taken.
    let dir = match model_dir(MODEL) {
        Ok(dir) => dir,
        Err(reason) => {
            println!("skipped: {reason}");
            return;
        }
    };
    let error = Model::load(&dir, Device::open().expect("a Metal device"), &requesting("apple9:linear"))
        .expect_err("an Apple9 kernel on an Apple8 device");
    assert_eq!(error.code(), Code::Unsupported, "{error}");
    let text = error.to_string();
    assert!(text.contains("linear") && text.contains("Apple8"), "the refusal names the kernel and the family: {text}");
    println!("refused: {text}");

    let error = Model::load(&dir, Device::open().expect("a Metal device"), &requesting("apple9:mlp"))
        .expect_err("a kernel without an Apple9 set");
    assert_eq!(error.code(), Code::Unsupported, "{error}");
    assert!(error.to_string().contains("mlp"), "{error}");

    let error = Model::load(&dir, Device::open().expect("a Metal device"), &requesting("apple9:conv"))
        .expect_err("an unknown kernel");
    assert_eq!(error.code(), Code::Argument, "{error}");

    let over_mlx = LoadOptions { backend: Some(Backend::Mlx), ..requesting("m2") };
    let error = Model::load(&dir, Device::open().expect("a Metal device"), &over_mlx).expect_err("not the own path");
    assert_eq!(error.code(), Code::Argument, "{error}");
    assert!(error.to_string().contains("kernel_variants"), "{error}");
}

#[test]
fn the_report_string_of_a_routed_load_and_of_null() {
    // SAFETY: NULL is a documented argument.
    let null = unsafe { CStr::from_ptr(asirl_model_kernel_variants(ptr::null())) };
    assert_eq!(null.to_bytes(), b"");
    if chip_class().expect("the device is at or above the floor") != ChipClass::M2 {
        println!("skipped: the routed report below is the M2 class's");
        return;
    }
    match load(MODEL, &LoadOptions::default()) {
        Ok(model) => {
            assert_eq!(model.backend(), Backend::Own);
            assert_eq!(model.kernel_variants(), M2_EVERYWHERE);
            println!("{MODEL}: {}", model.kernel_variants());
        }
        Err(error) if error.code() == Code::Missing => println!("skipped: {error}"),
        Err(error) => panic!("{MODEL}: {error}"),
    }
    match load("snowflake-arctic-embed-m-v2.0", &requesting("m2")) {
        Ok(model) => {
            assert_eq!(model.kernel_variants(), "attention=m2,embed=m2,gate=m2,linear=m2,norm=m2,pool=m2");
            println!("snowflake-arctic-embed-m-v2.0: {}", model.kernel_variants());
        }
        Err(error) if error.code() == Code::Missing => println!("skipped: {error}"),
        Err(error) => panic!("snowflake-arctic-embed-m-v2.0: {error}"),
    }
}

#[test]
fn each_case_runs_in_its_own_process() {
    let executable = std::env::current_exe().expect("this test binary");
    for case in CASES {
        let output = Command::new(&executable)
            .args(["--exact", case, "--ignored", "--nocapture", "--test-threads=1"])
            .env(CASE_VARIABLE, case)
            .output()
            .expect("the test binary runs");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        println!("--- {case}\n{stdout}{stderr}");
        assert!(output.status.success(), "{case} failed in its own process ({})", output.status);
        assert!(stdout.contains("1 passed"), "{case} did not run in its own process");
        assert!(stdout.contains(RAN_TO_THE_END), "{case} did not run to its end");
    }
}

/// Whether this process is the child that runs `case`.
fn running(case: &str) -> bool {
    std::env::var(CASE_VARIABLE).is_ok_and(|value| value == case)
}

#[test]
#[ignore = "runs in a process of its own, started by each_case_runs_in_its_own_process"]
fn case_two_models_with_different_sets_in_one_apple9_process() {
    if !running(CASES[0]) {
        return;
    }
    inject_gpu_family_for_tests(9).expect("the first decision of this process");
    assert_eq!(chip_class().expect("an injected class"), ChipClass::M3);
    if let Err(reason) = model_dir(MODEL) {
        println!("skipped: {reason}");
        println!("{RAN_TO_THE_END}");
        return;
    }
    let apple9 = load(MODEL, &requesting("apple9:linear")).expect("the Apple9 linear load");
    let m2 = load(MODEL, &requesting("m2")).expect("the M2 load");
    assert_eq!(apple9.kernel_variants(), APPLE9_LINEAR);
    assert_eq!(m2.kernel_variants(), M2_EVERYWHERE);
    // The routing entry of the M3 class lists no Apple9 kernel for the
    // model, so the routed load takes the M2 defaults everywhere.
    let routed = load(MODEL, &LoadOptions::default()).expect("the routed load");
    assert_eq!(routed.kernel_variants(), M2_EVERYWHERE);

    let keys = cached_library_keys();
    println!("cache:\n{}", keys.join("\n"));
    let holds =
        |prefix: &str| keys.iter().any(|key| key.split_once('|').is_some_and(|(_, rest)| rest.starts_with(prefix)));
    assert!(holds("linear/apple9/"), "the cache holds the Apple9 linear library");
    assert!(holds("linear/m2/"), "the cache holds the M2 linear library");
    for kernel in ["attention", "embed", "norm", "pool", "gate"] {
        assert!(holds(&format!("{kernel}/m2/")), "the cache holds the M2 {kernel} library");
        assert!(!holds(&format!("{kernel}/apple9/")), "no model took the Apple9 {kernel} library");
    }
    // The second M2 load took the libraries of the first: one key each.
    assert_eq!(keys.iter().filter(|key| key.contains("|linear/m2/")).count(), 1);

    // Each keeps its own set, and the two compute the same embedding: the
    // Apple9 sets are the M2 defaults until measured.
    let texts = ["Kernel variants keep the forward's result."];
    let first = apple9.embed(&texts, &EmbedOptions::default()).expect("the Apple9 embedding");
    let second = m2.embed(&texts, &EmbedOptions::default()).expect("the M2 embedding");
    assert_eq!(first, second);
    assert_eq!(apple9.kernel_variants(), APPLE9_LINEAR);
    println!("{RAN_TO_THE_END}");
}

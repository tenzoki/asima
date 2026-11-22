//! The kernel variants of the own path (`runtime/src/gpu/variants.rs`;
//! steps 32 and 34 of the plan
//! `261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1`).
//!
//! - The Apple9 sets stand in the sweep record they rest on: every kernel
//!   with an Apple9 set is a finding of
//!   `bench/results/kernel-variants/apple-m3-max-128gb/20261122T123702Z.json`
//!   with the macros, the ratio and the faster rounds the table cites, and
//!   every kernel without one is no finding there (step 34).
//! - Selection over injected classes and entries: on the M3 class with the
//!   entry `{pool}` the pool kernel takes its Apple9 set and the rest the
//!   M2 defaults; with no entry, the case of a model outside the routing
//!   table, every kernel takes the M2 defaults; on the M2 class every
//!   kernel takes the M2 defaults; an entry naming a kernel without an
//!   Apple9 set is refused.
//! - Two models with different sets in one process: the process answers
//!   for GPU family Apple9 (injected, as `tests/device.rs` does it, in a
//!   process of its own: [`each_case_runs_in_its_own_process`]), loads
//!   all-MiniLM-L6-v2 once with `apple9:pool` and once with `m2`, and finds
//!   each model reporting its own set, the host's library cache holding a
//!   pool library of each variant, and the two embeddings of a text within
//!   the C7 bar of each other (cosine at least 0.999).
//! - The model walk with the Apple9 sets of the sweep (step 35 reads it on
//!   the M3 Max): in a process answering for Apple9 (the device's own
//!   family on an M3, injected on an M2), every fetched own-capable encoder
//!   is loaded over the own path once with `m2` and once with every Apple9
//!   set its forward dispatches; the report names apple9 for exactly those
//!   kernels, and the outputs of a few texts stay within the C7 bars of the
//!   M2 load's (cosine at least 0.999; identical token labels for at least
//!   0.999 of the tokens; identical pair labels for at least 0.995 of the
//!   pairs). It is a check of the variants against each other; the
//!   closeness proof of a shipped set is its closeness record over the full
//!   check set, which `make variant-selection` writes.
//! - The override naming an Apple9 kernel on this device, an M2 of family
//!   Apple8, is refused with `Code::Unsupported` naming the kernel and the
//!   family, before any file is read; `apple9:linear` is refused because
//!   linear has no Apple9 set, `apple9:mlp` because `gated_mlp` has no
//!   variant; the option on a load over MLX is an argument error.
//! - The report string of a routed load on this device, and "" for NULL in
//!   the C interface.
//! - The stage shares of one timed pass, a measurement and no check
//!   (ignored; `bench/harness/variant_selection.py` runs it on the M3 Max):
//!   `ASIRL_STAGE_MODEL=<model directory>` loads the model over the own
//!   path with the M2 defaults everywhere, runs its frozen request set once
//!   untimed and once with the stage timers (`runtime/src/pipeline/timers.rs`,
//!   one command buffer per dispatch), and prints one line `stage-shares
//!   <json>`: the GPU seconds per stage, each kernel's share of the GPU
//!   total, the kernels the forward dispatches and those with an Apple9 set.
//!
//! The model is read from `ASIRL_MODELS`, or the workspace's `models/`;
//! a case whose model is not fetched says so and passes.

use std::ffi::CStr;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr;

use asirl::Code;
use asirl::capi::asirl_model_kernel_variants;
use asirl::device::{ChipClass, chip_class, gpu_family, inject_gpu_family_for_tests};
use asirl::gpu::variants::{APPLE9_SWEEP_RECORD, APPLE9_SWEEP_TIMED_ROUNDS, Kernel, VariantSet, select};
use asirl::gpu::{Device, cached_library_keys};
use asirl::json::Value;
use asirl::model::{Backend, LoadOptions, Model, kind_name};
use asirl::pipeline::timers::{GpuStage, Timers};
use asirl::pipeline::{EmbedOptions, LabelOptions};

/// The variable that names the case a child process runs.
const CASE_VARIABLE: &str = "ASIRL_VARIANTS_CASE";
/// The cases that need a process of their own, by the names of their tests.
const CASES: [&str; 2] =
    ["case_two_models_with_different_sets_in_one_apple9_process", "case_the_model_walk_with_the_apple9_sets"];
/// The line a child prints after its last check.
const RAN_TO_THE_END: &str = "the case ran to its end";
/// The model the loads take: an own-path embedder on both chip classes.
const MODEL: &str = "all-MiniLM-L6-v2";
/// The report of an own-path embedder whose pool kernel takes Apple9.
const APPLE9_POOL: &str = "attention=m2,embed=m2,linear=m2,norm=m2,pool=apple9";
/// The report of an own-path embedder on the M2 defaults.
const M2_EVERYWHERE: &str = "attention=m2,embed=m2,linear=m2,norm=m2,pool=m2";
/// The encoders the own path has model code for (companion plan step 34,
/// `### Which models`): every encoder of the set but Qwen3-Embedding-0.6B.
const OWN_CAPABLE: [&str; 8] = [
    "all-MiniLM-L6-v2",
    "bge-small-en-v1.5",
    "snowflake-arctic-embed-m-v2.0",
    "multilingual-e5-base",
    "bge-m3",
    "sat-3l-sm",
    "xlm-roberta-base-mapa_coarse-ner",
    "bge-m3-zeroshot-v2.0-c",
];
/// Spec C7: every cosine at least this.
const COSINE_MINIMUM: f64 = 0.999;
/// Spec C7: identical token labels for at least this share of the tokens.
const TOKEN_LABEL_SHARE_MINIMUM: f64 = 0.999;
/// Spec C7: identical pair labels for at least this share of the pairs.
const PAIR_LABEL_SHARE_MINIMUM: f64 = 0.995;
/// The variable that names the model of the stage-share pass.
const STAGE_MODEL_VARIABLE: &str = "ASIRL_STAGE_MODEL";
/// The prefix of the line the stage-share pass prints.
const STAGE_SHARES_LINE: &str = "stage-shares ";

/// The texts the walk compares, in two languages, one over a hundred tokens.
const TEXTS: [&str; 3] = [
    "Kernel variants keep the forward's result.",
    "Der Auftraggeber legt in der Bekanntmachung die Eignungskriterien fest und nennt die geforderten Nachweise.",
    "The contracting authority shall specify in the procurement documents the conditions for participation, the time limits for the receipt of tenders, the award criteria and their relative weighting, the minimum requirements that variants must meet, and the means of electronic communication that economic operators shall use throughout the procedure, including the submission of requests to participate.",
];

/// The workspace root, one above the crate.
fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("the crate lies in the workspace").to_path_buf()
}

/// The model directory, or why it is not there.
fn model_dir(name: &str) -> Result<PathBuf, String> {
    let root = std::env::var_os("ASIRL_MODELS").map_or_else(|| workspace_root().join("models"), PathBuf::from);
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

/// A load over the own path with the kernel variants `text`.
fn own_requesting(text: &str) -> LoadOptions {
    LoadOptions { backend: Some(Backend::Own), ..requesting(text) }
}

/// The cosine similarity in f64.
fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "two vectors of one model");
    let dot: f64 = a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
    let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>().sqrt();
    dot / (norm(a) * norm(b))
}

#[test]
fn the_apple9_sets_stand_in_the_sweep_record_they_rest_on() {
    let path = workspace_root().join(APPLE9_SWEEP_RECORD);
    let bytes = std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let record = Value::parse(&bytes).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let rounds = record.get("method").and_then(|method| method.get("timed_passes")).and_then(Value::as_u64);
    assert_eq!(rounds, Some(u64::from(APPLE9_SWEEP_TIMED_ROUNDS)), "the record's timed rounds");
    let load = record.get("machine").and_then(|machine| machine.get("load_average_1m")).and_then(Value::as_f64);
    assert!(load.is_some_and(|load| load < 3.0), "the record was run on an idle machine: {load:?}");
    let blocks = record.get("kernels").and_then(Value::as_array).expect("the record's kernels");
    for kernel in Kernel::ALL {
        let block = blocks
            .iter()
            .find(|block| block.get("kernel").and_then(Value::as_str) == Some(kernel.name()))
            .unwrap_or_else(|| panic!("the record has no block of {kernel}"));
        let field = |key: &str| block.get(key).unwrap_or_else(|| panic!("{kernel}: no {key}"));
        assert_eq!(field("m2_defaults").as_str(), Some(kernel.m2_defaults().text().as_str()), "{kernel}");
        let is_finding = field("best_is_finding").as_bool().expect("a boolean");
        if let Some(set) = kernel.apple9() {
            assert!(is_finding, "{kernel}: the record admits no finding");
            assert_eq!(field("best").as_str(), Some(set.finding.label), "{kernel}");
            assert_eq!(field("best_macros").as_str(), Some(set.macros.text().as_str()), "{kernel}");
            let ratio = field("best_over_defaults").as_f64().expect("a number");
            assert!(
                (ratio - set.finding.over_defaults).abs() < 5e-5,
                "{kernel}: {ratio} against {}",
                set.finding.over_defaults
            );
            let faster = field("best_faster_than_defaults_in_timed_rounds").as_u64();
            assert_eq!(faster, Some(u64::from(set.finding.faster_rounds)), "{kernel}");
            assert_eq!(field("best_within_tolerance").as_bool(), Some(true), "{kernel}");
            println!(
                "{kernel}: {} ratio {ratio:.4}, faster in {} of {APPLE9_SWEEP_TIMED_ROUNDS}",
                set.macros, set.finding.faster_rounds
            );
        } else {
            assert!(!is_finding, "{kernel}: the record admits a finding the table does not carry");
            println!("{kernel}: no Apple9 set ({})", kernel.without_apple9().unwrap_or_default());
        }
    }
}

#[test]
fn selection_over_injected_classes_and_entries() {
    let pool = ["pool".to_string()];
    let on_m3 = select(ChipClass::M3, 9, &pool, None).expect("the entry {pool} on the M3 class");
    assert_eq!(on_m3, VariantSet::apple9(&[Kernel::Pool]));
    for kernel in Kernel::ALL {
        let want = if kernel == Kernel::Pool { "apple9" } else { "m2" };
        assert_eq!(on_m3.variant(kernel).name(), want, "{kernel} on the M3 class");
    }
    assert_eq!(select(ChipClass::M3, 9, &[], None).expect("outside the set"), VariantSet::M2);
    assert_eq!(select(ChipClass::M3, 10, &[], None).expect("a later family"), VariantSet::M2);
    assert_eq!(select(ChipClass::M2, 8, &[], None).expect("the M2 class"), VariantSet::M2);
    assert_eq!(select(ChipClass::M3, 9, &pool, Some("m2")).expect("the override"), VariantSet::M2);
    let both = select(ChipClass::M3, 9, &[], Some("apple9:pool,norm")).expect("two kernels");
    assert_eq!(both.apple9_kernels(), [Kernel::Norm, Kernel::Pool]);
    let all = Kernel::with_apple9();
    let names: Vec<&str> = all.iter().map(|kernel| kernel.name()).collect();
    let every = select(ChipClass::M3, 9, &[], Some(&format!("apple9:{}", names.join(",")))).expect("every Apple9 set");
    assert_eq!(every.apple9_kernels(), all);
    for without in ["linear", "gate"] {
        let error =
            select(ChipClass::M3, 9, &[without.to_string()], None).expect_err("an entry naming a kernel without a set");
        assert_eq!(error.code(), Code::Unsupported, "{error}");
        assert!(error.to_string().contains(without), "{error}");
    }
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
    let error = Model::load(&dir, Device::open().expect("a Metal device"), &requesting("apple9:pool"))
        .expect_err("an Apple9 kernel on an Apple8 device");
    assert_eq!(error.code(), Code::Unsupported, "{error}");
    let text = error.to_string();
    assert!(text.contains("pool") && text.contains("Apple8"), "the refusal names the kernel and the family: {text}");
    println!("refused: {text}");

    let error = Model::load(&dir, Device::open().expect("a Metal device"), &requesting("apple9:linear"))
        .expect_err("a kernel without an Apple9 set");
    assert_eq!(error.code(), Code::Unsupported, "{error}");
    assert!(error.to_string().contains("linear") && error.to_string().contains("no Apple9 macro set"), "{error}");

    let error = Model::load(&dir, Device::open().expect("a Metal device"), &requesting("apple9:mlp"))
        .expect_err("a kernel without variants");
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

/// Makes this process answer for GPU family Apple9: the device's own
/// family where it is Apple9 or later, the injected one otherwise.
fn answer_for_apple9() {
    let (family, _) = asirl::gpu::default_gpu_family().expect("the device's family");
    if family < 9 {
        inject_gpu_family_for_tests(9).expect("the first decision of this process");
    }
    assert_eq!(chip_class().expect("the M3 class"), ChipClass::M3);
    println!(
        "GPU family Apple{} ({})",
        gpu_family().expect("the family"),
        if family < 9 { "injected" } else { "the device's" }
    );
}

#[test]
#[ignore = "runs in a process of its own, started by each_case_runs_in_its_own_process"]
fn case_two_models_with_different_sets_in_one_apple9_process() {
    if !running(CASES[0]) {
        return;
    }
    answer_for_apple9();
    if let Err(reason) = model_dir(MODEL) {
        println!("skipped: {reason}");
        println!("{RAN_TO_THE_END}");
        return;
    }
    let apple9 = load(MODEL, &requesting("apple9:pool")).expect("the Apple9 pool load");
    let m2 = load(MODEL, &requesting("m2")).expect("the M2 load");
    assert_eq!(apple9.kernel_variants(), APPLE9_POOL);
    assert_eq!(m2.kernel_variants(), M2_EVERYWHERE);
    // The routing entry of the M3 class lists no Apple9 kernel for the
    // model, so the routed load takes the M2 defaults everywhere.
    let routed = load(MODEL, &LoadOptions::default()).expect("the routed load");
    assert_eq!(routed.kernel_variants(), M2_EVERYWHERE);

    let keys = cached_library_keys();
    println!("cache:\n{}", keys.join("\n"));
    let holds =
        |prefix: &str| keys.iter().any(|key| key.split_once('|').is_some_and(|(_, rest)| rest.starts_with(prefix)));
    assert!(holds("pool/apple9/"), "the cache holds the Apple9 pool library");
    assert!(holds("pool/m2/"), "the cache holds the M2 pool library");
    for kernel in ["attention", "embed", "norm", "linear", "gate"] {
        assert!(holds(&format!("{kernel}/m2/")), "the cache holds the M2 {kernel} library");
        assert!(!holds(&format!("{kernel}/apple9/")), "no model took the Apple9 {kernel} library");
    }
    // The second M2 load took the libraries of the first: one key each.
    assert_eq!(keys.iter().filter(|key| key.contains("|pool/m2/")).count(), 1);

    // Each keeps its own set, and the two compute the same embedding
    // within the C7 bar: the Apple9 pool reduces in another order.
    let first = apple9.embed(&TEXTS, &EmbedOptions::default()).expect("the Apple9 embedding");
    let second = m2.embed(&TEXTS, &EmbedOptions::default()).expect("the M2 embedding");
    for (a, b) in first.embeddings.iter().zip(&second.embeddings) {
        let similarity = cosine(&a.vector, &b.vector);
        assert!(similarity >= COSINE_MINIMUM, "cosine {similarity}");
        println!("cosine Apple9 pool against M2: {similarity:.9}");
    }
    assert_eq!(apple9.kernel_variants(), APPLE9_POOL);
    println!("{RAN_TO_THE_END}");
}

/// The kernels of a report string that take `variant`.
fn kernels_taking<'a>(report: &'a str, variant: &str) -> Vec<&'a str> {
    report
        .split(',')
        .filter_map(|entry| entry.split_once('='))
        .filter(|(_, taken)| *taken == variant)
        .map(|(kernel, _)| kernel)
        .collect()
}

/// The outputs of `TEXTS` of one model, compared between the M2 load and
/// the Apple9 load within the C7 bars; returns the figure that held.
fn compare_outputs(name: &str, m2: &Model, apple9: &Model) -> String {
    match kind_name(&m2.config().head) {
        "embed" => {
            let a = m2.embed(&TEXTS, &EmbedOptions::default()).unwrap_or_else(|error| panic!("{name}: {error}"));
            let b = apple9.embed(&TEXTS, &EmbedOptions::default()).unwrap_or_else(|error| panic!("{name}: {error}"));
            let minimum = a
                .embeddings
                .iter()
                .zip(&b.embeddings)
                .map(|(x, y)| cosine(&x.vector, &y.vector))
                .fold(f64::INFINITY, f64::min);
            assert!(minimum >= COSINE_MINIMUM, "{name}: cosine minimum {minimum}");
            format!("cosine minimum {minimum:.9}")
        }
        "label_tokens" => {
            let options = LabelOptions::default();
            let a = m2.label_tokens(&TEXTS, &options).unwrap_or_else(|error| panic!("{name}: {error}"));
            let b = apple9.label_tokens(&TEXTS, &options).unwrap_or_else(|error| panic!("{name}: {error}"));
            let (mut same, mut total) = (0usize, 0usize);
            for (x, y) in a.texts.iter().zip(&b.texts) {
                assert_eq!(x.ids, y.ids, "{name}: the two loads tokenise alike");
                total += x.labels.len();
                same += x.labels.iter().zip(&y.labels).filter(|(p, q)| p == q).count();
            }
            let share = same as f64 / total as f64;
            assert!(share >= TOKEN_LABEL_SHARE_MINIMUM, "{name}: {same} of {total} token labels identical");
            format!("{same} of {total} token labels identical")
        }
        "label_pairs" => {
            let pairs: Vec<(&str, &str)> =
                TEXTS.iter().flat_map(|first| TEXTS.iter().map(move |second| (*first, *second))).collect();
            let options = LabelOptions::default();
            let a = m2.label_pairs(&pairs, &options).unwrap_or_else(|error| panic!("{name}: {error}"));
            let b = apple9.label_pairs(&pairs, &options).unwrap_or_else(|error| panic!("{name}: {error}"));
            let same = a.pairs.iter().zip(&b.pairs).filter(|(x, y)| x.label == y.label).count();
            let share = same as f64 / pairs.len() as f64;
            assert!(share >= PAIR_LABEL_SHARE_MINIMUM, "{name}: {same} of {} pair labels identical", pairs.len());
            format!("{same} of {} pair labels identical", pairs.len())
        }
        other => panic!("{name}: a model of kind {other}"),
    }
}

#[test]
#[ignore = "runs in a process of its own, started by each_case_runs_in_its_own_process"]
fn case_the_model_walk_with_the_apple9_sets() {
    if !running(CASES[1]) {
        return;
    }
    answer_for_apple9();
    let with_sets: Vec<&str> = Kernel::with_apple9().into_iter().map(Kernel::name).collect();
    let request = format!("apple9:{}", with_sets.join(","));
    for name in OWN_CAPABLE {
        if let Err(reason) = model_dir(name) {
            println!("{name}: skipped: {reason}");
            continue;
        }
        let m2 = load(name, &own_requesting("m2")).unwrap_or_else(|error| panic!("{name}: the M2 load: {error}"));
        let apple9 =
            load(name, &own_requesting(&request)).unwrap_or_else(|error| panic!("{name}: the Apple9 load: {error}"));
        let dispatched: Vec<&str> = kernels_taking(m2.kernel_variants(), "m2");
        assert!(kernels_taking(m2.kernel_variants(), "apple9").is_empty(), "{name}: {}", m2.kernel_variants());
        let expected: Vec<&str> = dispatched.iter().copied().filter(|kernel| with_sets.contains(kernel)).collect();
        assert_eq!(
            kernels_taking(apple9.kernel_variants(), "apple9"),
            expected,
            "{name}: {}",
            apple9.kernel_variants()
        );
        let figure = compare_outputs(name, &m2, &apple9);
        println!("{name}: {} against {}; {figure}", apple9.kernel_variants(), m2.kernel_variants());
    }
    println!("{RAN_TO_THE_END}");
}

/// The kernel a GPU stage dispatches, or `None` for the label head, which
/// dispatches pooling and products both (`runtime/src/model/heads.rs`).
fn kernel_of(stage: GpuStage) -> Option<Kernel> {
    match stage {
        GpuStage::Embedding => Some(Kernel::Embed),
        GpuStage::Projection | GpuStage::Output | GpuStage::Intermediate | GpuStage::Down => Some(Kernel::Linear),
        GpuStage::Attention => Some(Kernel::Attention),
        GpuStage::Norm => Some(Kernel::Norm),
        GpuStage::Gate => Some(Kernel::Gate),
        GpuStage::Pool => Some(Kernel::Pool),
        GpuStage::Head => None,
    }
}

/// One request of a frozen request set: its kind and its texts or pairs.
struct Request {
    kind: String,
    texts: Vec<String>,
    pairs: Vec<(String, String)>,
}

/// The frozen request set of `dir`.
fn read_requests(dir: &str) -> Vec<Request> {
    let path = workspace_root().join("bench").join("requests").join(dir).join("requests.jsonl");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    text.lines()
        .filter(|line| !line.is_empty())
        .map(|line| {
            let value = Value::parse(line.as_bytes()).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
            let kind = value.get("kind").and_then(Value::as_str).unwrap_or("").to_owned();
            let strings = |item: &Value| item.as_str().expect("a text").to_owned();
            let texts = value
                .get("texts")
                .and_then(Value::as_array)
                .map(|items| items.iter().map(strings).collect())
                .unwrap_or_default();
            let pairs = value
                .get("pairs")
                .and_then(Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .map(|pair| {
                            let pair = pair.as_array().expect("a pair");
                            (strings(&pair[0]), strings(&pair[1]))
                        })
                        .collect()
                })
                .unwrap_or_default();
            Request { kind, texts, pairs }
        })
        .collect()
}

/// One pass over the request set, timed into `timers` where given.
fn pass(model: &Model, requests: &[Request], mut timers: Option<&mut Timers>) {
    for Request { kind, texts, pairs } in requests {
        let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
        let pairs: Vec<(&str, &str)> = pairs.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
        let done = match (kind.as_str(), timers.as_deref_mut()) {
            ("embed", Some(timers)) => model.embed_timed(&texts, &EmbedOptions::default(), timers).map(drop),
            ("embed", None) => model.embed(&texts, &EmbedOptions::default()).map(drop),
            ("label_tokens", Some(timers)) => {
                model.label_tokens_timed(&texts, &LabelOptions::default(), timers).map(drop)
            }
            ("label_tokens", None) => model.label_tokens(&texts, &LabelOptions::default()).map(drop),
            ("label_pairs", Some(timers)) => {
                model.label_pairs_timed(&pairs, &LabelOptions::default(), timers).map(drop)
            }
            ("label_pairs", None) => model.label_pairs(&pairs, &LabelOptions::default()).map(drop),
            (other, _) => panic!("a request of kind {other}"),
        };
        done.unwrap_or_else(|error| panic!("{error}"));
    }
}

/// A JSON string of a name: the names here are ASCII without quotes.
fn quoted(text: &str) -> String {
    assert!(text.chars().all(|c| c.is_ascii() && c != '"' && c != '\\' && !c.is_control()), "{text:?}");
    format!("\"{text}\"")
}

#[test]
#[ignore = "a measurement: ASIRL_STAGE_MODEL=<model directory> cargo test --offline --release --test variants -- --ignored --exact --nocapture stage_shares_of_one_timed_pass"]
fn stage_shares_of_one_timed_pass() {
    let Ok(dir) = std::env::var(STAGE_MODEL_VARIABLE) else {
        println!("skipped: {STAGE_MODEL_VARIABLE} names no model directory");
        return;
    };
    let model = load(&dir, &own_requesting("m2")).unwrap_or_else(|error| panic!("{dir}: {error}"));
    let requests = read_requests(&dir);
    pass(&model, &requests, None);
    let mut timers = Timers::new();
    pass(&model, &requests, Some(&mut timers));
    let total = timers.gpu_total();
    assert!(total > 0.0, "{dir}: the timed pass took no GPU time");
    let mut stages = String::new();
    for (index, stage) in GpuStage::ALL.into_iter().enumerate() {
        let separator = if index == 0 { "" } else { ", " };
        write!(stages, "{separator}{}: {}", quoted(stage.name()), timers.gpu_seconds(stage)).expect("a string");
    }
    let mut kernels = String::new();
    for (index, kernel) in Kernel::ALL.into_iter().enumerate() {
        let seconds: f64 = GpuStage::ALL
            .into_iter()
            .filter(|stage| kernel_of(*stage) == Some(kernel))
            .map(|stage| timers.gpu_seconds(stage))
            .sum();
        let separator = if index == 0 { "" } else { ", " };
        write!(kernels, "{separator}{}: {}", quoted(kernel.name()), seconds / total).expect("a string");
    }
    let names = |kernels: Vec<&str>| kernels.into_iter().map(quoted).collect::<Vec<_>>().join(", ");
    println!("{timers}");
    println!(
        "{STAGE_SHARES_LINE}{{\"model\": {}, \"backend\": {}, \"kernel_variants\": {}, \"requests\": {}, \"gpu_total_seconds\": {total}, \"stage_seconds\": {{{stages}}}, \"kernel_shares\": {{{kernels}}}, \"head_share\": {}, \"dispatched\": [{}], \"apple9_kernels\": [{}]}}",
        quoted(&dir),
        quoted(model.backend().name()),
        quoted(model.kernel_variants()),
        requests.len(),
        timers.gpu_seconds(GpuStage::Head) / total,
        names(kernels_taking(model.kernel_variants(), "m2")),
        names(Kernel::with_apple9().into_iter().map(Kernel::name).collect()),
    );
}

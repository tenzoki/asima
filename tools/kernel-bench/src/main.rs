//! `kernel-bench`: times a synthetic forward pass of asirl's GPU routines
//! with random weights at the shape of each model, over the token lengths of
//! the model's frozen request set, and writes one bound per model. The
//! figure is a lower bound on asirl's time per request set, because
//! tokenisation and every other CPU stage are missing; it is not a
//! comparison. Plan step 23 (`PART=encoders`, `encoders.rs`). The part
//! `variants` (plan `261116-2028-…`, step 32, `variants.rs`) sweeps the
//! kernel variants of `runtime/src/gpu/variants.rs` over the shapes of the
//! own-capable encoders and writes one record of the sweep. Step 24's
//! generation part, which timed the own decoding kernels, was removed with
//! them by layer plan step 15; its records under
//! `bench/results/kernel-bounds/` stay as machine output.
//!
//! ```text
//! kernel-bench --part encoders --out bench/results/kernel-bounds/<part>.json [--root <project root>] [--passes 5] [--warm-up 1] [--model <name>]...
//! kernel-bench --part variants --out bench/results/kernel-variants/<machine id>/<session id>.json [--root <project root>] [--passes 5] [--warm-up 1] [--model <name>]... [--previous <earlier variants record>]
//! ```
//!
//! Per model the tool reads `models/<dir>/config.json` and the manifest
//! entry for the shape, the step-10 record `bench/reference/<dir>/request-lengths.json`
//! for the token counts of the frozen set, and the fastest timed records
//! under `bench/results/baseline/<dir>/` and of the newest interim session
//! under `bench/results/interim/<dir>/` for the headroom. The encoder part times two paths per model since plan step 44:
//! the fp32 path of step 23 and the path the runtime ships (`encoders.rs`,
//! `# The two paths`). It writes nothing but the result file. Exit 0 when
//! every model of the part got its bound, 1 on a failure, 2 on a usage
//! error.

mod encoders;
mod json;
mod manifest;
mod variants;

use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use asirl::gpu::Device;
use asirl::sha256;

use encoders::{
    AttentionRule, BatchBuffers, BatchNeeds, Failure, Forward, Layout, Libraries, Mode, ModelShape, PassTiming,
    PathChoice, Pipelines, Random, RequestSet, Stage, Weights, Workspace, median, pack, rule_from_sweep, spread,
    sweep_attention,
};
use json::Json;

/// The scratch the tiled attention may take for one batch; above it the
/// streaming form runs whatever the length.
const SCRATCH_CAP_BYTES: usize = 1 << 30;

/// The layouts timed per model, the first being the one the selection
/// records of llama.cpp and MLX found best for the encoders (sorted batches
/// of 16 sequences, `f16-sorted-s16`), the second the whole request as one
/// packed batch, which no comparison project runs without padding.
const LAYOUTS: [Layout; 2] = [Layout::Sorted(16), Layout::Whole];

/// The timed dispatches per point of the attention sweep.
const SWEEP_TIMED: usize = 5;

/// The command line.
pub(crate) struct Options {
    part: String,
    out: PathBuf,
    /// The project root, which every path below is relative to.
    pub(crate) root: PathBuf,
    /// The timed passes over a set.
    pub(crate) passes: usize,
    /// The warm-up passes before them.
    pub(crate) warm_up: usize,
    /// The models to run; every model of the part when empty.
    pub(crate) models: Vec<String>,
    /// `variants` only: an earlier sweep record, relative to the root, whose
    /// best per kernel this run says survives or not.
    pub(crate) previous: Option<String>,
}

fn usage() -> String {
    "usage: kernel-bench --part encoders|variants --out <file> [--root <dir>] [--passes <n>] [--warm-up <n>] [--model <name>]... [--previous <variants record>]"
        .to_string()
}

fn parse_options() -> Result<Options, String> {
    let mut options = Options {
        part: String::new(),
        out: PathBuf::new(),
        root: PathBuf::from("."),
        passes: 5,
        warm_up: 1,
        models: Vec::new(),
        previous: None,
    };
    let mut arguments = std::env::args().skip(1);
    while let Some(argument) = arguments.next() {
        let mut value = || arguments.next().ok_or_else(|| format!("{argument} takes a value\n{}", usage()));
        match argument.as_str() {
            "--part" => options.part = value()?,
            "--out" => options.out = PathBuf::from(value()?),
            "--root" => options.root = PathBuf::from(value()?),
            "--passes" => options.passes = value()?.parse().map_err(|_| "--passes takes a number".to_string())?,
            "--warm-up" => options.warm_up = value()?.parse().map_err(|_| "--warm-up takes a number".to_string())?,
            "--model" => options.models.push(value()?),
            "--previous" => options.previous = Some(value()?),
            other => return Err(format!("unknown argument {other}\n{}", usage())),
        }
    }
    if options.part.is_empty() || options.out.as_os_str().is_empty() {
        return Err(usage());
    }
    if options.passes == 0 {
        return Err("--passes must be at least 1".to_string());
    }
    Ok(options)
}

fn main() -> ExitCode {
    let options = match parse_options() {
        Ok(options) => options,
        Err(message) => {
            eprintln!("kernel-bench: {message}");
            return ExitCode::from(2);
        }
    };
    let result = match options.part.as_str() {
        "encoders" => run_encoders(&options),
        "variants" => run_variants(&options),
        other => {
            eprintln!("kernel-bench: unknown part {other}; PART is encoders or variants");
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("kernel-bench: {error}");
            ExitCode::from(1)
        }
    }
}

// --- Files -------------------------------------------------------------------------

/// A file's text and the SHA-256 of its bytes.
pub(crate) struct ReadFile {
    pub(crate) text: String,
    pub(crate) sha256: String,
}

pub(crate) fn read_file(path: &Path) -> Result<ReadFile, Failure> {
    let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let sha256 = sha256::hex(&bytes);
    let text = String::from_utf8(bytes).map_err(|_| format!("{}: not UTF-8", path.display()))?;
    Ok(ReadFile { text, sha256 })
}

pub(crate) fn read_json(path: &Path) -> Result<(Json, String), Failure> {
    let file = read_file(path)?;
    let value = Json::parse(&file.text).map_err(|error| format!("{}: {error}", path.display()))?;
    Ok((value, file.sha256))
}

pub(crate) fn file_record(path: &str, sha256: &str) -> Json {
    Json::object([("path", Json::from(path)), ("sha256", Json::from(sha256))])
}

// --- The machine --------------------------------------------------------------------

unsafe extern "C" {
    fn getloadavg(loadavg: *mut f64, nelem: i32) -> i32;
}

pub(crate) fn command_output(program: &str, arguments: &[&str]) -> Option<String> {
    let output = Command::new(program).args(arguments).env("LC_ALL", "C").output().ok()?;
    output.status.success().then(|| String::from_utf8_lossy(&output.stdout).trim().to_string())
}

/// The readings the harness takes (`bench/harness/machine.py`), without
/// its wait: the load average, the power source, chip, memory and OS, and
/// the GPU the device reports. Nothing waits on them.
pub(crate) fn machine_record(device: &Device) -> Json {
    let mut loads = [0.0f64; 3];
    // SAFETY: the array holds the three values the call may write.
    let read = unsafe { getloadavg(loads.as_mut_ptr(), 3) };
    let load = (read >= 1).then_some(loads[0]);
    let power_source = command_output("/usr/bin/pmset", &["-g", "batt"]).and_then(|text| {
        let start = text.find("Now drawing from '")? + "Now drawing from '".len();
        let end = text[start..].find('\'')? + start;
        Some(text[start..end].to_string())
    });
    Json::object([
        ("chip", Json::from(command_output("/usr/sbin/sysctl", &["-n", "machdep.cpu.brand_string"]))),
        (
            "memory_bytes",
            Json::from(
                command_output("/usr/sbin/sysctl", &["-n", "hw.memsize"]).and_then(|text| text.parse::<f64>().ok()),
            ),
        ),
        ("os_version", Json::from(command_output("/usr/bin/sw_vers", &["-productVersion"]))),
        ("power_source", Json::from(power_source)),
        ("load_average_1m", Json::from(load)),
        ("gpu", Json::from(device.name())),
        ("gpu_family", Json::from(device.gpu_family())),
    ])
}

// --- The baseline ------------------------------------------------------------------------

/// The fastest timed baseline record of a model: project, configuration,
/// median, spread, runs and the record's path.
fn fastest_baseline(root: &Path, dir: &str) -> Result<Option<Json>, Failure> {
    let directory = root.join("bench/results/baseline").join(dir);
    let Ok(entries) = std::fs::read_dir(&directory) else { return Ok(None) };
    let mut best: Option<(f64, Json)> = None;
    let mut paths: Vec<PathBuf> = entries.filter_map(Result::ok).map(|entry| entry.path()).collect();
    paths.sort();
    for path in paths {
        if path.extension().is_none_or(|extension| extension != "json") {
            continue;
        }
        let (record, _) = read_json(&path)?;
        if record.get("status").and_then(Json::as_str) != Some("timed") {
            continue;
        }
        let median_seconds = record.number("median_seconds")?;
        if best.as_ref().is_some_and(|(fastest, _)| median_seconds >= *fastest) {
            continue;
        }
        let relative = path.strip_prefix(root).unwrap_or(&path).to_string_lossy().to_string();
        best = Some((
            median_seconds,
            Json::object([
                ("project", Json::from(record.string("project")?)),
                ("configuration", Json::from(record.string("configuration")?)),
                ("median_seconds", Json::from(median_seconds)),
                ("spread_seconds", Json::from(record.number("spread_seconds")?)),
                ("runs", Json::from(record.array("run_seconds")?.len())),
                ("record", Json::from(relative)),
            ]),
        ));
    }
    Ok(best.map(|(_, record)| record))
}

/// The fastest comparison project of the newest interim session of a model
/// (`bench/results/interim/<dir>/<session>-<project>.json`, plan step 32):
/// the timed record of the smallest median among the projects other than
/// asirl, with its session; `None` without a session or a timed competitor.
fn fastest_interim(root: &Path, dir: &str) -> Result<Option<Json>, Failure> {
    let directory = root.join("bench/results/interim").join(dir);
    let Ok(entries) = std::fs::read_dir(&directory) else { return Ok(None) };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "json"))
        .collect();
    paths.sort();
    let session_of = |path: &Path| -> Option<String> {
        let name = path.file_stem()?.to_str()?;
        name.split_once('-').map(|(session, _)| session.to_string())
    };
    let Some(newest) = paths.iter().filter_map(|path| session_of(path)).max() else { return Ok(None) };
    let mut best: Option<(f64, Json)> = None;
    for path in paths.iter().filter(|path| session_of(path).as_deref() == Some(newest.as_str())) {
        let (record, _) = read_json(path)?;
        if record.get("status").and_then(Json::as_str) != Some("timed") {
            continue;
        }
        let project = record.string("project")?;
        if project == "asirl" {
            continue;
        }
        let median_seconds = record.number("median_seconds")?;
        if best.as_ref().is_some_and(|(fastest, _)| median_seconds >= *fastest) {
            continue;
        }
        let relative = path.strip_prefix(root).unwrap_or(path).to_string_lossy().to_string();
        best = Some((
            median_seconds,
            Json::object([
                ("project", Json::from(project)),
                ("configuration", Json::from(record.string("configuration")?)),
                ("median_seconds", Json::from(median_seconds)),
                ("spread_seconds", Json::from(record.number("spread_seconds")?)),
                ("runs", Json::from(record.array("run_seconds")?.len())),
                ("session", Json::from(newest.as_str())),
                ("record", Json::from(relative)),
            ]),
        ));
    }
    Ok(best.map(|(_, record)| record))
}

/// The ratio of a bound to a record's median, where the record exists.
fn ratio_to(record: Option<&Json>, bound: f64) -> Option<f64> {
    record.and_then(|record| record.get("median_seconds")).and_then(Json::as_f64).map(|median| bound / median)
}

// --- The encoder part -------------------------------------------------------------------

/// One layout's timing over the set.
struct LayoutResult {
    layout: Layout,
    needs: BatchNeeds,
    batches: usize,
    walls: Vec<f64>,
    gpus: Vec<f64>,
    output_finite: bool,
}

impl LayoutResult {
    fn median(&self) -> f64 {
        median(&self.walls)
    }

    fn to_json(&self) -> Json {
        Json::object([
            ("layout", Json::from(self.layout.name())),
            ("batches", Json::from(self.batches)),
            ("output_finite", Json::from(self.output_finite)),
            ("batches_tiled", Json::from(self.needs.tiled)),
            ("batches_streaming", Json::from(self.needs.streaming)),
            ("largest_batch_tokens", Json::from(self.needs.tokens)),
            ("largest_batch_sequences", Json::from(self.needs.sequences)),
            ("tiled_scratch_bytes", Json::from(self.needs.scratch_bytes)),
            ("pass_seconds", Json::from(self.walls.clone())),
            ("median_seconds", Json::from(self.median())),
            ("spread_seconds", Json::from(spread(&self.walls))),
            ("gpu_seconds", Json::from(self.gpus.clone())),
            ("gpu_seconds_median", Json::from(median(&self.gpus))),
        ])
    }
}

/// One model as it is timed: its shape, weights, pipelines, set and rule.
struct ModelRun<'a> {
    shape: &'a ModelShape,
    weights: &'a Weights,
    pipelines: &'a Pipelines<'a>,
    set: &'a RequestSet,
    rule: AttentionRule,
}

/// Times one layout: warm-up passes, then the timed passes in batch mode.
fn time_layout(
    device: &Device,
    run: &ModelRun<'_>,
    layout: Layout,
    options: &Options,
) -> Result<(LayoutResult, Vec<f64>), Failure> {
    let ModelRun { shape, weights, pipelines, set, rule } = *run;
    let path = pipelines.path();
    let batches = pack(set, layout);
    let needs = BatchNeeds::of(pipelines, shape, &batches, rule);
    let workspace = Workspace::new(device, shape, path, needs.tokens, needs.sequences, needs.scratch_bytes)?;
    let mut random = Random::new(0x5eed_01d5);
    let buffers = batches
        .iter()
        .map(|batch| BatchBuffers::new(device, batch, shape.vocab, &mut random))
        .collect::<Result<Vec<_>, _>>()?;
    let forward = Forward::new(shape, weights, pipelines, &workspace, rule);
    let mut walls = Vec::with_capacity(options.passes);
    let mut gpus = Vec::with_capacity(options.passes);
    let mut output_finite = true;
    for pass in 0..options.warm_up + options.passes {
        let timing = encoders::run_set(device, &forward, &batches, &buffers, Mode::Batch)?;
        if pass == 0 {
            output_finite = forward.output_finite(batches.last().expect("a set has a batch"));
            if !output_finite {
                eprintln!("  {} {} {}: the last batch's output is not finite", shape.name, path.name, layout.name());
            }
        }
        if pass >= options.warm_up {
            walls.push(timing.wall_seconds);
            gpus.push(timing.gpu_total());
        }
        eprintln!(
            "  {} {} {}: pass {} {:.4} s wall, {:.4} s GPU{}",
            shape.name,
            path.name,
            layout.name(),
            pass + 1,
            timing.wall_seconds,
            timing.gpu_total(),
            if pass < options.warm_up { " (warm-up)" } else { "" }
        );
    }
    // The split, in a pass of its own with one command buffer per stage.
    let profiled: PassTiming = encoders::run_set(device, &forward, &batches, &buffers, Mode::Stage)?;
    let result = LayoutResult { layout, needs, batches: batches.len(), walls, gpus, output_finite };
    Ok((result, profiled.gpu_seconds.to_vec()))
}

pub(crate) fn stage_record(stages: &[f64]) -> Json {
    let total: f64 = stages.iter().sum();
    let mut members: Vec<(&str, Json)> =
        Stage::ALL.iter().zip(stages).map(|(stage, &seconds)| (stage.key(), Json::from(seconds))).collect();
    members.push(("total", Json::from(total)));
    members.push((
        "how",
        Json::from("GPU seconds of a separate pass over the set with one command buffer per run of one stage, so the shares hold and the total carries that pass's extra command buffers"),
    ));
    Json::Object(members.into_iter().map(|(key, value)| (key.to_string(), value)).collect())
}

/// Runs one model and returns its record.
fn bound_model(
    device: &Device,
    libraries: &Libraries,
    root: &Path,
    entry: &manifest::ModelEntry,
    options: &Options,
) -> Result<Json, Failure> {
    let config_path = format!("models/{}/config.json", entry.dir);
    let (config, config_sha) = read_json(&root.join(&config_path))?;
    let shape = ModelShape::read(entry, &config)?;
    let lengths_path = format!("bench/reference/{}/request-lengths.json", entry.dir);
    let (lengths_record, lengths_sha) = read_json(&root.join(&lengths_path))?;
    let set = RequestSet::read(&lengths_record, shape.kind)?;
    eprintln!(
        "{}: {} layers of {}, {} requests, {} texts, {} tokens, longest {}",
        shape.name,
        shape.layers,
        shape.width,
        set.requests.len(),
        set.texts(),
        set.tokens(),
        set.longest()
    );
    let fp32 = PathChoice::fp32(&shape);
    let measured = PathChoice::measured(&shape);
    let pipelines = Pipelines::new(libraries, &shape, fp32)?;
    let weights = Weights::random(device, &shape, fp32.weights)?;

    // The sweep runs once, on the fp32 pipelines; the rule it gives serves
    // both paths, which differ in the activation type and not in the form.
    let sweep = sweep_attention(device, &pipelines, &shape, SCRATCH_CAP_BYTES, SWEEP_TIMED)?;
    let rule = rule_from_sweep(&sweep, SCRATCH_CAP_BYTES);
    for point in &sweep {
        eprintln!(
            "  attention at {} × {}: streaming {:.3} ms, tiled {}",
            point.sequences,
            point.length,
            point.streaming_seconds * 1e3,
            point.tiled_seconds.map_or("not run".to_string(), |seconds| format!("{:.3} ms", seconds * 1e3))
        );
    }
    eprintln!("  attention rule: tiled up to {:?}", rule.tiled_up_to);

    let baseline = fastest_baseline(root, &entry.dir)?;
    let interim = fastest_interim(root, &entry.dir)?;
    let competitor = |record: Option<&Json>| {
        record.map_or("none".to_string(), |record| {
            format!(
                "{} {:.4} s",
                record.get("project").and_then(Json::as_str).unwrap_or("?"),
                record.get("median_seconds").and_then(Json::as_f64).unwrap_or(f64::NAN)
            )
        })
    };

    let fp32_run = ModelRun { shape: &shape, weights: &weights, pipelines: &pipelines, set: &set, rule };
    let fp32_bound = bound_path(device, &fp32_run, options)?;
    let measured_pipelines = Pipelines::new(libraries, &shape, measured)?;
    let measured_weights = Weights::random(device, &shape, measured.weights)?;
    let measured_run =
        ModelRun { shape: &shape, weights: &measured_weights, pipelines: &measured_pipelines, set: &set, rule };
    let measured_bound = bound_path(device, &measured_run, options)?;
    eprintln!(
        "  bound fp32: {} {:.4} s (spread {:.4}); measured path ({}): {} {:.4} s (spread {:.4}); baseline {}, interim {}; measured bound over interim {:.3}",
        fp32_bound.bound().layout.name(),
        fp32_bound.bound().median(),
        spread(&fp32_bound.bound().walls),
        measured.name,
        measured_bound.bound().layout.name(),
        measured_bound.bound().median(),
        spread(&measured_bound.bound().walls),
        competitor(baseline.as_ref()),
        competitor(interim.as_ref()),
        ratio_to(interim.as_ref(), measured_bound.bound().median()).unwrap_or(f64::NAN)
    );

    Ok(Json::object([
        ("model", Json::from(shape.name.as_str())),
        ("dir", Json::from(shape.dir.as_str())),
        ("config", file_record(&config_path, &config_sha)),
        ("shape", shape.to_json()),
        ("weights_bytes", Json::from(weights.bytes())),
        (
            "request_set",
            Json::object([
                ("lengths_record", file_record(&lengths_path, &lengths_sha)),
                ("counting_rule", Json::from(set.counting_rule.as_str())),
                ("special_tokens_added", Json::from(set.special_tokens_added)),
                ("requests", Json::from(set.requests.len())),
                ("texts", Json::from(set.texts())),
                ("tokens", Json::from(set.tokens() as f64)),
                ("longest_text", Json::from(set.longest())),
            ]),
        ),
        ("attention_sweep", Json::from(sweep.iter().map(encoders::SweepPoint::to_json).collect::<Vec<_>>())),
        ("attention_rule", rule.to_json()),
        ("path", fp32.to_json()),
        ("layouts", Json::from(fp32_bound.layouts.iter().map(LayoutResult::to_json).collect::<Vec<_>>())),
        ("bound", fp32_bound.bound_record()),
        ("stages", stage_record(&fp32_bound.splits[fp32_bound.best])),
        ("measured_path", measured.to_json()),
        ("measured_weights_bytes", Json::from(measured_weights.bytes())),
        ("layouts_measured", Json::from(measured_bound.layouts.iter().map(LayoutResult::to_json).collect::<Vec<_>>())),
        ("bound_measured", measured_bound.bound_record()),
        ("stages_measured", stage_record(&measured_bound.splits[measured_bound.best])),
        ("bound_over_baseline", Json::from(ratio_to(baseline.as_ref(), fp32_bound.bound().median()))),
        ("baseline_fastest", Json::from(baseline)),
        ("bound_over_interim", Json::from(ratio_to(interim.as_ref(), fp32_bound.bound().median()))),
        ("bound_measured_over_interim", Json::from(ratio_to(interim.as_ref(), measured_bound.bound().median()))),
        ("interim_fastest", Json::from(interim)),
        ("leaves_out", Json::from(shape.leaves_out())),
    ]))
}

/// The layouts of one path timed, and the one the bound takes.
struct PathBound {
    layouts: Vec<LayoutResult>,
    splits: Vec<Vec<f64>>,
    best: usize,
}

impl PathBound {
    fn bound(&self) -> &LayoutResult {
        &self.layouts[self.best]
    }

    fn bound_record(&self) -> Json {
        let bound = self.bound();
        Json::object([
            ("layout", Json::from(bound.layout.name())),
            ("median_seconds", Json::from(bound.median())),
            ("spread_seconds", Json::from(spread(&bound.walls))),
            ("passes", Json::from(bound.walls.len())),
            ("gpu_seconds_median", Json::from(median(&bound.gpus))),
        ])
    }
}

/// Times every layout on one path and takes the fastest.
fn bound_path(device: &Device, run: &ModelRun<'_>, options: &Options) -> Result<PathBound, Failure> {
    let mut layouts = Vec::new();
    let mut splits = Vec::new();
    for layout in LAYOUTS {
        let (result, split) = time_layout(device, run, layout, options)?;
        layouts.push(result);
        splits.push(split);
    }
    let best = (0..layouts.len())
        .min_by(|&a, &b| layouts[a].median().total_cmp(&layouts[b].median()))
        .expect("at least one layout");
    Ok(PathBound { layouts, splits, best })
}

fn run_encoders(options: &Options) -> Result<(), Failure> {
    let root = &options.root;
    let manifest_file = read_file(&root.join("bench/models.toml"))?;
    let entries: Vec<manifest::ModelEntry> = manifest::read(&manifest_file.text)?
        .into_iter()
        .filter(|entry| entry.kind != "generate")
        // The Qwen3 embedder's row timed the own Qwen3 decoder path, which
        // layer plan step 15 removed (`encoders.rs`, module header).
        .filter(|entry| entry.architecture != "qwen3")
        .filter(|entry| options.models.is_empty() || options.models.contains(&entry.name))
        .collect();
    if entries.is_empty() {
        return Err("no encoder model selected".into());
    }
    let device = Device::open()?;
    eprintln!("device: {}, Apple{} family", device.name(), device.gpu_family());
    let libraries = Libraries::compile(&device)?;
    let machine = machine_record(&device);
    let date = command_output("/bin/date", &["-u", "+%Y-%m-%dT%H:%M:%SZ"]);
    let commit = command_output("git", &["-C", &root.to_string_lossy(), "rev-parse", "HEAD"]);

    let mut models = Vec::new();
    for entry in &entries {
        models.push(bound_model(&device, &libraries, root, entry, options)?);
    }
    let record = Json::object([
        ("schema", Json::from(1u32)),
        ("kind", Json::from("kernel_bound")),
        ("part", Json::from("encoders")),
        ("date", Json::from(date)),
        (
            "reading",
            Json::from(
                "asirl cannot be faster than this with these kernels: each bound is the median wall time of a synthetic forward pass with random weights over the token lengths of the model's frozen request set, without tokenisation or any other CPU stage; bound is the fp32 path's (fp32 activations, the weights at the published precision) and bound_measured the path the runtime ships for the model (measured_path: the activation type and the weight type the runtime's own rule chooses, plan step 44); baseline_fastest is the fastest project's median under the full protocol of the baseline and interim_fastest the fastest comparison project of the newest interim session; bound_over_baseline, bound_over_interim and bound_measured_over_interim are the ratios",
            ),
        ),
        ("runtime_commit", Json::from(commit)),
        ("machine", machine),
        ("manifest", file_record("bench/models.toml", &manifest_file.sha256)),
        (
            "method",
            Json::object([
                ("warm_up_passes", Json::from(options.warm_up)),
                ("timed_passes", Json::from(options.passes)),
                (
                    "statistic",
                    Json::from(
                        "median of the timed passes, spread as slowest minus fastest, as bench/harness/stats.py defines them",
                    ),
                ),
                ("layouts", Json::from(LAYOUTS.iter().map(|layout| Json::from(layout.name())).collect::<Vec<_>>())),
                (
                    "layout_rule",
                    Json::from(
                        "every request's sequences sorted by length and packed back to back without padding; sorted-s16 cuts them into batches of 16 sequences, the layout the selection records of llama.cpp and MLX found best for the encoders; whole packs the request as one batch; the bound takes the faster of the two",
                    ),
                ),
                (
                    "command_buffers",
                    Json::from(
                        "one per packed batch, at most 8 in flight ahead of the GPU; the stage split is a separate pass with one command buffer per run of one stage",
                    ),
                ),
                (
                    "attention_sweep",
                    Json::from(format!(
                        "per model, one dispatch of each form at every length of {:?} up to the model's limit, batches of min(16, 8192 / length) sequences, two warm-up dispatches, the median GPU time of {SWEEP_TIMED}; the rule takes the tiled form up to the last length of an unbroken run of tiled wins",
                        encoders::SWEEP_LENGTHS
                    )),
                ),
                ("scratch_cap_bytes", Json::from(SCRATCH_CAP_BYTES)),
                ("gpu_seconds", Json::from("the sum over the command buffers of GPUEndTime minus GPUStartTime")),
            ]),
        ),
        ("models", Json::from(models)),
    ]);
    if let Some(parent) = options.out.parent() {
        std::fs::create_dir_all(parent).map_err(|error| format!("{}: {error}", parent.display()))?;
    }
    std::fs::write(&options.out, record.to_pretty()).map_err(|error| format!("{}: {error}", options.out.display()))?;
    eprintln!("wrote {} with {} bounds", options.out.display(), entries.len());
    Ok(())
}

/// The earlier variants record `path` (relative to `root`) whose best per
/// kernel the sweep says survives or not.
fn previous_record(root: &Path, path: &str) -> Result<variants::Previous, Failure> {
    let (record, sha256) = read_json(&root.join(path))?;
    let kernels = record.array("kernels").map_err(|error| format!("{path}: {error}"))?.to_vec();
    Ok(variants::Previous { path: path.to_string(), sha256, kernels })
}

/// The part `variants` (`variants.rs`): the sweep of the kernel variants
/// over the encoders the own path serves, one record at `options.out`,
/// whose file stem is the session id.
#[allow(clippy::too_many_lines)]
fn run_variants(options: &Options) -> Result<(), Failure> {
    let root = &options.root;
    let manifest_file = read_file(&root.join("bench/models.toml"))?;
    let entries: Vec<manifest::ModelEntry> = manifest::read(&manifest_file.text)?
        .into_iter()
        .filter(|entry| entry.kind != "generate")
        .filter(|entry| matches!(entry.architecture.as_str(), "bert" | "xlm-roberta" | "gte"))
        .filter(|entry| options.models.is_empty() || options.models.contains(&entry.name))
        .collect();
    if entries.is_empty() {
        return Err("no own-capable encoder model selected".into());
    }
    let mut shapes = Vec::new();
    let mut configs = Vec::new();
    for entry in &entries {
        let config_path = format!("models/{}/config.json", entry.dir);
        let (config, config_sha) = read_json(&root.join(&config_path))?;
        shapes.push(ModelShape::read(entry, &config)?);
        configs.push(file_record(&config_path, &config_sha));
    }
    let previous = options.previous.as_deref().map(|path| previous_record(root, path)).transpose()?;
    let device = Device::open()?;
    eprintln!("device: {}, Apple{} family; {} models", device.name(), device.gpu_family(), shapes.len());
    let kernels = variants::sweep(&device, &shapes, options.passes, options.warm_up, previous.as_ref())?;
    let session = options.out.file_stem().map(|stem| stem.to_string_lossy().into_owned());
    let record = Json::object([
        ("schema", Json::from(1u32)),
        ("kind", Json::from("kernel_variants")),
        ("part", Json::from("variants")),
        ("session", Json::from(session)),
        ("date", Json::from(command_output("/bin/date", &["-u", "+%Y-%m-%dT%H:%M:%SZ"]))),
        ("gpu_family", Json::from(device.gpu_family())),
        (
            "reading",
            Json::from(
                "per kernel with tunables (runtime/src/gpu/variants.rs), the M2 defaults and every candidate of the kernel's sweep grid, compiled with the runtime's own variant compile and run over the shapes of one layer of each own-capable encoder that dispatches the kernel, with random weights and inputs; total_median_seconds sums the median GPU seconds over every model and batch, over_defaults divides it by the defaults'; within_tolerance holds every output element of the candidate to the defaults' of the same inputs within the fp16 unit test's tolerance; best is the fastest candidate within tolerance, the defaults among them",
            ),
        ),
        ("runtime_commit", Json::from(command_output("git", &["-C", &root.to_string_lossy(), "rev-parse", "HEAD"]))),
        ("machine", machine_record(&device)),
        ("manifest", file_record("bench/models.toml", &manifest_file.sha256)),
        ("configs", Json::from(configs)),
        (
            "method",
            Json::object([
                ("warm_up_passes", Json::from(options.warm_up)),
                ("timed_passes", Json::from(options.passes)),
                ("order", Json::from(variants::ORDER)),
                ("finding_rule", Json::from(variants::FINDING_RULE)),
                ("previous_record", Json::from(options.previous.clone())),
                (
                    "batches",
                    Json::from(
                        variants::BATCHES
                            .iter()
                            .map(|(sequences, tokens)| Json::from(format!("{sequences} x {tokens} tokens")))
                            .collect::<Vec<_>>(),
                    ),
                ),
                (
                    "shapes",
                    Json::from(
                        "one layer per model and batch: linear the fused projection, the output projection, the up projection with GELU and the down projection, with a bias and f16 weights; attention the streaming form, without the GTE rotation; norm the LayerNorm with a residual; embed with a position and a type table over at most 4096 word rows; gate the GTE models' GELU gate; pool the model's pooling; activations in the type the runtime ships for the model",
                    ),
                ),
                (
                    "statistic",
                    Json::from(
                        "median of the timed passes, spread as slowest minus fastest, as bench/harness/stats.py defines them",
                    ),
                ),
                (
                    "tolerance",
                    Json::from(format!(
                        "|difference| <= {} + {} * |defaults' value| per element, the tolerance of runtime/tests/kernel_f16.rs",
                        variants::ABSOLUTE_TOLERANCE,
                        variants::RELATIVE_TOLERANCE
                    )),
                ),
                (
                    "gpu_seconds",
                    Json::from("GPUEndTime minus GPUStartTime of one command buffer holding one dispatch per shape"),
                ),
            ]),
        ),
        (
            "models",
            Json::from(
                shapes
                    .iter()
                    .map(|shape| Json::object([("name", Json::from(shape.name.as_str())), ("shape", shape.to_json())]))
                    .collect::<Vec<_>>(),
            ),
        ),
        ("kernels", Json::from(kernels)),
    ]);
    if let Some(parent) = options.out.parent() {
        std::fs::create_dir_all(parent).map_err(|error| format!("{}: {error}", parent.display()))?;
    }
    std::fs::write(&options.out, record.to_pretty()).map_err(|error| format!("{}: {error}", options.out.display()))?;
    eprintln!("wrote {}", options.out.display());
    Ok(())
}

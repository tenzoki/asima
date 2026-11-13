//! The bring-up through the levels (plan step 30): for the three texts of
//! the hidden-states record of step 10, `bench/reference/<model>/hidden-states.json`
//! with its `.bin`, the model path runs over the recorded token ids and the
//! hidden state after the embedding (level 0) and after each layer (level
//! n) is compared with the recorded one. The test prints the largest
//! deviation per level and names the first level that deviates beyond the
//! tolerance with the position and the magnitude. Ignored unless
//! `ASIMA_MODELS` names the models directory:
//!
//!     ASIMA_MODELS=models ASIMA_MODEL=all-MiniLM-L6-v2 cargo test --offline --release --test layers_exact -- --ignored --nocapture
//!
//! `ASIMA_MODEL` names one model directory under `ASIMA_MODELS` and under
//! `bench/reference`; without it the test takes every reference record
//! whose model the runtime can load and says which it skipped and why: an
//! architecture without a path yet (`Unsupported`), or a directory without
//! a weight file the runtime reads (`Missing`; since step 36 the reader
//! takes `pytorch_model.bin` as well, so bge-m3 is no longer skipped).
//!
//! # Tolerance
//!
//! |Δ| ≤ 3e-3 + 1e-4 · |reference| per element. The relative term and,
//! until step 36, the absolute term of 1e-4 were the tolerance of the
//! routine tests (`kernel_encoder.rs`); `# bge-m3` below says why the
//! absolute term moved. The reference ran the publisher's
//! `BertModel` in float32 on the CPU with the `sdpa` attention
//! (`encoders-record.json`, `producer`), asima runs float32 on the GPU, so
//! the two differ in the order of the summations, in the GELU (asima's erf
//! is Abramowitz and Stegun 7.1.26, absolute error below 1.5e-7,
//! `linear_common.metal`) and in the shading language's `exp` and `rsqrt`
//! under the Metal compiler's default fast math. A product over k = 384 or
//! 1 536 terms rounds to about √k · 2^-24 ≈ 1e-6 relative, a `LayerNorm`
//! over 384 values to about 1e-6, the softmax to a few ulps per weight; a
//! post-norm layer renormalises its output, so the deviations add over the
//! layers and do not multiply. Measured on 2026-11-12 on the reference
//! machine: the largest deviation over the three texts is 6.1e-6 after
//! layer 5 of all-MiniLM-L6-v2 and 1.2e-5 after layer 8 of
//! bge-small-en-v1.5, on hidden states of magnitude up to about ten. 1e-4
//! is ten times the measured maximum and two orders below what a wrong
//! weight, offset or stage order produces, which is what the test is for.
//!
//! # The fp16 tolerance
//!
//! A path with fp16 activations (`PathOptions::activations`, step 32) stores
//! every hidden state in binary16, whose 11-bit significand rounds a value
//! to within 2^-11 ≈ 4.9e-4 of itself; the products accumulate in fp32 and
//! the fp16 weight copy rounds each weight once as well. Measured on
//! 2026-11-13 on the reference machine with the measured options (fp16
//! activations, the fp16 weight copy, the fused projection): the largest
//! deviation over the three texts is 8.6e-3 after layer 5 of
//! all-MiniLM-L6-v2 and 7.3e-3 after layer 5 of bge-small-en-v1.5, on
//! hidden states of magnitude up to about ten, where one half ulp is 7.8e-3.
//! The fp16 tolerance is 1e-1 + 1e-2 · |reference|: about twelve times the
//! measured maximum in the absolute term, twenty times a half's relative
//! rounding in the relative term, and an order below what a wrong weight,
//! offset or stage order produces (a fused bias read in the wrong type gave
//! deviations of 1.0 at layer 1 while this tolerance was being set, and
//! the test named it). The fp32 path is held to the tolerance above
//! unchanged. The test picks the tolerance by the loaded path's activation
//! type and prints which it used; `ASIMA_PATH` (`PathOptions::parse`)
//! chooses the path, the measured options apply without it.
//!
//! multilingual-e5-base (step 35, the XLM-RoBERTa variant: positions from
//! `pad_token_id + 1`, one token type) joined on 2026-11-13: in fp32 its
//! largest deviation is 1.1e-4 after layer 11, in fp16 2.7e-2 at the same
//! level, both on hidden states of magnitude up to about 32, where one
//! half ulp is 1.6e-2; the two tolerances hold it at 3.2e-3 and 4.2e-1
//! there.
//!
//! # bge-m3
//!
//! bge-m3 (step 36: XLM-RoBERTa large, 24 layers of width 1 024, read from
//! its checkpoint archive) joined on 2026-11-13 and moved the fp32 absolute
//! term from 1e-4 to 3e-3. In fp32 its deviation on the two short texts (4
//! and 32 tokens) stays at 2e-5 through every layer, and on the 127-token
//! text e-011 it grows from layer 12 on to 9.9e-4 after layer 20, on hidden
//! states of magnitude up to about 30; the first element outside the old
//! tolerance was one of magnitude 0.18 after layer 19, off by 1.4e-4. That
//! growth is the model's and not asima's: a float64 run of the publisher's
//! model on the same ids (`bench/.venv`, `XLMRobertaModel` in float64 with
//! the eager attention) differs from the recorded float32 reference by the
//! same profile, 1.3e-4 after layer 12 and 1.4e-3 after layer 20 on that
//! text and 2e-5 on the two short ones, so asima is as close to the record
//! as the record is to float64, and the text's deep layers amplify every
//! rounding by about a hundred. 3e-3 is three times asima's measured
//! maximum and twice the record's own distance from float64, and still two
//! orders below what a wrong weight, offset or stage order produces. In
//! fp16 the same amplification turns the half's rounding into deviations
//! of up to 8.5e-1 after layer 20 on that text, far outside the fp16
//! tolerance, which is why `PathOptions::measured` keeps the activations of
//! this width in fp32 (`encoder_bert.rs`).
//!
//! # The three label models
//!
//! Step 37 brought up sat-3l-sm (3 layers of width 768), the named-entity
//! model (12 layers of width 768, bf16 weights read from its checkpoint
//! archive) and the zero-shot classifier (24 layers of width 1 024, fp16
//! weights) on 2026-11-13; the test runs their encoders over the recorded
//! ids and leaves the head out, as the record does. Under the measured
//! options the two base-width models run in fp16 and their largest
//! deviations are 1.07e-2 after layer 2 of sat-3l-sm and 3.07e-2 after
//! layer 9 of the named-entity model, inside the fp16 tolerance; the
//! classifier runs in fp32 and its largest deviation is 4.30e-4 after
//! layer 16 on the 128-token pair, inside the fp32 tolerance.
//!
//! # The GTE path
//!
//! snowflake-arctic-embed-m-v2.0 (step 38: rotary positions, the packed
//! projection and the gated feed-forward block, `runtime/src/model/encoder_gte.rs`)
//! joined on 2026-11-13, its record made by the publisher's `GteModel`
//! with the `sdpa` attention and the padded path (`unpad_inputs` off). In
//! fp32 its largest deviation is 1.05e-5 through layer 8 on every text and
//! 3.98e-4 after layer 9 on the 127-token text e-011 (1.33e-4 after the
//! last), the same deep-layer growth as bge-m3's; under the measured
//! options (fp16) it is 1.10e-1 after layer 9 on that text, on an element
//! of magnitude above one, inside the fp16 tolerance by its relative term,
//! and 2.53e-2 at most on the two shorter texts. The rotation enters the
//! kernel in f32 (the angle `p · f_i` rounds to a float as the publisher's
//! code rounds it), which the per-level figures through layer 8 put below
//! the summation noise of the products.
//!
//! # The Qwen3 decoder path
//!
//! Qwen3-Embedding-0.6B (step 41: the pre-norm decoder with the causal
//! mask, grouped keys, the per-head norms and the fused gated feed-forward
//! block, `runtime/src/model/decoder_qwen3.rs`) joined on 2026-11-13, its
//! record made by the publisher's `Qwen3Model` in float32 with the `sdpa`
//! attention, one text at a time; level 0 of the record is the raw token
//! lookup and level 28 the state after the model's final norm, which is
//! what the path reports at those levels. In fp32 (the measured options:
//! width 1 024) its largest deviation is 6.2e-6 through layer 2 and then
//! a constant 4.88e-4 on the two short texts and 1.46e-3 on the 127-token
//! text e-011 from layer 3 to layer 27, and 1.83e-4 after the final norm:
//! the residual stream of this model carries a few elements of magnitude
//! in the thousands from layer 3 on, where one float ulp is 2.4e-4 to
//! 4.9e-4, so a deviation of one to three ulps on those elements is the
//! whole of it, and the relative term of the tolerance covers it a hundred
//! times over. The bf16 weights are read bit-exactly as the upper half of
//! a float, so no rounding of a weight enters.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use asima::error::Code;
use asima::gpu::Device;
use asima::gpu::routines::Precision;
use asima::json::Value;
use asima::model::encoder_bert::PathOptions;
use asima::model::{LoadOptions, Model};

const ABSOLUTE_TOLERANCE: f32 = 3e-3;
const RELATIVE_TOLERANCE: f32 = 1e-4;
const F16_ABSOLUTE_TOLERANCE: f32 = 1e-1;
const F16_RELATIVE_TOLERANCE: f32 = 1e-2;

/// The tolerance of a path with activations of `precision` (module header).
fn tolerance(precision: Precision) -> (f32, f32) {
    match precision {
        Precision::F32 => (ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE),
        Precision::F16 => (F16_ABSOLUTE_TOLERANCE, F16_RELATIVE_TOLERANCE),
    }
}

/// The path options `ASIMA_PATH` names, if set.
fn path_from_env() -> Option<PathOptions> {
    std::env::var("ASIMA_PATH").ok().map(|spec| PathOptions::parse(&spec).unwrap_or_else(|error| panic!("{error}")))
}

/// The workspace root, where `make` runs and the relative paths start.
fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("the crate lies in the workspace").to_path_buf()
}

/// The models directory `ASIMA_MODELS` names, read from the workspace root.
fn models_root() -> PathBuf {
    let root = PathBuf::from(std::env::var_os("ASIMA_MODELS").expect("ASIMA_MODELS names the models directory"));
    workspace_root().join(root)
}

/// The model directories to check: `ASIMA_MODEL`, or every directory under
/// `bench/reference` with a hidden-states record.
fn model_dirs(reference: &Path) -> (Vec<String>, bool) {
    if let Some(model) = std::env::var_os("ASIMA_MODEL") {
        return (vec![model.to_string_lossy().into_owned()], true);
    }
    let mut dirs: Vec<String> = std::fs::read_dir(reference)
        .unwrap_or_else(|error| panic!("{}: {error}", reference.display()))
        .map(|entry| entry.expect("an entry").path())
        .filter(|dir| dir.join("hidden-states.json").is_file())
        .map(|dir| dir.file_name().expect("a name").to_string_lossy().into_owned())
        .collect();
    dirs.sort();
    (dirs, false)
}

/// One text of the record.
struct Entry {
    request: String,
    index: u64,
    ids: Vec<u32>,
    /// The byte offset of the text's states in the data file.
    offset: usize,
    /// `[levels, tokens, width]`.
    shape: [usize; 3],
}

/// The record and its data file.
struct Record {
    texts: Vec<Entry>,
    data: Vec<u8>,
}

fn read_record(dir: &Path) -> Record {
    let path = dir.join("hidden-states.json");
    let record = Value::read_file(&path).unwrap_or_else(|error| panic!("{error}"));
    let field = |value: &Value, key: &str| -> Value {
        value.get(key).cloned().unwrap_or_else(|| panic!("{}: a text lacks `{key}`", path.display()))
    };
    let number = |value: &Value, key: &str| -> usize {
        field(value, key).as_u64().and_then(|value| usize::try_from(value).ok()).expect("a count")
    };
    let texts = record
        .get("texts")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{}: no `texts`", path.display()))
        .iter()
        .map(|text| {
            let ids = field(text, "ids")
                .as_array()
                .expect("an array of ids")
                .iter()
                .map(|id| id.as_u64().and_then(|id| u32::try_from(id).ok()).expect("an id"))
                .collect();
            let shape: Vec<usize> = field(text, "shape")
                .as_array()
                .expect("a shape")
                .iter()
                .map(|value| value.as_u64().and_then(|value| usize::try_from(value).ok()).expect("a dimension"))
                .collect();
            assert_eq!(shape.len(), 3, "{}: a shape of three dimensions", path.display());
            Entry {
                request: field(text, "request").as_str().expect("a request id").to_owned(),
                index: field(text, "index").as_u64().expect("an index"),
                ids,
                offset: number(text, "offset"),
                shape: [shape[0], shape[1], shape[2]],
            }
        })
        .collect();
    let data_file = record.get("data_file").and_then(Value::as_str).unwrap_or("hidden-states.bin");
    let data =
        std::fs::read(dir.join(data_file)).unwrap_or_else(|error| panic!("{}: {error}", dir.join(data_file).display()));
    Record { texts, data }
}

/// The reference's floats of `text` at `level`, little-endian f32.
fn reference_level(record: &Record, text: &Entry, level: usize) -> Vec<f32> {
    let [_, tokens, width] = text.shape;
    let count = tokens * width;
    let start = text.offset + level * count * 4;
    record.data[start..start + count * 4]
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

/// One deviation: its magnitude and its position.
#[derive(Clone, Copy)]
struct Deviation {
    magnitude: f32,
    token: usize,
    dimension: usize,
}

/// The largest deviation of `got` from `want`, and the first one outside
/// the tolerance `(absolute, relative)` when there is one.
fn compare(
    got: &[f32],
    want: &[f32],
    width: usize,
    (absolute, relative): (f32, f32),
) -> (Deviation, Option<Deviation>) {
    assert_eq!(got.len(), want.len(), "the level has the record's size");
    let mut largest = Deviation { magnitude: 0.0, token: 0, dimension: 0 };
    let mut first_outside = None;
    for (index, (got, want)) in got.iter().zip(want).enumerate() {
        let deviation = Deviation { magnitude: (got - want).abs(), token: index / width, dimension: index % width };
        if deviation.magnitude > largest.magnitude {
            largest = deviation;
        }
        if first_outside.is_none() && deviation.magnitude > absolute + relative * want.abs() {
            first_outside = Some(deviation);
        }
    }
    (largest, first_outside)
}

#[test]
#[ignore = "needs the downloaded models: ASIMA_MODELS=models cargo test --offline --release --test layers_exact -- --ignored"]
fn every_level_of_the_three_texts_equals_the_recorded_hidden_state() {
    let models = models_root();
    let reference = workspace_root().join("bench").join("reference");
    let (dirs, selected) = model_dirs(&reference);
    assert!(!dirs.is_empty(), "no hidden-states record under {}", reference.display());
    let mut failures = Vec::new();
    let mut compared_models = 0usize;
    for dir in &dirs {
        let device = Device::open().expect("a Metal device");
        let options = LoadOptions { path: path_from_env(), ..LoadOptions::default() };
        let model = match Model::load(&models.join(dir), device, &options) {
            Ok(model) => model,
            Err(error) if !selected && matches!(error.code(), Code::Unsupported | Code::Missing) => {
                println!("layers {dir}: skipped, {error}");
                continue;
            }
            Err(error) => panic!("{error}"),
        };
        let path = model.path();
        let (absolute, relative) = tolerance(path.options().activations);
        let record = read_record(&reference.join(dir));
        println!(
            "layers {dir}: loaded in {:.3} s with {}, {} texts; tolerance {absolute:e} + {relative:e} · |reference|",
            model.load_seconds(),
            path.options().describe(),
            record.texts.len()
        );
        let mut first_failure: Option<String> = None;
        let mut per_level_max = vec![0.0f32; 0];
        for text in &record.texts {
            let [levels, tokens, width] = text.shape;
            assert_eq!(
                tokens,
                text.ids.len(),
                "{dir}: the shape of {} {} agrees with its ids",
                text.request,
                text.index
            );
            assert_eq!(width, model.width(), "{dir}: the record's width is the model's");
            let states = model.hidden_states(&text.ids).unwrap_or_else(|error| panic!("{error}"));
            assert_eq!(states.len(), levels, "{dir}: the path has as many levels as the record");
            per_level_max.resize(levels, 0.0);
            let mut line =
                format!("layers {dir}: {} index {} ({tokens} tokens), max |Δ| per level:", text.request, text.index);
            for (level, got) in states.iter().enumerate() {
                let want = reference_level(&record, text, level);
                let (largest, outside) = compare(got, &want, width, (absolute, relative));
                per_level_max[level] = per_level_max[level].max(largest.magnitude);
                write!(line, " {level}:{:.2e}", largest.magnitude).expect("a string takes the write");
                if let (Some(deviation), None) = (outside, &first_failure) {
                    let name = if level == 0 { "the embedding".to_string() } else { format!("layer {level}") };
                    let at = deviation.token * width + deviation.dimension;
                    first_failure = Some(format!(
                        "{dir}: {} index {}: the first deviating level is {name}, at token {} dimension {}: asima {} against the reference {} (|Δ| = {:.3e}, tolerance {absolute:e} + {relative:e} · |reference|)",
                        text.request,
                        text.index,
                        deviation.token,
                        deviation.dimension,
                        got[at],
                        want[at],
                        deviation.magnitude
                    ));
                }
            }
            println!("{line}");
        }
        let summary: Vec<String> =
            per_level_max.iter().enumerate().map(|(level, max)| format!("{level}:{max:.2e}")).collect();
        println!("layers {dir}: max |Δ| over the three texts per level: {}", summary.join(" "));
        compared_models += 1;
        if let Some(failure) = first_failure {
            failures.push(failure);
        }
    }
    assert!(compared_models > 0, "no model could be loaded");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

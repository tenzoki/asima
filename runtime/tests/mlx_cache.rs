//! The quantised MLX file in the cache (companion plan
//! `261116-1028-plan-asirl-quantisation-cache-and-caller-gguf-v1.md`, step
//! 25): the recipe, the build loop and the streaming writer, reached through
//! `asirl::model::mlx_cached_file`, the entry the MLX model code of the
//! layer plan's step 21 will load from. A load of either generative family
//! is still refused as not yet supported (layer plan step 39), so these
//! tests call that function below the router.
//!
//! The tests that run by default build synthetic models written here, a
//! `qwen3_5` of two layers (one linear-attention, one full-attention) and a
//! `mistral3` of one, with random bf16 weights, and hold:
//!
//! - the header: every tensor the recipe names, in its order, type and
//!   shape, the vision tower and the multi-token-prediction head left out,
//!   the stamp in the metadata;
//! - the values: every nvfp4 tensor byte for byte the CPU reference of the
//!   own kernel (`asirl::gpu::reference::nvfp4_quantize`) at the amaxes of
//!   the fused pairs, every mxfp8 and affine tensor byte for byte
//!   `mlx_quantize` over the same bytes, the norms as `1 + w`, the float32
//!   norm rounded to bf16, the convolution in its channels-last shape;
//! - a second call is a hit;
//! - a member of a fused pair without its partner is refused naming both,
//!   before anything is written;
//! - a build interrupted after the second tensor leaves no file and no
//!   partial, and the next call builds the file anew;
//! - a build the budget's build term does not fit is refused before
//!   anything is written.
//!
//! The ignored test builds the 9B's `nvfp4mo_mxfp8` file into
//! `build/asirl-cache/` (it removes a file of the same key first, so that it
//! measures a build) and compares it with the harness's rung
//! `bench/vendor/mlx/qwen3.5-9b-nvfp4mo_mxfp8/` tensor for tensor under the
//! name mapping: the mxfp8 and bf16 tensors byte-equal, and for the nvfp4
//! tensors the share of identical blocks (scale and all 16 codes) and of
//! equal global scales, reported. It reports the build's duration, the
//! nvfp4 tensors' time apart, the file's size, and the build's reading
//! under the layer plan's build reading (the process's peak footprint,
//! `ri_lifetime_max_phys_footprint`, plus the largest range wrapped at
//! once), against 12 GiB; it needs 30 GiB free on the cache's volume.
//!
//! ```text
//! cargo test --offline --release --test mlx_cache
//! cargo test --offline --release --test mlx_cache -- --ignored --nocapture
//! ```

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use asirl::Code;
use asirl::cache::{Cache, CacheState, CachedFormat, Request, Stamp};
use asirl::config::ModelConfig;
use asirl::error::Error;
use asirl::gpu::reference::{self, bf16_to_f32, f32_to_bf16};
use asirl::gpu::routines::nvfp4::Nvfp4Shape;
use asirl::json::Value;
use asirl::mlx::cache_build::{MlxQuantisedFile, QUANTISER_VERSION};
use asirl::mlx::recipe::{NVFP4MO_MXFP8, Recipe, Scheme, Transform};
use asirl::mlx::{self, Array, Stream};
use asirl::model::{LoadOptions, mlx_cached_file};
use asirl::weights::Weights;
use asirl::weights::mmap::MappedFile;
use asirl::weights::safetensors::{Dtype, Header, Index};
use asirl::weights::safetensors_write::{Layout, TensorSpec, Writer};

/// The builds of this binary run one at a time: each opens the GPU and
/// MLX's default stream on its own thread.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("the crate lies in the workspace").to_path_buf()
}

/// `mlx.metallib` of the mlx-c build `runtime/foreign-libraries.json` names.
fn metallib() -> PathBuf {
    let list =
        Value::read_file(&workspace().join("runtime/foreign-libraries.json")).expect("the list of foreign libraries");
    let projects = list.get("projects").and_then(Value::as_array).expect("the list's projects");
    let mlxc = projects
        .iter()
        .find(|project| project.get("name").and_then(Value::as_str) == Some("mlx-c"))
        .expect("the list's mlx-c entry");
    workspace()
        .join(mlxc.get("build_dir").and_then(Value::as_str).expect("mlx-c's build_dir"))
        .join(mlx::SHADER_LIBRARY_FILE)
}

fn options(cache_dir: &Path) -> LoadOptions {
    LoadOptions { cache_dir: Some(cache_dir.to_path_buf()), shader_library: Some(metallib()), ..LoadOptions::default() }
}

/// A scratch directory of its own, emptied.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("asirl-mlx-cache-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("a scratch directory");
    dir
}

/// A deterministic stream of values.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 11
    }

    /// A value in `[-scale, scale)`, never exactly zero over a tensor.
    fn value(&mut self, scale: f32) -> f32 {
        ((self.next() % 2_000_001) as f32 / 1_000_000.0 - 1.0) * scale
    }
}

/// One synthetic tensor: name, type, shape.
type Synthetic = (String, Dtype, Vec<usize>);

/// Writes `config` and one `model.safetensors` of `tensors` filled with
/// random values into `dir`.
fn write_model(dir: &Path, config: &str, tensors: &[Synthetic], seed: u64) {
    fs::create_dir_all(dir).expect("the model directory");
    fs::write(dir.join("config.json"), config).expect("config.json");
    let specs: Vec<TensorSpec> =
        tensors.iter().map(|(name, dtype, shape)| TensorSpec::new(name.clone(), *dtype, shape.clone())).collect();
    let layout = Layout::new(specs, &[("format".to_string(), "pt".to_string())]).expect("a layout");
    let mut out = Vec::new();
    let mut writer = Writer::begin(&layout, &mut out).expect("the header");
    let mut random = Random(seed);
    for (name, dtype, shape) in tensors {
        let count: usize = shape.iter().product();
        let bytes: Vec<u8> = match dtype {
            Dtype::BF16 => (0..count).flat_map(|_| f32_to_bf16(random.value(0.5)).to_le_bytes()).collect(),
            Dtype::F32 => (0..count).flat_map(|_| random.value(2.0).to_le_bytes()).collect(),
            other => panic!("no synthetic {other}"),
        };
        writer.tensor(name, &bytes).expect("a tensor");
    }
    writer.finish().expect("the file");
    fs::write(dir.join("model.safetensors"), &out).expect("model.safetensors");
}

const QWEN_CONFIG: &str = r#"{"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
    "tie_word_embeddings": false, "text_config": {"hidden_size": 64, "num_hidden_layers": 2,
    "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32, "intermediate_size": 96,
    "vocab_size": 64, "max_position_embeddings": 256, "rms_norm_eps": 1e-06, "hidden_act": "silu",
    "attn_output_gate": true, "layer_types": ["linear_attention", "full_attention"],
    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16, "linear_num_key_heads": 2,
    "linear_num_value_heads": 2, "linear_value_head_dim": 16, "mlp_only_layers": [],
    "rope_parameters": {"mrope_interleaved": true, "mrope_section": [2, 1, 1], "rope_type": "default",
    "rope_theta": 10000000, "partial_rotary_factor": 0.25}}}"#;

/// The tensors of a `qwen3_5` of two layers, in the published names, with
/// a vision tensor and a multi-token-prediction tensor to be left out.
fn qwen_tensors() -> Vec<Synthetic> {
    let t = |name: &str, dtype: Dtype, shape: &[usize]| (name.to_string(), dtype, shape.to_vec());
    let mut tensors = vec![
        t("lm_head.weight", Dtype::BF16, &[64, 64]),
        t("model.language_model.embed_tokens.weight", Dtype::BF16, &[64, 64]),
        t("model.language_model.norm.weight", Dtype::BF16, &[64]),
        t("model.visual.blocks.0.attn.qkv.weight", Dtype::BF16, &[48, 16]),
        t("mtp.fc.weight", Dtype::BF16, &[64, 128]),
    ];
    for layer in 0..2 {
        let l = |rest: &str| format!("model.language_model.layers.{layer}.{rest}");
        tensors.push((l("input_layernorm.weight"), Dtype::BF16, vec![64]));
        tensors.push((l("post_attention_layernorm.weight"), Dtype::BF16, vec![64]));
        tensors.push((l("mlp.gate_proj.weight"), Dtype::BF16, vec![96, 64]));
        tensors.push((l("mlp.up_proj.weight"), Dtype::BF16, vec![96, 64]));
        tensors.push((l("mlp.down_proj.weight"), Dtype::BF16, vec![64, 96]));
    }
    let linear = |rest: &str| format!("model.language_model.layers.0.linear_attn.{rest}");
    tensors.extend([
        (linear("in_proj_qkv.weight"), Dtype::BF16, vec![96, 64]),
        (linear("in_proj_z.weight"), Dtype::BF16, vec![32, 64]),
        (linear("in_proj_a.weight"), Dtype::BF16, vec![2, 64]),
        (linear("in_proj_b.weight"), Dtype::BF16, vec![2, 64]),
        (linear("out_proj.weight"), Dtype::BF16, vec![64, 32]),
        (linear("conv1d.weight"), Dtype::BF16, vec![96, 1, 4]),
        (linear("A_log"), Dtype::F32, vec![2]),
        (linear("dt_bias"), Dtype::BF16, vec![2]),
        (linear("norm.weight"), Dtype::F32, vec![16]),
    ]);
    let full = |rest: &str| format!("model.language_model.layers.1.self_attn.{rest}");
    tensors.extend([
        (full("q_proj.weight"), Dtype::BF16, vec![128, 64]),
        (full("k_proj.weight"), Dtype::BF16, vec![32, 64]),
        (full("v_proj.weight"), Dtype::BF16, vec![32, 64]),
        (full("o_proj.weight"), Dtype::BF16, vec![64, 64]),
        (full("q_norm.weight"), Dtype::BF16, vec![32]),
        (full("k_norm.weight"), Dtype::BF16, vec![32]),
    ]);
    tensors
}

/// The cached file's tensors by name, with their bytes.
struct Opened {
    _file: MappedFile,
    header: Header,
    bytes: *const u8,
    length: usize,
}

impl Opened {
    fn open(path: &Path) -> Opened {
        let file = MappedFile::open(path).expect("the cached file maps");
        let header = Header::parse(file.bytes()).expect("the cached file's header");
        let (bytes, length) = (file.bytes().as_ptr(), file.len());
        Opened { _file: file, header, bytes, length }
    }

    fn tensor(&self, name: &str) -> &[u8] {
        let info = self.header.tensor(name).unwrap_or_else(|| panic!("the file holds {name}"));
        // SAFETY: the mapping lives as long as `self`, and the range lies in it.
        let all = unsafe { std::slice::from_raw_parts(self.bytes, self.length) };
        &all[self.header.data_start() + info.begin..self.header.data_start() + info.end]
    }
}

fn u16s(bytes: &[u8]) -> Vec<u16> {
    bytes.chunks_exact(2).map(|pair| u16::from_le_bytes([pair[0], pair[1]])).collect()
}

/// The bytes `mlx_quantize` writes for a bf16 matrix, in its result order.
fn mlx_reference(
    bytes: &[u8],
    rows: usize,
    columns: usize,
    mode: &std::ffi::CStr,
    group: u32,
    bits: u32,
) -> Vec<Vec<u8>> {
    let stream = Stream::default_gpu().expect("MLX's default stream");
    let weight = Array::from_bf16_bytes(bytes, &[rows, columns]).expect("the weight");
    let outputs = mlx::quantize(&weight, group, bits, mode, &stream).expect("mlx_quantize");
    outputs.iter().map(|array| array.bytes().expect("the result").to_vec()).collect()
}

/// Holds every tensor of the cached file at `path` to what the recipe
/// says it is, computed independently from the published `weights`.
fn check_values(path: &Path, weights: &Weights, recipe: &Recipe) {
    let opened = Opened::open(path);
    let names: Vec<&str> = opened.header.tensors().iter().map(|tensor| tensor.name.as_str()).collect();
    let expected: Vec<TensorSpec> = recipe.outputs();
    assert_eq!(names, expected.iter().map(|spec| spec.name.as_str()).collect::<Vec<_>>(), "the header's order");
    for spec in &expected {
        let info = opened.header.tensor(&spec.name).expect("named");
        assert_eq!((info.dtype, &info.shape), (spec.dtype, &spec.shape), "{}", spec.name);
    }
    // The amaxes of the CPU reference, with the pairs applied by hand.
    let own: BTreeMap<String, f32> = recipe
        .nvfp4()
        .map(|entry| {
            let weight = u16s(weights.tensor(&entry.source).expect("published").bytes());
            (entry.stem().to_owned(), reference::nvfp4_amax(&weight))
        })
        .collect();
    let amaxes = recipe.amaxes(&own).expect("the amaxes");
    for entry in recipe.entries() {
        let source = weights.tensor(&entry.source).expect("published");
        let stem = entry.stem();
        let (rows, columns) = entry.matrix();
        match entry.scheme {
            Scheme::Nvfp4 => {
                let shape = Nvfp4Shape { rows: rows as u32, columns: columns as u32 };
                let cpu = reference::nvfp4_quantize(&shape, &u16s(source.bytes()), amaxes[stem]);
                let codes: Vec<u8> = cpu.codes.iter().flat_map(|word| word.to_le_bytes()).collect();
                assert_eq!(opened.tensor(&format!("{stem}.weight")), codes.as_slice(), "{stem}: the codes");
                assert_eq!(opened.tensor(&format!("{stem}.scales")), cpu.scales.as_slice(), "{stem}: the scales");
                assert_eq!(
                    opened.tensor(&format!("{stem}.global_scale")),
                    cpu.global_scale.to_le_bytes(),
                    "{stem}: the global scale"
                );
            }
            Scheme::Mxfp8 | Scheme::Affine { .. } => {
                let (mode, group, bits) = match entry.scheme {
                    Scheme::Affine { bits, group } => (c"affine", group, bits),
                    _ => (c"mxfp8", 32, 8),
                };
                let reference = mlx_reference(source.bytes(), rows, columns, mode, group, bits);
                for (spec, bytes) in entry.outputs().iter().zip(&reference) {
                    assert_eq!(opened.tensor(&spec.name), bytes.as_slice(), "{}: mlx_quantize's bytes", spec.name);
                }
            }
            Scheme::Bf16(transform) => {
                let values: Vec<f32> = match source.dtype() {
                    Dtype::BF16 => u16s(source.bytes()).into_iter().map(bf16_to_f32).collect(),
                    _ => source
                        .bytes()
                        .chunks_exact(4)
                        .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                        .collect(),
                };
                let expected: Vec<u8> = values
                    .into_iter()
                    .flat_map(|value| {
                        f32_to_bf16(if transform == Transform::OffsetByOne { value + 1.0 } else { value }).to_le_bytes()
                    })
                    .collect();
                assert_eq!(opened.tensor(&entry.source), expected.as_slice(), "{}: the bf16 values", entry.source);
            }
            Scheme::Kept => assert_eq!(opened.tensor(&entry.source), source.bytes(), "{}", entry.source),
        }
    }
}

#[test]
fn a_synthetic_qwen3_5_is_built_as_the_recipe_says_and_a_second_call_hits() {
    let _serial = serial();
    let root = scratch("qwen");
    let dir = root.join("qwen3.5-synthetic");
    write_model(&dir, QWEN_CONFIG, &qwen_tensors(), 7);
    let cache_dir = root.join("cache");
    fs::create_dir_all(&cache_dir).expect("the cache directory");

    let first = mlx_cached_file(&dir, NVFP4MO_MXFP8, &options(&cache_dir)).unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(first.cached.state, CacheState::Built);
    let report = first.build.expect("a build report");
    assert!(report.largest_wrapped > 0 && report.tensors > 0);
    assert!(first.build_need.total() > 0);
    let name = first.cached.path.file_name().and_then(|name| name.to_str()).expect("a file name").to_owned();
    assert!(name.starts_with("qwen3.5-synthetic-nvfp4mo_mxfp8-") && name.ends_with(".safetensors"), "{name}");

    let weights = Weights::open(&dir).expect("the synthetic weights");
    let config = ModelConfig::read(&dir).expect("the configuration");
    let recipe = Recipe::for_model(&config, NVFP4MO_MXFP8, &weights).expect("the recipe");
    assert_eq!(recipe.dropped(), ["model.visual.blocks.0.attn.qkv.weight", "mtp.fc.weight"]);
    check_values(&first.cached.path, &weights, &recipe);

    let opened = Opened::open(&first.cached.path);
    let metadata: BTreeMap<&str, &str> =
        opened.header.metadata().iter().map(|(key, value)| (key.as_str(), value.as_str())).collect();
    assert_eq!(metadata.get("asirl.weights"), Some(&NVFP4MO_MXFP8));
    assert_eq!(metadata.get("asirl.quantiser_version"), Some(&QUANTISER_VERSION.to_string().as_str()));
    assert_eq!(metadata.get("asirl.source_files"), Some(&"[\"model.safetensors\"]"));
    assert_eq!(metadata.get("format"), Some(&"mlx"));
    // The pairs: gate and up share one global scale; in_proj_qkv and z are
    // exported at one.
    let scale = |stem: &str| opened.tensor(&format!("model.language_model.layers.0.{stem}.global_scale")).to_vec();
    assert_eq!(scale("mlp.gate_proj"), scale("mlp.up_proj"));
    assert_eq!(scale("linear_attn.in_proj_qkv"), scale("linear_attn.in_proj_z"));

    let second = mlx_cached_file(&dir, NVFP4MO_MXFP8, &options(&cache_dir)).unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(second.cached.state, CacheState::Hit);
    assert!(second.build.is_none());
    assert_eq!(second.cached.path, first.cached.path);
    fs::remove_dir_all(&root).expect("removed");
}

#[test]
fn a_synthetic_mistral3_is_built_affine_in_both_configurations() {
    let _serial = serial();
    let root = scratch("mistral");
    let dir = root.join("ministral-synthetic");
    let config = r#"{"architectures": ["Mistral3ForConditionalGeneration"], "model_type": "mistral3",
        "text_config": {"hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2,
        "num_key_value_heads": 1, "head_dim": 32, "intermediate_size": 128, "vocab_size": 64,
        "max_position_embeddings": 256, "rms_norm_eps": 1e-05, "hidden_act": "silu",
        "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0}}}"#;
    let l = |rest: &str| format!("language_model.model.layers.0.{rest}");
    let tensors: Vec<Synthetic> = vec![
        ("language_model.lm_head.weight".into(), Dtype::BF16, vec![64, 64]),
        ("language_model.model.embed_tokens.weight".into(), Dtype::BF16, vec![64, 64]),
        ("language_model.model.norm.weight".into(), Dtype::BF16, vec![64]),
        (l("input_layernorm.weight"), Dtype::BF16, vec![64]),
        (l("post_attention_layernorm.weight"), Dtype::BF16, vec![64]),
        (l("self_attn.q_proj.weight"), Dtype::BF16, vec![64, 64]),
        (l("self_attn.k_proj.weight"), Dtype::BF16, vec![32, 64]),
        (l("self_attn.v_proj.weight"), Dtype::BF16, vec![32, 64]),
        (l("self_attn.o_proj.weight"), Dtype::BF16, vec![64, 64]),
        (l("mlp.gate_proj.weight"), Dtype::BF16, vec![128, 64]),
        (l("mlp.up_proj.weight"), Dtype::BF16, vec![128, 64]),
        (l("mlp.down_proj.weight"), Dtype::BF16, vec![64, 128]),
        ("vision_tower.ln_pre.weight".into(), Dtype::BF16, vec![16]),
    ];
    write_model(&dir, config, &tensors, 11);
    let cache_dir = root.join("cache");
    fs::create_dir_all(&cache_dir).expect("the cache directory");
    let weights = Weights::open(&dir).expect("the synthetic weights");
    let model = ModelConfig::read(&dir).expect("the configuration");
    for configuration in ["q8_g64", "q4_g64"] {
        let built =
            mlx_cached_file(&dir, configuration, &options(&cache_dir)).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(built.cached.state, CacheState::Built, "{configuration}");
        let recipe = Recipe::for_model(&model, configuration, &weights).expect("the recipe");
        assert_eq!(recipe.dropped(), ["vision_tower.ln_pre.weight"]);
        check_values(&built.cached.path, &weights, &recipe);
    }
    let error = mlx_cached_file(&dir, NVFP4MO_MXFP8, &options(&cache_dir)).unwrap_err();
    assert_eq!(error.code(), Code::Unsupported);
    assert!(error.reason().contains("builds q8_g64, q4_g64"), "{error}");
    fs::remove_dir_all(&root).expect("removed");
}

#[test]
fn a_member_of_a_fused_pair_without_its_partner_is_refused_before_anything_is_written() {
    let _serial = serial();
    let root = scratch("pair");
    let dir = root.join("qwen3.5-unpaired");
    let tensors: Vec<Synthetic> = qwen_tensors()
        .into_iter()
        .filter(|(name, _, _)| name != "model.language_model.layers.0.linear_attn.in_proj_z.weight")
        .collect();
    write_model(&dir, QWEN_CONFIG, &tensors, 3);
    let cache_dir = root.join("cache");
    fs::create_dir_all(&cache_dir).expect("the cache directory");
    let error = mlx_cached_file(&dir, NVFP4MO_MXFP8, &options(&cache_dir)).unwrap_err();
    assert_eq!(error.code(), Code::Format);
    assert!(
        error.reason().contains("layers.0.linear_attn.in_proj_qkv.weight is a member of a fused pair")
            && error.reason().contains("layers.0.linear_attn.in_proj_z.weight is no nvfp4 tensor"),
        "{error}"
    );
    assert_eq!(fs::read_dir(&cache_dir).expect("the cache directory").count(), 0, "nothing is written");
    fs::remove_dir_all(&root).expect("removed");
}

#[test]
fn a_build_the_budget_does_not_fit_is_refused_before_anything_is_written() {
    let _serial = serial();
    let root = scratch("budget");
    let dir = root.join("qwen3.5-synthetic");
    write_model(&dir, QWEN_CONFIG, &qwen_tensors(), 5);
    let cache_dir = root.join("cache");
    fs::create_dir_all(&cache_dir).expect("the cache directory");
    let tight = LoadOptions { memory_limit: Some(1 << 30), ..options(&cache_dir) };
    let error = mlx_cached_file(&dir, NVFP4MO_MXFP8, &tight).unwrap_err();
    assert_eq!(error.code(), Code::Memory);
    assert!(error.reason().contains("the build of the cached MLX file does not fit the budget"), "{error}");
    let files = not_locks(&cache_dir);
    assert!(files.is_empty(), "only the lock: {files:?}");
    fs::remove_dir_all(&root).expect("removed");
}

/// The entries of `dir` other than the cache's lock files.
fn not_locks(dir: &Path) -> Vec<PathBuf> {
    fs::read_dir(dir)
        .expect("the cache directory")
        .map(|entry| entry.expect("an entry").path())
        .filter(|path| path.extension().and_then(|extension| extension.to_str()) != Some("lock"))
        .collect()
}

/// The MLX file's format with a writer that fails once the header and the
/// first `tensors` tensors are written.
struct Interrupted<'a> {
    inner: &'a MlxQuantisedFile<'a>,
    tensors: usize,
}

/// A writer that takes `left` bytes and then fails.
struct Limited<'a> {
    out: &'a mut dyn Write,
    left: usize,
}

impl Write for Limited<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if self.left == 0 {
            return Err(std::io::Error::other("the build is interrupted"));
        }
        let taken = buf.len().min(self.left);
        self.left -= taken;
        self.out.write(&buf[..taken])
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.out.flush()
    }
}

impl CachedFormat for Interrupted<'_> {
    fn extension(&self) -> &'static str {
        self.inner.extension()
    }

    fn format_version(&self) -> u32 {
        self.inner.format_version()
    }

    fn quantiser_version(&self) -> u32 {
        self.inner.quantiser_version()
    }

    fn total_len(&self, stamp: &Stamp) -> Result<u64, Error> {
        self.inner.total_len(stamp)
    }

    fn write(&self, stamp: &Stamp, out: &mut dyn Write) -> Result<(), Error> {
        let layout = self.inner.layout(stamp)?;
        let tensors: usize = layout.tensors().take(self.tensors).map(|spec| spec.byte_len().expect("a length")).sum();
        let mut limited = Limited { out, left: layout.header().len() + tensors };
        self.inner.write(stamp, &mut limited)
    }

    fn read_stamp(&self, path: &Path) -> Result<Stamp, Error> {
        self.inner.read_stamp(path)
    }
}

#[test]
fn a_build_interrupted_after_the_second_tensor_leaves_nothing_and_the_next_call_builds() {
    let _serial = serial();
    let root = scratch("interrupted");
    let dir = root.join("qwen3.5-synthetic");
    write_model(&dir, QWEN_CONFIG, &qwen_tensors(), 9);
    let cache_dir = root.join("cache");
    fs::create_dir_all(&cache_dir).expect("the cache directory");
    mlx::set_shader_library(Some(&metallib())).expect("the shader library");

    let weights = Weights::open(&dir).expect("the synthetic weights");
    let config = ModelConfig::read(&dir).expect("the configuration");
    let recipe = Recipe::for_model(&config, NVFP4MO_MXFP8, &weights).expect("the recipe");
    let format = MlxQuantisedFile::new(&weights, recipe);
    let sources: Vec<PathBuf> = weights.files().map(Path::to_path_buf).collect();
    let request = Request { model_name: "qwen3.5-synthetic", weights: NVFP4MO_MXFP8, source_files: &sources };
    let interrupted = Interrupted { inner: &format, tensors: 2 };
    let error = Cache::new(&cache_dir).open_or_build(&request, &interrupted).unwrap_err();
    assert_eq!(error.code(), Code::Io, "{error}");
    assert!(error.reason().contains("the build is interrupted"), "{error}");
    let files = not_locks(&cache_dir);
    assert!(files.is_empty(), "no file and no partial is left: {files:?}");

    let built = mlx_cached_file(&dir, NVFP4MO_MXFP8, &options(&cache_dir)).unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(built.cached.state, CacheState::Built);
    check_values(&built.cached.path, &weights, format.recipe());
    fs::remove_dir_all(&root).expect("removed");
}

// --- The 9B against the harness's rung --------------------------------------------

/// `struct rusage_info_v4` of `<sys/resource.h>`: the UUID and 35 counters;
/// `ri_lifetime_max_phys_footprint` is counter [`LIFETIME_MAX_PHYS_FOOTPRINT`]
/// (the order `bench/harness/readers.py` reads them in).
#[repr(C)]
struct RusageInfoV4 {
    uuid: [u8; 16],
    counters: [u64; 35],
}

const RUSAGE_INFO_V4: i32 = 4;
const LIFETIME_MAX_PHYS_FOOTPRINT: usize = 28;

unsafe extern "C" {
    fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut std::ffi::c_void) -> i32;
}

/// The peak footprint of this process since it started.
fn peak_footprint() -> u64 {
    let mut info = RusageInfoV4 { uuid: [0; 16], counters: [0; 35] };
    let pid = i32::try_from(std::process::id()).expect("a pid");
    // SAFETY: a struct of the system's layout for the flavour named.
    let status = unsafe { proc_pid_rusage(pid, RUSAGE_INFO_V4, (&raw mut info).cast()) };
    assert_eq!(status, 0, "proc_pid_rusage: {}", std::io::Error::last_os_error());
    let _ = info.uuid;
    info.counters[LIFETIME_MAX_PHYS_FOOTPRINT]
}

const GIB: f64 = (1u64 << 30) as f64;

/// The rung's name of a tensor of asirl's file.
fn rung_name(name: &str) -> String {
    if let Some(rest) = name.strip_prefix("model.language_model.") {
        format!("language_model.model.{rest}")
    } else {
        format!("language_model.{name}")
    }
}

/// The rung's shards, mapped, by tensor name.
struct Rung {
    files: Vec<(MappedFile, Header)>,
    map: BTreeMap<String, usize>,
}

impl Rung {
    fn open(dir: &Path) -> Rung {
        let index = Index::read(&dir.join("model.safetensors.index.json")).expect("the rung's index");
        let files = index
            .shards()
            .iter()
            .map(|name| {
                let file = MappedFile::open(&dir.join(name)).expect("a rung shard maps");
                let header = Header::parse(file.bytes()).expect("a rung shard's header");
                (file, header)
            })
            .collect();
        Rung { files, map: index.weight_map().iter().cloned().collect() }
    }

    fn tensor(&self, name: &str) -> Option<(Dtype, Vec<usize>, &[u8])> {
        let (file, header) = &self.files[*self.map.get(name)?];
        let info = header.tensor(name)?;
        let start = header.data_start();
        Some((info.dtype, info.shape.clone(), &file.bytes()[start + info.begin..start + info.end]))
    }
}

#[test]
#[ignore = "needs models/qwen3.5-9b, the harness's rung and 30 GiB free; run with --ignored"]
fn the_9b_is_built_into_the_cache_and_held_to_the_harness_rung() {
    let _serial = serial();
    let workspace = workspace();
    let dir = workspace.join("models/qwen3.5-9b");
    let rung_dir = workspace.join("bench/vendor/mlx/qwen3.5-9b-nvfp4mo_mxfp8");
    assert!(dir.join("model.safetensors.index.json").is_file(), "the 9B is fetched under {}", dir.display());
    assert!(rung_dir.join("model.safetensors.index.json").is_file(), "the rung lies under {}", rung_dir.display());
    let cache_dir = workspace.join("build/asirl-cache");
    fs::create_dir_all(&cache_dir).expect("build/asirl-cache");
    let free = asirl::cache::available_bytes(&cache_dir).expect("the free space");
    assert!(free >= 30 << 30, "{:.1} GiB free on the cache's volume, and the step needs 30", free as f64 / GIB);
    // The test measures a build: a file of this key built before is removed.
    for entry in fs::read_dir(&cache_dir).expect("the cache directory") {
        let path = entry.expect("an entry").path();
        let name = path.file_name().and_then(|name| name.to_str()).unwrap_or_default().to_owned();
        if name.starts_with("qwen3.5-9b-nvfp4mo_mxfp8-") && name.ends_with(".safetensors") {
            fs::remove_file(&path).expect("the earlier file removed");
        }
    }

    let started = Instant::now();
    let built = mlx_cached_file(&dir, NVFP4MO_MXFP8, &options(&cache_dir)).unwrap_or_else(|error| panic!("{error}"));
    let call_seconds = started.elapsed().as_secs_f64();
    let footprint = peak_footprint();
    assert_eq!(built.cached.state, CacheState::Built);
    let report = built.build.expect("a build report");
    let reading = footprint + report.largest_wrapped as u64;
    let size = fs::metadata(&built.cached.path).expect("the file").len();
    println!(
        "build: {} ({:.2} GiB), {} tensors; the call {call_seconds:.1} s (source hash, build, sync), the cache's build {:.1} s, the loop {:.1} s: amax pass {:.1} s, nvfp4 tensors {:.1} s ({:.1} s on the GPU), mxfp8 tensors {:.1} s",
        built.cached.path.display(),
        size as f64 / GIB,
        report.tensors,
        built.cached.build_seconds.unwrap_or(0.0),
        report.seconds,
        report.amax_seconds,
        report.nvfp4_seconds,
        report.nvfp4_gpu_seconds,
        report.mlx_seconds
    );
    println!(
        "build reading: peak footprint {footprint} + largest wrapped range {} = {reading} bytes ({:.2} GiB) against 12 GiB; the build term admitted {} bytes ({:.2} GiB)",
        report.largest_wrapped,
        reading as f64 / GIB,
        built.build_need.total(),
        built.build_need.total() as f64 / GIB
    );

    let differing = compare_with_rung(&built.cached.path, &dir, &rung_dir);
    assert!(differing.is_empty(), "the mxfp8 and bf16 tensors are byte-equal to the rung: {differing:?}");
    assert!(reading as f64 <= 12.0 * GIB, "the build's reading {:.2} GiB exceeds 12 GiB", reading as f64 / GIB);
}

/// Compares the cached file at `path` with the rung under `rung_dir`
/// tensor for tensor under the name mapping, prints the counts, and returns
/// the names of the mxfp8, bf16 and kept tensors that differ.
fn compare_with_rung(path: &Path, dir: &Path, rung_dir: &Path) -> Vec<String> {
    let weights = Weights::open(dir).expect("the 9B's weights");
    let config = ModelConfig::read(dir).expect("the 9B's configuration");
    let recipe = Recipe::for_model(&config, NVFP4MO_MXFP8, &weights).expect("the recipe");
    let opened = Opened::open(path);
    let rung = Rung::open(rung_dir);
    let asirl_names: Vec<String> = opened.header.tensors().iter().map(|tensor| rung_name(&tensor.name)).collect();
    let mut rung_names: Vec<&String> = rung.map.keys().collect();
    rung_names.sort();
    let mut mapped = asirl_names.iter().collect::<Vec<_>>();
    mapped.sort();
    assert_eq!(mapped, rung_names, "the file and the rung hold the same tensors under the name mapping");

    let (mut equal, mut differing) = (BTreeMap::<&str, usize>::new(), Vec::new());
    let (mut nvfp4_tensors, mut global_equal, mut minimum, mut sum) = (0usize, 0usize, 1.0f64, 0.0f64);
    for entry in recipe.entries() {
        let stem = entry.stem();
        let kind = match entry.scheme {
            Scheme::Mxfp8 => "mxfp8",
            Scheme::Bf16(_) | Scheme::Kept => "bf16 and kept",
            Scheme::Nvfp4 => {
                let ours = (opened.tensor(&format!("{stem}.weight")), opened.tensor(&format!("{stem}.scales")));
                let theirs = (
                    rung.tensor(&rung_name(&format!("{stem}.weight"))).expect("the rung's codes").2,
                    rung.tensor(&rung_name(&format!("{stem}.scales"))).expect("the rung's scales").2,
                );
                let blocks = ours.1.len();
                let identical = (0..blocks)
                    .filter(|&block| {
                        ours.1[block] == theirs.1[block]
                            && ours.0[block * 8..block * 8 + 8] == theirs.0[block * 8..block * 8 + 8]
                    })
                    .count();
                let share = identical as f64 / blocks as f64;
                minimum = minimum.min(share);
                sum += share;
                nvfp4_tensors += 1;
                let global = opened.tensor(&format!("{stem}.global_scale"))
                    == rung.tensor(&rung_name(&format!("{stem}.global_scale"))).expect("the rung's global scale").2;
                global_equal += usize::from(global);
                if share < 1.0 || !global {
                    println!(
                        "nvfp4 {stem}: {identical} of {blocks} blocks identical ({share:.6}), global scale equal: {global}"
                    );
                }
                continue;
            }
            Scheme::Affine { .. } => "affine",
        };
        for spec in entry.outputs() {
            let (dtype, shape, bytes) = rung.tensor(&rung_name(&spec.name)).expect("the rung holds it");
            if (dtype, shape.as_slice(), bytes) == (spec.dtype, spec.shape.as_slice(), opened.tensor(&spec.name)) {
                *equal.entry(kind).or_default() += 1;
            } else {
                differing.push(spec.name.clone());
            }
        }
    }
    println!("byte-equal to the rung: {equal:?}; differing: {} {differing:?}", differing.len());
    println!(
        "nvfp4: {nvfp4_tensors} tensors, identical blocks minimum {minimum:.6}, mean {:.6}; global scales equal {global_equal} of {nvfp4_tensors}",
        sum / nvfp4_tensors.max(1) as f64
    );
    differing
}

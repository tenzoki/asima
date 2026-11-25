//! A GGUF file a caller brings (companion plan
//! `261116-1028-plan-asirl-quantisation-cache-and-caller-gguf-v1.md`, step
//! 27; spec C5.5, C5.6, C5.7, C4, C9): a path ending in `.gguf`, its kind
//! read from its own header by asirl's reader, loaded over llama.cpp as it
//! is beside the model's `tokenizer.json` and, for a generative file, its
//! `chat_template.jinja`.
//!
//! The fixtures are written here with the runtime's own GGUF writer
//! (`asirl::gguf::Plan`, layer plan step 10) into a scratch directory under
//! the system's temporary directory, and removed: two small synthetic
//! `qwen3` models with random float32 weights, an embedder (its header names
//! mean pooling) and a decoder (it names none), never a foreign file and
//! never a model of the set. Their header carries no vocabulary
//! (`tokenizer.ggml.model` `none`, llama.cpp's form for a file without one,
//! with `qwen3.vocab_size` the token table's rows), and the decoder's header
//! carries a `tokenizer.chat_template` that asirl must not read. Beside them
//! lie a byte-level BPE `tokenizer.json` in the shape of the Qwen files and,
//! for the decoder, `chat_template.jinja` and `tokenizer_config.json` naming
//! the end token. The tests hold:
//!
//! - a missing `tokenizer.json` is refused naming it and the directory;
//! - a generative file without its template is refused naming the template,
//!   though its header carries one;
//! - an embedder without a template loads;
//! - both load with their files beside them, over llama.cpp, routed as a
//!   file, with the cache unused and nothing written to the cache directory
//!   the load names; the embedder returns unit vectors of the header's
//!   width; the decoder generates through the generation loop at
//!   temperature 0 the same text twice, and its greedy ids through the two
//!   decoder calls are the same twice;
//! - the C interface loads the decoder and reports its kind, backend and
//!   route;
//! - a header whose need exceeds a small `memory_limit` is refused by the
//!   budget's first check, before libllama is called;
//! - an override to `mlx` is refused.
//!
//! ```text
//! cargo test --offline --release --test gguf_caller
//! ```

use std::ffi::{CStr, CString};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use asirl::Code;
use asirl::cache::CacheState;
use asirl::capi;
use asirl::gguf::{GgmlType, Plan, TensorSpec, Value};
use asirl::gpu::Device;
use asirl::model::{Backend, LoadOptions, Model, is_generative};
use asirl::pipeline::EmbedOptions;
use asirl::pipeline::generate::{GenerateOptions, Prompt, prompt_ids};
use asirl::route::{GGUF_WEIGHTS, Reason};
use asirl::template::Message;
use asirl::tokenizer::split_patterns::QWEN2_PATTERN;

/// The fixtures' dimensions: two layers of width 128, two query heads and
/// one key-value head of 64, a feed-forward width of 192, the 32 ids of the
/// tokenizer below, and a context of 256.
const LAYERS: u64 = 2;
const WIDTH: u64 = 128;
const HEADS: u64 = 2;
const KV_HEADS: u64 = 1;
const HEAD_DIM: u64 = 64;
const FFN: u64 = 192;
const VOCAB: u64 = 32;
const CONTEXT: u64 = 256;

/// `LLAMA_POOLING_TYPE_MEAN`.
const POOLING_MEAN: u32 = 1;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("asirl-gguf-caller-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("a scratch directory");
    dir
}

/// A deterministic stream of values.
struct Random(u64);

impl Random {
    fn value(&mut self, scale: f32) -> f32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) % 2_000_001) as f32 / 1_000_000.0 * scale - scale
    }
}

/// The tensors of a `qwen3` of [`LAYERS`] layers in GGUF names and ggml's
/// order of dimensions, innermost first, all float32.
fn tensors() -> Vec<TensorSpec> {
    let t = |name: String, dims: &[u64]| TensorSpec { name, dims: dims.to_vec(), ty: GgmlType::F32 };
    let mut tensors =
        vec![t("token_embd.weight".to_owned(), &[WIDTH, VOCAB]), t("output_norm.weight".to_owned(), &[WIDTH])];
    for layer in 0..LAYERS {
        let l = |rest: &str| format!("blk.{layer}.{rest}");
        tensors.extend([
            t(l("attn_norm.weight"), &[WIDTH]),
            t(l("attn_q.weight"), &[WIDTH, HEADS * HEAD_DIM]),
            t(l("attn_k.weight"), &[WIDTH, KV_HEADS * HEAD_DIM]),
            t(l("attn_v.weight"), &[WIDTH, KV_HEADS * HEAD_DIM]),
            t(l("attn_output.weight"), &[HEADS * HEAD_DIM, WIDTH]),
            t(l("attn_q_norm.weight"), &[HEAD_DIM]),
            t(l("attn_k_norm.weight"), &[HEAD_DIM]),
            t(l("ffn_norm.weight"), &[WIDTH]),
            t(l("ffn_gate.weight"), &[WIDTH, FFN]),
            t(l("ffn_up.weight"), &[WIDTH, FFN]),
            t(l("ffn_down.weight"), &[FFN, WIDTH]),
        ]);
    }
    tensors
}

/// Writes the GGUF of a synthetic `qwen3` to `path`: an embedder of mean
/// pooling where `pooling` is set, a decoder otherwise, whose header then
/// carries a chat template asirl must not read. The norms are 1, every other
/// weight random.
fn write_gguf(path: &Path, pooling: Option<u32>, seed: u64) {
    let u32_value = |value: u64| Value::U32(u32::try_from(value).expect("small"));
    let mut metadata = vec![
        ("general.architecture".to_owned(), Value::String("qwen3".to_owned())),
        ("general.type".to_owned(), Value::String("model".to_owned())),
        ("general.name".to_owned(), Value::String("synthetic".to_owned())),
        ("qwen3.block_count".to_owned(), u32_value(LAYERS)),
        ("qwen3.context_length".to_owned(), u32_value(CONTEXT)),
        ("qwen3.embedding_length".to_owned(), u32_value(WIDTH)),
        ("qwen3.feed_forward_length".to_owned(), u32_value(FFN)),
        ("qwen3.attention.head_count".to_owned(), u32_value(HEADS)),
        ("qwen3.attention.head_count_kv".to_owned(), u32_value(KV_HEADS)),
        ("qwen3.rope.freq_base".to_owned(), Value::F32(1_000_000.0)),
        ("qwen3.attention.layer_norm_rms_epsilon".to_owned(), Value::F32(1e-6)),
        ("qwen3.attention.key_length".to_owned(), u32_value(HEAD_DIM)),
        ("qwen3.attention.value_length".to_owned(), u32_value(HEAD_DIM)),
        ("general.file_type".to_owned(), Value::U32(0)),
        ("qwen3.vocab_size".to_owned(), u32_value(VOCAB)),
        ("tokenizer.ggml.model".to_owned(), Value::String("none".to_owned())),
    ];
    match pooling {
        Some(pooling) => metadata.push(("qwen3.pooling_type".to_owned(), Value::U32(pooling))),
        None => metadata.push((
            "tokenizer.chat_template".to_owned(),
            Value::String("{{ 'the GGUF template, which asirl never reads' }}".to_owned()),
        )),
    }
    let plan = Plan::new(metadata, tensors()).expect("a plan");
    let mut random = Random(seed);
    let mut out = fs::File::create(path).expect("the GGUF file");
    plan.write(&mut out, |_, spec, sink| {
        let count = usize::try_from(spec.dims.iter().product::<u64>()).expect("small");
        let norm = spec.name.ends_with("norm.weight");
        let bytes: Vec<u8> =
            (0..count).flat_map(|_| if norm { 1.0f32 } else { random.value(0.08) }.to_le_bytes()).collect();
        sink.write_all(&bytes).map_err(asirl::gguf::write_error)
    })
    .expect("written");
    out.flush().expect("flushed");
}

/// A byte-level BPE `tokenizer.json` in the shape of the Qwen files (the
/// fixture of `runtime/src/tokenizer/mod.rs`): 29 vocabulary entries and
/// three added tokens, ids 0 to 31.
fn tokenizer_json() -> String {
    let vocab = [
        "!",
        "H",
        "e",
        "l",
        "o",
        "w",
        "r",
        "d",
        "1",
        "2",
        "\u{120}",
        "\u{10A}",
        "\u{C3}",
        "\u{A9}",
        "He",
        "Hel",
        "Hell",
        "Hello",
        "\u{120}w",
        "\u{120}wo",
        "\u{120}wor",
        "\u{120}worl",
        "\u{120}world",
        "\u{120}\u{120}",
        "'",
        "s",
        "'s",
        "\u{C3}\u{A9}",
        "\u{120}\u{C3}\u{A9}",
    ];
    let vocab: Vec<String> = vocab.iter().enumerate().map(|(id, token)| format!("\"{token}\": {id}")).collect();
    let merges = [
        ["H", "e"],
        ["He", "l"],
        ["Hel", "l"],
        ["Hell", "o"],
        ["\u{120}", "w"],
        ["\u{120}w", "o"],
        ["\u{120}wo", "r"],
        ["\u{120}wor", "l"],
        ["\u{120}worl", "d"],
        ["\u{120}", "\u{120}"],
        ["'", "s"],
        ["\u{C3}", "\u{A9}"],
        ["\u{120}", "\u{C3}\u{A9}"],
    ];
    let merges: Vec<String> = merges.iter().map(|[a, b]| format!("[\"{a}\", \"{b}\"]")).collect();
    let post = r#"{"type": "Sequence", "processors": [{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}, {"type": "TemplateProcessing", "single": [{"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}}], "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 0}}, {"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}}], "special_tokens": {"<|endoftext|>": {"id": "<|endoftext|>", "ids": [29], "tokens": ["<|endoftext|>"]}}}]}"#;
    format!(
        r#"{{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {{"id": 29, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
    {{"id": 30, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
    {{"id": 31, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}}
  ],
  "normalizer": {{"type": "NFC"}},
  "pre_tokenizer": {{"type": "Sequence", "pretokenizers": [{{"type": "Split", "pattern": {{"Regex": "{pattern}"}}, "behavior": "Isolated", "invert": false}}, {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}}]}},
  "post_processor": {post},
  "decoder": {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}},
  "model": {{"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "", "end_of_word_suffix": "", "fuse_unk": false, "byte_fallback": false, "ignore_merges": false, "vocab": {{{}}}, "merges": [{}]}}
}}"#,
        vocab.join(", "),
        merges.join(", "),
        pattern = QWEN2_PATTERN.replace('\\', "\\\\"),
    )
}

/// The decoder's template, read by asirl's interpreter.
const TEMPLATE: &str = "{% for message in messages %}<|im_start|>{{ message.content }}<|endoftext|>{% endfor %}{% if add_generation_prompt %}<|im_start|>{% endif %}";

/// The files of a fixture: the embedder and the decoder in one directory,
/// with the files beside them that `with_template` and `with_tokenizer`
/// name, and an empty cache directory apart.
struct Fixture {
    root: PathBuf,
    dir: PathBuf,
    embedder: PathBuf,
    decoder: PathBuf,
    cache: PathBuf,
}

impl Fixture {
    fn new(name: &str, with_tokenizer: bool, with_template: bool) -> Fixture {
        let root = scratch(name);
        let dir = root.join("model");
        let cache = root.join("cache");
        fs::create_dir_all(&dir).expect("the model directory");
        fs::create_dir_all(&cache).expect("the cache directory");
        let embedder = dir.join("embedder.gguf");
        let decoder = dir.join("decoder.gguf");
        write_gguf(&embedder, Some(POOLING_MEAN), 3);
        write_gguf(&decoder, None, 7);
        if with_tokenizer {
            fs::write(dir.join("tokenizer.json"), tokenizer_json()).expect("tokenizer.json");
        }
        if with_template {
            fs::write(dir.join("chat_template.jinja"), TEMPLATE).expect("chat_template.jinja");
            fs::write(dir.join("tokenizer_config.json"), r#"{"eos_token": "<|endoftext|>"}"#)
                .expect("tokenizer_config.json");
        }
        Fixture { root, dir, embedder, decoder, cache }
    }

    fn options(&self) -> LoadOptions {
        LoadOptions { cache_dir: Some(self.cache.clone()), ..LoadOptions::default() }
    }

    /// Asserts that nothing was written into the cache directory.
    fn cache_untouched(&self) {
        let entries: Vec<PathBuf> =
            fs::read_dir(&self.cache).expect("the cache").map(|e| e.expect("an entry").path()).collect();
        assert!(entries.is_empty(), "nothing is written to the cache for a caller's file: {entries:?}");
    }
}

/// Loads `file` on the default GPU.
fn load(file: &Path, options: &LoadOptions) -> Result<Model, asirl::Error> {
    Model::load(file, Device::open().expect("a Metal device"), options)
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[test]
fn a_missing_tokenizer_is_refused_naming_it_and_the_directory() {
    let fixture = Fixture::new("no-tokenizer", false, true);
    for file in [&fixture.embedder, &fixture.decoder] {
        let error = load(file, &fixture.options()).unwrap_err();
        assert_eq!(error.code(), Code::Missing, "{error}");
        assert!(error.reason().contains("tokenizer.json"), "{error}");
        assert!(error.reason().contains(&fixture.dir.display().to_string()), "the directory: {error}");
        assert_eq!(error.file(), Some(fixture.dir.join("tokenizer.json").as_path()));
    }
    fixture.cache_untouched();
}

#[test]
fn a_generative_file_without_its_template_is_refused_naming_the_template() {
    let fixture = Fixture::new("no-template", true, false);
    let error = load(&fixture.decoder, &fixture.options()).unwrap_err();
    assert_eq!(error.code(), Code::Missing, "{error}");
    let template = fixture.dir.join("chat_template.jinja");
    assert!(error.reason().contains(&template.display().to_string()), "the template and its directory: {error}");
    assert_eq!(error.file(), Some(template.as_path()));
    // The embedder needs no template.
    let embedder = load(&fixture.embedder, &fixture.options()).unwrap_or_else(|error| panic!("{error}"));
    assert!(!is_generative(embedder.config()));
    fixture.cache_untouched();
}

#[test]
fn the_embedder_loads_beside_its_tokenizer_and_returns_unit_vectors_of_the_header_width() {
    let fixture = Fixture::new("embedder", true, false);
    let model = load(&fixture.embedder, &fixture.options()).unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(
        (model.backend(), model.reason(), model.weights_name()),
        (Backend::LlamaCpp, Some(Reason::File), GGUF_WEIGHTS)
    );
    assert_eq!(model.cache_state(), CacheState::Unused);
    assert_eq!(model.cache_build_seconds(), None);
    assert_eq!(model.config().model_type, "qwen3");
    assert_eq!(model.width(), WIDTH as usize);
    let texts = ["Hello world!", "Hello", "'s world"];
    let result = model.embed(&texts, &EmbedOptions::default()).unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(result.dimension, WIDTH as usize);
    assert_eq!(result.embeddings.len(), texts.len());
    for embedding in &result.embeddings {
        assert_eq!(embedding.vector.len(), WIDTH as usize);
        let norm: f64 = embedding.vector.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "unit length: {norm}");
    }
    assert_ne!(result.embeddings[0].vector, result.embeddings[1].vector, "two texts, two vectors");
    let again = model.embed(&texts, &EmbedOptions::default()).unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(again, result, "the same texts give the same vectors");
    // A generative call is refused on the embedder, naming the call it takes.
    let error = model.score(&[1, 2, 3]).unwrap_err();
    assert_eq!(error.code(), Code::Argument, "{error}");
    fixture.cache_untouched();
}

#[test]
fn the_decoder_loads_beside_its_tokenizer_and_template_and_generates_the_same_ids_twice() {
    let fixture = Fixture::new("decoder", true, true);
    let model = load(&fixture.decoder, &fixture.options()).unwrap_or_else(|error| panic!("{error}"));
    assert!(is_generative(model.config()));
    assert_eq!(
        (model.backend(), model.reason(), model.weights_name()),
        (Backend::LlamaCpp, Some(Reason::File), GGUF_WEIGHTS)
    );
    assert_eq!(model.cache_state(), CacheState::Unused);
    assert_eq!(model.chat().expect("a chat setup").end_ids(), [29], "the end token of tokenizer_config.json");
    let messages = [Message { role: "user".to_owned(), content: "Hello world!".to_owned(), reasoning_content: None }];
    let prompt = Prompt::Chat { messages: &messages, variables: &[] };
    let ids = prompt_ids(&model, prompt).unwrap_or_else(|error| panic!("{error}"));
    // asirl's template and tokenizer, not the GGUF's: <|im_start|>, the
    // text's ids, <|endoftext|>, then the generation prompt's <|im_start|>.
    assert_eq!(ids, [30, 17, 22, 0, 29, 30], "the ids of asirl's own rendering");

    let options = GenerateOptions { max_tokens: Some(6), ignore_end_token: true, ..GenerateOptions::default() };
    let first = model.generate(prompt, &options).unwrap_or_else(|error| panic!("{error}"));
    let second = model.generate(prompt, &options).unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(first, second, "temperature 0 generates the same twice");
    assert_eq!((first.prompt_tokens, first.tokens), (ids.len(), 6));

    // The greedy ids through the decoder's two calls, twice.
    let decoder = model.decoder().expect("a decoder");
    let greedy = || {
        let mut next = *decoder.prompt(&ids).unwrap_or_else(|error| panic!("{error}")).last().expect("a pick");
        let mut picked = vec![next];
        for _ in 1..6 {
            let scores = decoder.step(next).unwrap_or_else(|error| panic!("{error}"));
            assert_eq!(scores.len(), VOCAB as usize);
            next = (0..scores.len()).fold(0, |best, id| if scores[id] > scores[best] { id } else { best }) as u32;
            picked.push(next);
        }
        picked
    };
    let once = greedy();
    assert_eq!(greedy(), once, "the same ids twice");
    assert_eq!(model.score(&ids).unwrap(), model.score(&ids).unwrap());
    // An encoder call is refused on the decoder.
    assert_eq!(model.embed(&["Hello"], &EmbedOptions::default()).unwrap_err().code(), Code::Argument);
    fixture.cache_untouched();
}

#[test]
fn the_c_interface_loads_a_caller_gguf_and_reports_its_kind_backend_and_route() {
    let fixture = Fixture::new("capi", true, true);
    let path = CString::new(fixture.decoder.to_str().expect("UTF-8")).expect("no NUL");
    let cache = CString::new(fixture.cache.to_str().expect("UTF-8")).expect("no NUL");
    let options = capi::asirl_load_options { cache_dir: cache.as_ptr(), ..capi::asirl_load_options::default() };
    let mut model = std::ptr::null_mut();
    let mut error = std::ptr::null_mut();
    // SAFETY: NUL-terminated strings that outlive the call, valid out pointers.
    let status = unsafe { capi::asirl_model_load(path.as_ptr(), &raw const options, &raw mut model, &raw mut error) };
    if status != 0 {
        // SAFETY: the error the failed call handed out.
        let message = unsafe { CStr::from_ptr(capi::asirl_error_message(error)) }.to_string_lossy().into_owned();
        // SAFETY: released once.
        unsafe { capi::asirl_error_free(error) };
        panic!("the load failed: {message}");
    }
    let mut reason = 0;
    // SAFETY: a model the load handed out, released once at the end.
    unsafe {
        assert_eq!(capi::asirl_model_kind(model), capi::ASIRL_KIND_GENERATE);
        assert_eq!(capi::asirl_model_backend(model, &raw mut reason), capi::ASIRL_BACKEND_LLAMACPP);
        assert_eq!(reason, capi::ASIRL_ROUTE_FILE);
        assert_eq!(capi::asirl_model_cache_state(model), capi::ASIRL_CACHE_UNUSED);
        capi::asirl_model_release(model);
    }
    fixture.cache_untouched();
}

#[test]
fn a_header_whose_need_exceeds_the_memory_limit_is_refused_before_libllama_is_called() {
    let fixture = Fixture::new("budget", true, true);
    let tight = LoadOptions { memory_limit: Some(64 << 20), ..fixture.options() };
    for file in [&fixture.embedder, &fixture.decoder] {
        let error = load(file, &tight).unwrap_err();
        assert_eq!(error.code(), Code::Memory, "{error}");
        assert!(error.reason().contains("on the llamacpp path") && error.reason().contains("is available"), "{error}");
        // The first check refused it: no context exists, so no buffer the
        // library reported is in the reason, and nothing it logged.
        assert!(!error.reason().contains("llama.cpp reported") && !error.reason().contains("llama.cpp:"), "{error}");
    }
    fixture.cache_untouched();
}

#[test]
fn an_override_to_another_backend_is_refused() {
    let fixture = Fixture::new("override", true, true);
    for backend in [Backend::Mlx, Backend::Own] {
        let options = LoadOptions { backend: Some(backend), ..fixture.options() };
        let error = load(&fixture.decoder, &options).unwrap_err();
        assert_eq!(error.code(), Code::Unsupported, "{error}");
        assert!(error.reason().contains(backend.name()) && error.reason().contains("llamacpp alone"), "{error}");
        assert_eq!(error.file(), Some(fixture.decoder.as_path()));
    }
    let named = LoadOptions { backend: Some(Backend::LlamaCpp), ..fixture.options() };
    let model = load(&fixture.embedder, &named).unwrap_or_else(|error| panic!("{error}"));
    assert_eq!((model.backend(), model.reason()), (Backend::LlamaCpp, Some(Reason::Override)));
    fixture.cache_untouched();
}

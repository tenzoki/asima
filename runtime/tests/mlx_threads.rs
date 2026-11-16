//! The thread test of the MLX path (issue
//! `261114-1630-the-mlx-path-binds-its-stream-to-the-loading-thread-so-a-run-on-another-os-thread-fails-with-no-stream-in-current-thread.md`):
//! the C interface promises its caller no thread, so a model loaded on one
//! OS thread has to run on any other. In MLX 0.32.4 a stream is bound to the
//! thread that created it (`asirl::mlx`, `# Streams and threads`), and the
//! path takes a thread-unsafe stream, registered for every thread, instead
//! of the thread's default stream (`asirl::mlx::encoder_bert_mlx`,
//! `# Threads`). Three tests, in that order of evidence:
//!
//! 1. The affinity as MLX has it: an operation scheduled on one thread's
//!    default stream and evaluated on another fails with MLX's "There is no
//!    Stream(gpu, n) in current thread", arriving as an [`Error`] of
//!    [`Code::Gpu`] and not as an exit. This is the control the fix rests
//!    on; a later MLX that lifts the affinity turns it red and says so.
//! 2. The stream the path takes: the forward's two kernels (`addmm`,
//!    `fast_layer_norm`) scheduled on a thread-unsafe stream made on one
//!    thread evaluate on two others, with the numbers of the first.
//! 3. The path itself: multilingual-e5-base loaded through `Model::load` on
//!    one thread with the MLX backend, its first embedding call made on a
//!    second thread, as the Go runner's goroutine may do, and a third
//!    thread's call returning the same vectors. In every test the creating
//!    thread lives on while the others run, for the reason
//!    [`created_then_used_elsewhere`] gives. Needs the model under
//!    `ASIRL_MODELS` and skips, naming the reason, when the variable is unset
//!    or the model is not fetched; `make test` does not set the variable for
//!    this test, so it is run by hand, in release, for the load's sake:
//!
//!        ASIRL_MODELS=models cargo test --offline --release --test mlx_threads -- --nocapture
//!
//! Every test sets the shader library of the mlx-c build for the process
//! before its first stream or load ([`shader_library`]), and needs a Metal
//! GPU.

use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;

use asirl::Code;
use asirl::gpu::Device;
use asirl::json::Value;
use asirl::mlx::{self, Array, Stream};
use asirl::model::{Backend, LoadOptions, Model};
use asirl::pipeline::EmbedOptions;

const MODEL: &str = "multilingual-e5-base";
const TOLERANCE: f32 = 1e-5;

/// A deterministic value in `[-0.5, 0.5)` for position `index`.
fn pattern(index: usize, salt: usize) -> f32 {
    ((index * 37 + salt * 11) % 23) as f32 / 23.0 - 0.5
}

fn values(count: usize, salt: usize) -> Vec<f32> {
    (0..count).map(|index| pattern(index, salt)).collect()
}

/// The inputs of the kernel sequence: `x` of `rows × inner`, the weight of
/// `inner × columns`, a bias and the norm's scale and shift of `columns`.
struct Inputs {
    x: Array,
    weight: Array,
    bias: Array,
    gamma: Array,
    beta: Array,
}

const ROWS: usize = 5;
const INNER: usize = 7;
const COLUMNS: usize = 4;

fn inputs() -> Inputs {
    Inputs {
        x: Array::from_f32(&values(ROWS * INNER, 1), &[ROWS, INNER]).expect("x"),
        weight: Array::from_f32(&values(INNER * COLUMNS, 2), &[INNER, COLUMNS]).expect("weight"),
        bias: Array::from_f32(&values(COLUMNS, 3), &[COLUMNS]).expect("bias"),
        gamma: Array::from_f32(&values(COLUMNS, 4).iter().map(|v| 1.0 + v).collect::<Vec<_>>(), &[COLUMNS])
            .expect("gamma"),
        beta: Array::from_f32(&values(COLUMNS, 5), &[COLUMNS]).expect("beta"),
    }
}

/// `fast_layer_norm(addmm(bias, x, weight))` on `s`, lazily.
fn sequence(inputs: &Inputs, s: &Stream) -> Result<Array, asirl::Error> {
    let product = mlx::addmm(&inputs.bias, &inputs.x, &inputs.weight, 1.0, 1.0, s)?;
    mlx::fast_layer_norm(&product, Some(&inputs.gamma), Some(&inputs.beta), 1e-5, s)
}

/// The sequence computed on the CPU, in float64, for the comparison.
fn sequence_on_the_cpu() -> Vec<f32> {
    let (x, w, b) = (values(ROWS * INNER, 1), values(INNER * COLUMNS, 2), values(COLUMNS, 3));
    let gamma: Vec<f32> = values(COLUMNS, 4).iter().map(|v| 1.0 + v).collect();
    let beta = values(COLUMNS, 5);
    let mut out = vec![0f32; ROWS * COLUMNS];
    for row in 0..ROWS {
        let mut h = [0f64; COLUMNS];
        for (column, value) in h.iter_mut().enumerate() {
            *value = f64::from(b[column]);
            for index in 0..INNER {
                *value += f64::from(x[row * INNER + index]) * f64::from(w[index * COLUMNS + column]);
            }
        }
        let mean = h.iter().sum::<f64>() / COLUMNS as f64;
        let variance = h.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / COLUMNS as f64;
        let scale = 1.0 / (variance + 1e-5).sqrt();
        for column in 0..COLUMNS {
            out[row * COLUMNS + column] =
                ((h[column] - mean) * scale * f64::from(gamma[column]) + f64::from(beta[column])) as f32;
        }
    }
    out
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: the lengths differ");
    let mut worst = 0f32;
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        let difference = (a - e).abs();
        worst = worst.max(difference);
        assert!(difference <= tolerance, "{what}: element {index} is {a}, expected {e}, difference {difference}");
    }
    println!("mlx_threads: {what}: {} values within {tolerance}, largest difference {worst}", actual.len());
}

/// Runs `work` on a fresh OS thread and returns what it produced.
fn on_another_thread<T: Send>(name: &str, work: impl FnOnce() -> T + Send) -> T {
    thread::scope(|scope| {
        thread::Builder::new()
            .name(name.to_owned())
            .spawn_scoped(scope, work)
            .unwrap_or_else(|error| panic!("spawning the thread {name}: {error}"))
            .join()
            .unwrap_or_else(|_| panic!("the thread {name} panicked"))
    })
}

/// Runs `create` on one OS thread and `use_it` on a second with what the
/// first produced, the first staying alive until the second is done. The
/// creating thread must live on: MLX tells the first thread it saw apart
/// from every other by `std::this_thread::get_id()` (`is_main_thread`,
/// `mlx/utils.cpp`), and macOS hands a thread's id to a new thread once the
/// old one has exited, so a creator that had exited would let the user pass
/// as it and find its encoders. A long-lived caller, the Go runtime's
/// threads among them, never hands its id on; the test keeps the same shape.
fn created_then_used_elsewhere<T: Send, U: Send>(
    create: impl FnOnce() -> T + Send,
    use_it: impl FnOnce(T) -> U + Send,
) -> U {
    thread::scope(|scope| {
        let (hand, take) = mpsc::channel::<T>();
        let (done, finished) = mpsc::channel::<()>();
        let creator = thread::Builder::new()
            .name("creator".to_owned())
            .spawn_scoped(scope, move || {
                hand.send(create()).expect("the using thread takes what was created");
                // Alive until the user is done, or has panicked and dropped
                // its end.
                let _ = finished.recv();
            })
            .expect("spawning the creating thread");
        let user = thread::Builder::new()
            .name("user".to_owned())
            .spawn_scoped(scope, move || {
                let created = take.recv().expect("the creating thread hands over what it made");
                let result = use_it(created);
                let _ = done.send(());
                result
            })
            .expect("spawning the using thread");
        let result = user.join().unwrap_or_else(|_| panic!("the using thread panicked"));
        creator.join().unwrap_or_else(|_| panic!("the creating thread panicked"));
        result
    })
}

#[test]
fn a_default_stream_evaluates_on_its_own_thread_alone() {
    // The thread that creates the stream also schedules the operation; the
    // array and the stream then move to a second thread, which evaluates
    // while the first is alive.
    let (error, after) = created_then_used_elsewhere(
        || {
            shader_library();
            let stream = Stream::default_gpu().expect("the creating thread's default GPU stream");
            let inputs = inputs();
            let lazy = sequence(&inputs, &stream).expect("the operations are recorded without evaluating");
            (stream, lazy, inputs)
        },
        |(stream, lazy, inputs)| {
            let error = lazy.to_f32().expect_err("MLX 0.32.4 binds a default stream's encoder to its thread");
            // The stream handle is still usable for scheduling, and an
            // operation scheduled here on it fails the same way: the
            // affinity is the encoder's, not the handle's.
            let again = sequence(&inputs, &stream).expect("scheduling records a node on any thread");
            let after = again.to_f32().expect_err("evaluating on the second thread fails as well");
            (error, after)
        },
    );
    for (what, error) in [("the array of the first thread", &error), ("an array scheduled here", &after)] {
        assert_eq!(error.code(), Code::Gpu, "{what}: {error}");
        assert!(error.reason().contains("in current thread"), "{what}: the reason is MLX's affinity message: {error}");
        println!("mlx_threads: {what}: {}", error.reason());
    }
}

#[test]
fn a_thread_unsafe_stream_evaluates_on_any_thread() {
    let expected = sequence_on_the_cpu();
    let (first, second, third) = created_then_used_elsewhere(
        || {
            shader_library();
            let stream = Stream::thread_unsafe_gpu().expect("a thread-unsafe GPU stream");
            let inputs = inputs();
            let first = sequence(&inputs, &stream).expect("the sequence").to_f32().expect("evaluated on the creator");
            (stream, inputs, first)
        },
        |(stream, inputs, first)| {
            let second =
                sequence(&inputs, &stream).expect("the sequence").to_f32().expect("evaluated on the second thread");
            // A third thread, while the first two are alive; the handles
            // move there and back, since a stream is not shared (`Send`, not
            // `Sync`).
            let (_stream, _inputs, third) = on_another_thread("third", move || {
                let lazy = sequence(&inputs, &stream).expect("the sequence");
                stream.synchronize().expect("synchronising the stream on a third thread");
                (stream, inputs, lazy.to_f32().expect("evaluated on the third thread"))
            });
            (first, second, third)
        },
    );
    assert_close(&first, &expected, TOLERANCE, "the sequence on the creating thread");
    assert_close(&second, &first, 0.0, "the sequence on a second thread");
    assert_close(&third, &first, 0.0, "the sequence on a third thread");
}

/// The directory of multilingual-e5-base under `ASIRL_MODELS`, or the reason
/// the model test is skipped.
/// A path of the mlx-c entry of `runtime/foreign-libraries.json` (`key`,
/// `build_dir` or `checkout`), the one place the build names it, joined to
/// the workspace.
fn mlxc_path(key: &str) -> PathBuf {
    let workspace = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().expect("the workspace").to_path_buf();
    let list =
        Value::read_file(&workspace.join("runtime/foreign-libraries.json")).expect("the list of foreign libraries");
    let projects = list.get("projects").and_then(Value::as_array).expect("the list's projects");
    let mlxc = projects
        .iter()
        .find(|project| project.get("name").and_then(Value::as_str) == Some("mlx-c"))
        .expect("the list's mlx-c entry");
    workspace.join(mlxc.get(key).and_then(Value::as_str).unwrap_or_else(|| panic!("mlx-c's {key} in the list")))
}

/// The shader library of the mlx-c build, set for the process (`asirl::mlx`,
/// `# The shader library`); a load names the same file through its option.
fn shader_library() -> PathBuf {
    let path = mlxc_path("build_dir").join(mlx::SHADER_LIBRARY_FILE);
    mlx::set_shader_library(Some(&path)).expect("the shader library of the mlx-c build")
}

fn model_dir() -> Result<PathBuf, String> {
    let root = std::env::var_os("ASIRL_MODELS").ok_or("ASIRL_MODELS does not name the models directory")?;
    let root = PathBuf::from(root);
    let root = if root.is_absolute() { root } else { Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(root) };
    let dir = root.join(MODEL);
    if dir.join("config.json").is_file() {
        Ok(dir)
    } else {
        Err(format!("{} is not fetched (no config.json)", dir.display()))
    }
}

fn embed(model: &Model) -> Vec<Vec<f32>> {
    const TEXTS: [&str; 3] = [
        "query: Wie spät ist es in Hamburg?",
        "passage: Hamburg liegt in der mitteleuropäischen Zeitzone.",
        "passage: An inference runtime for Apple Silicon Macs.",
    ];
    let result = model.embed(&TEXTS, &EmbedOptions::default()).expect("the embedding call");
    assert_eq!(result.embeddings.len(), TEXTS.len());
    result.embeddings.into_iter().map(|embedding| embedding.vector).collect()
}

#[test]
fn a_model_loaded_on_one_thread_embeds_first_on_another() {
    let dir = match model_dir() {
        Ok(dir) => dir,
        Err(reason) => {
            println!("mlx_threads: the model test is skipped, {reason}");
            return;
        }
    };
    let (first, second) = created_then_used_elsewhere(
        move || {
            let device = Device::open().expect("a Metal device");
            let options = LoadOptions {
                backend: Some(Backend::Mlx),
                shader_library: Some(shader_library()),
                ..LoadOptions::default()
            };
            let model = Model::load(&dir, device, &options).expect("the MLX path of multilingual-e5-base");
            println!("mlx_threads: loaded {MODEL} on the MLX path in {:.3} s", model.load_seconds());
            model
        },
        |model| {
            // The first call after the load, on a thread the load never saw
            // and while the loading thread lives: the shape of the Go
            // runner's failure of 2026-11-14.
            let first = embed(&model);
            let second = on_another_thread("second caller", || embed(&model));
            (first, second)
        },
    );
    for (index, (a, b)) in first.iter().zip(&second).enumerate() {
        assert_eq!(a.len(), 768, "vector {index} has the model's width");
        assert_close(a, b, TOLERANCE, &format!("vector {index} on the first and the second calling thread"));
    }
}

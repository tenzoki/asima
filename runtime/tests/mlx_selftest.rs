//! The MLX self-test (experiment plan step 2, part of the shipped build since
//! layer plan step 7): arrays made from Rust memory, one `mlx_addmm` and one
//! `mlx_fast_layer_norm` through MLX's Metal kernels, the result read back
//! and compared with a computation on the CPU; the gather, the cast to
//! float16 and the reductions of the pooling beside them; one failing call
//! shown to arrive as an [`Error`] and not as an exit of the process; and
//! the shader library loaded from the location asirl sets. Needs a Metal
//! GPU and the build of `make mlxc`.
//!
//! # The shader library
//!
//! MLX's kernels are pre-built into `mlx.metallib`, which `make mlxc`
//! places in the build directory `runtime/foreign-libraries.json` names.
//! Every test here sets that file as the process's shader library before its
//! first stream ([`stream`]), as a load over the MLX path does with its
//! option (`asirl::mlx`, `# The shader library`). The first GPU operation
//! loads the library from there, and a file MLX cannot load fails that
//! operation before anything else can: so a GPU operation that returns the
//! right numbers is the proof that the set file was loaded, and the test
//! also names the file and its size, so that a failure reads as the path
//! problem it is.
//!
//! # Tolerances
//!
//! The products run in float32 on the GPU and on the CPU; a seven-term
//! dot product differs by rounding alone, so the bound is `1e-5` absolute.
//! The layer norm's CPU reference computes mean and variance in float64 and
//! is held to `1e-5` as well. A value cast to float16 and read back is held
//! to half an ulp of binary16 (`2^-11` relative), the rounding the cast may
//! do, plus `1e-6` for values near zero.

use std::path::PathBuf;

use asirl::gpu::reference::f16_to_f32;
use asirl::json::Value;
use asirl::mlx::{self, Array, Dtype, Stream};
use asirl::{Code, Error};

const PRODUCT_TOLERANCE: f32 = 1e-5;
const NORM_TOLERANCE: f32 = 1e-5;

/// A deterministic value in `[-0.5, 0.5)` for position `index`.
fn pattern(index: usize, salt: usize) -> f32 {
    ((index * 37 + salt * 11) % 23) as f32 / 23.0 - 0.5
}

fn values(count: usize, salt: usize) -> Vec<f32> {
    (0..count).map(|index| pattern(index, salt)).collect()
}

/// The calling thread's default stream, with the shader library of the
/// build directory set for the process first (module header).
fn stream() -> Stream {
    mlx::set_shader_library(Some(&metallib_path())).expect("the shader library of the mlx-c build");
    Stream::default_gpu().expect("MLX's default GPU stream: a Metal device and the Metal backend")
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: the lengths differ");
    let mut worst = 0f32;
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        let difference = (a - e).abs();
        worst = worst.max(difference);
        assert!(difference <= tolerance, "{what}: element {index} is {a}, the CPU has {e}, difference {difference}");
    }
    println!("mlx_selftest: {what}: {} values within {tolerance}, largest difference {worst}", actual.len());
}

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

fn metallib_path() -> PathBuf {
    mlxc_path("build_dir").join(mlx::SHADER_LIBRARY_FILE)
}

#[test]
fn the_metal_backend_is_available_and_the_shader_library_is_the_one_set() {
    let metallib = metallib_path();
    let size = std::fs::metadata(&metallib)
        .unwrap_or_else(|error| panic!("{}: {error}; `make mlxc` places the shader library there", metallib.display()))
        .len();
    assert!(size > 0, "{} is empty", metallib.display());
    let _stream = stream();
    assert_eq!(mlx::shader_library_in_force().expect("the location in force"), Some(metallib.clone()));
    let version = mlx::version().expect("mlx_version");
    println!("mlx_selftest: MLX {version}, metallib {} ({size} bytes)", metallib.display());
    assert!(version.starts_with("0.32.4"), "the linked MLX is {version}, the harness pins 0.32.4");
}

#[test]
fn addmm_from_rust_memory_matches_the_cpu() {
    let s = stream();
    let (rows, inner, columns) = (5usize, 7usize, 3usize);
    let a_values = values(rows * inner, 1);
    let b_values = values(inner * columns, 2);
    let bias_values = values(columns, 3);
    let a = Array::from_f32(&a_values, &[rows, inner]).expect("a");
    let b = Array::from_f32(&b_values, &[inner, columns]).expect("b");
    let bias = Array::from_f32(&bias_values, &[columns]).expect("bias");
    let product = mlx::addmm(&bias, &a, &b, 1.0, 1.0, &s).expect("mlx_addmm");
    assert_eq!(product.shape(), [rows, columns]);
    assert_eq!(product.dtype().expect("dtype"), Dtype::Float32);
    let result = product.to_f32().expect("the product read back");
    let mut expected = vec![0f32; rows * columns];
    for row in 0..rows {
        for column in 0..columns {
            let mut sum = bias_values[column];
            for index in 0..inner {
                sum += a_values[row * inner + index] * b_values[index * columns + column];
            }
            expected[row * columns + column] = sum;
        }
    }
    assert_close(&result, &expected, PRODUCT_TOLERANCE, "addmm [5,7]x[7,3] + bias");
}

#[test]
fn fast_layer_norm_matches_the_cpu() {
    let s = stream();
    let (rows, width) = (4usize, 16usize);
    let eps = 1e-5f32;
    let x_values = values(rows * width, 4);
    let weight_values: Vec<f32> = values(width, 5).iter().map(|value| 1.0 + value).collect();
    let bias_values = values(width, 6);
    let x = Array::from_f32(&x_values, &[rows, width]).expect("x");
    let weight = Array::from_f32(&weight_values, &[width]).expect("weight");
    let bias = Array::from_f32(&bias_values, &[width]).expect("bias");
    let normed = mlx::fast_layer_norm(&x, Some(&weight), Some(&bias), eps, &s).expect("mlx_fast_layer_norm");
    assert_eq!(normed.shape(), [rows, width]);
    let result = normed.to_f32().expect("the norm read back");
    let mut expected = vec![0f32; rows * width];
    for row in 0..rows {
        let slice = &x_values[row * width..(row + 1) * width];
        let mean = slice.iter().map(|&value| f64::from(value)).sum::<f64>() / width as f64;
        let variance = slice.iter().map(|&value| (f64::from(value) - mean).powi(2)).sum::<f64>() / width as f64;
        let scale = 1.0 / (variance + f64::from(eps)).sqrt();
        for column in 0..width {
            let normalised = (f64::from(slice[column]) - mean) * scale;
            expected[row * width + column] =
                (normalised * f64::from(weight_values[column]) + f64::from(bias_values[column])) as f32;
        }
    }
    assert_close(&result, &expected, NORM_TOLERANCE, "fast_layer_norm [4,16]");
}

#[test]
fn take_gathers_rows_and_the_cast_to_float16_rounds_to_nearest() {
    let s = stream();
    let (rows, width) = (6usize, 4usize);
    let table_values = values(rows * width, 7);
    let table = Array::from_f32(&table_values, &[rows, width]).expect("table");
    let indices = Array::from_i32(&[2, 0, 5, 2], &[4]).expect("indices");
    let gathered = mlx::take_axis(&table, &indices, 0, &s).expect("mlx_take_axis");
    // `mlx_take` without an axis reads the table flat: the first index picks
    // one element, not one row.
    let flat = mlx::take(&table, &Array::from_i32(&[5], &[1]).expect("one index"), &s).expect("mlx_take");
    assert_close(&flat.to_f32().expect("flat take"), &[table_values[5]], 0.0, "take over the flat table");
    assert_eq!(gathered.shape(), [4, width]);
    let expected: Vec<f32> =
        [2usize, 0, 5, 2].iter().flat_map(|&row| table_values[row * width..(row + 1) * width].to_vec()).collect();
    assert_close(&gathered.to_f32().expect("the gather read back"), &expected, 0.0, "take of four rows");

    let half = mlx::astype(&gathered, Dtype::Float16, &s).expect("mlx_astype to float16");
    assert_eq!(half.dtype().expect("dtype"), Dtype::Float16);
    let bits = half.to_f16_bits().expect("the halves read back");
    assert_eq!(bits.len(), expected.len());
    for (index, (&bit, &value)) in bits.iter().zip(&expected).enumerate() {
        let rounded = f16_to_f32(bit);
        let bound = value.abs() * 2f32.powi(-11) + 1e-6;
        assert!(
            (rounded - value).abs() <= bound,
            "half {index}: {rounded} from {value} is off by more than half an ulp"
        );
    }
    let back = mlx::astype(&half, Dtype::Float32, &s).expect("mlx_astype to float32");
    let round_trip = back.to_f32().expect("the cast back read back");
    let direct: Vec<f32> = bits.iter().map(|&bit| f16_to_f32(bit)).collect();
    assert_close(&round_trip, &direct, 0.0, "float16 cast back to float32");
    println!("mlx_selftest: the float16 path returns {} halves, the first {:#06x}", bits.len(), bits[0]);
}

#[test]
fn the_reductions_of_the_pooling_match_the_cpu() {
    let s = stream();
    let (rows, width) = (3usize, 8usize);
    let x_values = values(rows * width, 8);
    let x = Array::from_f32(&x_values, &[rows, width]).expect("x");
    // Mean pooling over the rows, then L2 normalisation of the pooled row.
    let pooled = mlx::mean_axis(&x, 0, false, &s).expect("mlx_mean_axis");
    let squares = mlx::square(&pooled, &s).expect("mlx_square");
    let norm = mlx::sum_axis(&squares, 0, true, &s).expect("mlx_sum_axis");
    let scale = mlx::rsqrt(&norm, &s).expect("mlx_rsqrt");
    let unit = mlx::multiply(&pooled, &scale, &s).expect("mlx_multiply");
    mlx::eval(&[&pooled, &unit]).expect("mlx_eval");
    let mut expected_pooled = vec![0f32; width];
    for row in 0..rows {
        for column in 0..width {
            expected_pooled[column] += x_values[row * width + column] / rows as f32;
        }
    }
    let length = expected_pooled.iter().map(|value| value * value).sum::<f32>().sqrt();
    let expected_unit: Vec<f32> = expected_pooled.iter().map(|value| value / length).collect();
    assert_close(&pooled.to_f32().expect("pooled"), &expected_pooled, PRODUCT_TOLERANCE, "mean over three rows");
    assert_close(&unit.to_f32().expect("unit"), &expected_unit, PRODUCT_TOLERANCE, "L2 normalisation");
    assert_eq!(unit.size(), width);
    assert_eq!(unit.ndim(), 1);
    assert_eq!(unit.shape(), [width]);
}

#[test]
fn an_mlx_error_arrives_as_an_error_of_the_runtime_and_the_next_call_succeeds() {
    let s = stream();
    let a = Array::from_f32(&values(6, 9), &[2, 3]).expect("a");
    let b = Array::from_f32(&values(6, 10), &[2, 3]).expect("b");
    // [2,3] @ [2,3] has no inner dimension to contract.
    let error: Error = mlx::matmul(&a, &b, &s).err().expect("a shape error is reported, not aborted");
    assert_eq!(error.code(), Code::Gpu);
    assert!(error.reason().starts_with("mlx: "), "the reason names MLX: {}", error.reason());
    assert!(error.reason().contains("matmul"), "the reason carries MLX's message: {}", error.reason());
    println!("mlx_selftest: the error path: {}", error.reason());
    let sum = mlx::add(&a, &b, &s).expect("the call after the failure");
    let expected: Vec<f32> = values(6, 9).iter().zip(values(6, 10)).map(|(x, y)| x + y).collect();
    assert_close(&sum.to_f32().expect("sum"), &expected, 0.0, "add after the error");
    let shape_error = Array::from_f32(&[1.0, 2.0, 3.0], &[2, 2]).err().expect("three values do not fill [2,2]");
    assert_eq!(shape_error.code(), Code::Argument);
}

#[test]
fn the_memory_limits_are_settable_and_the_peak_is_read() {
    let s = stream();
    let previous_cache = mlx::set_cache_limit(64 << 20).expect("mlx_set_cache_limit");
    let previous_memory = mlx::set_memory_limit(8 << 30).expect("mlx_set_memory_limit");
    let x = Array::from_f32(&values(1 << 16, 11), &[256, 256]).expect("x");
    let y = mlx::matmul(&x, &x, &s).expect("mlx_matmul");
    y.eval().expect("eval");
    let peak = mlx::peak_memory().expect("mlx_get_peak_memory");
    assert!(peak >= 2 * (1 << 18), "the peak {peak} covers at least the two 256x256 float32 arrays");
    mlx::clear_cache().expect("mlx_clear_cache");
    mlx::set_cache_limit(previous_cache).expect("the cache limit restored");
    mlx::set_memory_limit(previous_memory).expect("the memory limit restored");
    s.synchronize().expect("mlx_synchronize");
    println!(
        "mlx_selftest: peak memory {peak} bytes; previous limits cache {previous_cache}, memory {previous_memory}"
    );
}

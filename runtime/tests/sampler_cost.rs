//! The choice of the next token on the CPU against MLX's own sampling
//! primitive (plan step 53): asirl's sampler (`asirl::pipeline::sampler`)
//! over the float32 scores a decoder's `step` returns, timed against mlx-c's
//! `mlx_random_categorical` and `mlx_argmax_axis` over the same scores on
//! the GPU. The generation loop calls neither MLX function; the figure is
//! listed in `docs/cpu-steps.md` and decides nothing.
//!
//! The scores are one row of the two generative models' vocabularies
//! (248 320 for qwen3.5-9b, 131 072 for ministral-3-14b), filled with a
//! fixed pseudo-random spread. Four ways to pick are timed per vocabulary,
//! each the median of [`ROUNDS`] picks after a warm-up:
//!
//! - `cpu greedy`: the argmax on the CPU, temperature 0;
//! - `cpu draw`: temperature 1 over the whole vocabulary;
//! - `cpu draw top-k 40, top-p 0.95`: the same with both cuts;
//! - `mlx categorical, from host` and `mlx argmax, from host`: the scores
//!   copied into an MLX array, the primitive, the evaluation and the
//!   index read back, which is what the loop would pay with the scores on
//!   the host, where `step` returns them;
//! - `mlx categorical, on device`: the primitive and the read-back over an
//!   array already evaluated on the device, the bound for a loop that kept
//!   the scores there.
//!
//! The test prints the table and holds only that every pick lies in the
//! vocabulary and that the two greedy picks agree. Run it alone for the
//! figure:
//!
//!     cargo test --offline --release --test sampler_cost -- --nocapture

use std::path::PathBuf;
use std::time::Instant;

use asirl::mlx::{self, Array, Dtype, Stream};
use asirl::pipeline::sampler::{Sampler, SamplingOptions, most_likely};

/// The picks per figure.
const ROUNDS: usize = 200;

fn metallib() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../bench/vendor/mlx-c/build").join(mlx::SHADER_LIBRARY_FILE)
}

/// A fixed spread of scores, about the range a head gives.
#[allow(clippy::cast_precision_loss)]
fn scores(vocab: usize) -> Vec<f32> {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    (0..vocab)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 30.0 - 15.0
        })
        .collect()
}

/// The median of `ROUNDS` timings of `pick`, in microseconds, and the last pick.
fn median_micros(mut pick: impl FnMut() -> u32) -> (f64, u32) {
    for _ in 0..10 {
        pick();
    }
    let mut times = Vec::with_capacity(ROUNDS);
    let mut last = 0;
    for _ in 0..ROUNDS {
        let started = Instant::now();
        last = pick();
        times.push(started.elapsed().as_secs_f64() * 1e6);
    }
    times.sort_by(f64::total_cmp);
    (times[ROUNDS / 2], last)
}

/// The index an evaluated uint32 array of one element holds.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn index(array: &Array, s: &Stream) -> u32 {
    mlx::astype(array, Dtype::Float32, s).and_then(|value| value.to_f32()).expect("the index")[0] as u32
}

#[test]
fn the_cpu_choice_against_mlx_categorical_sampling() {
    mlx::set_shader_library(Some(&metallib())).expect("the shader library of the mlx-c build");
    let s = Stream::default_gpu().expect("MLX's default GPU stream");
    let key = mlx::random_key(7).expect("a key");
    println!("vocabulary  way                                   median µs");
    for vocab in [248_320usize, 131_072] {
        let row = scores(vocab);
        let check = |name: &str, (micros, pick): (f64, u32)| {
            assert!((pick as usize) < vocab, "{name} picked {pick} outside {vocab}");
            println!("{vocab:>10}  {name:<36}  {micros:>9.1}");
            pick
        };
        let greedy = check("cpu greedy", median_micros(|| most_likely(&row)));
        let mut draw = Sampler::new(SamplingOptions { temperature: 1.0, seed: 1, ..SamplingOptions::default() })
            .expect("the options");
        check("cpu draw", median_micros(|| draw.choose(&mut row.clone()).expect("a choice")));
        let mut cut = Sampler::new(SamplingOptions {
            temperature: 1.0,
            top_k: 40,
            top_p: 0.95,
            seed: 1,
            ..SamplingOptions::default()
        })
        .expect("the options");
        check("cpu draw top-k 40, top-p 0.95", median_micros(|| cut.choose(&mut row.clone()).expect("a choice")));
        check(
            "mlx categorical, from host",
            median_micros(|| {
                let logits = Array::from_f32(&row, &[1, vocab]).expect("the logits");
                index(&mlx::random_categorical(&logits, 1, &key, &s).expect("a draw"), &s)
            }),
        );
        let mlx_greedy = check(
            "mlx argmax, from host",
            median_micros(|| {
                let logits = Array::from_f32(&row, &[1, vocab]).expect("the logits");
                index(&mlx::argmax_axis(&logits, 1, false, &s).expect("the argmax"), &s)
            }),
        );
        assert_eq!(greedy, mlx_greedy, "the two greedy picks differ");
        let on_device = Array::from_f32(&row, &[1, vocab]).expect("the logits");
        on_device.eval().expect("evaluated");
        check(
            "mlx categorical, on device",
            median_micros(|| index(&mlx::random_categorical(&on_device, 1, &key, &s).expect("a draw"), &s)),
        );
    }
}

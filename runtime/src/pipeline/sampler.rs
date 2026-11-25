//! The choice of the next token (plan step 53): asirl's own sampler over the
//! float32 scores a decoder's `step` returns, the same code for every
//! backend. No backend's sampler is called in the loop; mlx-c's categorical
//! sampling is measured against this one on the CPU and the figure stands in
//! `docs/cpu-steps.md` (`runtime/tests/sampler_cost.rs`).
//!
//! # The controls, in the order they act
//!
//! The order is the one `transformers`' generation applies its logits
//! processors in (repetition penalty, then temperature, then top-k, then
//! top-p), so a setting means here what it means there:
//!
//! 1. **Repetition penalty** `p` (CTRL's rule, as `transformers`
//!    `RepetitionPenaltyLogitsProcessor` has it): the score of every token
//!    already seen, in the prompt or generated, is divided by `p` where it is
//!    positive and multiplied by `p` where it is not, so `p > 1` makes a
//!    repeat less likely and `p < 1` more. 1 leaves the scores alone. It acts
//!    at temperature 0 too.
//! 2. **Temperature** `t`: 0 is greedy decoding, the token with the highest
//!    score and the lowest id on an exact tie, which is deterministic and
//!    reads no random number. Above 0 the scores are divided by `t` and a
//!    token is drawn from their softmax: below 1 the draw sharpens towards
//!    the most likely token, above 1 it flattens.
//! 3. **Top-k** `k`: only the `k` tokens with the highest scores can be
//!    drawn (ties at the cut broken by the lowest id). 0 keeps every token.
//! 4. **Top-p** `q` (nucleus): of those, only the smallest set of the most
//!    likely tokens whose probabilities sum to at least `q` can be drawn; the
//!    most likely token always stays. 1 keeps every token.
//!
//! The draw takes one uniform number from the sampler's own generator,
//! `xoshiro256**` seeded through `SplitMix64` from the caller's seed, so a
//! request with the same seed draws the same tokens.

use crate::error::Error;

/// The caller's controls over the choice (module header). The default is
/// greedy decoding with no penalty.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingOptions {
    /// 0 for greedy decoding; above 0 the softmax temperature.
    pub temperature: f32,
    /// The tokens a draw keeps by score; 0 keeps every token.
    pub top_k: usize,
    /// The probability mass a draw keeps; 1 keeps every token.
    pub top_p: f32,
    /// The penalty on a token already seen; 1 for none.
    pub repetition_penalty: f32,
    /// The seed of the draw's generator.
    pub seed: u64,
}

impl Default for SamplingOptions {
    fn default() -> Self {
        SamplingOptions { temperature: 0.0, top_k: 0, top_p: 1.0, repetition_penalty: 1.0, seed: 0 }
    }
}

impl SamplingOptions {
    /// Refuses a control outside its range, naming it.
    pub fn check(&self) -> Result<(), Error> {
        if !(self.temperature.is_finite() && self.temperature >= 0.0) {
            return Err(Error::argument(format!(
                "temperature is {}; it takes 0 or a finite positive number",
                self.temperature
            )));
        }
        if !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return Err(Error::argument(format!("top_p is {}; it lies above 0 and at most 1", self.top_p)));
        }
        if !(self.repetition_penalty.is_finite() && self.repetition_penalty > 0.0) {
            return Err(Error::argument(format!(
                "repetition_penalty is {}; it takes a finite positive number, 1 for none",
                self.repetition_penalty
            )));
        }
        Ok(())
    }
}

/// The generator of the draw: xoshiro256** (Blackman and Vigna), its state
/// filled by `SplitMix64` from the seed.
#[derive(Debug, Clone)]
struct Generator {
    state: [u64; 4],
}

impl Generator {
    fn new(seed: u64) -> Generator {
        let mut mix = seed;
        let mut next = || {
            mix = mix.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = mix;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Generator { state: [next(), next(), next(), next()] }
    }

    fn next_u64(&mut self) -> u64 {
        let result = self.state[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let shifted = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= shifted;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// A uniform number in [0, 1) from the top 53 bits.
    #[allow(clippy::cast_precision_loss)]
    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

/// The sampler of one generation: the controls, the generator, and the
/// tokens seen so far for the repetition penalty.
#[derive(Debug, Clone)]
pub struct Sampler {
    options: SamplingOptions,
    generator: Generator,
    /// One flag per id seen up to the highest, and the ids flagged, in
    /// the order first seen.
    seen_flags: Vec<bool>,
    seen: Vec<u32>,
    /// The candidates of a draw and their weights, reused from one choice
    /// to the next.
    candidates: Vec<(f32, u32)>,
    weights: Vec<f64>,
}

impl Sampler {
    /// A sampler under `options`, which are checked first.
    pub fn new(options: SamplingOptions) -> Result<Sampler, Error> {
        options.check()?;
        Ok(Sampler {
            options,
            generator: Generator::new(options.seed),
            seen_flags: Vec::new(),
            seen: Vec::new(),
            candidates: Vec::new(),
            weights: Vec::new(),
        })
    }

    /// Marks `id` as seen, for the repetition penalty: every prompt id and
    /// every generated id passes here.
    pub fn observe(&mut self, id: u32) {
        let index = id as usize;
        if index >= self.seen_flags.len() {
            self.seen_flags.resize(index + 1, false);
        }
        if !self.seen_flags[index] {
            self.seen_flags[index] = true;
            self.seen.push(id);
        }
    }

    /// The next token from `scores`, one per vocabulary entry; the scores
    /// are changed in place by the penalty. No score, or a score that is not
    /// a number, is an internal error.
    pub fn choose(&mut self, scores: &mut [f32]) -> Result<u32, Error> {
        if scores.is_empty() {
            return Err(Error::internal("the decoder returned no scores"));
        }
        if let Some(id) = scores.iter().position(|score| score.is_nan()) {
            return Err(Error::internal(format!("the decoder's score of token {id} is not a number")));
        }
        let penalty = self.options.repetition_penalty;
        if (penalty - 1.0).abs() > f32::EPSILON {
            for &id in &self.seen {
                if let Some(score) = scores.get_mut(id as usize) {
                    *score = if *score > 0.0 { *score / penalty } else { *score * penalty };
                }
            }
        }
        if self.options.temperature == 0.0 {
            return Ok(most_likely(scores));
        }
        Ok(self.draw(scores))
    }

    /// A draw under temperature, top-k and top-p (module header).
    #[allow(clippy::cast_possible_truncation)]
    fn draw(&mut self, scores: &[f32]) -> u32 {
        let Sampler { options, generator, candidates, weights, .. } = self;
        candidates.clear();
        candidates.extend(scores.iter().enumerate().map(|(id, &score)| (score, id as u32)));
        // Higher score first, the lower id first on a tie.
        let order = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
        let k = options.top_k;
        if k > 0 && k < candidates.len() {
            candidates.select_nth_unstable_by(k - 1, order);
            candidates.truncate(k);
        }
        let top_p = options.top_p;
        if top_p < 1.0 {
            candidates.sort_unstable_by(order);
        }
        let temperature = f64::from(options.temperature);
        let highest = candidates.iter().map(|&(score, _)| f64::from(score)).fold(f64::NEG_INFINITY, f64::max);
        // The weights, unnormalised, over the candidates in place of the
        // scores; summed in float64.
        let mut total = 0.0f64;
        weights.clear();
        for &(score, _) in candidates.iter() {
            let weight = ((f64::from(score) - highest) / temperature).exp();
            weights.push(weight);
            total += weight;
        }
        let mut kept = candidates.len();
        if top_p < 1.0 {
            let target = f64::from(top_p) * total;
            let mut sum = 0.0;
            for (index, weight) in weights.iter().enumerate() {
                sum += weight;
                if sum >= target {
                    kept = index + 1;
                    break;
                }
            }
            total = weights[..kept].iter().sum();
        }
        let mut left = generator.uniform() * total;
        for index in 0..kept {
            left -= weights[index];
            if left < 0.0 {
                return candidates[index].1;
            }
        }
        // Rounding left a sliver past the last weight: the last kept token.
        candidates[kept - 1].1
    }
}

/// The token with the highest score, the lowest id on an exact tie.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn most_likely(scores: &[f32]) -> u32 {
    let mut best = 0usize;
    for (id, &score) in scores.iter().enumerate().skip(1) {
        if score > scores[best] {
            best = id;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampler(options: SamplingOptions) -> Sampler {
        Sampler::new(options).expect("valid options")
    }

    /// How often each id is drawn in `draws` draws from `scores`.
    fn histogram(options: SamplingOptions, scores: &[f32], draws: usize) -> Vec<usize> {
        let mut sampler = sampler(options);
        let mut counts = vec![0usize; scores.len()];
        for _ in 0..draws {
            let mut copy = scores.to_vec();
            counts[sampler.choose(&mut copy).expect("a choice") as usize] += 1;
        }
        counts
    }

    const SCORES: [f32; 5] = [1.0, 3.0, 2.5, 0.5, 3.0];

    #[test]
    fn temperature_zero_is_the_highest_score_and_the_lowest_id_on_a_tie_every_time() {
        let counts = histogram(SamplingOptions::default(), &SCORES, 50);
        assert_eq!(counts, [0, 50, 0, 0, 0]);
        assert_eq!(most_likely(&[0.0, 0.0]), 0);
    }

    #[test]
    fn a_temperature_above_zero_draws_and_a_higher_one_flattens_the_draw() {
        let options = SamplingOptions { temperature: 1.0, seed: 7, ..SamplingOptions::default() };
        let warm = histogram(options, &SCORES, 20_000);
        // Every token can be drawn at temperature 1, the two highest most often.
        assert!(warm.iter().all(|&count| count > 0), "{warm:?}");
        assert!(warm[1] > warm[2] && warm[2] > warm[0] && warm[0] > warm[3], "{warm:?}");
        let cold = histogram(SamplingOptions { temperature: 0.25, ..options }, &SCORES, 20_000);
        let hot = histogram(SamplingOptions { temperature: 4.0, ..options }, &SCORES, 20_000);
        // The least likely token is drawn more often the hotter the draw.
        assert!(cold[3] < warm[3] && warm[3] < hot[3], "{cold:?} {warm:?} {hot:?}");
        // The softmax at temperature 1: token 3 has weight e^0.5 / sum.
        let sum: f64 = SCORES.iter().map(|&s| f64::from(s).exp()).sum();
        let expected = f64::from(SCORES[3]).exp() / sum;
        #[allow(clippy::cast_precision_loss)]
        let measured = warm[3] as f64 / 20_000.0;
        assert!((measured - expected).abs() < 0.01, "{measured} against {expected}");
    }

    #[test]
    fn the_same_seed_draws_the_same_tokens_and_another_seed_others() {
        let options = SamplingOptions { temperature: 1.0, seed: 42, ..SamplingOptions::default() };
        let draw = |options: SamplingOptions| {
            let mut sampler = sampler(options);
            (0..64).map(|_| sampler.choose(&mut SCORES.to_vec()).expect("a choice")).collect::<Vec<_>>()
        };
        assert_eq!(draw(options), draw(options));
        assert_ne!(draw(options), draw(SamplingOptions { seed: 43, ..options }));
    }

    #[test]
    fn top_k_keeps_only_the_k_highest_scores() {
        let options = SamplingOptions { temperature: 1.0, top_k: 2, seed: 3, ..SamplingOptions::default() };
        let counts = histogram(options, &SCORES, 5_000);
        // Ids 1 and 4 tie at 3.0 and are the two kept.
        assert_eq!((counts[0], counts[2], counts[3]), (0, 0, 0), "{counts:?}");
        assert!(counts[1] > 2_000 && counts[4] > 2_000, "{counts:?}");
        // With three kept, the tie at the cut does not matter and 2 comes in.
        let counts = histogram(SamplingOptions { top_k: 3, ..options }, &SCORES, 5_000);
        assert!(counts[2] > 0 && counts[0] == 0 && counts[3] == 0, "{counts:?}");
    }

    #[test]
    fn top_p_keeps_the_smallest_set_that_reaches_the_mass_and_never_less_than_one() {
        let scores = [0.0f32, 2.0, 1.0, -1.0];
        let options = SamplingOptions { temperature: 1.0, top_p: 0.7, seed: 5, ..SamplingOptions::default() };
        // Softmax: id 1 0.66, id 2 0.24, id 0 0.09, id 3 0.03; 0.7 keeps 1 and 2.
        let counts = histogram(options, &scores, 5_000);
        assert_eq!((counts[0], counts[3]), (0, 0), "{counts:?}");
        assert!(counts[1] > counts[2] && counts[2] > 0, "{counts:?}");
        // A mass below the most likely token's keeps that token alone.
        let counts = histogram(SamplingOptions { top_p: 0.1, ..options }, &scores, 1_000);
        assert_eq!(counts, [0, 1_000, 0, 0]);
    }

    #[test]
    fn the_repetition_penalty_lowers_a_seen_token_and_a_penalty_below_one_raises_it() {
        let scores = [2.0f32, 1.9, -1.0, -1.1];
        let mut penalised = sampler(SamplingOptions { repetition_penalty: 1.2, ..SamplingOptions::default() });
        assert_eq!(penalised.choose(&mut scores.to_vec()).expect("a choice"), 0);
        penalised.observe(0);
        // 2.0 / 1.2 = 1.67 falls below 1.9: the greedy choice moves to id 1.
        let mut changed = scores.to_vec();
        assert_eq!(penalised.choose(&mut changed).expect("a choice"), 1);
        assert!((changed[0] - 2.0 / 1.2).abs() < 1e-6, "{changed:?}");
        // A negative score is multiplied: -1.0 becomes -1.2, below -1.1.
        penalised.observe(2);
        let mut negative = scores.to_vec();
        penalised.choose(&mut negative).expect("a choice");
        assert!((negative[2] + 1.2).abs() < 1e-6, "{negative:?}");
        // A penalty below 1 rewards the seen token.
        let mut rewarded = sampler(SamplingOptions { repetition_penalty: 0.5, ..SamplingOptions::default() });
        rewarded.observe(1);
        assert_eq!(rewarded.choose(&mut scores.to_vec()).expect("a choice"), 1);
    }

    #[test]
    fn a_control_out_of_its_range_and_a_score_that_is_no_number_are_refused() {
        for options in [
            SamplingOptions { temperature: -1.0, ..SamplingOptions::default() },
            SamplingOptions { temperature: f32::INFINITY, ..SamplingOptions::default() },
            SamplingOptions { top_p: 0.0, ..SamplingOptions::default() },
            SamplingOptions { top_p: 1.5, ..SamplingOptions::default() },
            SamplingOptions { repetition_penalty: 0.0, ..SamplingOptions::default() },
        ] {
            let error = Sampler::new(options).expect_err("out of range");
            assert_eq!(error.code(), crate::error::Code::Argument, "{error}");
        }
        let mut sampler = sampler(SamplingOptions::default());
        let error = sampler.choose(&mut [0.0, f32::NAN, 1.0]).expect_err("NaN");
        assert!(error.to_string().contains("token 1"), "{error}");
        assert!(sampler.choose(&mut []).is_err(), "no scores");
    }
}

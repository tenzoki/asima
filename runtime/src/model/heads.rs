//! The label heads of the encoder path (plan step 37): what a classifier
//! computes on top of the hidden state after the last layer, as the
//! publishers' classes compute it, each stage one dispatch of a routine of
//! `gpu::routines` into the same command buffer as the layers.
//!
//! # The token head ([`TokenHead`])
//!
//! `XLMRobertaForTokenClassification` and wtpsplit's
//! `SubwordXLMForTokenClassification`: one `linear` product over every
//! token's row of `x`, `classifier.weight` (`labels × width`) with its bias,
//! into `tokens × labels` scores in the path's activation type. The label
//! of a token is decided on the CPU from its scores ([`token_label`]): the
//! argmax where the head has several labels (the named-entity model, 13),
//! and `sigmoid(score) > threshold` where it has one (sat-3l-sm, whose one
//! score is the newline score; wtpsplit's threshold for the `sm` models is
//! 0.25, which the caller passes). The score the result carries beside the
//! label is the probability the label was decided from: the softmax
//! probability of the argmax, or the sigmoid of the one score.
//!
//! # The sequence head ([`SequenceHead`])
//!
//! `XLMRobertaForSequenceClassification`, whose `RobertaClassificationHead`
//! takes the first token's hidden state (the `<s>` row), applies
//! `classifier.dense` (`width × width`) with `tanh`, then
//! `classifier.out_proj` (`labels × width`), and the caller takes the
//! softmax. Here: one `pool_normalise` dispatch with the first-token
//! pooling and no scaling gathers the `<s>` rows of the batch into
//! `sequences × width` fp32 rows, the dense product runs over them with
//! `tanh` fused into its epilogue ([`Activation::Tanh`]), and the output
//! product writes `sequences × labels` fp32 scores; the softmax over the
//! two or more scores of a pair is taken on the CPU ([`softmax`]). The
//! head's two products run in fp32 whatever the path's activation type,
//! because their input is the pooled fp32 row and their cost is one row
//! per pair.
//!
//! # Binding
//!
//! The head tensors stand without the encoder's prefix in every file of
//! the model set (`classifier.weight`, `classifier.dense.weight`,
//! `classifier.out_proj.weight`; read on 2026-11-13). The product weights
//! follow the path's copy option like every other product weight, the
//! biases are widened to fp32 where the file holds them in 16 bits
//! (`encoder_bert`, `# Binding`).

use crate::config::Head;
use crate::error::Error;
use crate::gpu::routines::linear::{Activation, Linear, LinearShape, Tile, WeightDtype};
use crate::gpu::routines::pool::{Pool, PoolOptions, PoolShape, Pooling};
use crate::gpu::routines::{Operand, Precision};
use crate::pipeline::timers::GpuStage;

use super::Libraries;
use super::encoder_bert::{BatchInputs, Binder, Map, Run, Sink};

/// The head a model carries, bound to its tensors.
#[derive(Debug)]
pub enum HeadPath {
    /// One label per token.
    Tokens(TokenHead),
    /// One label per sequence.
    Sequence(SequenceHead),
}

/// The token-classification head (module header).
#[derive(Debug)]
pub struct TokenHead {
    classifier: Map,
    labels: u32,
}

/// The sequence-classification head (module header).
#[derive(Debug)]
pub struct SequenceHead {
    dense: Map,
    out_proj: Map,
    labels: u32,
}

/// The pipelines of a head, bound to the libraries.
#[derive(Debug)]
pub enum HeadPipelines<'l> {
    /// The token head uses the path's own `linear` pipelines.
    Tokens,
    /// The sequence head's pooling and its two fp32 products.
    Sequence {
        /// First-token pooling, no scaling.
        pool: Pool<'l>,
        /// `classifier.dense` with `tanh`.
        dense: Linear<'l>,
        /// `classifier.out_proj`.
        out_proj: Linear<'l>,
    },
}

/// Where a batch's head writes.
#[derive(Debug, Clone, Copy)]
pub enum HeadOutput<'a> {
    /// The token head: `tokens × labels` scores in the path's activation
    /// type, row stride `labels`.
    Tokens {
        /// The scores of the batch's rows.
        scores: Operand<'a>,
    },
    /// The sequence head: `sequences` rows each of the `<s>` state, of the
    /// dense stage and of the scores, all fp32, row strides `width`, `width`
    /// and `labels`.
    Sequence {
        /// The pooled `<s>` rows.
        pooled: Operand<'a>,
        /// The dense stage's rows.
        dense: Operand<'a>,
        /// The scores.
        scores: Operand<'a>,
    },
}

impl HeadPath {
    /// Binds the head `config.json` announces, if any, to its tensors.
    pub(super) fn bind(binder: &mut Binder<'_>, head: &Head, width: usize) -> Result<Option<HeadPath>, Error> {
        let labels = |names: &[String]| -> Result<u32, Error> {
            u32::try_from(names.len())
                .ok()
                .filter(|&count| count > 0)
                .ok_or_else(|| Error::format(format!("a head with {} labels, which the path cannot take", names.len())))
        };
        Ok(match head {
            Head::None => None,
            Head::TokenLabels(names) => {
                let labels = labels(names)?;
                Some(HeadPath::Tokens(TokenHead {
                    classifier: binder.map("classifier", labels as usize, width)?,
                    labels,
                }))
            }
            Head::SequenceLabels(names) => {
                let labels = labels(names)?;
                Some(HeadPath::Sequence(SequenceHead {
                    dense: binder.map("classifier.dense", width, width)?,
                    out_proj: binder.map("classifier.out_proj", labels as usize, width)?,
                    labels,
                }))
            }
        })
    }

    /// The number of labels the head decides between.
    #[must_use]
    pub fn labels(&self) -> u32 {
        match self {
            HeadPath::Tokens(head) => head.labels,
            HeadPath::Sequence(head) => head.labels,
        }
    }

    /// The pipelines of the head: none of its own for the token head, the
    /// pooling in the path's activation type and the two fp32 products for
    /// the sequence head.
    pub(super) fn pipelines<'l>(
        &self,
        libraries: &'l Libraries,
        product_dtype: WeightDtype,
        precision: Precision,
    ) -> Result<HeadPipelines<'l>, Error> {
        Ok(match self {
            HeadPath::Tokens(_) => HeadPipelines::Tokens,
            HeadPath::Sequence(_) => HeadPipelines::Sequence {
                pool: Pool::with_precision(
                    &libraries.pool,
                    PoolOptions { pooling: Pooling::First, normalise: false },
                    precision,
                )?,
                dense: Linear::with_precision(
                    &libraries.linear,
                    product_dtype,
                    true,
                    Activation::Tanh,
                    Tile::T32X32,
                    Precision::F32,
                )?,
                out_proj: Linear::with_precision(
                    &libraries.linear,
                    product_dtype,
                    true,
                    Activation::None,
                    Tile::T32X32,
                    Precision::F32,
                )?,
            },
        })
    }

    /// Encodes the head over the hidden state in the workspace's `x`.
    pub(super) fn encode(
        &self,
        run: &Run<'_>,
        batch: &BatchInputs<'_>,
        output: &HeadOutput<'_>,
        sink: &mut dyn Sink,
    ) -> Result<(), Error> {
        let ws = run.workspace;
        let width = ws.width();
        match (self, output, run.pipelines.head.as_ref()) {
            (HeadPath::Tokens(head), HeadOutput::Tokens { scores }, Some(HeadPipelines::Tokens)) => {
                let shape = LinearShape::packed(batch.tokens, head.labels, width);
                run.product(sink, GpuStage::Head, &shape, Operand::whole(ws.x()), &head.classifier, *scores, false)
            }
            (
                HeadPath::Sequence(head),
                HeadOutput::Sequence { pooled, dense, scores },
                Some(HeadPipelines::Sequence { pool, dense: dense_pipeline, out_proj }),
            ) => {
                let buffers = run.buffers;
                let pooling = PoolShape::packed(batch.tokens, batch.sequences, width);
                pool.encode(sink.pass(GpuStage::Head)?, &pooling, Operand::whole(ws.x()), batch.extents, *pooled)?;
                let square = LinearShape::packed(batch.sequences, width, width);
                dense_pipeline.encode(
                    sink.pass(GpuStage::Head)?,
                    &square,
                    *pooled,
                    head.dense.weight.operand(buffers),
                    Some(head.dense.bias.operand(buffers)),
                    *dense,
                )?;
                let out = LinearShape::packed(batch.sequences, head.labels, width);
                out_proj.encode(
                    sink.pass(GpuStage::Head)?,
                    &out,
                    *dense,
                    head.out_proj.weight.operand(buffers),
                    Some(head.out_proj.bias.operand(buffers)),
                    *scores,
                )?;
                Ok(())
            }
            _ => Err(Error::argument("the head output asked for does not fit the head the model carries")),
        }
    }
}

/// The logistic function, in f64 as the reference code takes it.
#[must_use]
pub fn sigmoid(score: f32) -> f32 {
    (1.0 / (1.0 + (-f64::from(score)).exp())) as f32
}

/// The softmax of `scores` in place, computed in f64 and rounded once.
pub fn softmax(scores: &mut [f32]) {
    let largest = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f64;
    let mut exponents = Vec::with_capacity(scores.len());
    for &score in scores.iter() {
        let value = (f64::from(score) - f64::from(largest)).exp();
        exponents.push(value);
        sum += value;
    }
    for (score, value) in scores.iter_mut().zip(exponents) {
        *score = (value / sum) as f32;
    }
}

/// The index of the largest score, the first on a tie, as `argmax` of the
/// reference library gives it.
#[must_use]
pub fn argmax(scores: &[f32]) -> usize {
    let mut best = 0;
    for (index, &score) in scores.iter().enumerate().skip(1) {
        if score > scores[best] {
            best = index;
        }
    }
    best
}

/// The label and its probability from the scores of one token (module
/// header, `# The token head`): the argmax with its softmax probability
/// for several labels, `sigmoid(score) > threshold` with the sigmoid for
/// one.
#[must_use]
pub fn token_label(scores: &[f32], threshold: f32) -> (u32, f32) {
    if scores.len() == 1 {
        let probability = sigmoid(scores[0]);
        return (u32::from(probability > threshold), probability);
    }
    let best = argmax(scores);
    let mut probabilities = scores.to_vec();
    softmax(&mut probabilities);
    (best as u32, probabilities[best])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_token_label_follows_the_head_width() {
        let (label, probability) = token_label(&[0.0], 0.25);
        assert_eq!(label, 1);
        assert!((probability - 0.5).abs() < 1e-6);
        // sigmoid(-1.1) = 0.2497, just under 0.25; the half's rounding does not matter here.
        assert_eq!(token_label(&[-1.1], 0.25).0, 0);
        assert_eq!(token_label(&[-1.0], 0.25).0, 1);
        assert_eq!(token_label(&[-1.0], 0.5).0, 0);
        let (label, probability) = token_label(&[1.0, 3.0, 2.0], 0.5);
        assert_eq!(label, 1);
        assert!((probability - 0.665_240_9).abs() < 1e-6);
    }

    #[test]
    fn the_softmax_sums_to_one_and_the_argmax_takes_the_first_of_a_tie() {
        let mut scores = [2.0f32, 2.0, -1.0];
        softmax(&mut scores);
        assert!((scores.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert_eq!(scores[0].to_bits(), scores[1].to_bits());
        assert_eq!(argmax(&[2.0, 2.0, -1.0]), 0);
        assert_eq!(argmax(&[-3.0]), 0);
        let mut large = [1000.0f32, 999.0];
        softmax(&mut large);
        assert!((large[0] - 0.731_058_6).abs() < 1e-6, "no overflow: {large:?}");
    }
}

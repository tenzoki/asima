//! The token-label pipeline: texts in, one label per token out, in the
//! shape of the embedding pipeline (`super::embed`): parallel tokenisation,
//! sorting and packing, one command buffer per packed batch with the token
//! head's product at its end ([`crate::model::heads`], `# The token head`),
//! the scores read back, the labels decided on the CPU and the texts put
//! back into the caller's order.
//!
//! # Windows
//!
//! A text is the sequence of its own tokens, the template's special tokens
//! around it. The model sees at most `token_limit` tokens at once, special
//! tokens included, so a longer text is either shortened to that window
//! with the flag (no [`LabelOptions::stride`]; with
//! `refuse_over_limit` set it fails the call instead), or run in windows as the
//! reference code of sat-3l-sm (wtpsplit's `extract`, read in
//! `bench/.venv` on 2026-11-13) and ax-k2-1's two token-label packages do
//! it: windows of `token_limit − added` tokens starting at multiples of
//! the stride, the last one pulled back so that it holds a full body (or,
//! with [`LabelOptions::last_window_remainder`], holding the rest), each
//! wrapped in the template's special tokens and run on its own, and the
//! scores of a token averaged over the windows that hold it. The special
//! positions, when the caller keeps them, take the scores of the first
//! window's leading and the last window's trailing special rows, as
//! ax-k2-1's named-entity package reports them. A text with at most a
//! window of tokens runs in one window under either setting.
//!
//! The template's special tokens are found once per call by applying the
//! tokenizer's template to a sentinel id ([`Template::of`]): the ids before
//! the sentinel lead every text, the ids after it trail it, and a text's
//! own tokens are what [`Tokenizer::encode`] gives between the two. A
//! template that places the text more than once is refused.
//!
//! # The MLX path
//!
//! On the MLX path (`crate::mlx::encoder_bert_mlx`, `# The heads`, layer
//! plan step 9) the GPU section is one call per packed batch
//! ([`EncoderBertMlx::token_scores`]) over the same windows, packed by the
//! same plan, which returns the scores the Metal path reads back; the
//! windows, their geometry and the decision from the averaged scores are
//! this module's on both paths. Stage timers are not implemented for that
//! path, and a timed call on it is refused as the embedding call refuses it.

use std::time::Instant;

use crate::config::Head;
use crate::error::Error;
use crate::gpu::routines::Operand;
use crate::mlx::encoder_bert_mlx::{EncoderBertMlx, timers_not_implemented};
use crate::model::encoder_bert::BatchOutput;
use crate::model::heads::{HeadOutput, token_label};
use crate::model::{Model, ModelPath};
use crate::tokenizer::postprocess::TemplateProcessing;
use crate::tokenizer::{Encoding, PostProcessor, Tokenizer};

use super::timers::{CpuStage, Timers};
use super::{
    LabelOptions, LabelTokensResult, LabelledText, Plan, PlanBuffers, limit_for, over_limit, pack, read_values,
    run_plan, timed, tokenise_parallel,
};

/// Labels every token of `texts` with `model` (module header).
pub fn label_tokens(model: &Model, texts: &[&str], options: &LabelOptions) -> Result<LabelTokensResult, Error> {
    label_tokens_with(model, texts, options, None)
}

/// [`label_tokens`] with every stage timed into `timers` (`super::timers`).
pub fn label_tokens_timed(
    model: &Model,
    texts: &[&str],
    options: &LabelOptions,
    timers: &mut Timers,
) -> Result<LabelTokensResult, Error> {
    label_tokens_with(model, texts, options, Some(timers))
}

/// The template's special tokens around a text (module header,
/// `# Windows`).
pub(crate) struct Template<'t> {
    processor: Option<&'t TemplateProcessing>,
    /// The ids the template puts before the text.
    pub(crate) leading: Vec<u32>,
    /// The ids the template puts after the text.
    pub(crate) trailing: Vec<u32>,
}

impl<'t> Template<'t> {
    /// An id no vocabulary holds, placed where the text goes.
    const SENTINEL: u32 = u32::MAX;

    /// The template of `tokenizer`; none when the file has no
    /// post-processor, in which case nothing surrounds a text.
    pub(crate) fn of(tokenizer: &'t Tokenizer) -> Result<Template<'t>, Error> {
        let Some(PostProcessor::Template(processor)) = tokenizer.post_processor() else {
            return Ok(Template { processor: None, leading: Vec::new(), trailing: Vec::new() });
        };
        let mut probe = Encoding::default();
        processor.apply(&[Self::SENTINEL], None, &mut probe);
        let positions: Vec<usize> =
            probe.ids.iter().enumerate().filter(|(_, id)| **id == Self::SENTINEL).map(|(at, _)| at).collect();
        let [at] = positions[..] else {
            return Err(Error::unsupported(format!(
                "the tokenizer's template places the text {} times; the token-label pipeline takes a template with the text once",
                positions.len()
            )));
        };
        Ok(Template {
            processor: Some(processor),
            leading: probe.ids[..at].to_vec(),
            trailing: probe.ids[at + 1..].to_vec(),
        })
    }

    /// The ids the template adds around a text.
    pub(crate) fn added(&self) -> usize {
        self.leading.len() + self.trailing.len()
    }

    /// A text's own ids out of its full encoding.
    pub(crate) fn inner<'e>(&self, encoding: &'e Encoding) -> &'e [u32] {
        let end = encoding.ids.len().saturating_sub(self.trailing.len()).max(self.leading.len());
        &encoding.ids[self.leading.len().min(end)..end]
    }

    /// `ids` wrapped in the template's special tokens.
    pub(crate) fn wrap(&self, ids: &[u32]) -> Encoding {
        let mut encoding = Encoding::default();
        if let Some(processor) = self.processor {
            processor.apply(ids, None, &mut encoding);
        } else {
            encoding.ids.extend_from_slice(ids);
            encoding.type_ids.extend(std::iter::repeat_n(0, ids.len()));
        }
        encoding
    }
}

/// One window of a text: which of its own tokens it holds, and its
/// encoding with the special tokens around them.
struct Window {
    /// The first and one past the last of the text's own tokens it holds.
    start: usize,
    end: usize,
    encoding: Encoding,
}

/// A text's own ids and its windows.
struct TextPlan {
    ids: Vec<u32>,
    /// The text's own tokens before any shortening.
    full_tokens: usize,
    shortened: bool,
    windows: Vec<(usize, usize)>,
}

/// The label names a result carries, one per label the call can decide,
/// so that every label indexes a name. A head with several scores names
/// them as `config.json` does. A head with one score decides 0 or 1
/// ([`token_label`]), and its file names the scored class alone, so label
/// 1 takes that name and label 0 the empty string: the complement has no
/// name in the model's files, and the runtime invents none.
pub(crate) fn label_names_for(names: &[String]) -> Vec<String> {
    match names {
        [one] => vec![String::new(), one.clone()],
        several => several.to_vec(),
    }
}

/// The windows over `tokens` tokens (module header, `# Windows`): one over
/// the first `body` tokens without a stride, else windows of `body`
/// advanced by `stride`.
pub(crate) fn windows_over(
    tokens: usize,
    body: usize,
    stride: Option<usize>,
    last_remainder: bool,
) -> Vec<(usize, usize)> {
    let Some(stride) = stride.filter(|_| tokens > body) else {
        return vec![(0, tokens.min(body))];
    };
    let mut windows = Vec::new();
    let mut start = 0usize;
    loop {
        let end = start + body;
        if end >= tokens {
            if !last_remainder {
                start = tokens.saturating_sub(body);
            }
            windows.push((start, tokens));
            return windows;
        }
        windows.push((start, end));
        start += stride;
    }
}

impl TextPlan {
    fn new(
        tokenizer: &Tokenizer,
        template: &Template<'_>,
        text: &str,
        body: usize,
        options: &LabelOptions,
    ) -> TextPlan {
        let full = tokenizer.encode(text, None);
        let mut ids = template.inner(&full).to_vec();
        let full_tokens = ids.len();
        let shortened = options.stride.is_none() && ids.len() > body;
        if shortened {
            // The text is cut to the one window, as the reference library
            // shortens it: the ids reported are the ones the model saw.
            ids.truncate(body);
        }
        let windows = windows_over(ids.len(), body, options.stride, options.last_window_remainder);
        TextPlan { ids, full_tokens, shortened, windows }
    }
}

#[allow(clippy::too_many_lines)]
fn label_tokens_with(
    model: &Model,
    texts: &[&str],
    options: &LabelOptions,
    mut timers: Option<&mut Timers>,
) -> Result<LabelTokensResult, Error> {
    let started = Instant::now();
    let path = model.path();
    // The head the configuration announces, which both backends bind.
    let Head::TokenLabels(head_names) = &model.config().head else {
        return Err(Error::argument(format!(
            "{} carries no token-label head; it takes {}",
            model.config().class,
            if model.modules().is_some() { "embed" } else { "the pair-label call" }
        )));
    };
    let labels = head_names.len();
    let names = label_names_for(model.label_names());
    let limit = limit_for(model, options.token_limit)?;
    let tokenizer = model.tokenizer();
    let template = Template::of(tokenizer)?;
    let template = &template;
    let body = limit.checked_sub(template.added()).filter(|&body| body >= 1).ok_or_else(|| {
        Error::argument(format!(
            "a token limit of {limit}; the template adds {} special tokens and leaves no room for a text",
            template.added()
        ))
    })?;
    if let Some(stride) = options.stride
        && !(1..=body).contains(&stride)
    {
        return Err(Error::argument(format!(
            "a stride of {stride}; it lies in 1 to {body}, the window less the special tokens"
        )));
    }
    if texts.is_empty() {
        return Ok(LabelTokensResult { names, texts: Vec::new() });
    }

    let plans: Vec<TextPlan> = timed(&mut timers, CpuStage::Tokenise, || {
        tokenise_parallel(texts, |text| TextPlan::new(tokenizer, template, text, body, options))
    });
    if options.refuse_over_limit
        && let Some((index, plan)) = plans.iter().enumerate().find(|(_, plan)| plan.shortened)
    {
        return Err(over_limit("texts", index, plan.full_tokens + template.added(), limit));
    }
    let (windows, plan) = timed(&mut timers, CpuStage::Pack, || {
        let windows: Vec<Window> = plans
            .iter()
            .flat_map(|plan| {
                plan.windows.iter().map(move |&(start, end)| Window {
                    start,
                    end,
                    encoding: template.wrap(&plan.ids[start..end]),
                })
            })
            .collect();
        let lengths: Vec<usize> = windows.iter().map(|window| window.encoding.len()).collect();
        (windows, pack(&lengths))
    });

    // The scores of every row of every window, in the plan's order.
    let values = match path {
        ModelPath::EncoderBertMlx(mlx) => {
            if timers.is_some() {
                return Err(timers_not_implemented());
            }
            token_scores_mlx(mlx, &plan, &windows)?
        }
        _ => token_scores_metal(model, path, &plan, &windows, labels, &mut timers)?,
    };
    let texts_out = timed(&mut timers, CpuStage::Reorder, || {
        // The first row of every window in the sorted order: the sum of
        // the lengths of the windows sorted before it.
        let mut row_start = vec![0usize; windows.len()];
        let mut at = 0usize;
        for &window in &plan.order {
            row_start[window] = at;
            at += windows[window].encoding.len();
        }
        let threshold = options.threshold();
        let lead = template.leading.len();
        let trail = template.trailing.len();
        let mut window_index = 0usize;
        plans
            .iter()
            .map(|text_plan| {
                let n = text_plan.ids.len();
                // Slots: `lead` leading specials, the text's tokens, `trail`
                // trailing specials; each a running sum of scores and a count.
                let slots = lead + n + trail;
                let mut sums = vec![0.0f64; slots * labels];
                let mut counts = vec![0u32; slots];
                let mut add = |slot: usize, row: &[f32]| {
                    for (sum, &value) in sums[slot * labels..(slot + 1) * labels].iter_mut().zip(row) {
                        *sum += f64::from(value);
                    }
                    counts[slot] += 1;
                };
                for &(start, end) in &text_plan.windows {
                    let window = &windows[window_index];
                    debug_assert!(window.start == start && window.end == end);
                    let rows = &values[row_start[window_index] * labels..];
                    window_index += 1;
                    let row = |position: usize| &rows[position * labels..(position + 1) * labels];
                    let held = end - start;
                    if start == 0 {
                        for position in 0..lead {
                            add(position, row(position));
                        }
                    }
                    for offset in 0..held {
                        add(lead + start + offset, row(lead + offset));
                    }
                    if end == n {
                        for position in 0..trail {
                            add(lead + n + position, row(lead + held + position));
                        }
                    }
                }
                let (first, last) = if options.drop_special_positions { (lead, lead + n) } else { (0, slots) };
                let mut ids = Vec::with_capacity(last - first);
                if !options.drop_special_positions {
                    ids.extend_from_slice(&template.leading);
                }
                ids.extend_from_slice(&text_plan.ids);
                if !options.drop_special_positions {
                    ids.extend_from_slice(&template.trailing);
                }
                let mut labels_out = Vec::with_capacity(last - first);
                let mut scores_out = Vec::with_capacity(last - first);
                let mut averaged = vec![0.0f32; labels];
                for slot in first..last {
                    debug_assert!(counts[slot] > 0, "every position lies in a window");
                    for (value, sum) in averaged.iter_mut().zip(&sums[slot * labels..(slot + 1) * labels]) {
                        *value = (sum / f64::from(counts[slot].max(1))) as f32;
                    }
                    let (label, score) = token_label(&averaged, threshold);
                    labels_out.push(label);
                    scores_out.push(score);
                }
                LabelledText {
                    ids,
                    labels: labels_out,
                    scores: scores_out,
                    shortened: text_plan.shortened,
                    windows: text_plan.windows.len(),
                }
            })
            .collect::<Vec<_>>()
    });
    if let Some(timers) = timers {
        timers.add_call(started.elapsed().as_secs_f64());
    }
    Ok(LabelTokensResult { names, texts: texts_out })
}

/// The scores on the Metal path: the ids and extents uploaded, one command
/// buffer per packed batch with the token head at its end, the scores read
/// back once every pass has completed, `plan.tokens × labels` in the plan's
/// order.
fn token_scores_metal(
    model: &Model,
    path: &ModelPath,
    plan: &Plan,
    windows: &[Window],
    labels: usize,
    timers: &mut Option<&mut Timers>,
) -> Result<Vec<f32>, Error> {
    let device = model.device();
    let precision = path.options().activations;
    let element = precision.size();
    let (inputs, scores) = timed(timers, CpuStage::Upload, || {
        let encodings: Vec<Encoding> = windows.iter().map(|window| window.encoding.clone()).collect();
        Ok::<_, Error>((
            PlanBuffers::new(device, plan, &encodings)?,
            device.new_buffer((plan.tokens * labels * element).max(4))?,
        ))
    })?;
    let pipelines = path.pipelines(model.libraries(), None)?;
    run_plan(model, path, &pipelines, plan, &inputs, timers, |batch| {
        Some(BatchOutput::Head(HeadOutput::Tokens {
            scores: Operand { buffer: &scores, offset: batch.token_start * labels * element },
        }))
    })?;
    // SAFETY: every pass that wrote the scores has completed.
    Ok(timed(timers, CpuStage::Download, || unsafe { read_values(&scores, precision, plan.tokens * labels) }))
}

/// The scores on the MLX path (`crate::mlx::encoder_bert_mlx`, `# The
/// heads`): per packed batch the ids of its windows in the plan's order and
/// its extent table, the same the Metal path uploads, handed to
/// `EncoderBertMlx::token_scores`; the batches' scores back to back are
/// `plan.tokens × labels` in the plan's order, as the Metal path reads them.
fn token_scores_mlx(path: &EncoderBertMlx, plan: &Plan, windows: &[Window]) -> Result<Vec<f32>, Error> {
    let mut values = Vec::new();
    for batch in &plan.batches {
        let ids: Vec<u32> = plan.order[batch.first..batch.first + batch.sequences()]
            .iter()
            .flat_map(|&window| windows[window].encoding.ids.iter().copied())
            .collect();
        values.extend(path.token_scores(&ids, &batch.extents)?);
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_windows_follow_wtpsplit_and_the_two_packages() {
        // A text within the body runs in one window under either setting.
        assert_eq!(windows_over(300, 510, None, false), [(0, 300)]);
        assert_eq!(windows_over(300, 510, Some(256), false), [(0, 300)]);
        assert_eq!(windows_over(0, 510, Some(256), false), [(0, 0)]);
        // Without a stride a longer text is shortened to the body.
        assert_eq!(windows_over(803, 510, None, false), [(0, 510)]);
        // wtpsplit and the sentence package: the last window pulled back to a full body.
        assert_eq!(windows_over(803, 510, Some(256), false), [(0, 510), (256, 766), (293, 803)]);
        // The named-entity package: the last window holds the rest.
        assert_eq!(windows_over(803, 510, Some(128), true), [(0, 510), (128, 638), (256, 766), (384, 803)]);
        // A text exactly one body long is one window; one token more is two.
        assert_eq!(windows_over(510, 510, Some(256), false), [(0, 510)]);
        assert_eq!(windows_over(511, 510, Some(256), false), [(0, 510), (1, 511)]);
    }

    #[test]
    fn a_one_score_head_names_both_of_its_labels() {
        assert_eq!(label_names_for(&["LABEL_0".to_owned()]), ["", "LABEL_0"]);
        let several = ["O".to_owned(), "B-X".to_owned()];
        assert_eq!(label_names_for(&several), several);
        assert!(label_names_for(&[]).is_empty());
    }
}

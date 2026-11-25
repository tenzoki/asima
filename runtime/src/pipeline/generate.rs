//! The generation loop and the scoring call (plan step 53), asirl's own code
//! over the decode seam every generative path gives ([`Decoder`]: `prompt`
//! and `step`, layer plan steps 21 and 22), the same for every backend.
//!
//! # The input
//!
//! A [`Prompt`] is a text or a chat conversation. A conversation is rendered
//! into the prompt text by asirl's template interpreter ([`crate::template`],
//! plan steps 47 and 48) from the model's published `chat_template.jinja`,
//! with the assistant's turn opened (`add_generation_prompt`), the special
//! tokens of `tokenizer_config.json` as template variables (`bos_token`,
//! `eos_token`, `unk_token`, `pad_token` where the file names them, as the
//! reference's `apply_chat_template` passes them) and the caller's variables
//! after them, a later one replacing an earlier one of the same name. The
//! rendered text is tokenised with no special token added, because the
//! template has placed them; a plain text is tokenised as the tokenizer's
//! post-processor prescribes (the 14B's adds `<s>`). Both go through asirl's
//! tokenizer (plan step 46); no backend's tokenizer or template is called.
//! [`Chat`] holds what the conversation needs and is read once, at load.
//!
//! # The loop
//!
//! The prompt's ids but the last are run as one prompt pass, which fills the
//! backend's key-value cache; the last id is then the first `step`, whose
//! scores give the first generated token, and every generated token is the
//! next `step`'s input. The choice is [`super::sampler`]'s, the stop
//! sequences are [`super::stop`]'s, and the text is decoded piece by piece
//! by the tokenizer's streaming decoder with the special tokens left out
//! ([`crate::tokenizer::decode`]), so the pieces joined are the text of the
//! generated ids. Generation ends on the first of:
//!
//! - **an end token** ([`StopCause::EndToken`]): one of the model's end ids,
//!   read as the reference reads them, `eos_token_id` of `config.json`, of
//!   its `text_config` and of `generation_config.json`, and the id of
//!   `tokenizer_config.json`'s `eos_token` (the 9B's `248044` and `248046`,
//!   the 14B's `2`). The end token is counted and not output. With
//!   [`GenerateOptions::ignore_end_token`] set it is generated like any other
//!   token and generation goes on: the token rule of the comparison
//!   (`261109-1831-…`, `### (c)`) needs exactly `max_tokens` tokens;
//! - **a stop sequence** ([`StopCause::Sequence`]): the text ends before it;
//! - **the maximum length** ([`StopCause::Limit`]): `max_tokens` tokens were
//!   generated. Unset, it is what the load's context leaves after the
//!   prompt; a request whose prompt and `max_tokens` do not fit the context
//!   is refused before anything runs.
//!
//! The number of generated tokens and the stop cause are readable while a
//! stream runs and after it ends.
//!
//! # One generation at a time per model
//!
//! A decoder holds one state, so a generation, a stream from its start to
//! its end, and a scoring call each hold the model's [`Lease`] for their
//! whole length: a second one on the same model, from any thread, waits
//! until the first ends or is dropped. A stream that has ended frees the
//! lease at once, before it is dropped.

use std::path::Path;
use std::sync::{Condvar, Mutex};

use super::sampler::{Sampler, SamplingOptions};
use super::stop::StopMatcher;
use crate::error::Error;
use crate::json::Value as Json;
use crate::model::{Decoder, Model};
use crate::template::{Message, Template, Value};
use crate::tokenizer::Tokenizer;
use crate::tokenizer::decode::DecodeStream;

/// The template variables of `tokenizer_config.json` the reference passes,
/// in its order.
const SPECIAL_TOKEN_NAMES: [&str; 4] = ["bos_token", "eos_token", "unk_token", "pad_token"];

/// What a chat conversation needs beside the tokenizer (module header):
/// the template, the special tokens as template variables, the end ids.
///
/// The template is held as its source and parsed again for each render:
/// a parsed template and the interpreter's values share their parts by
/// reference count and are neither `Send` nor `Sync`, while a model is
/// shared between threads. The source is parsed once at load, so that a
/// template the interpreter does not read fails the load; a render parses
/// it again, which costs well under a millisecond against the prompt pass.
#[derive(Debug)]
pub struct Chat {
    source: String,
    path: std::path::PathBuf,
    variables: Vec<(String, String)>,
    end_ids: Vec<u32>,
}

impl Chat {
    /// Reads `chat_template.jinja` and, where they lie there,
    /// `tokenizer_config.json`, `config.json` and `generation_config.json`
    /// of `dir`. A missing template is [`Code::Missing`] naming it and the
    /// directory, and so is a model none of the three names an end token for.
    pub fn read(dir: &Path, tokenizer: &Tokenizer) -> Result<Chat, Error> {
        let template_path = dir.join("chat_template.jinja");
        if !template_path.is_file() {
            return Err(Error::missing(format!(
                "a generative model needs its chat template beside tokenizer.json, and {} is not there",
                template_path.display()
            ))
            .in_file(&template_path));
        }
        let source = std::fs::read_to_string(&template_path)
            .map_err(|error| Error::io(error.to_string()).in_file(&template_path))?;
        Template::parse(&source).map_err(|error| error.in_file(&template_path))?;
        let config_path = dir.join("tokenizer_config.json");
        let tokenizer_config = if config_path.is_file() { Some(Json::read_file(&config_path)?) } else { None };
        let mut variables = Vec::new();
        let mut end_ids = Vec::new();
        for name in SPECIAL_TOKEN_NAMES {
            let Some(content) = tokenizer_config.as_ref().and_then(|config| token_content(config.get(name))) else {
                continue;
            };
            if name == "eos_token" {
                let id = tokenizer.token_to_id(content).ok_or_else(|| {
                    Error::format(format!("eos_token {content:?} is no token of tokenizer.json")).in_file(&config_path)
                })?;
                end_ids.push(id);
            }
            variables.push((name.to_owned(), content.to_owned()));
        }
        // A model of the set ships config.json; a GGUF file a caller brings
        // has none (`crate::model`, `# A GGUF file a caller brings`), and
        // its end token is read from the files beside it alone.
        let config_path = dir.join("config.json");
        if config_path.is_file() {
            let config = Json::read_file(&config_path)?;
            end_ids.extend(eos_ids(Some(&config)));
            end_ids.extend(eos_ids(config.get("text_config")));
        }
        let generation_path = dir.join("generation_config.json");
        if generation_path.is_file() {
            end_ids.extend(eos_ids(Some(&Json::read_file(&generation_path)?)));
        }
        end_ids.sort_unstable();
        end_ids.dedup();
        if end_ids.is_empty() {
            return Err(Error::missing(format!(
                "the model names no end token: no eos_token in tokenizer_config.json and no eos_token_id in config.json or generation_config.json in {}",
                dir.display()
            ))
            .in_file(dir));
        }
        Ok(Chat { source, path: template_path, variables, end_ids })
    }

    /// The end ids, sorted.
    #[must_use]
    pub fn end_ids(&self) -> &[u32] {
        &self.end_ids
    }

    /// The prompt text of a conversation (module header, `# The input`).
    pub fn render(&self, messages: &[Message], variables: &[(String, Value)]) -> Result<String, Error> {
        let template = Template::parse(&self.source).map_err(|error| error.in_file(&self.path))?;
        let mut merged: Vec<(String, Value)> =
            self.variables.iter().map(|(name, content)| (name.clone(), Value::from(content.as_str()))).collect();
        merged.extend(variables.iter().cloned());
        template.render(messages, true, &merged)
    }
}

/// A special token's content in `tokenizer_config.json`: a string, or an
/// object's `content`; `null` and absent are none.
fn token_content(value: Option<&Json>) -> Option<&str> {
    let value = value?;
    value.as_str().or_else(|| value.get("content").and_then(Json::as_str))
}

/// The ids of an `eos_token_id` entry, one id or a list.
fn eos_ids(source: Option<&Json>) -> Vec<u32> {
    let Some(value) = source.and_then(|source| source.get("eos_token_id")) else { return Vec::new() };
    let one = |value: &Json| value.as_u64().and_then(|id| u32::try_from(id).ok());
    match value.as_array() {
        Some(items) => items.iter().filter_map(one).collect(),
        None => one(value).into_iter().collect(),
    }
}

/// The model's one generation at a time (module header).
#[derive(Debug, Default)]
pub struct Lease {
    busy: Mutex<bool>,
    freed: Condvar,
}

/// The lease held; dropping it frees it, from whichever thread drops it.
#[derive(Debug)]
pub struct Held<'m> {
    lease: &'m Lease,
}

impl Lease {
    /// Waits until no generation or scoring call holds the lease, and takes it.
    pub fn take(&self) -> Result<Held<'_>, Error> {
        let poisoned = |_| Error::internal("a generation panicked while it held the model's lease");
        let mut busy = self.busy.lock().map_err(poisoned)?;
        while *busy {
            busy = self.freed.wait(busy).map_err(poisoned)?;
        }
        *busy = true;
        Ok(Held { lease: self })
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        // A poisoned flag is cleared all the same, so that the model stays usable.
        let mut busy = self.lease.busy.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        *busy = false;
        self.lease.freed.notify_one();
    }
}

/// What a generation takes as input (module header, `# The input`).
#[derive(Debug, Clone, Copy)]
pub enum Prompt<'a> {
    /// A text, tokenised as the tokenizer's post-processor prescribes.
    Text(&'a str),
    /// A conversation, rendered through the model's template with the
    /// caller's template variables.
    Chat {
        /// The messages, in order.
        messages: &'a [Message],
        /// The caller's template variables, such as the 9B's
        /// `enable_thinking`.
        variables: &'a [(String, Value)],
    },
}

/// The controls of a generation beside the sampling.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GenerateOptions {
    /// Temperature, top-k, top-p, repetition penalty and the seed.
    pub sampling: SamplingOptions,
    /// The most tokens to generate; `None` for what the context leaves.
    pub max_tokens: Option<usize>,
    /// The stop sequences; none is empty.
    pub stop: Vec<String>,
    /// Generate past the end token (module header).
    pub ignore_end_token: bool,
}

/// Why a generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopCause {
    /// An end token was generated.
    EndToken = 1,
    /// A stop sequence was found.
    Sequence = 2,
    /// The maximum length was reached.
    Limit = 3,
}

impl StopCause {
    /// The number of `ASIRL_STOP_*` of the header.
    #[must_use]
    pub fn number(self) -> i32 {
        self as i32
    }

    /// The name the harness uses (`bench/harness/adapters/base.py`, `STOP_*`).
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            StopCause::EndToken => "end_token",
            StopCause::Sequence => "stop_sequence",
            StopCause::Limit => "limit",
        }
    }
}

/// A complete generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Generated {
    /// The text.
    pub text: String,
    /// The prompt's tokens.
    pub prompt_tokens: usize,
    /// The tokens generated, an end token included.
    pub tokens: usize,
    /// Why generation ended.
    pub stop_cause: StopCause,
}

/// A generation running: pull its pieces with [`Generation::next_piece`].
pub struct Generation<'m> {
    decoder: &'m dyn Decoder,
    tokenizer: &'m Tokenizer,
    end_ids: &'m [u32],
    lease: Option<Held<'m>>,
    sampler: Sampler,
    stop: StopMatcher,
    decode: DecodeStream,
    ignore_end_token: bool,
    max_tokens: usize,
    prompt_tokens: usize,
    generated: usize,
    /// The id the next `step` takes.
    input: u32,
    cause: Option<StopCause>,
}

impl std::fmt::Debug for Generation<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Generation")
            .field("prompt_tokens", &self.prompt_tokens)
            .field("generated", &self.generated)
            .field("max_tokens", &self.max_tokens)
            .field("cause", &self.cause)
            .finish_non_exhaustive()
    }
}

/// The ids of `prompt` (module header, `# The input`).
pub fn prompt_ids(model: &Model, prompt: Prompt<'_>) -> Result<Vec<u32>, Error> {
    let chat = generative(model, "generate")?.1;
    let ids = match prompt {
        Prompt::Text(text) => model.tokenizer().encode(text, None).ids,
        Prompt::Chat { messages, variables } => chat_prompt_ids(chat, model.tokenizer(), messages, variables)?,
    };
    if ids.is_empty() {
        return Err(Error::argument("the prompt gives no tokens"));
    }
    Ok(ids)
}

/// The ids of a conversation: rendered through `chat` and tokenised with
/// no special token added (module header, `# The input`).
pub fn chat_prompt_ids(
    chat: &Chat,
    tokenizer: &Tokenizer,
    messages: &[Message],
    variables: &[(String, Value)],
) -> Result<Vec<u32>, Error> {
    if messages.is_empty() {
        return Err(Error::argument("a chat prompt of no messages"));
    }
    Ok(tokenizer.encode_without_special_tokens(&chat.render(messages, variables)?))
}

/// The decoder and the chat setup of a generative model, or an argument
/// error naming the call an encoder takes.
fn generative<'m>(model: &'m Model, call: &str) -> Result<(&'m dyn Decoder, &'m Chat), Error> {
    match (model.decoder(), model.chat()) {
        (Some(decoder), Some(chat)) => Ok((decoder, chat)),
        _ => Err(Error::argument(format!(
            "{} is not a generative model; it takes {}, not {call}",
            model.config().class,
            crate::model::model_kind(model.config())
        ))),
    }
}

impl<'m> Generation<'m> {
    /// Starts a generation: the lease, the prompt's ids, the prompt pass and
    /// the checks of the options, so that a request that cannot run fails
    /// here and not in a later [`Generation::next_piece`].
    ///
    /// # Panics
    ///
    /// Never: the prompt was checked to hold a token before it is split.
    pub fn start(model: &'m Model, prompt: Prompt<'_>, options: &GenerateOptions) -> Result<Generation<'m>, Error> {
        let (decoder, chat) = generative(model, "generate")?;
        let tokenizer = model.tokenizer();
        let ids = prompt_ids(model, prompt)?;
        let context = decoder.context();
        let room = (context + 1).saturating_sub(ids.len());
        let max_tokens = match options.max_tokens {
            Some(0) => {
                return Err(Error::argument(
                    "max_tokens is 0; it takes at least 1, or none for what the context leaves",
                ));
            }
            Some(max) if max > room => {
                return Err(Error::argument(format!(
                    "a prompt of {} tokens and max_tokens {max} need {} positions, and the load holds {context}",
                    ids.len(),
                    ids.len() + max - 1
                )));
            }
            Some(max) => max,
            None if room == 0 => {
                return Err(Error::argument(format!(
                    "a prompt of {} tokens leaves no room in the {context} positions of the load",
                    ids.len()
                )));
            }
            None => room,
        };
        let stop = StopMatcher::new(&options.stop)?;
        let mut sampler = Sampler::new(options.sampling)?;
        for &id in &ids {
            sampler.observe(id);
        }
        let lease = model.lease().take()?;
        let (&last, head) = ids.split_last().expect("a prompt holds a token");
        if head.is_empty() {
            decoder.reset()?;
        } else {
            decoder.prompt(head)?;
        }
        Ok(Generation {
            decoder,
            tokenizer,
            end_ids: chat.end_ids(),
            lease: Some(lease),
            sampler,
            stop,
            decode: DecodeStream::new(true),
            ignore_end_token: options.ignore_end_token,
            max_tokens,
            prompt_tokens: ids.len(),
            generated: 0,
            input: last,
            cause: None,
        })
    }

    /// The next piece of text, which may be empty while a character or a
    /// possible stop sequence is held back; `None` once the generation has
    /// ended and its last piece was returned. Each piece but the last stands
    /// for one generated token.
    pub fn next_piece(&mut self) -> Result<Option<String>, Error> {
        if self.cause.is_some() {
            return Ok(None);
        }
        let outcome = self.advance();
        if outcome.is_err() {
            // A failed step ends the generation; the lease is freed.
            self.lease = None;
        }
        outcome.map(Some)
    }

    fn advance(&mut self) -> Result<String, Error> {
        let mut scores = self.decoder.step(self.input)?;
        let id = self.sampler.choose(&mut scores)?;
        self.sampler.observe(id);
        self.generated += 1;
        if !self.ignore_end_token && self.end_ids.contains(&id) {
            return Ok(self.end(StopCause::EndToken, String::new()));
        }
        let text = self.tokenizer.decode_piece(&mut self.decode, &[id])?;
        let matched = self.stop.push(&text);
        if matched.stopped {
            return Ok(self.end(StopCause::Sequence, matched.text));
        }
        if self.generated == self.max_tokens {
            return Ok(self.end(StopCause::Limit, matched.text));
        }
        self.input = id;
        Ok(matched.text)
    }

    /// Ends the generation with `cause`: the text still held back joins
    /// `text` unless a stop sequence ended it, and the lease is freed.
    fn end(&mut self, cause: StopCause, mut text: String) -> String {
        self.lease = None;
        self.cause = Some(cause);
        if cause == StopCause::Sequence {
            return text;
        }
        let tail = std::mem::take(&mut self.decode).finish();
        let matched = self.stop.push(&tail);
        text.push_str(&matched.text);
        if matched.stopped {
            self.cause = Some(StopCause::Sequence);
        } else {
            text.push_str(&std::mem::take(&mut self.stop).finish());
        }
        text
    }

    /// The tokens of the prompt.
    #[must_use]
    pub fn prompt_tokens(&self) -> usize {
        self.prompt_tokens
    }

    /// The tokens generated so far, an end token included.
    #[must_use]
    pub fn token_count(&self) -> usize {
        self.generated
    }

    /// Why the generation ended; `None` while it runs.
    #[must_use]
    pub fn stop_cause(&self) -> Option<StopCause> {
        self.cause
    }

    /// Runs the generation to its end and returns it whole.
    ///
    /// # Panics
    ///
    /// Never: a generation whose pieces are all returned has its cause set.
    pub fn complete(mut self) -> Result<Generated, Error> {
        let mut text = String::new();
        while let Some(piece) = self.next_piece()? {
            text.push_str(&piece);
        }
        Ok(Generated {
            text,
            prompt_tokens: self.prompt_tokens,
            tokens: self.generated,
            stop_cause: self.cause.expect("an ended generation has a cause"),
        })
    }
}

/// For a sequence of token ids, the most likely next token after each of
/// its positions, from one prompt pass (the scoring call of `## API
/// Changes`): the measurement of the closeness of generated text.
pub fn score(model: &Model, ids: &[u32]) -> Result<Vec<u32>, Error> {
    let (decoder, _) = generative(model, "score")?;
    if ids.is_empty() {
        return Err(Error::argument("a sequence of no tokens"));
    }
    // Each decoder holds the ids to its vocabulary before it runs them.
    let _lease = model.lease().take()?;
    decoder.prompt(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_end_ids_are_read_from_every_place_the_reference_reads() {
        let config = Json::parse(br#"{"eos_token_id": [2, 7], "text_config": {"eos_token_id": 9}}"#).expect("JSON");
        assert_eq!(eos_ids(Some(&config)), [2, 7]);
        assert_eq!(eos_ids(config.get("text_config")), [9]);
        assert!(eos_ids(None).is_empty());
        let tokens = Json::parse(br#"{"bos_token": null, "eos_token": {"content": "</s>"}, "pad_token": "<pad>"}"#)
            .expect("JSON");
        assert_eq!(token_content(tokens.get("bos_token")), None);
        assert_eq!(token_content(tokens.get("eos_token")), Some("</s>"));
        assert_eq!(token_content(tokens.get("pad_token")), Some("<pad>"));
    }

    #[test]
    fn a_lease_waits_for_the_one_held_and_is_freed_from_another_thread() {
        let lease: &'static Lease = Box::leak(Box::new(Lease::default()));
        let held = lease.take().expect("the lease");
        let waiting = std::thread::spawn(move || {
            let started = std::time::Instant::now();
            drop(lease.take().expect("the lease after the first"));
            started.elapsed()
        });
        std::thread::sleep(std::time::Duration::from_millis(50));
        // Freed from another thread than the one that took it.
        std::thread::spawn(move || drop(held)).join().expect("freed");
        assert!(waiting.join().expect("the waiter") >= std::time::Duration::from_millis(40));
        drop(lease.take().expect("free again"));
    }

    #[test]
    fn the_stop_causes_carry_the_header_numbers_and_the_harness_names() {
        assert_eq!([StopCause::EndToken, StopCause::Sequence, StopCause::Limit].map(StopCause::number), [1, 2, 3]);
        assert_eq!(StopCause::Sequence.name(), "stop_sequence");
    }
}

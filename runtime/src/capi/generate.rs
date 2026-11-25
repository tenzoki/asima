//! The generation calls and the scoring call (header: `asirl_generate_start`,
//! `asirl_generate_next`, `asirl_generate`, the `asirl_generation_*`
//! accessors and `asirl_score`), over [`crate::pipeline::generate`].
//!
//! A generation handle borrows the model it was started on: the header's
//! contract is that the model outlives every generation started on it, so
//! the borrow is widened to `'static` here and never escapes the handle.

use std::ffi::c_char;
use std::ptr;

use crate::error::Error;
use crate::json::Value as Json;
use crate::pipeline::generate::{GenerateOptions, Generation, Prompt, StopCause};
use crate::pipeline::sampler::SamplingOptions;
use crate::template::{Message, Value};

use super::{ASIRL_OK, asirl_error, asirl_model, fail, guarded, model_ref, succeed, text_argument, texts_argument};

/// `ASIRL_DONE` of the header: `asirl_generate_next` has no piece left.
pub const ASIRL_DONE: i32 = -1;

/// `ASIRL_STOP_NONE` of the header: the generation runs.
pub const ASIRL_STOP_NONE: i32 = 0;
/// `ASIRL_STOP_END_TOKEN` of the header.
pub const ASIRL_STOP_END_TOKEN: i32 = StopCause::EndToken as i32;
/// `ASIRL_STOP_SEQUENCE` of the header.
pub const ASIRL_STOP_SEQUENCE: i32 = StopCause::Sequence as i32;
/// `ASIRL_STOP_LIMIT` of the header.
pub const ASIRL_STOP_LIMIT: i32 = StopCause::Limit as i32;

/// `asirl_message` of the header: one message of a conversation.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct asirl_message {
    /// `system`, `user` or `assistant`.
    pub role: *const c_char,
    /// The text.
    pub content: *const c_char,
    /// An assistant turn's reasoning; NULL for none.
    pub reasoning_content: *const c_char,
}

/// `asirl_template_variable` of the header: a template variable by name,
/// its value as JSON text.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct asirl_template_variable {
    /// The variable's name.
    pub name: *const c_char,
    /// Its value as JSON, for example `false`.
    pub value_json: *const c_char,
}

/// `asirl_prompt` of the header: a text, or a conversation with template
/// variables.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct asirl_prompt {
    /// A plain prompt; NULL for a conversation.
    pub text: *const c_char,
    /// The messages of a conversation.
    pub messages: *const asirl_message,
    /// How many messages.
    pub message_count: usize,
    /// The caller's template variables.
    pub variables: *const asirl_template_variable,
    /// How many variables.
    pub variable_count: usize,
}

/// `asirl_generate_options` of the header; zero sets nothing.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct asirl_generate_options {
    /// 0: greedy; above 0 the softmax temperature.
    pub temperature: f32,
    /// 0: every token; else the `top_k` highest.
    pub top_k: u32,
    /// 0: every token (as 1); else the nucleus mass.
    pub top_p: f32,
    /// 0: no penalty (as 1); else the penalty on a seen token.
    pub repetition_penalty: f32,
    /// The seed of the draw.
    pub seed: u64,
    /// 0: what the context leaves; else the most tokens to generate.
    pub max_tokens: usize,
    /// The stop sequences.
    pub stop: *const *const c_char,
    /// How many stop sequences.
    pub stop_count: usize,
    /// 1: generate past the end token.
    pub ignore_end_token: i32,
}

impl Default for asirl_generate_options {
    fn default() -> Self {
        asirl_generate_options {
            temperature: 0.0,
            top_k: 0,
            top_p: 0.0,
            repetition_penalty: 0.0,
            seed: 0,
            max_tokens: 0,
            stop: ptr::null(),
            stop_count: 0,
            ignore_end_token: 0,
        }
    }
}

impl asirl_generate_options {
    /// # Safety
    ///
    /// `stop` points to `stop_count` NUL-terminated strings, or
    /// `stop_count` is 0.
    unsafe fn to_options(self) -> Result<GenerateOptions, Error> {
        // SAFETY: the caller's contract above.
        let stop = unsafe { texts_argument(self.stop, self.stop_count, "options.stop") }?;
        Ok(GenerateOptions {
            sampling: SamplingOptions {
                temperature: self.temperature,
                top_k: self.top_k as usize,
                top_p: if self.top_p == 0.0 { 1.0 } else { self.top_p },
                repetition_penalty: if self.repetition_penalty == 0.0 { 1.0 } else { self.repetition_penalty },
                seed: self.seed,
            },
            max_tokens: (self.max_tokens > 0).then_some(self.max_tokens),
            stop: stop.into_iter().map(str::to_owned).collect(),
            ignore_end_token: self.ignore_end_token != 0,
        })
    }
}

/// `asirl_piece` of the header: the text of one step.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct asirl_piece {
    /// The piece's UTF-8 bytes, NUL-terminated, owned by the generation.
    pub text: *const c_char,
    /// The bytes before the NUL.
    pub length: usize,
}

/// A prompt as the loop takes it, owning what it read from the caller.
enum OwnedPrompt {
    Text(String),
    Chat { messages: Vec<Message>, variables: Vec<(String, Value)> },
}

impl OwnedPrompt {
    /// # Safety
    ///
    /// `prompt` is a valid `asirl_prompt` whose strings and arrays hold
    /// what its counts say.
    unsafe fn read(prompt: &asirl_prompt) -> Result<OwnedPrompt, Error> {
        if !prompt.text.is_null() {
            if prompt.message_count > 0 || prompt.variable_count > 0 {
                return Err(Error::argument(
                    "prompt.text and prompt.messages are both set; a prompt is one or the other",
                ));
            }
            // SAFETY: the caller's contract above.
            return Ok(OwnedPrompt::Text(unsafe { text_argument(prompt.text, "prompt.text") }?.to_owned()));
        }
        if prompt.messages.is_null() || prompt.message_count == 0 {
            return Err(Error::argument("the prompt holds neither a text nor messages"));
        }
        if prompt.variables.is_null() && prompt.variable_count > 0 {
            return Err(Error::argument(format!("prompt.variables is NULL for a count of {}", prompt.variable_count)));
        }
        let mut messages = Vec::with_capacity(prompt.message_count);
        for index in 0..prompt.message_count {
            // SAFETY: the caller's contract above: `message_count` messages.
            let message = unsafe { *prompt.messages.add(index) };
            // SAFETY: as above, for the message's strings.
            let role = unsafe { text_argument(message.role, &format!("prompt.messages[{index}].role")) }?;
            // SAFETY: as above.
            let content = unsafe { text_argument(message.content, &format!("prompt.messages[{index}].content")) }?;
            let reasoning_content = if message.reasoning_content.is_null() {
                None
            } else {
                // SAFETY: as above.
                let what = format!("prompt.messages[{index}].reasoning_content");
                Some(unsafe { text_argument(message.reasoning_content, &what) }?.to_owned())
            };
            messages.push(Message { role: role.to_owned(), content: content.to_owned(), reasoning_content });
        }
        let mut variables = Vec::with_capacity(prompt.variable_count);
        for index in 0..prompt.variable_count {
            // SAFETY: the caller's contract above: `variable_count` variables.
            let variable = unsafe { *prompt.variables.add(index) };
            // SAFETY: as above.
            let name = unsafe { text_argument(variable.name, &format!("prompt.variables[{index}].name")) }?;
            // SAFETY: as above.
            let json = unsafe { text_argument(variable.value_json, &format!("prompt.variables[{index}].value_json")) }?;
            let value = Json::parse(json.as_bytes()).map_err(|error| {
                Error::argument(format!(
                    "prompt.variables[{index}].value_json ({name}) is not JSON: {}",
                    error.reason()
                ))
            })?;
            variables.push((name.to_owned(), Value::from_json(&value)));
        }
        Ok(OwnedPrompt::Chat { messages, variables })
    }

    fn as_prompt(&self) -> Prompt<'_> {
        match self {
            OwnedPrompt::Text(text) => Prompt::Text(text),
            OwnedPrompt::Chat { messages, variables } => Prompt::Chat { messages, variables },
        }
    }
}

/// A generation behind `asirl_generation *`: the loop, the bytes of the
/// last piece and of the whole text so far, each with a NUL after it.
pub struct asirl_generation {
    generation: Generation<'static>,
    piece: Vec<u8>,
    text: Vec<u8>,
    /// The text so far without the NUL, which `text` carries for C.
    length: usize,
}

impl asirl_generation {
    fn new(generation: Generation<'static>) -> asirl_generation {
        asirl_generation { generation, piece: vec![0], text: vec![0], length: 0 }
    }

    /// Pulls the next piece into `piece` and appends it to the text; false
    /// once the generation has ended and its last piece was taken.
    fn pull(&mut self) -> Result<bool, Error> {
        let Some(piece) = self.generation.next_piece()? else { return Ok(false) };
        self.piece.clear();
        self.piece.extend_from_slice(piece.as_bytes());
        self.piece.push(0);
        self.text.pop();
        self.text.extend_from_slice(piece.as_bytes());
        self.length = self.text.len();
        self.text.push(0);
        Ok(true)
    }
}

/// Reads the arguments every start shares and starts the generation.
///
/// # Safety
///
/// As for `asirl_generate_start`.
unsafe fn start(
    model: *mut asirl_model,
    prompt: *const asirl_prompt,
    options: *const asirl_generate_options,
) -> Result<asirl_generation, Error> {
    // SAFETY: the caller's contract.
    let model = unsafe { model_ref(model) }?;
    if prompt.is_null() {
        return Err(Error::argument("prompt is NULL"));
    }
    // SAFETY: the caller's contract.
    let owned = unsafe { OwnedPrompt::read(&*prompt) }?;
    // SAFETY: the caller's contract.
    let options = if options.is_null() { asirl_generate_options::default() } else { unsafe { *options } };
    // SAFETY: the caller's contract covers the stop strings.
    let options = unsafe { options.to_options() }?;
    // SAFETY: the header's contract: the model outlives the generation
    // (module header), and the handle is all the borrow reaches.
    let model: &'static crate::model::Model = unsafe { &*ptr::from_ref(model) };
    Ok(asirl_generation::new(model.generate_start(owned.as_prompt(), &options)?))
}

/// Starts a generation (header: `asirl_generate_start`).
///
/// # Safety
///
/// `model` is a live handle that outlives the generation; `prompt` points
/// to an `asirl_prompt` whose strings and arrays hold what its counts say;
/// `options` is NULL or points to an `asirl_generate_options` whose `stop`
/// holds `stop_count` strings; `out` is a valid pointer to write; `error`
/// is NULL or one.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_generate_start(
    model: *mut asirl_model,
    prompt: *const asirl_prompt,
    options: *const asirl_generate_options,
    out: *mut *mut asirl_generation,
    error: *mut *mut asirl_error,
) -> i32 {
    let started = guarded(|| {
        if out.is_null() {
            return Err(Error::argument("out is NULL"));
        }
        // SAFETY: the caller's contract above.
        unsafe { start(model, prompt, options) }
    });
    match started {
        // SAFETY: `out` was checked above; `error` by the caller's contract.
        Ok(generation) => unsafe { succeed(out, error, generation) },
        // SAFETY: the caller's contract above.
        Err(failure) => unsafe { fail(error, &failure) },
    }
}

/// The next piece of a generation (header: `asirl_generate_next`):
/// `ASIRL_OK` with `piece` filled, `ASIRL_DONE` when nothing is left, or an
/// error's code.
///
/// # Safety
///
/// `generation` is a live handle; `piece` is a valid pointer to write;
/// `error` is NULL or one.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_generate_next(
    generation: *mut asirl_generation,
    piece: *mut asirl_piece,
    error: *mut *mut asirl_error,
) -> i32 {
    let pulled = guarded(|| {
        if generation.is_null() {
            return Err(Error::argument("generation is NULL"));
        }
        if piece.is_null() {
            return Err(Error::argument("piece is NULL"));
        }
        // SAFETY: the caller's contract above.
        let handle = unsafe { &mut *generation };
        let more = handle.pull()?;
        // SAFETY: `piece` was checked above.
        unsafe {
            *piece = if more {
                asirl_piece { text: handle.piece.as_ptr().cast::<c_char>(), length: handle.piece.len() - 1 }
            } else {
                asirl_piece { text: super::EMPTY_C.as_ptr().cast::<c_char>(), length: 0 }
            };
        }
        Ok(more)
    });
    match pulled {
        Ok(more) => {
            if !error.is_null() {
                // SAFETY: the caller's contract above.
                unsafe { *error = ptr::null_mut() };
            }
            if more { ASIRL_OK } else { ASIRL_DONE }
        }
        // SAFETY: the caller's contract above.
        Err(failure) => unsafe { fail(error, &failure) },
    }
}

/// Generates to the end (header: `asirl_generate`): the handle then holds
/// the whole text, the token count and the stop cause.
///
/// # Safety
///
/// As for `asirl_generate_start`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_generate(
    model: *mut asirl_model,
    prompt: *const asirl_prompt,
    options: *const asirl_generate_options,
    out: *mut *mut asirl_generation,
    error: *mut *mut asirl_error,
) -> i32 {
    let generated = guarded(|| {
        if out.is_null() {
            return Err(Error::argument("out is NULL"));
        }
        // SAFETY: the caller's contract above.
        let mut handle = unsafe { start(model, prompt, options) }?;
        while handle.pull()? {}
        Ok(handle)
    });
    match generated {
        // SAFETY: `out` was checked above; `error` by the caller's contract.
        Ok(generation) => unsafe { succeed(out, error, generation) },
        // SAFETY: the caller's contract above.
        Err(failure) => unsafe { fail(error, &failure) },
    }
}

/// The text generated so far, NUL-terminated (header:
/// `asirl_generation_text`); "" for NULL. It belongs to the generation and
/// stays valid until the next call on it.
///
/// # Safety
///
/// `generation` is NULL or a live handle; `length` is NULL or a valid
/// pointer to write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_generation_text(
    generation: *const asirl_generation,
    length: *mut usize,
) -> *const c_char {
    // SAFETY: the caller's contract above.
    let (text, bytes) = match unsafe { generation.as_ref() } {
        Some(handle) => (handle.text.as_ptr().cast::<c_char>(), handle.length),
        None => (super::EMPTY_C.as_ptr().cast::<c_char>(), 0),
    };
    if !length.is_null() {
        // SAFETY: the caller's contract above.
        unsafe { *length = bytes };
    }
    text
}

/// The prompt's tokens (header: `asirl_generation_prompt_tokens`); 0 for
/// NULL.
///
/// # Safety
///
/// `generation` is NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_generation_prompt_tokens(generation: *const asirl_generation) -> usize {
    // SAFETY: the caller's contract above.
    unsafe { generation.as_ref() }.map_or(0, |handle| handle.generation.prompt_tokens())
}

/// The tokens generated so far (header: `asirl_generation_token_count`);
/// 0 for NULL.
///
/// # Safety
///
/// `generation` is NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_generation_token_count(generation: *const asirl_generation) -> usize {
    // SAFETY: the caller's contract above.
    unsafe { generation.as_ref() }.map_or(0, |handle| handle.generation.token_count())
}

/// Why the generation ended (header: `asirl_generation_stop_cause`): one
/// of `ASIRL_STOP_*`, `ASIRL_STOP_NONE` while it runs and for NULL.
///
/// # Safety
///
/// `generation` is NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_generation_stop_cause(generation: *const asirl_generation) -> i32 {
    // SAFETY: the caller's contract above.
    unsafe { generation.as_ref() }
        .and_then(|handle| handle.generation.stop_cause())
        .map_or(ASIRL_STOP_NONE, StopCause::number)
}

/// Releases a generation (header: `asirl_generation_release`); one that
/// had not ended frees the model for the next.
///
/// # Safety
///
/// `generation` is NULL or a handle a start handed out, released once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_generation_release(generation: *mut asirl_generation) {
    if generation.is_null() {
        return;
    }
    // SAFETY: the caller's contract above; a panic in a destructor is
    // swallowed rather than aborting the caller.
    let _ = guarded(|| {
        drop(unsafe { Box::from_raw(generation) });
        Ok(())
    });
}

/// The most likely next token after every position of `ids` (header:
/// `asirl_score`), written to `most_likely_next`, `count` of them.
///
/// # Safety
///
/// `model` is a live handle; `ids` and `most_likely_next` each point to
/// `count` values; `error` is NULL or a valid pointer to write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn asirl_score(
    model: *mut asirl_model,
    ids: *const u32,
    count: usize,
    most_likely_next: *mut u32,
    error: *mut *mut asirl_error,
) -> i32 {
    let scored = guarded(|| {
        // SAFETY: the caller's contract above.
        let model = unsafe { model_ref(model) }?;
        if count == 0 {
            return Err(Error::argument("a sequence of no tokens"));
        }
        if ids.is_null() || most_likely_next.is_null() {
            return Err(Error::argument("ids or most_likely_next is NULL"));
        }
        // SAFETY: the caller's contract above: `count` ids.
        let sequence = unsafe { std::slice::from_raw_parts(ids, count) };
        let picked = model.score(sequence)?;
        if picked.len() != count {
            return Err(Error::internal(format!("the decoder scored {} of {count} positions", picked.len())));
        }
        // SAFETY: the caller's contract above: room for `count` values.
        unsafe { std::slice::from_raw_parts_mut(most_likely_next, count) }.copy_from_slice(&picked);
        Ok(())
    });
    match scored {
        Ok(()) => {
            if !error.is_null() {
                // SAFETY: the caller's contract above.
                unsafe { *error = ptr::null_mut() };
            }
            ASIRL_OK
        }
        // SAFETY: the caller's contract above.
        Err(failure) => unsafe { fail(error, &failure) },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::{CStr, CString};

    #[test]
    fn zero_options_are_greedy_with_no_penalty_and_no_limit() {
        // SAFETY: no stop strings.
        let options = unsafe { asirl_generate_options::default().to_options() }.expect("the defaults");
        assert_eq!(options, GenerateOptions::default());
        let stops = [CString::new("\n\n").expect("a C string")];
        let pointers: Vec<*const c_char> = stops.iter().map(|stop| stop.as_ptr()).collect();
        let raw = asirl_generate_options {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            repetition_penalty: 1.1,
            seed: 9,
            max_tokens: 64,
            stop: pointers.as_ptr(),
            stop_count: 1,
            ignore_end_token: 1,
        };
        // SAFETY: one live stop string.
        let options = unsafe { raw.to_options() }.expect("the options");
        assert_eq!(
            options,
            GenerateOptions {
                sampling: SamplingOptions { temperature: 0.7, top_k: 40, top_p: 0.9, repetition_penalty: 1.1, seed: 9 },
                max_tokens: Some(64),
                stop: vec!["\n\n".to_owned()],
                ignore_end_token: true,
            }
        );
    }

    #[test]
    fn a_prompt_is_a_text_or_messages_with_json_variables_and_never_both() {
        let text = CString::new("Hello").expect("a C string");
        let role = CString::new("user").expect("a C string");
        let content = CString::new("Hi").expect("a C string");
        let name = CString::new("enable_thinking").expect("a C string");
        let value = CString::new("false").expect("a C string");
        let messages =
            [asirl_message { role: role.as_ptr(), content: content.as_ptr(), reasoning_content: ptr::null() }];
        let variables = [asirl_template_variable { name: name.as_ptr(), value_json: value.as_ptr() }];
        let chat = asirl_prompt {
            text: ptr::null(),
            messages: messages.as_ptr(),
            message_count: 1,
            variables: variables.as_ptr(),
            variable_count: 1,
        };
        // SAFETY: live strings and arrays.
        match unsafe { OwnedPrompt::read(&chat) }.expect("a conversation") {
            OwnedPrompt::Chat { messages, variables } => {
                assert_eq!(messages, [Message::new("user", "Hi")]);
                assert_eq!(variables.len(), 1);
                assert_eq!(variables[0].0, "enable_thinking");
                assert!(matches!(variables[0].1, Value::Bool(false)));
            }
            OwnedPrompt::Text(_) => panic!("a conversation read as a text"),
        }
        let both = asirl_prompt { text: text.as_ptr(), ..chat };
        // SAFETY: as above.
        assert!(unsafe { OwnedPrompt::read(&both) }.is_err());
        let neither =
            asirl_prompt { messages: ptr::null(), message_count: 0, variables: ptr::null(), variable_count: 0, ..chat };
        // SAFETY: as above.
        assert!(unsafe { OwnedPrompt::read(&neither) }.is_err());
        let broken = CString::new("{nope").expect("a C string");
        let variables = [asirl_template_variable { name: name.as_ptr(), value_json: broken.as_ptr() }];
        let bad = asirl_prompt { variables: variables.as_ptr(), ..chat };
        // SAFETY: as above.
        let error = unsafe { OwnedPrompt::read(&bad) }.err().expect("not JSON");
        assert!(error.to_string().contains("enable_thinking"), "{error}");
    }

    #[test]
    fn null_handles_are_argument_errors_or_zero_and_no_crash() {
        let mut out: *mut asirl_generation = ptr::null_mut();
        let mut error: *mut asirl_error = ptr::null_mut();
        // SAFETY: a NULL model with valid out and error pointers.
        let status =
            unsafe { asirl_generate_start(ptr::null_mut(), ptr::null(), ptr::null(), &raw mut out, &raw mut error) };
        assert_eq!(status, crate::error::Code::Argument.number());
        assert!(out.is_null());
        // SAFETY: the error the call handed out.
        unsafe { super::super::asirl_error_free(error) };
        let mut piece = asirl_piece { text: ptr::null(), length: 7 };
        // SAFETY: a NULL generation, error dropped.
        let status = unsafe { asirl_generate_next(ptr::null_mut(), &raw mut piece, ptr::null_mut()) };
        assert_eq!(status, crate::error::Code::Argument.number());
        // SAFETY: NULL is accepted by every accessor and the release.
        unsafe {
            assert_eq!(asirl_generation_token_count(ptr::null()), 0);
            assert_eq!(asirl_generation_prompt_tokens(ptr::null()), 0);
            assert_eq!(asirl_generation_stop_cause(ptr::null()), ASIRL_STOP_NONE);
            let mut length = 7usize;
            assert_eq!(CStr::from_ptr(asirl_generation_text(ptr::null(), &raw mut length)).to_bytes(), b"");
            assert_eq!(length, 0);
            asirl_generation_release(ptr::null_mut());
        }
        let ids = [1u32];
        let mut next = [0u32];
        // SAFETY: a NULL model.
        let status = unsafe { asirl_score(ptr::null_mut(), ids.as_ptr(), 1, next.as_mut_ptr(), ptr::null_mut()) };
        assert_eq!(status, crate::error::Code::Argument.number());
        assert_eq!([ASIRL_STOP_END_TOKEN, ASIRL_STOP_SEQUENCE, ASIRL_STOP_LIMIT], [1, 2, 3]);
        const { assert!(ASIRL_DONE < 0 && ASIRL_DONE != ASIRL_OK) };
    }
}

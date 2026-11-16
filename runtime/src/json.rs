//! A JSON reader over the standard library, for the model files: `config.json`
//! of every model, `tokenizer.json` (17 MiB for the Unigram tokenizers), the
//! header of a safetensors file (step 27) and the header of asirl's own
//! weight cache. It reads RFC 8259 JSON and nothing beside it: no comments, no
//! trailing commas, no `NaN`, no byte-order mark.
//!
//! Two ways to read. [`Value::parse`] and [`Value::read_file`] build a tree,
//! which is right for a configuration of a few hundred bytes. [`Parser`] is
//! the reader under the tree: it hands out one [`Event`] at a time, so a
//! caller walks a large object or array incrementally, reads the members it
//! wants with [`Parser::read_value`] and passes the rest with
//! [`Parser::skip_value`], without the whole file as a tree in memory. A
//! string the file holds without escapes is borrowed from the input in both
//! modes of the parser; the tree copies it.
//!
//! **Strings** are kept exactly. An escaped surrogate pair becomes the
//! character it encodes. A *lone* surrogate (`"\uD800"` without its partner,
//! or `"\uDC00"` on its own) is refused with a format error that names the
//! escape: a Rust string cannot hold one, and a replacement character in its
//! place would be a silent change of the file's content. No file of the model
//! set holds one (the conformance test over the real files checks this), so
//! refusing is exact where substituting would not be. An unescaped control
//! character below U+0020 is refused, as the grammar requires, and invalid
//! UTF-8 is refused naming the byte.
//!
//! **Numbers** keep what the lexeme says. An integer lexeme (no fraction, no
//! exponent) that fits `i64` is [`Number::Integer`]; every other lexeme is
//! [`Number::Float`], converted by the standard library, which rounds
//! correctly, so `1e-12` and `1000000000.0` are floats and `1000000` is an
//! integer. `-0` stays the float `-0.0`. An integer lexeme beyond `i64` is a
//! float too, and a lexeme the conversion cannot represent (`1e999`) is a
//! format error.
//!
//! **Objects** keep their members in file order. The tree refuses a duplicate
//! key with a format error that names it, because two values under one key
//! have no right answer. The event stream reports every key as it stands and
//! leaves duplicates to its caller, which sees each one.
//!
//! **Nesting** is bounded by [`MAX_DEPTH`]; a deeper document is a format
//! error. The bound exists so that the recursive tree builder cannot overrun
//! its stack on hostile input, and no model file comes near it.
//!
//! An error is [`Code::Format`](crate::error::Code::Format) with the line and
//! the column (both counted from 1; the column counts bytes) of the offending
//! place; the caller that knows the file adds it.

use std::borrow::Cow;
use std::fmt;
use std::fs;
use std::path::Path;

use crate::error::Error;

/// The deepest nesting of arrays and objects the reader accepts.
pub const MAX_DEPTH: usize = 128;

/// A number as the file wrote it: an integer lexeme that fits `i64`, or
/// anything else as a float.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Number {
    /// An integer lexeme within `i64`.
    Integer(i64),
    /// A lexeme with a fraction or an exponent, `-0`, or an integer beyond
    /// `i64`.
    Float(f64),
}

impl Number {
    /// The value as a float; an integer is converted.
    #[must_use]
    pub fn as_f64(self) -> f64 {
        match self {
            Number::Integer(value) => value as f64,
            Number::Float(value) => value,
        }
    }

    /// The value of an integer lexeme; `None` for a float.
    #[must_use]
    pub fn as_i64(self) -> Option<i64> {
        match self {
            Number::Integer(value) => Some(value),
            Number::Float(_) => None,
        }
    }

    /// The value of a non-negative integer lexeme; `None` otherwise.
    #[must_use]
    pub fn as_u64(self) -> Option<u64> {
        self.as_i64().and_then(|value| u64::try_from(value).ok())
    }
}

impl fmt::Display for Number {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Number::Integer(value) => write!(f, "{value}"),
            Number::Float(value) => write!(f, "{value:?}"),
        }
    }
}

/// A JSON document as a tree.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// `null`.
    Null,
    /// `true` or `false`.
    Bool(bool),
    /// A number.
    Number(Number),
    /// A string.
    String(String),
    /// An array, in file order.
    Array(Vec<Value>),
    /// An object, its members in file order and its keys distinct.
    Object(Vec<(String, Value)>),
}

impl Value {
    /// Reads one document from `bytes`; anything but whitespace after it is
    /// an error.
    pub fn parse(bytes: &[u8]) -> Result<Value, Error> {
        let mut parser = Parser::new(bytes);
        let value = parser.read_value()?;
        parser.finish()?;
        Ok(value)
    }

    /// Reads the document in the file at `path`; the error names the file.
    pub fn read_file(path: &Path) -> Result<Value, Error> {
        let bytes = fs::read(path).map_err(|error| Error::io(error.to_string()).in_file(path))?;
        Value::parse(&bytes).map_err(|error| error.in_file(path))
    }

    /// The member `key` of an object; `None` for another kind or an absent
    /// key.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.as_object()?.iter().find(|(name, _)| name == key).map(|(_, value)| value)
    }

    /// The string, if this is one.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(text) => Some(text),
            _ => None,
        }
    }

    /// The boolean, if this is one.
    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(value) => Some(*value),
            _ => None,
        }
    }

    /// The number, if this is one.
    #[must_use]
    pub fn as_number(&self) -> Option<Number> {
        match self {
            Value::Number(number) => Some(*number),
            _ => None,
        }
    }

    /// The value of an integer lexeme, if this is one.
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        self.as_number().and_then(Number::as_i64)
    }

    /// The value of a non-negative integer lexeme, if this is one.
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        self.as_number().and_then(Number::as_u64)
    }

    /// The number as a float, if this is a number of either kind.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        self.as_number().map(Number::as_f64)
    }

    /// The elements, if this is an array.
    #[must_use]
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(items) => Some(items),
            _ => None,
        }
    }

    /// The members, if this is an object.
    #[must_use]
    pub fn as_object(&self) -> Option<&[(String, Value)]> {
        match self {
            Value::Object(members) => Some(members),
            _ => None,
        }
    }

    /// Whether this is `null`.
    #[must_use]
    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }

    /// The kind, with its article, for a message: "a string", "an object".
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Value::Null => "null",
            Value::Bool(_) => "a boolean",
            Value::Number(_) => "a number",
            Value::String(_) => "a string",
            Value::Array(_) => "an array",
            Value::Object(_) => "an object",
        }
    }
}

/// One step of a document as [`Parser::next_event`] reports it.
#[derive(Debug, Clone, PartialEq)]
pub enum Event<'a> {
    /// `null`.
    Null,
    /// `true` or `false`.
    Bool(bool),
    /// A number.
    Number(Number),
    /// A string value; borrowed from the input when it holds no escape.
    String(Cow<'a, str>),
    /// `{`.
    BeginObject,
    /// A member's key; the member's value follows as the next event or
    /// events.
    Key(Cow<'a, str>),
    /// `}`.
    EndObject,
    /// `[`.
    BeginArray,
    /// `]`.
    EndArray,
}

#[derive(Debug, Clone, Copy)]
enum Frame {
    Array { count: usize },
    Object { count: usize, expect_key: bool },
}

/// The incremental reader: a document as a sequence of [`Event`]s, with the
/// grammar checked as they are produced.
///
/// The typed calls ([`begin_object`](Parser::begin_object),
/// [`next_key`](Parser::next_key), [`begin_array`](Parser::begin_array),
/// [`array_continues`](Parser::array_continues), [`read_value`](Parser::read_value),
/// [`skip_value`](Parser::skip_value), the `read_*` readers) are the walk a
/// caller writes; [`next_event`](Parser::next_event) is the stream they stand on. A call
/// at a place where its event cannot come (a key where a value stands) is a
/// format error naming both, so a walk that misreads the file's shape stops
/// at the first wrong step.
pub struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    frames: Vec<Frame>,
    started: bool,
}

impl<'a> Parser<'a> {
    /// A reader over `bytes`, positioned before the document.
    #[must_use]
    pub fn new(bytes: &'a [u8]) -> Self {
        Parser { bytes, pos: 0, frames: Vec::new(), started: false }
    }

    /// The byte offset the reader stands at.
    #[must_use]
    pub fn offset(&self) -> usize {
        self.pos
    }

    /// The next event, or `None` once the document is complete and nothing
    /// but whitespace followed it.
    pub fn next_event(&mut self) -> Result<Option<Event<'a>>, Error> {
        self.skip_whitespace();
        let depth = self.frames.len();
        let Some(frame) = self.frames.last().copied() else {
            if self.started {
                return if self.pos < self.bytes.len() {
                    Err(self.error("content after the end of the document"))
                } else {
                    Ok(None)
                };
            }
            self.started = true;
            return self.value_start().map(Some);
        };
        match frame {
            Frame::Array { count } => {
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    self.frames.pop();
                    return Ok(Some(Event::EndArray));
                }
                if count > 0 {
                    self.expect(b',', "',' or ']'")?;
                    self.skip_whitespace();
                }
                self.frames[depth - 1] = Frame::Array { count: count + 1 };
                self.value_start().map(Some)
            }
            Frame::Object { count, expect_key: true } => {
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    self.frames.pop();
                    return Ok(Some(Event::EndObject));
                }
                if count > 0 {
                    self.expect(b',', "',' or '}'")?;
                    self.skip_whitespace();
                }
                if self.peek() != Some(b'"') {
                    return Err(self.unexpected("a key"));
                }
                let key = self.parse_string()?;
                self.frames[depth - 1] = Frame::Object { count: count + 1, expect_key: false };
                Ok(Some(Event::Key(key)))
            }
            Frame::Object { count, expect_key: false } => {
                self.expect(b':', "':'")?;
                self.skip_whitespace();
                self.frames[depth - 1] = Frame::Object { count, expect_key: true };
                self.value_start().map(Some)
            }
        }
    }

    /// Checks that the document is complete: the next event must be `None`.
    pub fn finish(&mut self) -> Result<(), Error> {
        match self.next_event()? {
            None => Ok(()),
            Some(event) => Err(self.error(format!("expected the end of the document, found {}", describe(&event)))),
        }
    }

    /// Reads the next value whole, as a tree.
    pub fn read_value(&mut self) -> Result<Value, Error> {
        let event = self.value_event()?;
        self.value_from(event)
    }

    /// Passes over the next value without building it.
    pub fn skip_value(&mut self) -> Result<(), Error> {
        let mut depth = 0usize;
        loop {
            match self.value_or_end()? {
                Event::BeginArray | Event::BeginObject => depth += 1,
                Event::EndArray | Event::EndObject => {
                    depth -= 1;
                    if depth == 0 {
                        return Ok(());
                    }
                }
                Event::Key(_) => {}
                Event::Null | Event::Bool(_) | Event::Number(_) | Event::String(_) => {
                    if depth == 0 {
                        return Ok(());
                    }
                }
            }
        }
    }

    /// Enters the object that stands next.
    pub fn begin_object(&mut self) -> Result<(), Error> {
        match self.value_event()? {
            Event::BeginObject => Ok(()),
            other => Err(self.error(format!("expected an object, found {}", describe(&other)))),
        }
    }

    /// Inside an object: the next member's key, or `None` at its end, which
    /// is then consumed.
    pub fn next_key(&mut self) -> Result<Option<Cow<'a, str>>, Error> {
        match self.next_event()? {
            Some(Event::Key(key)) => Ok(Some(key)),
            Some(Event::EndObject) => Ok(None),
            Some(other) => Err(self.error(format!("expected a key, found {}", describe(&other)))),
            None => Err(self.error("expected a key, found the end of the document")),
        }
    }

    /// Enters the array that stands next.
    pub fn begin_array(&mut self) -> Result<(), Error> {
        match self.value_event()? {
            Event::BeginArray => Ok(()),
            other => Err(self.error(format!("expected an array, found {}", describe(&other)))),
        }
    }

    /// Inside an array: `true` when an element follows, `false` at its end,
    /// which is then consumed.
    pub fn array_continues(&mut self) -> Result<bool, Error> {
        match self.frames.last() {
            Some(Frame::Array { .. }) => {}
            _ => return Err(self.error("array_continues called outside an array")),
        }
        self.skip_whitespace();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.frames.pop();
            return Ok(false);
        }
        Ok(true)
    }

    /// The string that stands next.
    pub fn read_string(&mut self) -> Result<Cow<'a, str>, Error> {
        match self.value_event()? {
            Event::String(text) => Ok(text),
            other => Err(self.error(format!("expected a string, found {}", describe(&other)))),
        }
    }

    /// The number that stands next.
    pub fn read_number(&mut self) -> Result<Number, Error> {
        match self.value_event()? {
            Event::Number(number) => Ok(number),
            other => Err(self.error(format!("expected a number, found {}", describe(&other)))),
        }
    }

    /// The boolean that stands next.
    pub fn read_bool(&mut self) -> Result<bool, Error> {
        match self.value_event()? {
            Event::Bool(value) => Ok(value),
            other => Err(self.error(format!("expected a boolean, found {}", describe(&other)))),
        }
    }

    // ----- the event stream's building blocks ---------------------------------

    /// The next event, which must start a value.
    fn value_event(&mut self) -> Result<Event<'a>, Error> {
        match self.value_or_end()? {
            event @ (Event::Key(_) | Event::EndArray | Event::EndObject) => {
                Err(self.error(format!("expected a value, found {}", describe(&event))))
            }
            event => Ok(event),
        }
    }

    /// The next event, which must exist.
    fn value_or_end(&mut self) -> Result<Event<'a>, Error> {
        match self.next_event()? {
            Some(event) => Ok(event),
            None => Err(self.error("expected a value, found the end of the document")),
        }
    }

    fn value_from(&mut self, event: Event<'a>) -> Result<Value, Error> {
        match event {
            Event::Null => Ok(Value::Null),
            Event::Bool(value) => Ok(Value::Bool(value)),
            Event::Number(number) => Ok(Value::Number(number)),
            Event::String(text) => Ok(Value::String(text.into_owned())),
            Event::BeginArray => {
                let mut items = Vec::new();
                loop {
                    match self.value_or_end()? {
                        Event::EndArray => return Ok(Value::Array(items)),
                        event => items.push(self.value_from(event)?),
                    }
                }
            }
            Event::BeginObject => {
                let mut members: Vec<(String, Value)> = Vec::new();
                while let Some(key) = self.next_key()? {
                    let value = self.read_value()?;
                    members.push((key.into_owned(), value));
                }
                if let Some(key) = duplicate_key(&members) {
                    return Err(self.error(format!("duplicate key \"{key}\" in an object")));
                }
                Ok(Value::Object(members))
            }
            Event::Key(_) | Event::EndArray | Event::EndObject => {
                Err(self.error(format!("expected a value, found {}", describe(&event))))
            }
        }
    }

    fn value_start(&mut self) -> Result<Event<'a>, Error> {
        match self.peek() {
            None => Err(self.error("unexpected end of input")),
            Some(b'{') => {
                self.push(Frame::Object { count: 0, expect_key: true })?;
                Ok(Event::BeginObject)
            }
            Some(b'[') => {
                self.push(Frame::Array { count: 0 })?;
                Ok(Event::BeginArray)
            }
            Some(b'"') => Ok(Event::String(self.parse_string()?)),
            Some(b't') => self.literal(b"true", Event::Bool(true)),
            Some(b'f') => self.literal(b"false", Event::Bool(false)),
            Some(b'n') => self.literal(b"null", Event::Null),
            Some(b'-' | b'0'..=b'9') => Ok(Event::Number(self.parse_number()?)),
            Some(_) => Err(self.unexpected("a value")),
        }
    }

    fn push(&mut self, frame: Frame) -> Result<(), Error> {
        if self.frames.len() >= MAX_DEPTH {
            return Err(self.error(format!("nesting deeper than {MAX_DEPTH} levels")));
        }
        self.frames.push(frame);
        self.pos += 1;
        Ok(())
    }

    fn literal(&mut self, word: &'static [u8], event: Event<'a>) -> Result<Event<'a>, Error> {
        if self.bytes[self.pos..].starts_with(word) {
            self.pos += word.len();
            Ok(event)
        } else {
            Err(self.unexpected("a value"))
        }
    }

    fn parse_number(&mut self) -> Result<Number, Error> {
        let start = self.pos;
        let mut integer = true;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.error("a number must not start with a leading zero"));
                }
            }
            Some(b'1'..=b'9') => self.digits(),
            _ => return Err(self.unexpected("a digit")),
        }
        if self.peek() == Some(b'.') {
            integer = false;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.unexpected("a digit after the decimal point"));
            }
            self.digits();
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            integer = false;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.unexpected("a digit in the exponent"));
            }
            self.digits();
        }
        // The lexeme is ASCII by construction.
        let lexeme = std::str::from_utf8(&self.bytes[start..self.pos]).expect("a number lexeme is ASCII");
        if integer
            && lexeme != "-0"
            && let Ok(value) = lexeme.parse::<i64>()
        {
            return Ok(Number::Integer(value));
        }
        match lexeme.parse::<f64>() {
            Ok(value) if value.is_finite() => Ok(Number::Float(value)),
            _ => Err(self.error_at(start, format!("the number {lexeme} is out of range"))),
        }
    }

    fn digits(&mut self) {
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
    }

    /// Reads the string whose opening quote stands at `pos`.
    fn parse_string(&mut self) -> Result<Cow<'a, str>, Error> {
        let opening = self.pos;
        self.pos += 1;
        let mut chunk_start = self.pos;
        let mut buffer: Option<String> = None;
        loop {
            let Some(byte) = self.peek() else {
                return Err(self.error_at(opening, "unterminated string"));
            };
            match byte {
                b'"' => {
                    let chunk = self.chunk(chunk_start)?;
                    self.pos += 1;
                    return Ok(match buffer {
                        None => Cow::Borrowed(chunk),
                        Some(mut text) => {
                            text.push_str(chunk);
                            Cow::Owned(text)
                        }
                    });
                }
                b'\\' => {
                    let chunk = self.chunk(chunk_start)?;
                    let text = buffer.get_or_insert_with(String::new);
                    text.push_str(chunk);
                    let escaped = self.parse_escape()?;
                    text.push(escaped);
                    chunk_start = self.pos;
                }
                0x00..=0x1F => {
                    return Err(self.error(format!("control character U+{byte:04X} in a string must be escaped")));
                }
                _ => self.pos += 1,
            }
        }
    }

    /// The string bytes from `start` to the current position, checked as
    /// UTF-8.
    fn chunk(&self, start: usize) -> Result<&'a str, Error> {
        std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|error| self.error_at(start + error.valid_up_to(), "invalid UTF-8 in a string"))
    }

    /// Reads the escape whose backslash stands at `pos`.
    fn parse_escape(&mut self) -> Result<char, Error> {
        let start = self.pos;
        self.pos += 1;
        let Some(byte) = self.peek() else {
            return Err(self.error_at(start, "unterminated escape"));
        };
        self.pos += 1;
        let escaped = match byte {
            b'"' => '"',
            b'\\' => '\\',
            b'/' => '/',
            b'b' => '\u{8}',
            b'f' => '\u{C}',
            b'n' => '\n',
            b'r' => '\r',
            b't' => '\t',
            b'u' => {
                let first = self.hex4(start)?;
                match first {
                    0xD800..=0xDBFF => {
                        let partner = self.pos;
                        if self.bytes[self.pos..].starts_with(b"\\u") {
                            self.pos += 2;
                            let second = self.hex4(partner)?;
                            if !(0xDC00..=0xDFFF).contains(&second) {
                                return Err(self.error_at(
                                    start,
                                    format!("lone surrogate \\u{first:04X}: \\u{second:04X} is not a low surrogate"),
                                ));
                            }
                            let code = 0x10000 + ((u32::from(first) - 0xD800) << 10) + (u32::from(second) - 0xDC00);
                            char::from_u32(code).expect("a surrogate pair encodes a supplementary character")
                        } else {
                            return Err(self.error_at(start, format!("lone surrogate \\u{first:04X}")));
                        }
                    }
                    0xDC00..=0xDFFF => return Err(self.error_at(start, format!("lone surrogate \\u{first:04X}"))),
                    _ => char::from_u32(u32::from(first)).expect("a code unit outside the surrogates is a character"),
                }
            }
            _ => return Err(self.error_at(start, format!("invalid escape \\{}", char::from(byte)))),
        };
        Ok(escaped)
    }

    /// Four hex digits at `pos`; `escape` is where the escape began, for the
    /// message.
    fn hex4(&mut self, escape: usize) -> Result<u16, Error> {
        let end = self.pos + 4;
        if end > self.bytes.len() {
            return Err(self.error_at(escape, "unterminated \\u escape"));
        }
        let mut code = 0u16;
        for &byte in &self.bytes[self.pos..end] {
            let digit = match byte {
                b'0'..=b'9' => byte - b'0',
                b'a'..=b'f' => byte - b'a' + 10,
                b'A'..=b'F' => byte - b'A' + 10,
                _ => return Err(self.error_at(escape, "a \\u escape needs four hex digits")),
            };
            code = (code << 4) | u16::from(digit);
        }
        self.pos = end;
        Ok(code)
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect(&mut self, byte: u8, wanted: &str) -> Result<(), Error> {
        if self.peek() == Some(byte) {
            self.pos += 1;
            Ok(())
        } else {
            Err(self.unexpected(wanted))
        }
    }

    /// An error at the current position that names what was wanted and what
    /// stands there.
    fn unexpected(&self, wanted: &str) -> Error {
        match self.peek() {
            None => self.error(format!("expected {wanted}, found the end of input")),
            Some(byte) if byte.is_ascii_graphic() => {
                self.error(format!("expected {wanted}, found '{}'", char::from(byte)))
            }
            Some(byte) => self.error(format!("expected {wanted}, found byte 0x{byte:02X}")),
        }
    }

    fn error(&self, reason: impl Into<String>) -> Error {
        self.error_at(self.pos, reason)
    }

    // The lint recommends a third-party crate for the byte count, which the
    // runtime takes none of; the count runs once, on an error.
    #[allow(clippy::naive_bytecount)]
    fn error_at(&self, offset: usize, reason: impl Into<String>) -> Error {
        let offset = offset.min(self.bytes.len());
        let line = 1 + self.bytes[..offset].iter().filter(|&&byte| byte == b'\n').count();
        let column = 1 + self.bytes[..offset].iter().rev().take_while(|&&byte| byte != b'\n').count();
        Error::format(format!("line {line}, column {column}: {}", reason.into()))
    }
}

/// A key that appears twice among `members`, if any.
fn duplicate_key(members: &[(String, Value)]) -> Option<&str> {
    if members.len() < 2 {
        return None;
    }
    let mut order: Vec<usize> = (0..members.len()).collect();
    order.sort_unstable_by(|&a, &b| members[a].0.cmp(&members[b].0));
    order.windows(2).find(|pair| members[pair[0]].0 == members[pair[1]].0).map(|pair| members[pair[0]].0.as_str())
}

/// An event's kind for a message.
fn describe(event: &Event<'_>) -> &'static str {
    match event {
        Event::Null => "null",
        Event::Bool(_) => "a boolean",
        Event::Number(_) => "a number",
        Event::String(_) => "a string",
        Event::BeginObject => "an object",
        Event::Key(_) => "a key",
        Event::EndObject => "the end of an object",
        Event::BeginArray => "an array",
        Event::EndArray => "the end of an array",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Value {
        Value::parse(text.as_bytes()).unwrap_or_else(|error| panic!("{text}: {error}"))
    }

    fn refuse(text: &str) -> String {
        match Value::parse(text.as_bytes()) {
            Ok(value) => panic!("{text} was accepted as {value:?}"),
            Err(error) => error.reason().to_string(),
        }
    }

    #[test]
    fn a_tree_keeps_order_and_kinds() {
        let value = parse(r#"{"b": [1, 2.5, -0, "x", true, null], "a": {}}"#);
        let members = value.as_object().expect("an object");
        assert_eq!(members[0].0, "b");
        assert_eq!(members[1].0, "a");
        let items = value.get("b").and_then(Value::as_array).expect("an array");
        assert_eq!(items[0], Value::Number(Number::Integer(1)));
        assert_eq!(items[1], Value::Number(Number::Float(2.5)));
        assert_eq!(items[2].as_f64().map(f64::is_sign_negative), Some(true));
        assert_eq!(items[3].as_str(), Some("x"));
        assert_eq!(items[4].as_bool(), Some(true));
        assert!(items[5].is_null());
        assert_eq!(value.get("a"), Some(&Value::Object(Vec::new())));
        assert_eq!(value.get("c"), None);
    }

    #[test]
    fn numbers_are_integers_or_floats_by_their_lexeme() {
        assert_eq!(parse("1000000").as_i64(), Some(1_000_000));
        assert_eq!(parse("1000000").as_f64(), Some(1e6));
        assert_eq!(parse("1000000000.0").as_i64(), None);
        assert_eq!(parse("1000000000.0").as_f64(), Some(1e9));
        assert_eq!(parse("1e-12").as_f64(), Some(1e-12));
        assert_eq!(parse("-3").as_u64(), None);
        assert_eq!(parse("-3").as_i64(), Some(-3));
        assert_eq!(parse("9223372036854775807").as_i64(), Some(i64::MAX));
        assert_eq!(parse("9223372036854775808").as_number(), Some(Number::Float(9_223_372_036_854_775_808.0)));
        assert_eq!(parse("0.1").as_f64(), Some(0.1));
        assert!(refuse("1e999").contains("out of range"));
        assert!(refuse("01").contains("leading zero"));
    }

    #[test]
    fn strings_decode_every_escape_and_borrow_without_one() {
        let value = parse(r#""a\"b\\c\/d\b\f\n\r\té😀""#);
        assert_eq!(value.as_str(), Some("a\"b\\c/d\u{8}\u{C}\n\r\t\u{e9}\u{1F600}"));
        let bytes = br#"["plain", "esc\n"]"#;
        let mut parser = Parser::new(bytes);
        parser.begin_array().expect("an array");
        assert!(parser.array_continues().expect("continues"));
        assert!(matches!(parser.read_string().expect("a string"), Cow::Borrowed("plain")));
        assert!(parser.array_continues().expect("continues"));
        assert!(matches!(parser.read_string().expect("a string"), Cow::Owned(ref text) if text == "esc\n"));
        assert!(!parser.array_continues().expect("ends"));
        parser.finish().expect("complete");
    }

    #[test]
    fn a_lone_surrogate_is_refused_by_name() {
        assert!(refuse(r#""\uD800""#).contains("lone surrogate \\uD800"));
        assert!(refuse(r#""\uDC00""#).contains("lone surrogate \\uDC00"));
        assert!(refuse("\"\\uD800\\u0041\"").contains("\\u0041 is not a low surrogate"));
        assert!(refuse(r#""\uD800x""#).contains("lone surrogate \\uD800"));
    }

    #[test]
    fn a_duplicate_key_is_refused_in_the_tree_and_reported_in_the_stream() {
        assert!(refuse(r#"{"a": 1, "b": 2, "a": 3}"#).contains("duplicate key \"a\""));
        let mut parser = Parser::new(br#"{"a": 1, "a": 2}"#);
        parser.begin_object().expect("an object");
        let mut keys = Vec::new();
        while let Some(key) = parser.next_key().expect("a key") {
            keys.push(key.into_owned());
            parser.skip_value().expect("a value");
        }
        assert_eq!(keys, ["a", "a"]);
    }

    #[test]
    fn errors_name_line_and_column() {
        assert_eq!(refuse("{\n  \"a\": tru\n}"), "line 2, column 8: expected a value, found 't'");
        assert_eq!(refuse("[1, 2"), "line 1, column 6: expected ',' or ']', found the end of input");
        assert_eq!(refuse("[1, 2] x"), "line 1, column 8: content after the end of the document");
        assert_eq!(refuse(""), "line 1, column 1: unexpected end of input");
    }

    #[test]
    fn nesting_is_bounded() {
        let deep = "[".repeat(MAX_DEPTH) + &"]".repeat(MAX_DEPTH);
        parse(&deep);
        let deeper = "[".repeat(MAX_DEPTH + 1) + &"]".repeat(MAX_DEPTH + 1);
        assert!(refuse(&deeper).contains("nesting deeper than"));
    }

    #[test]
    fn a_walk_reads_some_members_and_skips_the_rest() {
        let bytes = br#"{"version": "1.0", "big": [[1, 2], {"k": [3]}, "s"], "model": {"type": "WordPiece", "vocab": {"a": 0, "b": 1}}}"#;
        let mut parser = Parser::new(bytes);
        parser.begin_object().expect("an object");
        let mut version = None;
        let mut vocab = Vec::new();
        while let Some(key) = parser.next_key().expect("a key") {
            match &*key {
                "version" => version = Some(parser.read_string().expect("a string").into_owned()),
                "model" => {
                    parser.begin_object().expect("an object");
                    while let Some(key) = parser.next_key().expect("a key") {
                        if &*key == "vocab" {
                            parser.begin_object().expect("an object");
                            while let Some(token) = parser.next_key().expect("a key") {
                                let id = parser.read_number().expect("a number").as_u64().expect("an id");
                                vocab.push((token.into_owned(), id));
                            }
                        } else {
                            parser.skip_value().expect("skipped");
                        }
                    }
                }
                _ => parser.skip_value().expect("skipped"),
            }
        }
        parser.finish().expect("complete");
        assert_eq!(version.as_deref(), Some("1.0"));
        assert_eq!(vocab, [("a".to_string(), 0), ("b".to_string(), 1)]);
    }

    #[test]
    fn a_misread_shape_stops_at_the_first_wrong_step() {
        let mut parser = Parser::new(br#"{"a": [1]}"#);
        parser.begin_object().expect("an object");
        assert!(parser.read_string().unwrap_err().reason().contains("expected a value, found a key"));
        let mut parser = Parser::new(br#"{"a": [1]}"#);
        assert!(parser.begin_array().unwrap_err().reason().contains("expected an array, found an object"));
        let mut parser = Parser::new(b"[1]");
        parser.begin_array().expect("an array");
        parser.skip_value().expect("skipped");
        assert!(parser.read_number().unwrap_err().reason().contains("expected a value, found the end of an array"));
    }
}

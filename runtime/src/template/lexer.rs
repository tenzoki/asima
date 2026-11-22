//! The lexer: template source to tokens, with the whitespace control of the
//! publishers' chat environment already applied to the text between tags.
//!
//! It reproduces `Lexer.tokeniter` of `jinja2/lexer.py` (jinja2 3.1.6) for
//! the environment `transformers` renders chat templates in
//! (`trim_blocks=True`, `lstrip_blocks=True`, the default delimiters, no
//! line statements, `keep_trailing_newline=False`):
//!
//! - Line breaks `\r\n` and `\r` become `\n`, and one line break at the end
//!   of the source is dropped.
//! - Text runs up to the first `{{`, `{%` or `{#`. A `-` right after the
//!   opening delimiter strips all whitespace at the end of that text; a `+`
//!   keeps it; otherwise, for `{%` and `{#` only, the spaces and tabs
//!   between the last line break (or the start of a line the previous tag
//!   ended on) and the tag are stripped when nothing else stands there
//!   (`lstrip_blocks`).
//! - A tag ends at its closing delimiter while no bracket is open. A `-`
//!   before `%}`, `#}` or `}}` strips all whitespace after it; without a
//!   sign, `%}` and `#}` take one following line break with them
//!   (`trim_blocks`), and `}}` takes nothing.
//! - Comments are dropped. A `{% raw %}` block is refused.
//!
//! Whitespace is what Python's `str.isspace` calls whitespace: Unicode
//! `White_Space` and the four separators U+001C to U+001F.
//!
//! Inside a tag the tokens are names (ASCII identifiers), decimal integers
//! and floats, strings in single or double quotes with Python's escapes
//! decoded, and the operators of the reference lexer. A non-ASCII
//! identifier, a number in another base and the escape `\N{...}` are
//! refused; none occurs in the published templates.

use super::ast::Pos;
use crate::error::Error;

/// A token and where it starts.
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    /// What the token is.
    pub kind: TokenKind,
    /// Where it starts.
    pub pos: Pos,
}

/// The kinds of [`Token`].
#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    /// Text outside tags, whitespace control applied; never empty.
    Data(String),
    /// `{{`.
    VariableBegin,
    /// `}}`.
    VariableEnd,
    /// `{%`.
    BlockBegin,
    /// `%}`.
    BlockEnd,
    /// An identifier, keywords included.
    Name(String),
    /// A string literal, escapes decoded.
    String(String),
    /// A decimal integer literal.
    Integer(i64),
    /// A float literal.
    Float(f64),
    /// An operator or bracket.
    Operator(&'static str),
    /// The end of the source; the last token, always present.
    End,
}

/// The operators of the reference lexer, longer ones first so that the
/// first match is the longest.
const OPERATORS: [&str; 26] = [
    "//", "**", "==", "!=", ">=", "<=", "+", "-", "/", "*", "%", "~", "[", "]", "(", ")", "{", "}", ">", "<", "=", ".",
    ":", "|", ",", ";",
];

/// The three tags that open in text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tag {
    Comment,
    Block,
    Variable,
}

/// The source as tokens, ending with [`TokenKind::End`].
pub fn tokenize(source: &str) -> Result<Vec<Token>, Error> {
    let source = normalize_newlines(source);
    let mut lexer =
        Lexer { src: &source, at: 0, line_starts: line_starts(&source), tokens: Vec::new(), line_starting: true };
    lexer.run()?;
    Ok(lexer.tokens)
}

/// The source with `\r\n` and `\r` as `\n` and one final line break dropped.
fn normalize_newlines(source: &str) -> String {
    let mut out = source.replace("\r\n", "\n").replace('\r', "\n");
    if out.ends_with('\n') {
        out.pop();
    }
    out
}

/// The byte offset at which each line starts.
fn line_starts(source: &str) -> Vec<usize> {
    std::iter::once(0).chain(source.match_indices('\n').map(|(at, _)| at + 1)).collect()
}

/// Whitespace as Python's `str.isspace` and the `\s` of its `re` define it.
pub(super) fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

struct Lexer<'a> {
    src: &'a str,
    /// The byte offset of the next character to read.
    at: usize,
    line_starts: Vec<usize>,
    tokens: Vec<Token>,
    /// Whether the text matched last ended with a line break; the reference
    /// lexer's `line_starting`, which lets `lstrip_blocks` strip the
    /// indentation of a tag whose line began right after the previous tag.
    line_starting: bool,
}

impl Lexer<'_> {
    /// The position of a byte offset.
    fn pos(&self, at: usize) -> Pos {
        let line = self.line_starts.partition_point(|&start| start <= at);
        let start = self.line_starts[line - 1];
        let column = self.src[start..at].chars().count() + 1;
        Pos { line: line as u32, column: column as u32 }
    }

    fn syntax(&self, at: usize, reason: &str) -> Error {
        Error::format(format!("{}: {reason}", self.pos(at)))
    }

    fn unsupported(&self, at: usize, what: &str) -> Error {
        Error::unsupported(format!("{}: {what} is not supported by the template interpreter", self.pos(at)))
    }

    fn push(&mut self, kind: TokenKind, at: usize) {
        let pos = self.pos(at);
        self.tokens.push(Token { kind, pos });
    }

    fn rest(&self) -> &str {
        &self.src[self.at..]
    }

    /// The text state: text up to each tag, then the tag.
    fn run(&mut self) -> Result<(), Error> {
        while let Some((start, tag)) = self.next_tag() {
            let sign = self.src[start + 2..].chars().next().filter(|c| matches!(c, '-' | '+'));
            let opener_end = start + 2 + sign.map_or(0, char::len_utf8);
            if tag == Tag::Block && is_raw(&self.src[opener_end..]) {
                return Err(self.unsupported(start, "the `raw` block"));
            }
            let text = self.strip_before(&self.src[self.at..start], sign, tag);
            if !text.is_empty() {
                let text = text.to_owned();
                self.push(TokenKind::Data(text), self.at);
            }
            self.at = opener_end;
            self.line_starting = false;
            match tag {
                Tag::Comment => self.comment(start)?,
                Tag::Block => {
                    self.push(TokenKind::BlockBegin, start);
                    self.inside_tag(start, Tag::Block)?;
                }
                Tag::Variable => {
                    self.push(TokenKind::VariableBegin, start);
                    self.inside_tag(start, Tag::Variable)?;
                }
            }
        }
        if self.at < self.src.len() {
            let text = self.rest().to_owned();
            self.push(TokenKind::Data(text), self.at);
        }
        self.at = self.src.len();
        self.push(TokenKind::End, self.at);
        Ok(())
    }

    /// The offset and kind of the next opening delimiter.
    fn next_tag(&self) -> Option<(usize, Tag)> {
        let bytes = self.src.as_bytes();
        let mut at = self.at;
        while let Some(found) = self.src[at..].find('{') {
            let start = at + found;
            match bytes.get(start + 1) {
                Some(b'#') => return Some((start, Tag::Comment)),
                Some(b'%') => return Some((start, Tag::Block)),
                Some(b'{') => return Some((start, Tag::Variable)),
                _ => at = start + 1,
            }
        }
        None
    }

    /// The text before a tag, stripped by the tag's sign or by
    /// `lstrip_blocks`.
    fn strip_before<'t>(&self, text: &'t str, sign: Option<char>, tag: Tag) -> &'t str {
        match sign {
            Some('-') => text.trim_end_matches(is_space),
            Some(_) => text,
            None if tag == Tag::Variable => text,
            None => {
                let line_start = text.rfind('\n').map_or(0, |at| at + 1);
                let tail = &text[line_start..];
                if (line_start > 0 || self.line_starting) && !tail.is_empty() && tail.chars().all(is_space) {
                    &text[..line_start]
                } else {
                    text
                }
            }
        }
    }

    /// A comment from after its opener: skipped up to the first closing
    /// delimiter, which strips as a block's does.
    fn comment(&mut self, start: usize) -> Result<(), Error> {
        let mut at = self.at;
        loop {
            let rest = &self.src[at..];
            if rest.is_empty() {
                return Err(self.syntax(start, "the comment is not closed"));
            }
            if rest.starts_with("+#}") {
                self.at = at + 3;
                break;
            }
            if rest.starts_with("-#}") {
                self.at = at + 3;
                self.skip_spaces();
                break;
            }
            if rest.starts_with("#}") {
                self.at = at + 2;
                if self.rest().starts_with('\n') {
                    self.at += 1;
                }
                break;
            }
            at += rest.chars().next().map_or(1, char::len_utf8);
        }
        self.line_starting = self.src[..self.at].ends_with('\n');
        Ok(())
    }

    /// Skips whitespace after a closing delimiter with `-`.
    fn skip_spaces(&mut self) {
        let rest = self.rest();
        self.at += rest.len() - rest.trim_start_matches(is_space).len();
    }

    /// The tokens of a tag from after its opener through its closer.
    fn inside_tag(&mut self, start: usize, tag: Tag) -> Result<(), Error> {
        let mut open: Vec<(char, usize)> = Vec::new();
        loop {
            if open.is_empty() && self.close_tag(tag) {
                return Ok(());
            }
            let Some(c) = self.rest().chars().next() else {
                let what = if tag == Tag::Block { "the `{%` tag is not closed" } else { "the `{{` tag is not closed" };
                return Err(self.syntax(start, what));
            };
            let at = self.at;
            if is_space(c) {
                self.at += c.len_utf8();
            } else if c.is_ascii_digit() {
                self.number()?;
            } else if c.is_ascii_alphabetic() || c == '_' {
                let len =
                    self.rest().find(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).unwrap_or(self.rest().len());
                let name = self.rest()[..len].to_owned();
                self.at += len;
                self.push(TokenKind::Name(name), at);
            } else if c == '\'' || c == '"' {
                self.string(c)?;
            } else if let Some(&op) = OPERATORS.iter().find(|op| self.rest().starts_with(**op)) {
                self.bracket(op, at, &mut open)?;
                self.at += op.len();
                self.push(TokenKind::Operator(op), at);
            } else if c.is_alphabetic() {
                return Err(self.unsupported(at, &format!("the non-ASCII name starting with `{c}`")));
            } else {
                return Err(self.syntax(at, &format!("unexpected character `{c}`")));
            }
        }
    }

    /// Consumes the closer of `tag` if it stands at the current offset.
    fn close_tag(&mut self, tag: Tag) -> bool {
        let at = self.at;
        let rest = self.rest();
        let (minus, plus, plain, kind) = match tag {
            Tag::Block => ("-%}", Some("+%}"), "%}", TokenKind::BlockEnd),
            Tag::Variable => ("-}}", None, "}}", TokenKind::VariableEnd),
            Tag::Comment => unreachable!("comments are skipped, not tokenised"),
        };
        if rest.starts_with(minus) {
            self.at += 3;
            self.skip_spaces();
        } else if plus.is_some_and(|plus| rest.starts_with(plus)) {
            self.at += 3;
        } else if rest.starts_with(plain) {
            self.at += 2;
            if tag == Tag::Block && self.rest().starts_with('\n') {
                self.at += 1;
            }
        } else {
            return false;
        }
        self.push(kind, at);
        self.line_starting = self.src[..self.at].ends_with('\n');
        true
    }

    /// Keeps brackets balanced, as the reference lexer does.
    fn bracket(&self, op: &str, at: usize, open: &mut Vec<(char, usize)>) -> Result<(), Error> {
        let closer = match op {
            "(" => Some(')'),
            "[" => Some(']'),
            "{" => Some('}'),
            _ => None,
        };
        if let Some(closer) = closer {
            open.push((closer, at));
        } else if matches!(op, ")" | "]" | "}") {
            let c = op.chars().next().unwrap_or(')');
            match open.pop() {
                None => return Err(self.syntax(at, &format!("unexpected `{c}`"))),
                Some((expected, _)) if expected != c => {
                    return Err(self.syntax(at, &format!("unexpected `{c}`, expected `{expected}`")));
                }
                Some(_) => {}
            }
        }
        Ok(())
    }

    /// A decimal integer or float: digits with single underscores between
    /// them, and for a float a fraction, an exponent or both. A number
    /// right after a `.` is always an integer, so `a.0` is an item access.
    fn number(&mut self) -> Result<(), Error> {
        let start = self.at;
        self.digits();
        let after_dot = start > 0 && self.src.as_bytes()[start - 1] == b'.';
        let mut float = false;
        if !after_dot {
            let rest = self.rest().as_bytes();
            if rest.first() == Some(&b'.') && rest.get(1).is_some_and(u8::is_ascii_digit) {
                self.at += 1;
                self.digits();
                float = true;
            }
            let rest = self.rest().as_bytes();
            if matches!(rest.first(), Some(b'e' | b'E')) {
                let sign = usize::from(matches!(rest.get(1), Some(b'+' | b'-')));
                if rest.get(1 + sign).is_some_and(u8::is_ascii_digit) {
                    self.at += 1 + sign;
                    self.digits();
                    float = true;
                }
            }
        }
        if self.rest().starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_') {
            return Err(self.unsupported(start, "a number literal in this form"));
        }
        let text: String = self.src[start..self.at].chars().filter(|&c| c != '_').collect();
        let kind = if float {
            TokenKind::Float(text.parse().map_err(|_| self.syntax(start, "malformed number"))?)
        } else {
            if text.len() > 1 && text.starts_with('0') && text.bytes().any(|b| b != b'0') {
                return Err(self.unsupported(start, "a decimal integer with a leading zero"));
            }
            TokenKind::Integer(text.parse().map_err(|_| self.unsupported(start, "an integer beyond 64 bits"))?)
        };
        self.push(kind, start);
        Ok(())
    }

    /// Digits with single underscores between them: `(\d+_)*\d+`.
    fn digits(&mut self) {
        let bytes = self.src.as_bytes();
        while self.at < bytes.len() {
            if bytes[self.at].is_ascii_digit() {
                self.at += 1;
            } else if bytes[self.at] == b'_' && bytes.get(self.at + 1).is_some_and(u8::is_ascii_digit) {
                self.at += 2;
            } else {
                break;
            }
        }
    }

    /// A string literal from its opening quote.
    fn string(&mut self, quote: char) -> Result<(), Error> {
        let start = self.at;
        let mut chars = self.src[start + 1..].char_indices();
        let end = loop {
            match chars.next() {
                None => return Err(self.syntax(start, "the string is not closed")),
                Some((_, '\\')) => {
                    if chars.next().is_none() {
                        return Err(self.syntax(start, "the string is not closed"));
                    }
                }
                Some((offset, c)) if c == quote => break start + 1 + offset,
                Some(_) => {}
            }
        };
        let value = self.unescape(start + 1, &self.src[start + 1..end])?;
        self.at = end + 1;
        self.push(TokenKind::String(value), start);
        Ok(())
    }

    /// The body of a string literal with Python's `unicode-escape`
    /// decoding applied, as the reference lexer applies it: the named
    /// escapes, octal, `\x`, `\u` and `\U`, a backslash before a line
    /// break dropped with it, and any other backslash kept as it is.
    fn unescape(&self, body_at: usize, body: &str) -> Result<String, Error> {
        let mut out = String::with_capacity(body.len());
        let mut chars = body.char_indices().peekable();
        while let Some((offset, c)) = chars.next() {
            if c != '\\' {
                out.push(c);
                continue;
            }
            let at = body_at + offset;
            let Some((_, e)) = chars.next() else {
                return Err(self.syntax(at, "a backslash ends the string"));
            };
            match e {
                '\n' => {}
                '\\' | '\'' | '"' => out.push(e),
                'a' => out.push('\u{7}'),
                'b' => out.push('\u{8}'),
                'f' => out.push('\u{c}'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'v' => out.push('\u{b}'),
                '0'..='7' => {
                    let mut value = e.to_digit(8).unwrap_or(0);
                    for _ in 0..2 {
                        match chars.peek().and_then(|(_, d)| d.to_digit(8)) {
                            Some(digit) => {
                                value = value * 8 + digit;
                                chars.next();
                            }
                            None => break,
                        }
                    }
                    out.push(char::from_u32(value).unwrap_or('\0'));
                }
                'x' | 'u' | 'U' => {
                    let len = match e {
                        'x' => 2,
                        'u' => 4,
                        _ => 8,
                    };
                    let mut value = 0u32;
                    for _ in 0..len {
                        let Some(digit) = chars.next().and_then(|(_, d)| d.to_digit(16)) else {
                            return Err(self.syntax(at, &format!("truncated `\\{e}` escape")));
                        };
                        value = value.wrapping_mul(16).wrapping_add(digit);
                    }
                    let Some(decoded) = char::from_u32(value) else {
                        return Err(
                            self.unsupported(at, &format!("the escape of U+{value:04X}, which is no character"))
                        );
                    };
                    out.push(decoded);
                }
                'N' => return Err(self.unsupported(at, "the escape `\\N{...}`")),
                e if !e.is_ascii() => {
                    return Err(self.unsupported(at, "a backslash before a non-ASCII character"));
                }
                e => {
                    out.push('\\');
                    out.push(e);
                }
            }
        }
        Ok(out)
    }
}

/// Whether the text after a block opener (and its sign) is `raw` and a
/// closer: `\s*raw\s*(-%}|%})`.
fn is_raw(after_opener: &str) -> bool {
    let rest = after_opener.trim_start_matches(is_space);
    let Some(rest) = rest.strip_prefix("raw") else {
        return false;
    };
    let rest = rest.trim_start_matches(is_space);
    rest.starts_with("-%}") || rest.starts_with("%}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(source: &str) -> Vec<TokenKind> {
        tokenize(source).unwrap_or_else(|error| panic!("{error}")).into_iter().map(|token| token.kind).collect()
    }

    fn data(source: &str) -> String {
        kinds(source)
            .into_iter()
            .filter_map(|kind| if let TokenKind::Data(text) = kind { Some(text) } else { None })
            .collect::<Vec<_>>()
            .join("|")
    }

    #[test]
    fn template_lexer_reads_tags_and_operators() {
        use TokenKind::{BlockBegin, BlockEnd, End, Integer, Name, Operator, VariableBegin, VariableEnd};
        assert_eq!(
            kinds("{% if a.b[-1] != 'x' %}{{ c|length }}"),
            vec![
                BlockBegin,
                Name("if".into()),
                Name("a".into()),
                Operator("."),
                Name("b".into()),
                Operator("["),
                Operator("-"),
                Integer(1),
                Operator("]"),
                Operator("!="),
                TokenKind::String("x".into()),
                BlockEnd,
                VariableBegin,
                Name("c".into()),
                Operator("|"),
                Name("length".into()),
                VariableEnd,
                End,
            ]
        );
    }

    #[test]
    fn template_lexer_applies_trim_and_lstrip_blocks() {
        // `%}` takes one line break; `}}` takes none.
        assert_eq!(data("{% if x %}\nA\n{% endif %}\nB"), "A\n|B");
        assert_eq!(data("{{ x }}\nA"), "\nA");
        // The indentation before a block tag goes, but not before `{{`.
        assert_eq!(data("A\n    {% if x %}B"), "A\n|B");
        assert_eq!(data("A\n    {{ x }}"), "A\n    ");
        // Indentation after a tag that ended its line goes too.
        assert_eq!(data("{% if x %}\n  {% if y %}Z"), "Z");
        // Text before the tag on the same line stays.
        assert_eq!(data("A  {% if x %}B"), "A  |B");
        // `+` keeps the indentation.
        assert_eq!(data("A\n  {%+ if x %}B"), "A\n  |B");
        // Comments strip as blocks do and leave no token.
        assert_eq!(data("A\n  {# note #}\nB"), "A\n|B");
    }

    #[test]
    fn template_lexer_applies_minus_signs() {
        assert_eq!(data("A \n {%- if x -%} \n B{{- y -}}  C"), "A|B|C");
        assert_eq!(data("A\n{#- c -#}\n\nB"), "A|B");
    }

    #[test]
    fn template_lexer_normalises_line_breaks_and_drops_one_final_break() {
        assert_eq!(data("A\r\nB\rC\n"), "A\nB\nC");
        assert_eq!(data("A\n\n"), "A\n");
    }

    #[test]
    fn template_lexer_decodes_python_escapes() {
        let strings: Vec<String> = kinds(r#"{{ 'a\'b\n\t\\' "q\"\x41é\101\z" }}"#)
            .into_iter()
            .filter_map(|kind| if let TokenKind::String(text) = kind { Some(text) } else { None })
            .collect();
        assert_eq!(strings, vec!["a'b\n\t\\".to_owned(), "q\"A\u{e9}A\\z".to_owned()]);
    }

    #[test]
    fn template_lexer_keeps_closers_inside_brackets_as_operators() {
        let tokens = kinds("{{ {'a': {'b': 1}} }}");
        assert_eq!(tokens.iter().filter(|kind| **kind == TokenKind::Operator("}")).count(), 2);
        assert_eq!(tokens.iter().filter(|kind| **kind == TokenKind::VariableEnd).count(), 1);
    }

    #[test]
    fn template_lexer_reads_numbers() {
        assert_eq!(kinds("{{ 1_000 }}")[1], TokenKind::Integer(1000));
        assert_eq!(kinds("{{ 2.5 }}")[1], TokenKind::Float(2.5));
        assert_eq!(kinds("{{ 1e3 }}")[1], TokenKind::Float(1000.0));
        assert_eq!(kinds("{{ a.0 }}")[3], TokenKind::Integer(0));
    }

    #[test]
    fn template_lexer_errors_name_the_place() {
        let error = tokenize("A\n  {{ x").unwrap_err();
        assert_eq!(error.reason(), "line 2, column 3: the `{{` tag is not closed");
        let error = tokenize("{% raw %}x{% endraw %}").unwrap_err();
        assert_eq!(error.code(), crate::error::Code::Unsupported);
        assert!(error.reason().starts_with("line 1, column 1: the `raw` block"), "{}", error.reason());
        assert!(tokenize("{{ (a] }}").unwrap_err().reason().contains("expected `)`"));
        assert!(tokenize("{# open").unwrap_err().reason().contains("comment is not closed"));
        assert!(tokenize("{{ 'abc }}").unwrap_err().reason().contains("string is not closed"));
        assert_eq!(tokenize("{{ 0x1F }}").unwrap_err().code(), crate::error::Code::Unsupported);
    }
}

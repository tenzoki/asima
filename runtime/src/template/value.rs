//! The values a chat template computes with, and the Python semantics the
//! reference gives them.
//!
//! The reference renders with jinja2 under `transformers` (`super`), so a
//! value behaves as the Python object jinja2 would hold: `None`, `bool`,
//! `int`, `float`, `str`, `list` and `dict` (the messages and every literal),
//! jinja2's `Undefined` (a name or key that is not there), its `Namespace`,
//! and a macro. Truth, equality, `str()` and `repr()` follow Python, because
//! the rendered prompt has to equal the reference's character for character.
//! A tuple, which `|items` yields in Python, is a [`Value::List`] here: the
//! templates only unpack it.

use std::cell::RefCell;
use std::fmt::Write as _;
use std::rc::Rc;

use super::ast::Macro;
use crate::json;

/// A value of the template language.
#[derive(Debug, Clone)]
pub enum Value {
    /// jinja2's `Undefined`: renders as nothing, is false, has length 0 and
    /// iterates as empty; taking an attribute or item of it is an error.
    Undefined,
    /// Python's `None`.
    None,
    /// A boolean.
    Bool(bool),
    /// An integer; arithmetic that leaves 64 bits is an error.
    Integer(i64),
    /// A float.
    Float(f64),
    /// A string.
    String(Rc<str>),
    /// A list. Lists are never changed in place, so they are shared.
    List(Rc<Vec<Value>>),
    /// A mapping with string keys, in insertion order, each key once.
    Dict(Rc<Vec<(String, Value)>>),
    /// A `namespace(...)` object: the one value `set` changes in place, so
    /// every holder sees the change.
    Namespace(Rc<RefCell<Vec<(String, Value)>>>),
    /// A macro the template defined.
    Macro(Rc<Macro>),
}

impl Value {
    /// A string value.
    #[must_use]
    pub fn string(text: impl Into<Rc<str>>) -> Value {
        Value::String(text.into())
    }

    /// A list value.
    #[must_use]
    pub fn list(items: Vec<Value>) -> Value {
        Value::List(Rc::new(items))
    }

    /// A mapping value; the caller keeps the keys distinct.
    #[must_use]
    pub fn dict(entries: Vec<(String, Value)>) -> Value {
        Value::Dict(Rc::new(entries))
    }

    /// A JSON value as the value Python's `json` module would load: `null`
    /// is `None`, an object a mapping in file order.
    #[must_use]
    pub fn from_json(value: &json::Value) -> Value {
        match value {
            json::Value::Null => Value::None,
            json::Value::Bool(flag) => Value::Bool(*flag),
            json::Value::Number(json::Number::Integer(number)) => Value::Integer(*number),
            json::Value::Number(json::Number::Float(number)) => Value::Float(*number),
            json::Value::String(text) => Value::string(text.as_str()),
            json::Value::Array(items) => Value::list(items.iter().map(Value::from_json).collect()),
            json::Value::Object(members) => {
                Value::dict(members.iter().map(|(key, value)| (key.clone(), Value::from_json(value))).collect())
            }
        }
    }

    /// The name of the Python type, for error messages.
    #[must_use]
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Undefined => "undefined",
            Value::None => "none",
            Value::Bool(_) => "bool",
            Value::Integer(_) => "int",
            Value::Float(_) => "float",
            Value::String(_) => "string",
            Value::List(_) => "list",
            Value::Dict(_) => "mapping",
            Value::Namespace(_) => "namespace",
            Value::Macro(_) => "macro",
        }
    }

    /// Python's truth value.
    #[must_use]
    pub fn truthy(&self) -> bool {
        match self {
            Value::Undefined | Value::None => false,
            Value::Bool(flag) => *flag,
            Value::Integer(number) => *number != 0,
            Value::Float(number) => *number != 0.0,
            Value::String(text) => !text.is_empty(),
            Value::List(items) => !items.is_empty(),
            Value::Dict(entries) => !entries.is_empty(),
            Value::Namespace(_) | Value::Macro(_) => true,
        }
    }

    /// The value as a number, for arithmetic and ordering: `bool` counts as
    /// the integer it is in Python.
    #[must_use]
    pub fn number(&self) -> Option<Number> {
        match self {
            Value::Bool(flag) => Some(Number::Integer(i64::from(*flag))),
            Value::Integer(number) => Some(Number::Integer(*number)),
            Value::Float(number) => Some(Number::Float(*number)),
            _ => None,
        }
    }

    /// Python's `==`, with jinja2's rule that `Undefined` equals only
    /// `Undefined`.
    #[must_use]
    pub fn equals(&self, other: &Value) -> bool {
        match (self, other) {
            (Value::Undefined, Value::Undefined) | (Value::None, Value::None) => true,
            (Value::String(a), Value::String(b)) => a == b,
            (Value::List(a), Value::List(b)) => a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.equals(y)),
            (Value::Dict(a), Value::Dict(b)) => {
                a.len() == b.len() && a.iter().all(|(key, value)| b.iter().any(|(k, v)| k == key && v.equals(value)))
            }
            (Value::Namespace(a), Value::Namespace(b)) => Rc::ptr_eq(a, b),
            (Value::Macro(a), Value::Macro(b)) => Rc::ptr_eq(a, b),
            _ => match (self.number(), other.number()) {
                (Some(a), Some(b)) => a.equals(b),
                _ => false,
            },
        }
    }

    /// The text Python's `str()` gives, which is what `{{ value }}` emits;
    /// `None` for the values whose text is an object address in Python.
    #[must_use]
    pub fn to_text(&self) -> Option<String> {
        match self {
            Value::Undefined => Some(String::new()),
            Value::String(text) => Some(text.to_string()),
            _ => self.repr(),
        }
    }

    /// Python's `repr()`; `None` for a namespace and a macro, whose text
    /// is an object address in Python.
    #[must_use]
    pub fn repr(&self) -> Option<String> {
        let mut out = String::new();
        self.write_repr(&mut out).then_some(out)
    }

    fn write_repr(&self, out: &mut String) -> bool {
        match self {
            Value::Undefined => out.push_str("Undefined"),
            Value::None => out.push_str("None"),
            Value::Bool(true) => out.push_str("True"),
            Value::Bool(false) => out.push_str("False"),
            Value::Integer(number) => {
                let _ = write!(out, "{number}");
            }
            Value::Float(number) => out.push_str(&python_float(*number)),
            Value::String(text) => python_string_repr(text, out),
            Value::List(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    if !item.write_repr(out) {
                        return false;
                    }
                }
                out.push(']');
            }
            Value::Dict(entries) => {
                out.push('{');
                for (index, (key, value)) in entries.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    python_string_repr(key, out);
                    out.push_str(": ");
                    if !value.write_repr(out) {
                        return false;
                    }
                }
                out.push('}');
            }
            Value::Namespace(_) | Value::Macro(_) => return false,
        }
        true
    }
}

impl From<&str> for Value {
    fn from(text: &str) -> Value {
        Value::string(text)
    }
}

impl From<bool> for Value {
    fn from(flag: bool) -> Value {
        Value::Bool(flag)
    }
}

/// A number operand: an integer, `bool` included, or a float.
#[derive(Debug, Clone, Copy)]
pub enum Number {
    /// An integer.
    Integer(i64),
    /// A float.
    Float(f64),
}

impl Number {
    /// The value as a float.
    #[must_use]
    pub fn as_f64(self) -> f64 {
        match self {
            Number::Integer(number) => number as f64,
            Number::Float(number) => number,
        }
    }

    #[expect(clippy::float_cmp, reason = "Python compares numbers exactly, and so does the reference")]
    fn equals(self, other: Number) -> bool {
        match (self, other) {
            (Number::Integer(a), Number::Integer(b)) => a == b,
            (a, b) => a.as_f64() == b.as_f64(),
        }
    }
}

/// Python's `repr()` of a float: the shortest digits that read back to the
/// same value, positional for exponents from -4 to 15 with at least one
/// fractional digit, scientific with a signed two-digit exponent otherwise.
#[must_use]
pub fn python_float(number: f64) -> String {
    if number.is_nan() {
        return "nan".to_owned();
    }
    if number.is_infinite() {
        return if number > 0.0 { "inf".to_owned() } else { "-inf".to_owned() };
    }
    // Rust's `{:e}` gives the shortest round-trip digits, `d.ddde±x`.
    let scientific = format!("{number:e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let negative = mantissa.starts_with('-');
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let sign = if negative { "-" } else { "" };
    if (-4..16).contains(&exponent) {
        let point = exponent + 1;
        let text = if point <= 0 {
            format!("0.{}{digits}", "0".repeat(point.unsigned_abs() as usize))
        } else {
            let point = usize::try_from(point).unwrap_or(0);
            if digits.len() <= point {
                format!("{digits}{}.0", "0".repeat(point - digits.len()))
            } else {
                format!("{}.{}", &digits[..point], &digits[point..])
            }
        };
        format!("{sign}{text}")
    } else {
        let mantissa = if digits.len() > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits };
        let exponent_sign = if exponent < 0 { '-' } else { '+' };
        format!("{sign}{mantissa}e{exponent_sign}{:02}", exponent.unsigned_abs())
    }
}

/// Python's `repr()` of a string: single quotes unless the text holds a
/// single quote and no double quote; the backslash, the chosen quote and
/// the control characters escaped. Python also escapes the characters
/// Unicode does not class as printable beyond the control ones; those
/// stand as themselves here (the templates print no list or mapping).
fn python_string_repr(text: &str, out: &mut String) {
    let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
    out.push(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || (0x7f..0xa0).contains(&(c as u32)) => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn template_value_text_is_pythons_str() {
        assert_eq!(Value::None.to_text().as_deref(), Some("None"));
        assert_eq!(Value::Bool(true).to_text().as_deref(), Some("True"));
        assert_eq!(Value::Undefined.to_text().as_deref(), Some(""));
        assert_eq!(Value::Integer(-3).to_text().as_deref(), Some("-3"));
        let list = Value::list(vec![Value::from("it's"), Value::from("a\n"), Value::Float(1.0), Value::None]);
        assert_eq!(list.to_text().as_deref(), Some(r#"["it's", 'a\n', 1.0, None]"#));
        let dict = Value::dict(vec![("k".to_owned(), Value::Bool(false))]);
        assert_eq!(dict.to_text().as_deref(), Some("{'k': False}"));
    }

    #[test]
    fn template_value_floats_print_as_python_does() {
        for (number, text) in [
            (1.0, "1.0"),
            (0.5, "0.5"),
            (-2.25, "-2.25"),
            (1e16, "1e+16"),
            (1.5e-7, "1.5e-07"),
            (0.0001, "0.0001"),
            (123_456_789_012_345.6, "123456789012345.6"),
            (0.1 + 0.2, "0.30000000000000004"),
        ] {
            assert_eq!(python_float(number), text, "{number:e}");
        }
    }

    #[test]
    fn template_value_truth_and_equality_are_pythons() {
        assert!(!Value::Undefined.truthy());
        assert!(!Value::from("").truthy());
        assert!(Value::list(vec![Value::None]).truthy());
        assert!(Value::Bool(true).equals(&Value::Integer(1)));
        assert!(Value::Integer(2).equals(&Value::Float(2.0)));
        assert!(!Value::Undefined.equals(&Value::None));
        assert!(Value::Undefined.equals(&Value::Undefined));
        let a = Value::dict(vec![("a".into(), Value::Integer(1)), ("b".into(), Value::None)]);
        let b = Value::dict(vec![("b".into(), Value::None), ("a".into(), Value::Integer(1))]);
        assert!(a.equals(&b));
    }
}

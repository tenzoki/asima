//! The filters, tests, string methods and global functions of
//! [`super::ast`], as the reference implements them: jinja2 3.1.6's
//! `filters.py` and `tests.py`, Python's `str` methods, and the globals
//! `transformers` adds (`raise_exception`, `strftime_now`, and its own
//! `tojson`). Each function takes values already evaluated; the macro
//! calls and everything that needs the template's scopes are in
//! [`super::eval`].

use std::fmt::Write as _;

use super::ast::{Filter, Method, Pos, Test};
use super::lexer::is_space;
use super::value::Value;
use crate::error::Error;

/// An error the template meets while rendering, at `pos`: a value of the
/// wrong type, an attribute of an undefined value, a call that does not
/// fit. The reference raises a Python exception there.
pub(super) fn fail(pos: Pos, reason: &str) -> Error {
    Error::format(format!("{pos}: {reason}"))
}

/// The error for something the interface of version 1 does not offer.
pub(super) fn not_in_version_1(what: &str) -> Error {
    Error::unsupported(format!("{what}: not in version 1"))
}

/// The items `for` and the filters see when they iterate a value: a list's
/// items, a string's characters, a mapping's keys, nothing for an undefined
/// value.
pub(super) fn iterate(value: &Value, pos: Pos) -> Result<Vec<Value>, Error> {
    match value {
        Value::List(items) => Ok(items.as_ref().clone()),
        Value::String(text) => Ok(text.chars().map(|c| Value::string(c.to_string())).collect()),
        Value::Dict(entries) => Ok(entries.iter().map(|(key, _)| Value::string(key.as_str())).collect()),
        Value::Undefined => Ok(Vec::new()),
        other => Err(fail(pos, &format!("a value of type `{}` is not iterable", other.type_name()))),
    }
}

/// Binds the arguments of a call to the parameters `params`, positional
/// ones first and then by keyword, as Python binds them; a parameter that
/// gets none stays `None` and takes its default in the caller.
fn bind(
    pos: Pos,
    callee: &str,
    params: &[&str],
    args: Vec<Value>,
    kwargs: Vec<(String, Value)>,
) -> Result<Vec<Option<Value>>, Error> {
    if args.len() > params.len() {
        return Err(fail(
            pos,
            &format!("`{callee}` takes at most {} arguments, {} were given", params.len(), args.len()),
        ));
    }
    let mut bound: Vec<Option<Value>> = args.into_iter().map(Some).collect();
    bound.resize(params.len(), None);
    for (name, value) in kwargs {
        let Some(index) = params.iter().position(|param| *param == name) else {
            return Err(fail(pos, &format!("`{callee}` takes no argument `{name}`")));
        };
        if bound[index].is_some() {
            return Err(fail(pos, &format!("`{callee}` got the argument `{name}` twice")));
        }
        bound[index] = Some(value);
    }
    Ok(bound)
}

/// The text of a value where the reference calls `str()` on it.
pub(super) fn text_of(value: &Value, pos: Pos) -> Result<String, Error> {
    value.to_text().ok_or_else(|| fail(pos, &format!("a `{}` has no text", value.type_name())))
}

/// A filter applied to `value`.
pub(super) fn filter(
    filter: Filter,
    value: Value,
    args: Vec<Value>,
    kwargs: Vec<(String, Value)>,
    pos: Pos,
) -> Result<Value, Error> {
    let name = filter.name();
    match filter {
        Filter::Join => {
            let [separator] = <[_; 1]>::try_from(bind(pos, name, &["d"], args, kwargs)?).unwrap_or([None]);
            let separator = match separator {
                Some(separator) => text_of(&separator, pos)?,
                None => String::new(),
            };
            let parts = iterate(&value, pos)?.iter().map(|item| text_of(item, pos)).collect::<Result<Vec<_>, _>>()?;
            Ok(Value::string(parts.join(&separator)))
        }
        Filter::Length => {
            bind(pos, name, &[], args, kwargs)?;
            let length = match &value {
                Value::String(text) => text.chars().count(),
                Value::List(items) => items.len(),
                Value::Dict(entries) => entries.len(),
                Value::Undefined => 0,
                other => return Err(fail(pos, &format!("a value of type `{}` has no length", other.type_name()))),
            };
            Ok(Value::Integer(i64::try_from(length).unwrap_or(i64::MAX)))
        }
        Filter::List => {
            bind(pos, name, &[], args, kwargs)?;
            Ok(Value::list(iterate(&value, pos)?))
        }
        Filter::Items => {
            bind(pos, name, &[], args, kwargs)?;
            match &value {
                Value::Dict(entries) => Ok(Value::list(
                    entries
                        .iter()
                        .map(|(key, item)| Value::list(vec![Value::string(key.as_str()), item.clone()]))
                        .collect(),
                )),
                Value::Undefined => Ok(Value::list(Vec::new())),
                other => Err(fail(pos, &format!("`items` of a value of type `{}`", other.type_name()))),
            }
        }
        Filter::Safe => {
            bind(pos, name, &[], args, kwargs)?;
            Ok(value)
        }
        Filter::String => {
            bind(pos, name, &[], args, kwargs)?;
            Ok(Value::string(text_of(&value, pos)?))
        }
        Filter::ToJson => {
            if !args.is_empty() || !kwargs.is_empty() {
                return Err(Error::unsupported(format!(
                    "{pos}: arguments to `tojson` are not supported by the template interpreter"
                )));
            }
            let mut out = String::new();
            write_json(&value, &mut out, pos)?;
            Ok(Value::string(out))
        }
        Filter::Trim => {
            let [chars] = <[_; 1]>::try_from(bind(pos, name, &["chars"], args, kwargs)?).unwrap_or([None]);
            let text = text_of(&value, pos)?;
            Ok(Value::string(strip(&text, chars.as_ref(), pos, true, true)?))
        }
    }
}

/// A test of `value`.
pub(super) fn test(test: Test, value: &Value) -> bool {
    match test {
        Test::Defined => !matches!(value, Value::Undefined),
        Test::Undefined => matches!(value, Value::Undefined),
        Test::None => matches!(value, Value::None),
        Test::False => matches!(value, Value::Bool(false)),
        Test::String => matches!(value, Value::String(_)),
        Test::Mapping => matches!(value, Value::Dict(_)),
        // Python can iterate jinja2's `Undefined`, and it has a length and
        // a `__getitem__`, so it passes both tests as it does there.
        Test::Iterable | Test::Sequence => {
            matches!(value, Value::String(_) | Value::List(_) | Value::Dict(_) | Value::Undefined)
        }
    }
}

/// A string method called on `object`.
pub(super) fn method(
    method: Method,
    object: &Value,
    args: Vec<Value>,
    kwargs: Vec<(String, Value)>,
    pos: Pos,
) -> Result<Value, Error> {
    let name = method.name();
    let Value::String(text) = object else {
        return Err(fail(pos, &format!("a value of type `{}` has no method `{name}`", object.type_name())));
    };
    match method {
        Method::StartsWith | Method::EndsWith => {
            let [affix] = <[_; 1]>::try_from(bind(pos, name, &["prefix"], args, kwargs)?).unwrap_or([None]);
            let Some(Value::String(affix)) = affix else {
                return Err(fail(pos, &format!("`{name}` takes one string")));
            };
            let found = if method == Method::StartsWith {
                text.starts_with(affix.as_ref())
            } else {
                text.ends_with(affix.as_ref())
            };
            Ok(Value::Bool(found))
        }
        Method::Split => {
            let [separator] = <[_; 1]>::try_from(bind(pos, name, &["sep"], args, kwargs)?).unwrap_or([None]);
            let parts: Vec<Value> = match separator {
                None | Some(Value::None) => {
                    text.split(is_space).filter(|part| !part.is_empty()).map(Value::from).collect()
                }
                Some(Value::String(separator)) if separator.is_empty() => {
                    return Err(fail(pos, "`split` with an empty separator"));
                }
                Some(Value::String(separator)) => text.split(separator.as_ref()).map(Value::from).collect(),
                Some(other) => {
                    return Err(fail(pos, &format!("`split` takes a string, not a `{}`", other.type_name())));
                }
            };
            Ok(Value::list(parts))
        }
        Method::Lstrip | Method::Rstrip => {
            let [chars] = <[_; 1]>::try_from(bind(pos, name, &["chars"], args, kwargs)?).unwrap_or([None]);
            let left = method == Method::Lstrip;
            Ok(Value::string(strip(text, chars.as_ref(), pos, left, !left)?))
        }
    }
}

/// Python's `strip`, `lstrip` and `rstrip`: the characters of `chars`, or
/// whitespace by `str.isspace` when it is absent or `None`.
fn strip(text: &str, chars: Option<&Value>, pos: Pos, left: bool, right: bool) -> Result<String, Error> {
    let set: Option<Vec<char>> = match chars {
        None | Some(Value::None) => None,
        Some(Value::String(chars)) => Some(chars.chars().collect()),
        Some(other) => {
            return Err(fail(pos, &format!("strip characters must be a string, not a `{}`", other.type_name())));
        }
    };
    let strips = |c: char| set.as_ref().map_or_else(|| is_space(c), |set| set.contains(&c));
    let mut out = text;
    if left {
        out = out.trim_start_matches(strips);
    }
    if right {
        out = out.trim_end_matches(strips);
    }
    Ok(out.to_owned())
}

/// `namespace(key=value, ...)`.
pub(super) fn namespace(args: &[Value], kwargs: Vec<(String, Value)>, pos: Pos) -> Result<Value, Error> {
    if !args.is_empty() {
        return Err(Error::unsupported(format!(
            "{pos}: positional arguments to `namespace` are not supported by the template interpreter"
        )));
    }
    Ok(Value::Namespace(std::rc::Rc::new(std::cell::RefCell::new(kwargs))))
}

/// `raise_exception(message)`: the template refuses the conversation. The
/// reference raises jinja2's `TemplateError` with the message; here it is
/// an error of the caller's argument, the message in its reason.
pub(super) fn raise_exception(args: Vec<Value>, kwargs: Vec<(String, Value)>, pos: Pos) -> Result<Value, Error> {
    let [message] = <[_; 1]>::try_from(bind(pos, "raise_exception", &["message"], args, kwargs)?).unwrap_or([None]);
    let message = match message {
        Some(message) => text_of(&message, pos)?,
        None => return Err(fail(pos, "`raise_exception` takes a message")),
    };
    Err(Error::argument(format!("the chat template refuses the conversation ({pos}): {message}")))
}

/// `strftime_now(format)`. The reference formats the clock; asirl never
/// reads it, so that a rendered prompt depends on its inputs alone. The
/// caller supplies the formatted text in the template variable
/// `strftime_now`, a mapping from each format the template asks for to
/// its text, and the call returns the entry for its format.
pub(super) fn strftime_now(
    supplied: &Value,
    args: Vec<Value>,
    kwargs: Vec<(String, Value)>,
    pos: Pos,
) -> Result<Value, Error> {
    let [format] = <[_; 1]>::try_from(bind(pos, "strftime_now", &["format"], args, kwargs)?).unwrap_or([None]);
    let Some(Value::String(format)) = format else {
        return Err(fail(pos, "`strftime_now` takes one format string"));
    };
    let found = match supplied {
        Value::Dict(entries) => entries.iter().find(|(key, _)| key.as_str() == format.as_ref()).map(|(_, v)| v),
        _ => None,
    };
    match found {
        Some(Value::String(text)) => Ok(Value::String(text.clone())),
        _ => Err(Error::argument(format!(
            "{pos}: the template calls strftime_now({format:?}), and the template variable `strftime_now` holds no \
             string for that format; the caller supplies the date as text, the runtime reads no clock"
        ))),
    }
}

/// `tojson` as `transformers` defines it: Python's `json.dumps` with
/// `ensure_ascii=False` and the default separators `", "` and `": "`.
fn write_json(value: &Value, out: &mut String, pos: Pos) -> Result<(), Error> {
    match value {
        Value::None => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Integer(number) => out.push_str(&number.to_string()),
        Value::Float(number) if number.is_nan() => out.push_str("NaN"),
        Value::Float(number) if number.is_infinite() => {
            out.push_str(if *number > 0.0 { "Infinity" } else { "-Infinity" });
        }
        Value::Float(number) => out.push_str(&super::value::python_float(*number)),
        Value::String(text) => write_json_string(text, out),
        Value::List(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_json(item, out, pos)?;
            }
            out.push(']');
        }
        Value::Dict(entries) => {
            out.push('{');
            for (index, (key, item)) in entries.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_json_string(key, out);
                out.push_str(": ");
                write_json(item, out, pos)?;
            }
            out.push('}');
        }
        other => return Err(fail(pos, &format!("a value of type `{}` is not JSON serializable", other.type_name()))),
    }
    Ok(())
}

/// A JSON string as Python's `json` writes it without `ensure_ascii`.
fn write_json_string(text: &str, out: &mut String) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    const AT: Pos = Pos { line: 1, column: 1 };

    fn s(text: &str) -> Value {
        Value::from(text)
    }

    fn text(value: &Value) -> String {
        value.to_text().expect("text")
    }

    #[test]
    fn template_filters_behave_as_jinja2s() {
        let parts = Value::list(vec![s("a"), Value::Integer(1), Value::None]);
        assert_eq!(text(&filter(Filter::Join, parts, vec![s("\n\n")], vec![], AT).unwrap()), "a\n\n1\n\nNone");
        assert_eq!(text(&filter(Filter::Length, s("héllo"), vec![], vec![], AT).unwrap()), "5");
        assert_eq!(text(&filter(Filter::Length, Value::Undefined, vec![], vec![], AT).unwrap()), "0");
        assert_eq!(text(&filter(Filter::Trim, s("\u{1f} x\n\u{3000}"), vec![], vec![], AT).unwrap()), "x");
        assert_eq!(text(&filter(Filter::String, Value::None, vec![], vec![], AT).unwrap()), "None");
        let dict = Value::dict(vec![("a".into(), Value::Integer(1))]);
        assert_eq!(text(&filter(Filter::Items, dict.clone(), vec![], vec![], AT).unwrap()), "[['a', 1]]");
        assert_eq!(text(&filter(Filter::List, dict, vec![], vec![], AT).unwrap()), "['a']");
        assert!(filter(Filter::Length, Value::Integer(3), vec![], vec![], AT).is_err());
    }

    #[test]
    fn template_tojson_writes_as_python_json_dumps() {
        let value = Value::dict(vec![
            ("name".into(), s("é\"\n\u{1}")),
            ("args".into(), Value::list(vec![Value::Integer(1), Value::Float(2.0), Value::Bool(true), Value::None])),
        ]);
        let json = filter(Filter::ToJson, value, vec![], vec![], AT).unwrap();
        assert_eq!(text(&json), "{\"name\": \"é\\\"\\n\\u0001\", \"args\": [1, 2.0, true, null]}");
    }

    #[test]
    fn template_tests_behave_as_jinja2s() {
        assert!(test(Test::Iterable, &Value::Undefined));
        assert!(test(Test::Sequence, &s("")));
        assert!(!test(Test::Iterable, &Value::None));
        assert!(test(Test::False, &Value::Bool(false)));
        assert!(!test(Test::False, &Value::Integer(0)));
        assert!(!test(Test::Defined, &Value::Undefined));
        assert!(test(Test::None, &Value::None));
    }

    #[test]
    fn template_string_methods_behave_as_pythons() {
        let content = s("<think>\nwhy\n</think>\n\nanswer");
        let parts = method(Method::Split, &content, vec![s("</think>")], vec![], AT).unwrap();
        assert_eq!(text(&parts), "['<think>\\nwhy\\n', '\\n\\nanswer']");
        assert_eq!(text(&method(Method::Split, &s("  a  b "), vec![], vec![], AT).unwrap()), "['a', 'b']");
        assert_eq!(text(&method(Method::Rstrip, &s("x\n\n"), vec![s("\n")], vec![], AT).unwrap()), "x");
        assert_eq!(text(&method(Method::Lstrip, &s("\n\tx "), vec![], vec![], AT).unwrap()), "x ");
        assert_eq!(text(&method(Method::StartsWith, &content, vec![s("<think>")], vec![], AT).unwrap()), "True");
        assert_eq!(text(&method(Method::EndsWith, &content, vec![s("x")], vec![], AT).unwrap()), "False");
        assert!(method(Method::Split, &s("a"), vec![s("")], vec![], AT).is_err());
        assert!(method(Method::StartsWith, &Value::None, vec![s("a")], vec![], AT).is_err());
    }

    #[test]
    fn template_strftime_now_takes_the_callers_text() {
        let supplied = Value::dict(vec![("%Y-%m-%d".into(), s("2026-11-22"))]);
        assert_eq!(text(&strftime_now(&supplied, vec![s("%Y-%m-%d")], vec![], AT).unwrap()), "2026-11-22");
        let error = strftime_now(&Value::Undefined, vec![s("%d")], vec![], AT).unwrap_err();
        assert_eq!(error.code(), crate::error::Code::Argument);
        assert!(error.reason().contains("strftime_now(\"%d\")"), "{}", error.reason());
    }
}

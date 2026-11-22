//! The renderer: a parsed template and a conversation to the prompt text,
//! as jinja2 3.1.6 renders it in the environment of `transformers`
//! (`super`).
//!
//! **The inputs** are those `apply_chat_template` passes: `messages`,
//! `tools` and `documents` (both `None`, as the reference passes them when
//! the caller gives none), `add_generation_prompt`, and the caller's
//! template variables, which carry the tokenizer's special tokens
//! (`bos_token`, `eos_token`, ...) and the options a template reads, such
//! as `enable_thinking`. A message is a role, its text and, for an
//! assistant turn, the optional `reasoning_content`.
//!
//! **Not in version 1.** The interface offers neither tool definitions nor
//! images, and the branches of the templates that serve them are reached
//! only by inputs that carry them: a `tools` or `documents` variable, a
//! message of role `tool`, the `tool_calls` of a message, or content that
//! is a list of blocks. The last two cannot be expressed by [`Message`];
//! the first two are refused before rendering with an error of code
//! [`Code::Unsupported`](crate::error::Code::Unsupported) whose reason ends
//! in "not in version 1". Which branch of a template serves tools or images
//! cannot be told from the syntax tree, but which input reaches it can, so
//! the refusal stands at the input.
//!
//! **Scopes** follow jinja2: the template's top level holds the variables
//! and every top-level `set`; each pass of a `for` body has a scope of its
//! own, so a `set` there is gone after the pass, which is why the templates
//! carry state out of a loop in a `namespace`; `if` opens no scope; a macro
//! runs in a scope of its parameters over the top level, never over its
//! caller's scopes. Names not found are undefined.
//!
//! **Errors.** `raise_exception` is the template refusing the conversation
//! and returns an error of code `Argument` carrying its message; anything
//! the reference would raise as a Python exception (an attribute of an
//! undefined value, operands of the wrong type) is an error of code
//! `Format` naming the place in the template.

use std::collections::HashMap;
use std::rc::Rc;

use super::ast::{
    BinaryOp, Builtin, Callee, CompareOp, Expr, ExprKind, For, Literal, Macro, Node, Pos, SetTarget, Template,
};
use super::builtins::{self, fail, not_in_version_1, text_of};
use super::value::{Number, Value};
use crate::error::Error;

/// One message of a conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    /// `system`, `user` or `assistant`; the template decides what other
    /// roles mean, and `tool` is not in version 1.
    pub role: String,
    /// The text.
    pub content: String,
    /// An assistant turn's reasoning, which a template may render apart
    /// from the content.
    pub reasoning_content: Option<String>,
}

impl Message {
    /// A message without reasoning.
    #[must_use]
    pub fn new(role: &str, content: &str) -> Message {
        Message { role: role.to_owned(), content: content.to_owned(), reasoning_content: None }
    }

    /// The message as the mapping the template reads: `role`, then
    /// `content`, then `reasoning_content` where there is one.
    fn to_value(&self) -> Value {
        let mut entries = vec![("role".to_owned(), Value::from(self.role.as_str()))];
        entries.push(("content".to_owned(), Value::from(self.content.as_str())));
        if let Some(reasoning) = &self.reasoning_content {
            entries.push(("reasoning_content".to_owned(), Value::from(reasoning.as_str())));
        }
        Value::dict(entries)
    }
}

/// The names the renderer binds itself; a template variable of the same
/// name would replace the conversation.
const BOUND_NAMES: [&str; 2] = ["messages", "add_generation_prompt"];

/// The variables through which tool definitions and documents reach a
/// template.
const TOOL_NAMES: [&str; 2] = ["tools", "documents"];

/// How deep macro calls may nest before rendering stops; the templates
/// call one level deep.
const MAX_MACRO_DEPTH: usize = 64;

impl Template {
    /// The prompt text for `messages`.
    ///
    /// `variables` are the caller's template variables, the special tokens
    /// among them; where a name occurs twice the later entry holds, as in
    /// the mapping the reference builds from the special tokens and the
    /// caller's arguments. `add_generation_prompt` asks the template to
    /// open the assistant's turn.
    pub fn render(
        &self,
        messages: &[Message],
        add_generation_prompt: bool,
        variables: &[(String, Value)],
    ) -> Result<String, Error> {
        if messages.iter().any(|message| message.role == "tool") {
            return Err(not_in_version_1("a message of role `tool` (a tool result)"));
        }
        let mut globals: HashMap<String, Value> = HashMap::new();
        for (name, value) in variables {
            if BOUND_NAMES.contains(&name.as_str()) {
                return Err(Error::argument(format!(
                    "the template variable `{name}` is set by the renderer and cannot be given"
                )));
            }
            if TOOL_NAMES.contains(&name.as_str()) {
                return Err(not_in_version_1(&format!("the template variable `{name}` (tool definitions)")));
            }
            globals.insert(name.clone(), value.clone());
        }
        globals.insert("messages".to_owned(), Value::list(messages.iter().map(Message::to_value).collect()));
        globals.insert("add_generation_prompt".to_owned(), Value::Bool(add_generation_prompt));
        for name in TOOL_NAMES {
            globals.insert(name.to_owned(), Value::None);
        }
        let mut renderer = Renderer { globals, locals: Vec::new(), depth: 0 };
        let mut out = String::new();
        renderer.run(&self.body, &mut out)?;
        Ok(out)
    }
}

struct Renderer {
    /// The top-level scope: the inputs and every top-level `set`.
    globals: HashMap<String, Value>,
    /// The scopes of the passes of `for` bodies and of the running macro,
    /// innermost last; empty at the top level.
    locals: Vec<HashMap<String, Value>>,
    /// The depth of macro calls.
    depth: usize,
}

impl Renderer {
    fn lookup(&self, name: &str) -> Value {
        self.locals
            .iter()
            .rev()
            .find_map(|scope| scope.get(name))
            .or_else(|| self.globals.get(name))
            .cloned()
            .unwrap_or(Value::Undefined)
    }

    fn assign(&mut self, name: &str, value: Value) {
        let scope = self.locals.last_mut().unwrap_or(&mut self.globals);
        scope.insert(name.to_owned(), value);
    }

    fn run(&mut self, body: &[Node], out: &mut String) -> Result<(), Error> {
        for node in body {
            match node {
                Node::Text(text) => out.push_str(text),
                Node::Output(expr) => {
                    let value = self.eval(expr)?;
                    out.push_str(&text_of(&value, expr.pos)?);
                }
                Node::If(statement) => {
                    let mut taken = None;
                    for branch in &statement.branches {
                        if self.eval(&branch.test)?.truthy() {
                            taken = Some(&branch.body);
                            break;
                        }
                    }
                    self.run(taken.unwrap_or(&statement.otherwise), out)?;
                }
                Node::For(statement) => self.run_for(statement, out)?,
                Node::Set(statement) => {
                    let value = self.eval(&statement.value)?;
                    match &statement.target {
                        SetTarget::Name(name) => self.assign(name, value),
                        SetTarget::Attribute { namespace, attribute } => {
                            let Value::Namespace(object) = self.lookup(namespace) else {
                                return Err(fail(
                                    statement.pos,
                                    &format!(
                                        "`{namespace}` is not a namespace, so `{namespace}.{attribute}` cannot be set"
                                    ),
                                ));
                            };
                            let mut entries = object.borrow_mut();
                            match entries.iter_mut().find(|(key, _)| key == attribute) {
                                Some(entry) => entry.1 = value,
                                None => entries.push((attribute.clone(), value)),
                            }
                        }
                    }
                }
                Node::Macro(definition) => {
                    self.assign(&definition.name, Value::Macro(Rc::new(definition.clone())));
                }
            }
        }
        Ok(())
    }

    fn run_for(&mut self, statement: &For, out: &mut String) -> Result<(), Error> {
        let iterable = self.eval(&statement.iter)?;
        let items = builtins::iterate(&iterable, statement.iter.pos)?;
        let count = items.len();
        for (index, item) in items.iter().enumerate() {
            let mut scope = HashMap::new();
            if let [target] = statement.targets.as_slice() {
                scope.insert(target.clone(), item.clone());
            } else {
                let parts = builtins::iterate(item, statement.pos)?;
                if parts.len() != statement.targets.len() {
                    return Err(fail(
                        statement.pos,
                        &format!(
                            "an item of {} values cannot be unpacked into {} names",
                            parts.len(),
                            statement.targets.len()
                        ),
                    ));
                }
                for (target, part) in statement.targets.iter().zip(parts) {
                    scope.insert(target.clone(), part);
                }
            }
            let mut attributes = vec![
                ("index0".to_owned(), Value::Integer(i64::try_from(index).unwrap_or(i64::MAX))),
                ("first".to_owned(), Value::Bool(index == 0)),
                ("last".to_owned(), Value::Bool(index + 1 == count)),
            ];
            if index > 0 {
                attributes.push(("previtem".to_owned(), items[index - 1].clone()));
            }
            if index + 1 < count {
                attributes.push(("nextitem".to_owned(), items[index + 1].clone()));
            }
            scope.insert("loop".to_owned(), Value::dict(attributes));
            self.locals.push(scope);
            let result = self.run(&statement.body, out);
            self.locals.pop();
            result?;
        }
        Ok(())
    }

    fn eval(&mut self, expr: &Expr) -> Result<Value, Error> {
        let pos = expr.pos;
        match &expr.kind {
            ExprKind::Literal(literal) => Ok(match literal {
                Literal::None => Value::None,
                Literal::Bool(flag) => Value::Bool(*flag),
                Literal::Integer(number) => Value::Integer(*number),
                Literal::Float(number) => Value::Float(*number),
                Literal::String(text) => Value::from(text.as_str()),
            }),
            ExprKind::Name(name) => Ok(self.lookup(name)),
            ExprKind::List(items) => {
                Ok(Value::list(items.iter().map(|item| self.eval(item)).collect::<Result<_, _>>()?))
            }
            ExprKind::Dict(pairs) => {
                let mut entries: Vec<(String, Value)> = Vec::with_capacity(pairs.len());
                for (key, value) in pairs {
                    let Value::String(name) = self.eval(key)? else {
                        return Err(Error::unsupported(format!(
                            "{}: a mapping key that is not a string is not supported by the template interpreter",
                            key.pos
                        )));
                    };
                    let value = self.eval(value)?;
                    match entries.iter_mut().find(|(k, _)| **k == *name) {
                        Some(entry) => entry.1 = value,
                        None => entries.push((name.to_string(), value)),
                    }
                }
                Ok(Value::dict(entries))
            }
            ExprKind::Attribute { object, name } => {
                let object = self.eval(object)?;
                attribute(&object, name, pos)
            }
            ExprKind::Item { object, index } => {
                let object = self.eval(object)?;
                let index = self.eval(index)?;
                item(&object, &index, pos)
            }
            ExprKind::Slice { object, start, stop, step } => {
                let object = self.eval(object)?;
                let from = self.slice_bound(start.as_deref())?;
                let to = self.slice_bound(stop.as_deref())?;
                let stride = self.slice_bound(step.as_deref())?;
                slice(&object, from, to, stride, pos)
            }
            ExprKind::Call { callee, args, kwargs } => self.call(callee, args, kwargs, pos),
            ExprKind::Filter { value, filter, args, kwargs } => {
                let value = self.eval(value)?;
                let args = args.iter().map(|arg| self.eval(arg)).collect::<Result<Vec<_>, _>>()?;
                let kwargs = self.eval_kwargs(kwargs)?;
                builtins::filter(*filter, value, args, kwargs, pos)
            }
            ExprKind::Test { value, test, negated } => {
                let value = self.eval(value)?;
                Ok(Value::Bool(builtins::test(*test, &value) != *negated))
            }
            ExprKind::Not(operand) => Ok(Value::Bool(!self.eval(operand)?.truthy())),
            ExprKind::Neg(operand) => match self.eval(operand)?.number() {
                Some(Number::Integer(number)) => {
                    number.checked_neg().map(Value::Integer).ok_or_else(|| fail(pos, "the integer leaves 64 bits"))
                }
                Some(Number::Float(number)) => Ok(Value::Float(-number)),
                None => Err(fail(pos, "unary `-` of a value that is no number")),
            },
            ExprKind::Binary { op, left, right } => {
                let left = self.eval(left)?;
                match op {
                    BinaryOp::And if !left.truthy() => Ok(left),
                    BinaryOp::Or if left.truthy() => Ok(left),
                    BinaryOp::And | BinaryOp::Or => self.eval(right),
                    BinaryOp::Add | BinaryOp::Sub | BinaryOp::Concat => {
                        let right = self.eval(right)?;
                        arithmetic(*op, &left, &right, pos)
                    }
                }
            }
            ExprKind::Compare { op, left, right } => {
                let left = self.eval(left)?;
                let right = self.eval(right)?;
                compare(*op, &left, &right, pos).map(Value::Bool)
            }
            ExprKind::Conditional { test, then, otherwise } => {
                if self.eval(test)?.truthy() {
                    self.eval(then)
                } else {
                    match otherwise {
                        Some(otherwise) => self.eval(otherwise),
                        None => Ok(Value::Undefined),
                    }
                }
            }
        }
    }

    /// A bound of a slice: absent or `none`, or an integer.
    fn slice_bound(&mut self, part: Option<&Expr>) -> Result<Option<i64>, Error> {
        let Some(part) = part else {
            return Ok(None);
        };
        match self.eval(part)? {
            Value::None => Ok(None),
            value => match value.number() {
                Some(Number::Integer(number)) => Ok(Some(number)),
                _ => Err(fail(part.pos, "slice indices must be integers or none")),
            },
        }
    }

    /// A call of a macro, a global function or a string method.
    fn call(&mut self, callee: &Callee, args: &[Expr], kwargs: &[(String, Expr)], pos: Pos) -> Result<Value, Error> {
        let args = args.iter().map(|arg| self.eval(arg)).collect::<Result<Vec<_>, _>>()?;
        let kwargs = self.eval_kwargs(kwargs)?;
        match callee {
            Callee::Name(name) => self.call_name(name, args, kwargs, pos),
            Callee::Method { object, method } => {
                let object = self.eval(object)?;
                if matches!(object, Value::Undefined) {
                    return Err(fail(pos, &format!("`{}` of an undefined value", method.name())));
                }
                builtins::method(*method, &object, args, kwargs, pos)
            }
        }
    }

    fn eval_kwargs(&mut self, kwargs: &[(String, Expr)]) -> Result<Vec<(String, Value)>, Error> {
        kwargs.iter().map(|(name, value)| Ok((name.clone(), self.eval(value)?))).collect()
    }

    /// A call by name: a macro bound under the name, or else the global
    /// function of that name. A variable that holds no macro does not
    /// shadow a global function; the parser has made sure the name is one
    /// of the two.
    fn call_name(
        &mut self,
        name: &str,
        args: Vec<Value>,
        kwargs: Vec<(String, Value)>,
        pos: Pos,
    ) -> Result<Value, Error> {
        if let Value::Macro(definition) = self.lookup(name) {
            return self.call_macro(&definition, args, kwargs, pos);
        }
        match Builtin::from_name(name) {
            Some(Builtin::RaiseException) => builtins::raise_exception(args, kwargs, pos),
            Some(Builtin::Namespace) => builtins::namespace(&args, kwargs, pos),
            Some(Builtin::StrftimeNow) => builtins::strftime_now(&self.lookup("strftime_now"), args, kwargs, pos),
            None => Err(fail(pos, &format!("`{name}` is undefined and cannot be called"))),
        }
    }

    /// A macro call, as jinja2 binds it: the arguments by position and then
    /// by keyword; a parameter that gets none takes its default, evaluated
    /// in the macro's scope at the call, or is undefined without one.
    fn call_macro(
        &mut self,
        definition: &Macro,
        args: Vec<Value>,
        kwargs: Vec<(String, Value)>,
        pos: Pos,
    ) -> Result<Value, Error> {
        let name = &definition.name;
        if args.len() > definition.params.len() {
            return Err(fail(
                pos,
                &format!(
                    "the macro `{name}` takes at most {} arguments, {} were given",
                    definition.params.len(),
                    args.len()
                ),
            ));
        }
        if self.depth >= MAX_MACRO_DEPTH {
            return Err(fail(pos, &format!("macro calls nest deeper than {MAX_MACRO_DEPTH}")));
        }
        let mut given: Vec<Option<Value>> = args.into_iter().map(Some).collect();
        given.resize(definition.params.len(), None);
        for (key, value) in kwargs {
            let Some(index) = definition.params.iter().position(|param| param.name == key) else {
                return Err(fail(pos, &format!("the macro `{name}` takes no argument `{key}`")));
            };
            if given[index].is_some() {
                return Err(fail(pos, &format!("the macro `{name}` got the argument `{key}` twice")));
            }
            given[index] = Some(value);
        }
        let caller_scopes = std::mem::replace(&mut self.locals, vec![HashMap::new()]);
        self.depth += 1;
        let result = self.macro_body(definition, given);
        self.depth -= 1;
        self.locals = caller_scopes;
        result.map(Value::string)
    }

    fn macro_body(&mut self, definition: &Macro, given: Vec<Option<Value>>) -> Result<String, Error> {
        for (param, value) in definition.params.iter().zip(given) {
            let value = match (value, &param.default) {
                (Some(value), _) => value,
                (None, Some(default)) => self.eval(default)?,
                (None, None) => Value::Undefined,
            };
            self.assign(&param.name, value);
        }
        let mut out = String::new();
        self.run(&definition.body, &mut out)?;
        Ok(out)
    }
}

/// Python's attribute names of the types the templates hold, which jinja2
/// finds before a mapping's item of the same name; the interpreter does
/// not model them as values.
fn is_python_attribute(object: &Value, name: &str) -> bool {
    const DICT: [&str; 11] =
        ["clear", "copy", "fromkeys", "get", "items", "keys", "pop", "popitem", "setdefault", "update", "values"];
    matches!(object, Value::Dict(_)) && DICT.contains(&name)
}

/// `object.name`, as jinja2's sandboxed `getattr`: the attribute, or
/// failing that the item, or undefined; an error on an undefined object.
fn attribute(object: &Value, name: &str, pos: Pos) -> Result<Value, Error> {
    if is_python_attribute(object, name) {
        return Err(Error::unsupported(format!(
            "{pos}: the attribute `{name}` of a mapping is not supported by the template interpreter"
        )));
    }
    match object {
        Value::Undefined => Err(fail(pos, &format!("the attribute `{name}` of an undefined value"))),
        Value::Dict(entries) => {
            Ok(entries.iter().find(|(key, _)| key == name).map_or(Value::Undefined, |(_, v)| v.clone()))
        }
        Value::Namespace(entries) => {
            Ok(entries.borrow().iter().find(|(key, _)| key == name).map_or(Value::Undefined, |(_, v)| v.clone()))
        }
        _ => Ok(Value::Undefined),
    }
}

/// `object[index]`, as jinja2's `getitem`: the item, or failing that the
/// attribute of a string index, or undefined; an error on an undefined
/// object.
fn item(object: &Value, index: &Value, pos: Pos) -> Result<Value, Error> {
    match (object, index) {
        (Value::Undefined, _) => Err(fail(pos, "an item of an undefined value")),
        (Value::Dict(entries), Value::String(key)) => {
            Ok(entries.iter().find(|(k, _)| **k == **key).map_or(Value::Undefined, |(_, v)| v.clone()))
        }
        (Value::List(_) | Value::String(_), _) if index.number().is_some_and(|n| matches!(n, Number::Integer(_))) => {
            let Some(Number::Integer(index)) = index.number() else { unreachable!("checked by the guard") };
            Ok(match object {
                Value::List(items) => position(items.len(), index).map_or(Value::Undefined, |at| items[at].clone()),
                Value::String(text) => {
                    let chars: Vec<char> = text.chars().collect();
                    position(chars.len(), index).map_or(Value::Undefined, |at| Value::string(chars[at].to_string()))
                }
                _ => unreachable!("matched above"),
            })
        }
        (_, Value::String(name)) => attribute(object, name, pos),
        _ => Ok(Value::Undefined),
    }
}

/// A Python index into a sequence of `len` items, negative from the end.
fn position(len: usize, index: i64) -> Option<usize> {
    let len = i64::try_from(len).ok()?;
    let at = if index < 0 { index + len } else { index };
    if (0..len).contains(&at) { usize::try_from(at).ok() } else { None }
}

/// `object[start:stop:step]` with Python's rules for the bounds.
fn slice(object: &Value, from: Option<i64>, to: Option<i64>, stride: Option<i64>, pos: Pos) -> Result<Value, Error> {
    let step = stride.unwrap_or(1);
    if step == 0 {
        return Err(fail(pos, "the slice step cannot be zero"));
    }
    let picks = |len: usize| -> Vec<usize> {
        let len = i64::try_from(len).unwrap_or(i64::MAX);
        let (lower, upper) = if step > 0 { (0, len) } else { (-1, len - 1) };
        let clamp = |bound: Option<i64>, default: i64| match bound {
            None => default,
            Some(at) if at < 0 => (at + len).max(lower),
            Some(at) => at.min(upper),
        };
        let mut at = clamp(from, if step > 0 { lower } else { upper });
        let end = clamp(to, if step > 0 { upper } else { lower });
        let mut picked = Vec::new();
        while (step > 0 && at < end) || (step < 0 && at > end) {
            // Between the clamped bounds every index lies in `0..len`.
            picked.extend(usize::try_from(at).ok());
            at += step;
        }
        picked
    };
    match object {
        Value::List(items) => Ok(Value::list(picks(items.len()).into_iter().map(|at| items[at].clone()).collect())),
        Value::String(text) => {
            let chars: Vec<char> = text.chars().collect();
            Ok(Value::string(picks(chars.len()).into_iter().map(|at| chars[at]).collect::<String>()))
        }
        other => Err(fail(pos, &format!("a value of type `{}` cannot be sliced", other.type_name()))),
    }
}

/// `+`, `-` and `~`.
fn arithmetic(op: BinaryOp, left: &Value, right: &Value, pos: Pos) -> Result<Value, Error> {
    if op == BinaryOp::Concat {
        return Ok(Value::string(text_of(left, pos)? + &text_of(right, pos)?));
    }
    let symbol = if op == BinaryOp::Add { "+" } else { "-" };
    match (left.number(), right.number()) {
        (Some(Number::Integer(a)), Some(Number::Integer(b))) => {
            let result = if op == BinaryOp::Add { a.checked_add(b) } else { a.checked_sub(b) };
            return result.map(Value::Integer).ok_or_else(|| fail(pos, "the integer leaves 64 bits"));
        }
        (Some(a), Some(b)) => {
            let (a, b) = (a.as_f64(), b.as_f64());
            return Ok(Value::Float(if op == BinaryOp::Add { a + b } else { a - b }));
        }
        _ => {}
    }
    match (op, left, right) {
        (BinaryOp::Add, Value::String(a), Value::String(b)) => Ok(Value::string(format!("{a}{b}"))),
        (BinaryOp::Add, Value::List(a), Value::List(b)) => Ok(Value::list(a.iter().chain(b.iter()).cloned().collect())),
        _ => Err(fail(pos, &format!("`{symbol}` of a `{}` and a `{}`", left.type_name(), right.type_name()))),
    }
}

/// The comparisons.
fn compare(op: CompareOp, left: &Value, right: &Value, pos: Pos) -> Result<bool, Error> {
    match op {
        CompareOp::Eq => Ok(left.equals(right)),
        CompareOp::Ne => Ok(!left.equals(right)),
        CompareOp::Gt => match (left.number(), right.number(), left, right) {
            (Some(Number::Integer(a)), Some(Number::Integer(b)), _, _) => Ok(a > b),
            (Some(a), Some(b), _, _) => Ok(a.as_f64() > b.as_f64()),
            (_, _, Value::String(a), Value::String(b)) => Ok(a > b),
            _ => Err(fail(pos, &format!("`>` between a `{}` and a `{}`", left.type_name(), right.type_name()))),
        },
        CompareOp::In => contains(right, left, pos),
        CompareOp::NotIn => contains(right, left, pos).map(|found| !found),
    }
}

/// Python's `needle in haystack`.
fn contains(haystack: &Value, needle: &Value, pos: Pos) -> Result<bool, Error> {
    match haystack {
        Value::String(text) => match needle {
            Value::String(part) => Ok(text.contains(part.as_ref())),
            other => Err(fail(pos, &format!("`in` a string needs a string, not a `{}`", other.type_name()))),
        },
        Value::List(items) => Ok(items.iter().any(|item| item.equals(needle))),
        Value::Dict(entries) => Ok(match needle {
            Value::String(key) => entries.iter().any(|(k, _)| **k == **key),
            _ => false,
        }),
        Value::Undefined => Ok(false),
        other => Err(fail(pos, &format!("`in` a value of type `{}`", other.type_name()))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Code;

    fn render(source: &str, messages: &[Message], variables: &[(&str, Value)]) -> Result<String, Error> {
        let template = Template::parse(source).unwrap_or_else(|error| panic!("{error}"));
        let variables: Vec<(String, Value)> = variables.iter().map(|(k, v)| ((*k).to_owned(), v.clone())).collect();
        template.render(messages, true, &variables)
    }

    fn ok(source: &str) -> String {
        render(source, &[Message::new("user", "hi")], &[]).unwrap_or_else(|error| panic!("{source}: {error}"))
    }

    #[test]
    fn template_render_scopes_as_jinja2() {
        // A `set` in a loop pass is gone after it; a namespace carries state out.
        assert_eq!(ok("{% set x = 1 %}{% for i in [1, 2] %}{% set x = i %}{% endfor %}{{ x }}"), "1");
        assert_eq!(
            ok("{% set ns = namespace(n=0) %}{% for i in [1, 2] %}{% set ns.n = ns.n + i %}{% endfor %}{{ ns.n }}"),
            "3"
        );
        // `if` opens no scope.
        assert_eq!(ok("{% if true %}{% set y = 'a' %}{% endif %}{{ y }}"), "a");
        // A macro sees the top level and its parameters, not its caller's loop.
        assert_eq!(
            ok(
                "{% set g = 'G' %}{% macro m(a, b='d') %}{{ g }}{{ a }}{{ b }}{{ i }}{% endmacro %}{% for i in [1] %}{{ m('x') }}|{{ m(b='y') }}{% endfor %}"
            ),
            "Gxd|Gy"
        );
    }

    #[test]
    fn template_render_loop_variables() {
        assert_eq!(
            ok(
                "{% for c in 'abc' %}{{ loop.index0 }}{{ loop.first }}{{ loop.last }}{{ loop.previtem }}{{ loop.nextitem }};{% endfor %}"
            ),
            "0TrueFalseb;1FalseFalseac;2FalseTrueb;"
        );
        assert_eq!(ok("{% for k, v in {'a': 1, 'b': 2}|items %}{{ k }}={{ v }} {% endfor %}"), "a=1 b=2 ");
        assert_eq!(ok("{% for m in messages[::-1] %}{{ m.role }}:{{ m['content'] }}{% endfor %}"), "user:hi");
    }

    #[test]
    fn template_render_expressions_as_python() {
        assert_eq!(
            ok("{{ [1, 2, 3][::-1] }}{{ 'abcd'[1:3] }}{{ [1, 2, 3][-1] }}{{ [1][5] is undefined }}"),
            "[3, 2, 1]bc3True"
        );
        assert_eq!(ok("{{ none or 'x' }}{{ 0 and 1 }}{{ 'a' ~ 1 ~ none }}{{ x if false }}"), "x0a1None");
        assert_eq!(
            ok("{{ 'b' in 'abc' }}{{ 'k' in {'k': 1} }}{{ 2 in [1, 2] }}{{ 'z' not in undefined_name }}"),
            "TrueTrueTrueTrue"
        );
        assert_eq!(ok("{{ messages|length - 1 }}{{ -(1 + 2) }}{{ 1 == 1.0 }}{{ true == 1 }}"), "0-3TrueTrue");
        assert_eq!(ok("{{ enable_thinking is defined and enable_thinking is false }}"), "False");
        assert_eq!(ok("{{ {'role': 'x'}['missing'] is undefined }}{{ none.x is undefined }}"), "TrueTrue");
    }

    #[test]
    fn template_render_errors_name_their_kind_and_place() {
        let error = render("{{ raise_exception('No messages provided.') }}", &[], &[]).unwrap_err();
        assert_eq!(error.code(), Code::Argument);
        assert_eq!(
            error.reason(),
            "the chat template refuses the conversation (line 1, column 19): No messages provided."
        );
        let error = render("\n{{ nothing.attribute }}", &[], &[]).unwrap_err();
        assert_eq!(error.code(), Code::Format);
        assert_eq!(error.reason(), "line 2, column 11: the attribute `attribute` of an undefined value");
        let error = render("{{ 'a' + none }}", &[], &[]).unwrap_err();
        assert_eq!(error.reason(), "line 1, column 8: `+` of a `string` and a `none`");
    }

    #[test]
    fn template_render_refuses_tools_as_not_in_version_1() {
        let error = render("x", &[Message::new("tool", "42")], &[]).unwrap_err();
        assert_eq!(error.code(), Code::Unsupported);
        assert!(error.reason().ends_with("not in version 1"), "{}", error.reason());
        let error = render("x", &[], &[("tools", Value::list(vec![]))]).unwrap_err();
        assert_eq!(error.code(), Code::Unsupported);
        assert!(error.reason().ends_with("not in version 1"), "{}", error.reason());
        let error = render("x", &[], &[("messages", Value::None)]).unwrap_err();
        assert_eq!(error.code(), Code::Argument);
        // Without them, the tool variables are `None`, as the reference passes them.
        assert_eq!(ok("{{ tools is defined }}{{ tools is none }}{{ documents is none }}"), "TrueTrueTrue");
    }

    #[test]
    fn template_render_takes_variables_and_reasoning() {
        let message = Message { role: "assistant".into(), content: "c".into(), reasoning_content: Some("r".into()) };
        let out = render(
            "{{ bos_token }}{% for m in messages %}{{ m.reasoning_content }}/{{ m.content }}{% endfor %}{{ add_generation_prompt }}{{ strftime_now('%d') }}",
            &[message],
            &[("bos_token", Value::from("<s>")), ("strftime_now", Value::dict(vec![("%d".into(), Value::from("22"))]))],
        );
        assert_eq!(out.unwrap(), "<s>r/cTrue22");
        // A later variable of the same name holds.
        let out = render("{{ x }}", &[], &[("x", Value::from("a")), ("x", Value::from("b"))]);
        assert_eq!(out.unwrap(), "b");
    }
}

//! The parser: tokens to the syntax tree of [`super::ast`], for the
//! constructs the published templates use and nothing else.
//!
//! The grammar and the precedence are those of `jinja2/parser.py`
//! (jinja2 3.1.6), so that an expression groups as the reference groups it:
//! from loosest to tightest, the conditional expression `a if b else c`,
//! `or`, `and`, `not`, the comparisons, `+` and `-`, `~`, the unary minus,
//! and then a primary with its attributes, subscripts and calls, followed
//! by its filters and tests (`messages|length - 1` is
//! `(messages|length) - 1`). As in the reference, the test of an `if` and
//! the iterable of a `for` take no conditional expression unless it is in
//! parentheses.
//!
//! Every construct outside the list of `super` is a load error of code
//! [`crate::error::Code::Unsupported`] that names the construct and its
//! line and column; a template that is malformed by the reference's
//! grammar is one of code [`crate::error::Code::Format`]. Refused are,
//! among others: statements other than `set`, `if`, `for` and `macro`
//! (`include`, `call`, `filter`, `with`, `break`, `generation`, ...); the
//! block form of `set` and tuple assignment; a `for` with `else`, an `if`
//! filter or `recursive`; the operators `*`, `/`, `//`, `%`, `**`, `<`,
//! `<=`, `>=` and the unary `+` (of the comparisons, only `==`, `!=`, `>`,
//! `in` and `not in` occur); chained comparisons; tuples; `*args`
//! and `**kwargs` in calls; `varargs`, `kwargs` and `caller` in a macro
//! body; filters, tests, string methods, global functions and `loop`
//! attributes outside the sets of [`super::ast`]; and a call of anything
//! but a macro of the template, a global function or a string method.

use super::ast::{
    BinaryOp, Branch, Builtin, Callee, CompareOp, Expr, ExprKind, Filter, For, If, LOOP_ATTRIBUTES, Literal, Macro,
    Method, Node, Param, Pos, Set, SetTarget, Template, Test,
};
use super::lexer::{Token, TokenKind};
use crate::error::Error;

/// The template the tokens of [`super::lexer::tokenize`] spell.
pub fn parse(tokens: Vec<Token>) -> Result<Template, Error> {
    let mut parser = Parser { tokens, at: 0, macros: Vec::new(), called: Vec::new(), macro_depth: 0 };
    let (body, end) = parser.subparse(&[])?;
    debug_assert!(end.is_none(), "no end keyword is awaited at the top level");
    for (name, pos) in &parser.called {
        if !parser.macros.contains(name) && Builtin::from_name(name).is_none() {
            return Err(unsupported(
                *pos,
                &format!("the function `{name}`, which is neither a macro of the template nor a global function"),
            ));
        }
    }
    Ok(Template { body })
}

fn syntax(pos: Pos, reason: &str) -> Error {
    Error::format(format!("{pos}: {reason}"))
}

fn unsupported(pos: Pos, what: &str) -> Error {
    Error::unsupported(format!("{pos}: {what} is not supported by the template interpreter"))
}

/// How a token reads in an error message.
fn describe(kind: &TokenKind) -> String {
    match kind {
        TokenKind::Data(_) => "text".to_owned(),
        TokenKind::VariableBegin => "`{{`".to_owned(),
        TokenKind::VariableEnd => "`}}`".to_owned(),
        TokenKind::BlockBegin => "`{%`".to_owned(),
        TokenKind::BlockEnd => "`%}`".to_owned(),
        TokenKind::Name(name) => format!("`{name}`"),
        TokenKind::String(_) => "a string".to_owned(),
        TokenKind::Integer(value) => format!("`{value}`"),
        TokenKind::Float(value) => format!("`{value}`"),
        TokenKind::Operator(op) => format!("`{op}`"),
        TokenKind::End => "the end of the template".to_owned(),
    }
}

/// The names a template cannot assign.
const CONSTANTS: [&str; 6] = ["true", "false", "none", "True", "False", "None"];

/// The names that change a macro's signature when its body reads them.
const MACRO_SPECIALS: [&str; 3] = ["varargs", "kwargs", "caller"];

/// The operators of the reference grammar this interpreter refuses.
const REFUSED_OPERATORS: [&str; 8] = ["*", "/", "//", "%", "**", "<", "<=", ">="];

/// The keyword that ended a body, and where it stands.
type EndKeyword = (String, Pos);

/// The positional and the keyword arguments of a call or filter.
type Arguments = (Vec<Expr>, Vec<(String, Expr)>);

struct Parser {
    tokens: Vec<Token>,
    at: usize,
    /// The names of the macros the template defines.
    macros: Vec<String>,
    /// Every name called as a function, with the place of the call, checked
    /// against the macros once the whole template is read.
    called: Vec<(String, Pos)>,
    /// How many macro definitions enclose the current token.
    macro_depth: usize,
}

impl Parser {
    fn peek(&self) -> &Token {
        &self.tokens[self.at.min(self.tokens.len() - 1)]
    }

    fn peek_kind(&self) -> &TokenKind {
        &self.peek().kind
    }

    fn look(&self) -> &TokenKind {
        &self.tokens[(self.at + 1).min(self.tokens.len() - 1)].kind
    }

    fn pos(&self) -> Pos {
        self.peek().pos
    }

    fn next(&mut self) -> Token {
        let token = self.peek().clone();
        if self.at < self.tokens.len() - 1 {
            self.at += 1;
        }
        token
    }

    fn is_op(&self, op: &str) -> bool {
        matches!(self.peek_kind(), TokenKind::Operator(o) if *o == op)
    }

    fn is_name(&self, name: &str) -> bool {
        matches!(self.peek_kind(), TokenKind::Name(n) if n == name)
    }

    fn skip_op(&mut self, op: &str) -> bool {
        let found = self.is_op(op);
        if found {
            self.next();
        }
        found
    }

    fn skip_name(&mut self, name: &str) -> bool {
        let found = self.is_name(name);
        if found {
            self.next();
        }
        found
    }

    fn unexpected(&self, expected: &str) -> Error {
        syntax(self.pos(), &format!("expected {expected}, found {}", describe(self.peek_kind())))
    }

    fn expect_op(&mut self, op: &str) -> Result<Pos, Error> {
        if self.is_op(op) { Ok(self.next().pos) } else { Err(self.unexpected(&format!("`{op}`"))) }
    }

    fn expect_kind(&mut self, kind: &TokenKind) -> Result<(), Error> {
        if self.peek_kind() == kind {
            self.next();
            Ok(())
        } else {
            Err(self.unexpected(&describe(kind)))
        }
    }

    fn expect_block_end(&mut self) -> Result<(), Error> {
        self.expect_kind(&TokenKind::BlockEnd)
    }

    fn expect_identifier(&mut self) -> Result<(String, Pos), Error> {
        let token = self.peek().clone();
        if let TokenKind::Name(name) = token.kind {
            self.next();
            Ok((name, token.pos))
        } else {
            Err(self.unexpected("a name"))
        }
    }

    /// A name that may be assigned or bound.
    fn expect_assignable(&mut self) -> Result<(String, Pos), Error> {
        let (name, pos) = self.expect_identifier()?;
        if CONSTANTS.contains(&name.as_str()) {
            return Err(syntax(pos, &format!("cannot assign to `{name}`")));
        }
        Ok((name, pos))
    }

    // ---- statements ----

    /// Statements up to a `{%` followed by one of the `ends` keywords,
    /// which is consumed and returned with its place, or up to the end of
    /// the template, which returns no keyword.
    fn subparse(&mut self, ends: &[&str]) -> Result<(Vec<Node>, Option<EndKeyword>), Error> {
        let mut body = Vec::new();
        loop {
            let token = self.peek().clone();
            match token.kind {
                TokenKind::End => return Ok((body, None)),
                TokenKind::Data(text) => {
                    self.next();
                    body.push(Node::Text(text));
                }
                TokenKind::VariableBegin => {
                    self.next();
                    let value = self.tuple_expression(true)?;
                    self.expect_kind(&TokenKind::VariableEnd)?;
                    body.push(Node::Output(value));
                }
                TokenKind::BlockBegin => {
                    if let TokenKind::Name(name) = self.look()
                        && ends.contains(&name.as_str())
                    {
                        let name = name.clone();
                        self.next();
                        let pos = self.next().pos;
                        return Ok((body, Some((name, pos))));
                    }
                    self.next();
                    body.push(self.statement()?);
                }
                kind => return Err(syntax(token.pos, &format!("unexpected {}", describe(&kind)))),
            }
        }
    }

    /// The body of an opened statement up to one of `ends`.
    fn body_until(&mut self, opened: &str, at: Pos, ends: &[&str]) -> Result<(Vec<Node>, String), Error> {
        let (body, end) = self.subparse(ends)?;
        match end {
            Some((name, _)) => Ok((body, name)),
            None => {
                Err(syntax(at, &format!("the `{opened}` is not closed: `{{% {} %}}` is missing", ends[ends.len() - 1])))
            }
        }
    }

    /// A statement after its `{%`.
    fn statement(&mut self) -> Result<Node, Error> {
        let (keyword, pos) = self.expect_identifier()?;
        match keyword.as_str() {
            "set" => self.set_statement(pos),
            "if" => self.if_statement(pos),
            "for" => self.for_statement(pos),
            "macro" => self.macro_statement(pos),
            "elif" | "else" | "endif" | "endfor" | "endmacro" | "endset" => {
                Err(syntax(pos, &format!("unexpected `{{% {keyword} %}}`")))
            }
            _ => Err(unsupported(pos, &format!("the statement `{{% {keyword} %}}`"))),
        }
    }

    fn set_statement(&mut self, pos: Pos) -> Result<Node, Error> {
        let (name, _) = self.expect_assignable()?;
        let target = if self.skip_op(".") {
            let (attribute, _) = self.expect_identifier()?;
            SetTarget::Attribute { namespace: name, attribute }
        } else {
            SetTarget::Name(name)
        };
        if self.is_op(",") {
            return Err(unsupported(self.pos(), "tuple assignment in `set`"));
        }
        if !self.skip_op("=") {
            if matches!(self.peek_kind(), TokenKind::BlockEnd) || self.is_op("|") {
                return Err(unsupported(pos, "the block form of `set`"));
            }
            return Err(self.unexpected("`=`"));
        }
        let value = self.tuple_expression(true)?;
        self.expect_block_end()?;
        Ok(Node::Set(Set { pos, target, value }))
    }

    fn if_statement(&mut self, pos: Pos) -> Result<Node, Error> {
        let mut branches = Vec::new();
        let mut test = self.tuple_expression(false)?;
        self.expect_block_end()?;
        loop {
            let (body, end) = self.body_until("if", pos, &["elif", "else", "endif"])?;
            branches.push(Branch { test, body });
            match end.as_str() {
                "elif" => {
                    test = self.tuple_expression(false)?;
                    self.expect_block_end()?;
                }
                "else" => {
                    self.expect_block_end()?;
                    let (otherwise, _) = self.body_until("if", pos, &["endif"])?;
                    self.expect_block_end()?;
                    return Ok(Node::If(If { pos, branches, otherwise }));
                }
                _ => {
                    self.expect_block_end()?;
                    return Ok(Node::If(If { pos, branches, otherwise: Vec::new() }));
                }
            }
        }
    }

    fn for_statement(&mut self, pos: Pos) -> Result<Node, Error> {
        let mut targets = vec![self.expect_assignable()?.0];
        while self.skip_op(",") {
            targets.push(self.expect_assignable()?.0);
        }
        if !self.skip_name("in") {
            return Err(self.unexpected("`in`"));
        }
        let iter = self.tuple_expression(false)?;
        if self.is_name("if") {
            return Err(unsupported(self.pos(), "the `if` filter of `for`"));
        }
        if self.is_name("recursive") {
            return Err(unsupported(self.pos(), "the recursive `for`"));
        }
        self.expect_block_end()?;
        let (body, end) = self.body_until("for", pos, &["else", "endfor"])?;
        if end == "else" {
            return Err(unsupported(self.tokens[self.at - 1].pos, "the `else` branch of `for`"));
        }
        self.expect_block_end()?;
        Ok(Node::For(For { pos, targets, iter, body }))
    }

    fn macro_statement(&mut self, pos: Pos) -> Result<Node, Error> {
        let (name, _) = self.expect_assignable()?;
        self.expect_op("(")?;
        let mut params: Vec<Param> = Vec::new();
        while !self.is_op(")") {
            if !params.is_empty() {
                self.expect_op(",")?;
                if self.is_op(")") {
                    break;
                }
            }
            let (param, param_pos) = self.expect_assignable()?;
            if params.iter().any(|p| p.name == param) {
                return Err(syntax(param_pos, &format!("the parameter `{param}` is declared twice")));
            }
            let default = if self.skip_op("=") {
                Some(self.expression()?)
            } else if params.last().is_some_and(|p| p.default.is_some()) {
                return Err(syntax(param_pos, "a parameter without default follows one with a default"));
            } else {
                None
            };
            params.push(Param { name: param, default });
        }
        self.next();
        self.expect_block_end()?;
        self.macro_depth += 1;
        let body = self.body_until("macro", pos, &["endmacro"]);
        self.macro_depth -= 1;
        let (body, _) = body?;
        self.expect_block_end()?;
        self.macros.push(name.clone());
        Ok(Node::Macro(Macro { pos, name, params, body }))
    }

    // ---- expressions ----

    /// An expression where the reference reads a tuple: a comma after it
    /// is a tuple, which is refused.
    fn tuple_expression(&mut self, with_conditional: bool) -> Result<Expr, Error> {
        let expr = if with_conditional { self.expression()? } else { self.or()? };
        if self.is_op(",") {
            return Err(unsupported(self.pos(), "a tuple"));
        }
        Ok(expr)
    }

    /// A full expression, the conditional expression included.
    fn expression(&mut self) -> Result<Expr, Error> {
        let mut expr = self.or()?;
        while self.is_name("if") {
            let pos = self.next().pos;
            let test = self.or()?;
            let otherwise = if self.skip_name("else") { Some(Box::new(self.expression()?)) } else { None };
            expr = Expr { pos, kind: ExprKind::Conditional { test: Box::new(test), then: Box::new(expr), otherwise } };
        }
        Ok(expr)
    }

    fn binary(pos: Pos, op: BinaryOp, left: Expr, right: Expr) -> Expr {
        Expr { pos, kind: ExprKind::Binary { op, left: Box::new(left), right: Box::new(right) } }
    }

    fn or(&mut self) -> Result<Expr, Error> {
        let mut left = self.and()?;
        while self.is_name("or") {
            let pos = self.next().pos;
            let right = self.and()?;
            left = Self::binary(pos, BinaryOp::Or, left, right);
        }
        Ok(left)
    }

    fn and(&mut self) -> Result<Expr, Error> {
        let mut left = self.not()?;
        while self.is_name("and") {
            let pos = self.next().pos;
            let right = self.not()?;
            left = Self::binary(pos, BinaryOp::And, left, right);
        }
        Ok(left)
    }

    fn not(&mut self) -> Result<Expr, Error> {
        if self.is_name("not") {
            let pos = self.next().pos;
            let operand = self.not()?;
            return Ok(Expr { pos, kind: ExprKind::Not(Box::new(operand)) });
        }
        self.compare()
    }

    /// The comparison operator at the current token, consumed, if any.
    fn compare_op(&mut self) -> Result<Option<(CompareOp, Pos)>, Error> {
        let pos = self.pos();
        let op = match self.peek_kind() {
            TokenKind::Operator("==") => CompareOp::Eq,
            TokenKind::Operator("!=") => CompareOp::Ne,
            TokenKind::Operator(">") => CompareOp::Gt,
            TokenKind::Operator(op) if REFUSED_OPERATORS.contains(op) => {
                return Err(unsupported(pos, &format!("the operator `{op}`")));
            }
            TokenKind::Name(name) if name == "in" => CompareOp::In,
            TokenKind::Name(name) if name == "not" && matches!(self.look(), TokenKind::Name(n) if n == "in") => {
                self.next();
                CompareOp::NotIn
            }
            _ => return Ok(None),
        };
        self.next();
        Ok(Some((op, pos)))
    }

    fn compare(&mut self) -> Result<Expr, Error> {
        let left = self.additive()?;
        let Some((op, pos)) = self.compare_op()? else {
            return Ok(left);
        };
        let right = self.additive()?;
        let chained_at = self.pos();
        if self.compare_op()?.is_some() {
            return Err(unsupported(chained_at, "a chained comparison"));
        }
        Ok(Expr { pos, kind: ExprKind::Compare { op, left: Box::new(left), right: Box::new(right) } })
    }

    fn additive(&mut self) -> Result<Expr, Error> {
        let mut left = self.concat()?;
        loop {
            let op = if self.is_op("+") {
                BinaryOp::Add
            } else if self.is_op("-") {
                BinaryOp::Sub
            } else {
                return Ok(left);
            };
            let pos = self.next().pos;
            let right = self.concat()?;
            left = Self::binary(pos, op, left, right);
        }
    }

    fn concat(&mut self) -> Result<Expr, Error> {
        let mut left = self.multiplicative()?;
        while self.is_op("~") {
            let pos = self.next().pos;
            let right = self.multiplicative()?;
            left = Self::binary(pos, BinaryOp::Concat, left, right);
        }
        Ok(left)
    }

    /// Where the reference reads `*`, `/`, `//`, `%` and `**`: none is
    /// used, so the operand stands alone and the operator is refused.
    fn multiplicative(&mut self) -> Result<Expr, Error> {
        let operand = self.unary(true)?;
        if let TokenKind::Operator(op) = self.peek_kind()
            && REFUSED_OPERATORS[..5].contains(op)
        {
            return Err(unsupported(self.pos(), &format!("the operator `{op}`")));
        }
        Ok(operand)
    }

    fn unary(&mut self, with_filter: bool) -> Result<Expr, Error> {
        let mut expr = if self.is_op("-") {
            let pos = self.next().pos;
            let operand = self.unary(false)?;
            Expr { pos, kind: ExprKind::Neg(Box::new(operand)) }
        } else if self.is_op("+") {
            return Err(unsupported(self.pos(), "the unary `+`"));
        } else {
            self.primary()?
        };
        expr = self.postfix(expr)?;
        if with_filter {
            expr = self.filters_and_tests(expr)?;
        }
        Ok(expr)
    }

    fn primary(&mut self) -> Result<Expr, Error> {
        let token = self.next();
        let pos = token.pos;
        let kind = match token.kind {
            TokenKind::Name(name) => match name.as_str() {
                "true" | "True" => ExprKind::Literal(Literal::Bool(true)),
                "false" | "False" => ExprKind::Literal(Literal::Bool(false)),
                "none" | "None" => ExprKind::Literal(Literal::None),
                special if self.macro_depth > 0 && MACRO_SPECIALS.contains(&special) => {
                    return Err(unsupported(pos, &format!("`{special}` in a macro body")));
                }
                _ => ExprKind::Name(name),
            },
            TokenKind::String(mut text) => {
                while let TokenKind::String(more) = self.peek_kind() {
                    text.push_str(more);
                    self.next();
                }
                ExprKind::Literal(Literal::String(text))
            }
            TokenKind::Integer(value) => ExprKind::Literal(Literal::Integer(value)),
            TokenKind::Float(value) => ExprKind::Literal(Literal::Float(value)),
            TokenKind::Operator("(") => {
                if self.is_op(")") {
                    return Err(unsupported(pos, "the empty tuple"));
                }
                let inner = self.expression()?;
                if self.is_op(",") {
                    return Err(unsupported(self.pos(), "a tuple"));
                }
                self.expect_op(")")?;
                return Ok(inner);
            }
            TokenKind::Operator("[") => ExprKind::List(self.list()?),
            TokenKind::Operator("{") => ExprKind::Dict(self.dict()?),
            kind => return Err(syntax(pos, &format!("expected an expression, found {}", describe(&kind)))),
        };
        Ok(Expr { pos, kind })
    }

    /// The items of a list literal after its `[`, a trailing comma allowed.
    fn list(&mut self) -> Result<Vec<Expr>, Error> {
        let mut items = Vec::new();
        while !self.is_op("]") {
            if !items.is_empty() {
                self.expect_op(",")?;
                if self.is_op("]") {
                    break;
                }
            }
            items.push(self.expression()?);
        }
        self.next();
        Ok(items)
    }

    /// The pairs of a dict literal after its `{`, a trailing comma allowed.
    fn dict(&mut self) -> Result<Vec<(Expr, Expr)>, Error> {
        let mut pairs = Vec::new();
        while !self.is_op("}") {
            if !pairs.is_empty() {
                self.expect_op(",")?;
                if self.is_op("}") {
                    break;
                }
            }
            let key = self.expression()?;
            self.expect_op(":")?;
            pairs.push((key, self.expression()?));
        }
        self.next();
        Ok(pairs)
    }

    /// Attributes, subscripts and calls after a primary.
    fn postfix(&mut self, mut expr: Expr) -> Result<Expr, Error> {
        loop {
            if self.is_op(".") {
                expr = self.attribute(expr)?;
            } else if self.is_op("[") {
                expr = self.subscript(expr)?;
            } else if self.is_op("(") {
                expr = self.call(expr)?;
            } else {
                return Ok(expr);
            }
        }
    }

    fn attribute(&mut self, object: Expr) -> Result<Expr, Error> {
        let pos = self.next().pos;
        let token = self.next();
        let kind = match token.kind {
            TokenKind::Name(name) => {
                if matches!(&object.kind, ExprKind::Name(n) if n == "loop") && !LOOP_ATTRIBUTES.contains(&name.as_str())
                {
                    return Err(unsupported(token.pos, &format!("the loop attribute `loop.{name}`")));
                }
                ExprKind::Attribute { object: Box::new(object), name }
            }
            TokenKind::Integer(index) => ExprKind::Item {
                object: Box::new(object),
                index: Box::new(Expr { pos: token.pos, kind: ExprKind::Literal(Literal::Integer(index)) }),
            },
            kind => return Err(syntax(token.pos, &format!("expected an attribute name, found {}", describe(&kind)))),
        };
        Ok(Expr { pos, kind })
    }

    /// `[index]` or `[start:stop:step]`.
    fn subscript(&mut self, object: Expr) -> Result<Expr, Error> {
        let pos = self.next().pos;
        let object = Box::new(object);
        let start = if self.is_op(":") { None } else { Some(Box::new(self.expression()?)) };
        let kind = if self.skip_op(":") {
            let end = if self.is_op(":") || self.is_op("]") || self.is_op(",") {
                None
            } else {
                Some(Box::new(self.expression()?))
            };
            let stride = if self.skip_op(":") && !(self.is_op("]") || self.is_op(",")) {
                Some(Box::new(self.expression()?))
            } else {
                None
            };
            ExprKind::Slice { object, start, stop: end, step: stride }
        } else {
            let index = start.ok_or_else(|| self.unexpected("an index"))?;
            ExprKind::Item { object, index }
        };
        if self.is_op(",") {
            return Err(unsupported(self.pos(), "a tuple subscript"));
        }
        self.expect_op("]")?;
        Ok(Expr { pos, kind })
    }

    /// A call: of a name, which must turn out to be a macro or a global
    /// function, or of a string method.
    fn call(&mut self, function: Expr) -> Result<Expr, Error> {
        let pos = self.pos();
        let callee = match function.kind {
            ExprKind::Name(name) => {
                self.called.push((name.clone(), function.pos));
                Callee::Name(name)
            }
            ExprKind::Attribute { object, name } => match Method::from_name(&name) {
                Some(method) => Callee::Method { object, method },
                None => return Err(unsupported(function.pos, &format!("the method `{name}`"))),
            },
            _ => return Err(unsupported(pos, "a call of anything but a name or a string method")),
        };
        self.next();
        let (args, kwargs) = self.arguments()?;
        Ok(Expr { pos, kind: ExprKind::Call { callee, args, kwargs } })
    }

    /// The arguments of a call or filter after its `(`, through its `)`.
    fn arguments(&mut self) -> Result<Arguments, Error> {
        let mut args = Vec::new();
        let mut kwargs: Vec<(String, Expr)> = Vec::new();
        let mut first = true;
        while !self.is_op(")") {
            if !first {
                self.expect_op(",")?;
                if self.is_op(")") {
                    break;
                }
            }
            first = false;
            if self.is_op("*") || self.is_op("**") {
                return Err(unsupported(self.pos(), "`*` and `**` arguments"));
            }
            if let TokenKind::Name(name) = self.peek_kind()
                && matches!(self.look(), TokenKind::Operator("="))
            {
                let name = name.clone();
                let pos = self.next().pos;
                self.next();
                if kwargs.iter().any(|(k, _)| *k == name) {
                    return Err(syntax(pos, &format!("the keyword argument `{name}` is given twice")));
                }
                kwargs.push((name, self.expression()?));
            } else {
                if !kwargs.is_empty() {
                    return Err(syntax(self.pos(), "a positional argument follows a keyword argument"));
                }
                args.push(self.expression()?);
            }
        }
        self.next();
        Ok((args, kwargs))
    }

    /// The filters and tests after an operand, in the order written.
    fn filters_and_tests(&mut self, mut expr: Expr) -> Result<Expr, Error> {
        loop {
            if self.is_op("|") {
                expr = self.filter(expr)?;
            } else if self.is_name("is") {
                expr = self.test(expr)?;
            } else if self.is_op("(") {
                return Err(unsupported(self.pos(), "a call of a filter's or test's result"));
            } else {
                return Ok(expr);
            }
        }
    }

    /// A name, possibly dotted, as filters and tests are named.
    fn dotted_name(&mut self) -> Result<(String, Pos), Error> {
        let (mut name, pos) = self.expect_identifier()?;
        while self.skip_op(".") {
            name.push('.');
            name.push_str(&self.expect_identifier()?.0);
        }
        Ok((name, pos))
    }

    fn filter(&mut self, value: Expr) -> Result<Expr, Error> {
        let pos = self.next().pos;
        let (name, name_pos) = self.dotted_name()?;
        let filter = Filter::from_name(&name).ok_or_else(|| unsupported(name_pos, &format!("the filter `{name}`")))?;
        let (args, kwargs) = if self.skip_op("(") { self.arguments()? } else { (Vec::new(), Vec::new()) };
        Ok(Expr { pos, kind: ExprKind::Filter { value: Box::new(value), filter, args, kwargs } })
    }

    fn test(&mut self, value: Expr) -> Result<Expr, Error> {
        let pos = self.next().pos;
        let negated = self.skip_name("not");
        let (name, name_pos) = self.dotted_name()?;
        let test = Test::from_name(&name).ok_or_else(|| unsupported(name_pos, &format!("the test `{name}`")))?;
        // The reference reads `(` or one bare operand after a test name as
        // the test's argument; none of the tests takes one.
        let takes_operand = match self.peek_kind() {
            TokenKind::Name(next) => !matches!(next.as_str(), "else" | "or" | "and"),
            TokenKind::String(_) | TokenKind::Integer(_) | TokenKind::Float(_) => true,
            TokenKind::Operator(op) => matches!(*op, "(" | "[" | "{"),
            _ => false,
        };
        if takes_operand {
            if self.is_name("is") {
                return Err(syntax(self.pos(), "tests cannot be chained with `is`"));
            }
            return Err(unsupported(self.pos(), &format!("an argument to the test `{name}`")));
        }
        Ok(Expr { pos, kind: ExprKind::Test { value: Box::new(value), test, negated } })
    }
}

#[cfg(test)]
mod tests {
    use super::super::lexer::tokenize;
    use super::*;
    use crate::error::Code;

    fn parse_source(source: &str) -> Result<Template, Error> {
        parse(tokenize(source)?)
    }

    fn expr(source: &str) -> Expr {
        let template = parse_source(&format!("{{{{ {source} }}}}")).unwrap_or_else(|error| panic!("{error}"));
        match template.body.into_iter().next() {
            Some(Node::Output(expr)) => expr,
            other => panic!("not one output: {other:?}"),
        }
    }

    /// A compact rendering of an expression's grouping, for the tests.
    fn shape(expr: &Expr) -> String {
        match &expr.kind {
            ExprKind::Literal(Literal::String(text)) => format!("{text:?}"),
            ExprKind::Literal(Literal::Integer(value)) => value.to_string(),
            ExprKind::Literal(literal) => format!("{literal:?}"),
            ExprKind::Name(name) => name.clone(),
            ExprKind::List(items) => format!("[{}]", items.iter().map(shape).collect::<Vec<_>>().join(", ")),
            ExprKind::Dict(pairs) => {
                format!(
                    "{{{}}}",
                    pairs.iter().map(|(k, v)| format!("{}: {}", shape(k), shape(v))).collect::<Vec<_>>().join(", ")
                )
            }
            ExprKind::Attribute { object, name } => format!("{}.{name}", shape(object)),
            ExprKind::Item { object, index } => format!("{}[{}]", shape(object), shape(index)),
            ExprKind::Slice { object, start, stop, step } => {
                let part = |p: &Option<Box<Expr>>| p.as_deref().map(shape).unwrap_or_default();
                format!("{}[{}:{}:{}]", shape(object), part(start), part(stop), part(step))
            }
            ExprKind::Call { callee, args, kwargs } => {
                let mut parts: Vec<String> = args.iter().map(shape).collect();
                parts.extend(kwargs.iter().map(|(k, v)| format!("{k}={}", shape(v))));
                match callee {
                    Callee::Name(name) => format!("{name}({})", parts.join(", ")),
                    Callee::Method { object, method } => {
                        format!("{}.{}({})", shape(object), method.name(), parts.join(", "))
                    }
                }
            }
            ExprKind::Filter { value, filter, args, .. } => {
                format!(
                    "({} | {}({}))",
                    shape(value),
                    filter.name(),
                    args.iter().map(shape).collect::<Vec<_>>().join(", ")
                )
            }
            ExprKind::Test { value, test, negated } => {
                format!("({} is {}{})", shape(value), if *negated { "not " } else { "" }, test.name())
            }
            ExprKind::Not(operand) => format!("(not {})", shape(operand)),
            ExprKind::Neg(operand) => format!("(-{})", shape(operand)),
            ExprKind::Binary { op, left, right } => format!("({} {op:?} {})", shape(left), shape(right)),
            ExprKind::Compare { op, left, right } => format!("({} {op:?} {})", shape(left), shape(right)),
            ExprKind::Conditional { test, then, otherwise } => format!(
                "({} if {} else {})",
                shape(then),
                shape(test),
                otherwise.as_deref().map_or_else(|| "undefined".to_owned(), shape)
            ),
        }
    }

    #[test]
    fn template_parser_groups_as_the_reference() {
        assert_eq!(shape(&expr("messages|length - 1")), "((messages | length()) Sub 1)");
        assert_eq!(shape(&expr("a + b|list")), "(a Add (b | list()))");
        assert_eq!(shape(&expr("t|length > 0 and x")), "(((t | length()) Gt 0) And x)");
        assert_eq!(shape(&expr("'P ' ~ n ~ ': '")), "((\"P \" Concat n) Concat \": \")");
        assert_eq!(shape(&expr("not a and b or c")), "(((not a) And b) Or c)");
        assert_eq!(shape(&expr("x['t'] not in ['a', 'b']")), "(x[\"t\"] NotIn [\"a\", \"b\"])");
        assert_eq!(shape(&expr("-1")), "(-1)");
        assert_eq!(shape(&expr("m[::-1]")), "m[::(-1)]");
        assert_eq!(shape(&expr("m[1:]")), "m[1::]");
        assert_eq!(shape(&expr("a.0")), "a[0]");
        assert_eq!(
            shape(&expr("v | tojson | safe if v is mapping or (v is sequence and v is not string) else v | string")),
            "(((v | tojson()) | safe()) if ((v is mapping) Or ((v is sequence) And (v is not string))) else (v | string()))"
        );
        assert_eq!(
            shape(&expr("c.split('</think>')[0].rstrip('\\n').split('<think>')[-1]")),
            "c.split(\"</think>\")[0].rstrip(\"\\n\").split(\"<think>\")[(-1)]"
        );
        assert_eq!(shape(&expr("namespace(a=[], b=none)")), "namespace(a=[], b=None)");
        assert_eq!(shape(&expr("ns.parts | join('\\n\\n')")), "(ns.parts | join(\"\\n\\n\"))");
        assert_eq!(shape(&expr("{'role': 'x'}")), "{\"role\": \"x\"}");
        assert_eq!(shape(&expr("'a' 'b'")), "\"ab\"");
        assert_eq!(shape(&expr("not(a.startswith('<') and b)")), "(not (a.startswith(\"<\") And b))");
    }

    #[test]
    fn template_parser_reads_the_statements() {
        let source = "{%- macro m(c, flag=false) -%}{{ c }}{%- endmacro -%}\
                      {% set ns = namespace(v=0) %}{% set ns.v = 1 %}\
                      {% for k, v in d|items %}{% if loop.first %}A{% elif v %}B{% else %}C{% endif %}{% endfor %}\
                      {{ m('x', flag=true) }}";
        let template = parse_source(source).unwrap_or_else(|error| panic!("{error}"));
        let [Node::Macro(m), Node::Set(s1), Node::Set(s2), Node::For(f), Node::Output(call)] = template.body.as_slice()
        else {
            panic!("unexpected shape: {:?}", template.body);
        };
        assert_eq!(m.name, "m");
        assert_eq!(m.params.len(), 2);
        assert!(m.params[0].default.is_none() && m.params[1].default.is_some());
        assert_eq!(s1.target, SetTarget::Name("ns".into()));
        assert_eq!(s2.target, SetTarget::Attribute { namespace: "ns".into(), attribute: "v".into() });
        assert_eq!(f.targets, vec!["k".to_owned(), "v".to_owned()]);
        let [Node::If(branches)] = f.body.as_slice() else { panic!("{:?}", f.body) };
        assert_eq!(branches.branches.len(), 2);
        assert_eq!(branches.otherwise, vec![Node::Text("C".into())]);
        assert_eq!(shape(call), "m(\"x\", flag=Bool(true))");
        assert_eq!(f.pos, Pos { line: 1, column: 104 });
    }

    fn refusal(source: &str) -> Error {
        match parse_source(source) {
            Ok(template) => panic!("{source:?} parsed: {template:?}"),
            Err(error) => error,
        }
    }

    #[test]
    fn template_parser_refuses_what_is_not_listed_naming_it_and_its_place() {
        let cases = [
            ("{% include 'x' %}", "line 1, column 4: the statement `{% include %}`"),
            ("{% for x in y %}{% break %}{% endfor %}", "line 1, column 20: the statement `{% break %}`"),
            ("{% set x %}a{% endset %}", "line 1, column 4: the block form of `set`"),
            ("{% set a, b = c %}", "line 1, column 9: tuple assignment"),
            ("{% for x in y if x %}{% endfor %}", "line 1, column 15: the `if` filter of `for`"),
            ("{% for x in y %}a{% else %}b{% endfor %}", "line 1, column 21: the `else` branch of `for`"),
            ("{{ a * b }}", "line 1, column 6: the operator `*`"),
            ("{{ a < b }}", "line 1, column 6: the operator `<`"),
            ("{{ a == b == c }}", "line 1, column 11: a chained comparison"),
            ("{{ x|upper }}", "line 1, column 6: the filter `upper`"),
            ("{{ x is divisibleby(3) }}", "line 1, column 9: the test `divisibleby`"),
            ("{{ x is none(3) }}", "line 1, column 13: an argument to the test `none`"),
            ("{{ x.upper() }}", "line 1, column 5: the method `upper`"),
            ("{{ loop.cycle }}", "line 1, column 9: the loop attribute `loop.cycle`"),
            ("{{ (a, b) }}", "line 1, column 6: a tuple"),
            ("{{ a, b }}", "line 1, column 5: a tuple"),
            ("{{ f(*a) }}", "line 1, column 6: `*` and `**` arguments"),
            ("{{ undefined_function() }}", "line 1, column 4: the function `undefined_function`"),
            ("{% macro m() %}{{ varargs }}{% endmacro %}", "line 1, column 19: `varargs` in a macro body"),
            ("{{ +a }}", "line 1, column 4: the unary `+`"),
        ];
        for (source, expected) in cases {
            let error = refusal(source);
            assert_eq!(error.code(), Code::Unsupported, "{source}: {error}");
            assert!(error.reason().starts_with(expected), "{source}: {}", error.reason());
            assert!(error.reason().ends_with("is not supported by the template interpreter"), "{}", error.reason());
        }
    }

    #[test]
    fn template_parser_reports_malformed_templates_as_format_errors() {
        let cases = [
            ("{% if a %}x", "line 1, column 4: the `if` is not closed: `{% endif %}` is missing"),
            ("{% endif %}", "line 1, column 4: unexpected `{% endif %}`"),
            ("{{ a + }}", "line 1, column 8: expected an expression, found `}}`"),
            ("{% set true = 1 %}", "line 1, column 8: cannot assign to `true`"),
            ("{{ f(a=1, b) }}", "line 1, column 11: a positional argument follows a keyword argument"),
            ("{% macro m(a=1, b) %}{% endmacro %}", "line 1, column 17: a parameter without default"),
            ("{{ x is none is none }}", "line 1, column 14: tests cannot be chained"),
        ];
        for (source, expected) in cases {
            let error = refusal(source);
            assert_eq!(error.code(), Code::Format, "{source}: {error}");
            assert!(error.reason().starts_with(expected), "{source}: {}", error.reason());
        }
    }

    #[test]
    fn template_parser_accepts_a_macro_called_before_its_definition_in_source_order() {
        // The check runs over the whole template, as macros are values the
        // renderer binds when it reaches the definition.
        assert!(parse_source("{% if false %}{{ m() }}{% endif %}{% macro m() %}{% endmacro %}").is_ok());
        assert!(parse_source("{{ raise_exception('x') }}").is_ok());
    }
}

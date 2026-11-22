//! The syntax tree of a chat template, as [`super::parser`] builds it and the
//! renderer of plan step 48 walks it.
//!
//! The tree holds only the constructs the two published templates use
//! (`super` names them); anything else was refused while parsing, so a
//! renderer matches every enum here exhaustively and meets no construct it
//! has to refuse again. Every statement and expression carries the
//! [`Pos`] of the token that introduces it, so an error found while
//! rendering names its place in the template file as a parse error does.
//!
//! The names a template may call as filters, tests, string methods and
//! global functions are the enums [`Filter`], [`Test`], [`Method`] and
//! [`Builtin`]. Their `from_name` is the one list of what the parser
//! accepts, and the renderer implements each variant.

/// A place in the template source: the line and the column, both counted
/// from 1, the column in characters. Lines are counted after the line
/// breaks `\r\n` and `\r` became `\n`, as the reference lexer counts them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pos {
    /// The line, from 1.
    pub line: u32,
    /// The column in characters, from 1.
    pub column: u32,
}

impl std::fmt::Display for Pos {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "line {}, column {}", self.line, self.column)
    }
}

/// A parsed template: the statements of its top level, in source order.
#[derive(Debug, Clone, PartialEq)]
pub struct Template {
    /// The top-level statements.
    pub body: Vec<Node>,
}

/// One statement of a template body.
#[derive(Debug, Clone, PartialEq)]
pub enum Node {
    /// Literal text, whitespace control already applied: emitted as it is.
    Text(String),
    /// `{{ expression }}`: the value, converted to text, is emitted.
    Output(Expr),
    /// `{% if %}` with its `elif` branches and the optional `else`.
    If(If),
    /// `{% for %}` over one iterable, with the `loop` variable in its body.
    For(For),
    /// `{% set name = value %}` or `{% set namespace.attribute = value %}`.
    Set(Set),
    /// `{% macro name(parameters) %}`: defines a macro when reached.
    Macro(Macro),
}

/// An `if` statement: the branches in order, the first whose test is true
/// runs, and `otherwise` when none is.
#[derive(Debug, Clone, PartialEq)]
pub struct If {
    /// Where the `if` keyword stands.
    pub pos: Pos,
    /// The `if` branch followed by each `elif` branch.
    pub branches: Vec<Branch>,
    /// The body of the `else` branch, empty without one.
    pub otherwise: Vec<Node>,
}

/// One branch of an [`If`]: a test and the body it guards.
#[derive(Debug, Clone, PartialEq)]
pub struct Branch {
    /// The test.
    pub test: Expr,
    /// The statements that run when the test is true.
    pub body: Vec<Node>,
}

/// A `for` statement. With one target each item is bound to it; with
/// several each item is unpacked into them, as `for key, value in
/// mapping|items` does. The body sees the `loop` variable, whose attributes
/// are [`LOOP_ATTRIBUTES`].
#[derive(Debug, Clone, PartialEq)]
pub struct For {
    /// Where the `for` keyword stands.
    pub pos: Pos,
    /// The names each item is bound to, one or more.
    pub targets: Vec<String>,
    /// The iterable.
    pub iter: Expr,
    /// The statements run once per item.
    pub body: Vec<Node>,
}

/// A `set` statement with an expression on the right.
#[derive(Debug, Clone, PartialEq)]
pub struct Set {
    /// Where the `set` keyword stands.
    pub pos: Pos,
    /// What is assigned.
    pub target: SetTarget,
    /// The value.
    pub value: Expr,
}

/// The left side of a [`Set`].
#[derive(Debug, Clone, PartialEq)]
pub enum SetTarget {
    /// A variable of the current scope.
    Name(String),
    /// An attribute of a namespace object, `ns.attribute`: the one
    /// assignment that reaches out of a loop body.
    Attribute {
        /// The variable that holds the namespace.
        namespace: String,
        /// The attribute assigned.
        attribute: String,
    },
}

/// A macro definition. The body never names `varargs`, `kwargs` or
/// `caller` (the parser refuses them), so a call binds exactly the declared
/// parameters, by position or by keyword, and the defaults fill the rest.
#[derive(Debug, Clone, PartialEq)]
pub struct Macro {
    /// Where the `macro` keyword stands.
    pub pos: Pos,
    /// The macro's name, the variable the definition binds.
    pub name: String,
    /// The parameters in order; once one has a default, every later one has.
    pub params: Vec<Param>,
    /// The statements whose output is the macro's return value.
    pub body: Vec<Node>,
}

/// A macro parameter.
#[derive(Debug, Clone, PartialEq)]
pub struct Param {
    /// The name.
    pub name: String,
    /// The default, evaluated at the call when the caller passes none.
    pub default: Option<Expr>,
}

/// An expression and where it stands.
///
/// For an operator, a filter, a test, an attribute, a subscript or a call
/// the position is that of its operator token (`+`, `|`, `is`, `.`, `[`,
/// `(`); for every other expression it is that of its first token.
#[derive(Debug, Clone, PartialEq)]
pub struct Expr {
    /// Where the expression stands.
    pub pos: Pos,
    /// What it is.
    pub kind: ExprKind,
}

/// The kinds of [`Expr`].
#[derive(Debug, Clone, PartialEq)]
pub enum ExprKind {
    /// A constant.
    Literal(Literal),
    /// A variable.
    Name(String),
    /// `[a, b]`.
    List(Vec<Expr>),
    /// `{key: value}`, the pairs in source order.
    Dict(Vec<(Expr, Expr)>),
    /// `object.name`: an attribute, or failing that the item of that name.
    Attribute {
        /// The object.
        object: Box<Expr>,
        /// The attribute's name.
        name: String,
    },
    /// `object[index]`, and `object.0` for an integer after the dot.
    Item {
        /// The object.
        object: Box<Expr>,
        /// The index or key.
        index: Box<Expr>,
    },
    /// `object[start:stop:step]`, each part optional.
    Slice {
        /// The sequence.
        object: Box<Expr>,
        /// The first index.
        start: Option<Box<Expr>>,
        /// The index after the last.
        stop: Option<Box<Expr>>,
        /// The stride.
        step: Option<Box<Expr>>,
    },
    /// A call of a macro, a global function or a string method.
    Call {
        /// What is called.
        callee: Callee,
        /// The positional arguments.
        args: Vec<Expr>,
        /// The keyword arguments in source order, each name once.
        kwargs: Vec<(String, Expr)>,
    },
    /// `value | filter(args)`.
    Filter {
        /// The filtered value.
        value: Box<Expr>,
        /// The filter.
        filter: Filter,
        /// The positional arguments after the value.
        args: Vec<Expr>,
        /// The keyword arguments, each name once.
        kwargs: Vec<(String, Expr)>,
    },
    /// `value is test` or `value is not test`.
    Test {
        /// The tested value.
        value: Box<Expr>,
        /// The test.
        test: Test,
        /// True for `is not`.
        negated: bool,
    },
    /// `not operand`.
    Not(Box<Expr>),
    /// `-operand`.
    Neg(Box<Expr>),
    /// A binary operator other than a comparison.
    Binary {
        /// The operator.
        op: BinaryOp,
        /// The left operand.
        left: Box<Expr>,
        /// The right operand.
        right: Box<Expr>,
    },
    /// A comparison; chains such as `a == b == c` are refused.
    Compare {
        /// The operator.
        op: CompareOp,
        /// The left operand.
        left: Box<Expr>,
        /// The right operand.
        right: Box<Expr>,
    },
    /// `then if test else otherwise`; without `else` the value is
    /// undefined when the test is false.
    Conditional {
        /// The test.
        test: Box<Expr>,
        /// The value when the test is true.
        then: Box<Expr>,
        /// The value when it is false.
        otherwise: Option<Box<Expr>>,
    },
}

/// A constant of the template source.
#[derive(Debug, Clone, PartialEq)]
pub enum Literal {
    /// `none` or `None`.
    None,
    /// `true`, `false`, `True` or `False`.
    Bool(bool),
    /// A decimal integer.
    Integer(i64),
    /// A decimal number with a fraction or an exponent.
    Float(f64),
    /// A string, escapes decoded; adjacent string literals are one.
    String(String),
}

/// The binary operators other than comparisons.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    /// `+`: numbers add, strings and lists concatenate.
    Add,
    /// `-`.
    Sub,
    /// `~`: both operands as text, joined.
    Concat,
    /// `and`, short-circuiting, the value of the operand that decided.
    And,
    /// `or`, short-circuiting, the value of the operand that decided.
    Or,
}

/// The comparison operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareOp {
    /// `==`.
    Eq,
    /// `!=`.
    Ne,
    /// `>`, between numbers.
    Gt,
    /// `in`: membership in a string, list or mapping.
    In,
    /// `not in`.
    NotIn,
}

/// What a [`ExprKind::Call`] calls.
#[derive(Debug, Clone, PartialEq)]
pub enum Callee {
    /// A name: a macro the template defines or, when it defines none of
    /// that name, one of the [`Builtin`] functions. The parser has checked
    /// that it is one of the two.
    Name(String),
    /// A string method called on a value.
    Method {
        /// The string the method is called on.
        object: Box<Expr>,
        /// The method.
        method: Method,
    },
}

/// The attributes of the `loop` variable the templates read. The parser
/// refuses any other attribute of `loop`.
pub const LOOP_ATTRIBUTES: [&str; 5] = ["index0", "first", "last", "previtem", "nextitem"];

/// Declares a closed set of names: the enum, its `from_name` and its
/// `name`, one table per set so the two directions cannot drift apart.
macro_rules! name_set {
    ($(#[$meta:meta])* $name:ident { $($(#[$vmeta:meta])* $variant:ident = $text:literal,)+ }) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum $name {
            $($(#[$vmeta])* $variant,)+
        }

        impl $name {
            /// Every variant, in declaration order.
            pub const ALL: &'static [$name] = &[$($name::$variant,)+];

            /// The variant the template names `name`, if it is one.
            #[must_use]
            pub fn from_name(name: &str) -> Option<$name> {
                match name {
                    $($text => Some($name::$variant),)+
                    _ => None,
                }
            }

            /// The name a template writes.
            #[must_use]
            pub fn name(self) -> &'static str {
                match self {
                    $($name::$variant => $text,)+
                }
            }
        }
    };
}

name_set! {
    /// The filters the templates use, written `value | name`.
    Filter {
        /// `join(separator)`: the items as text, joined.
        Join = "join",
        /// `length`: the number of items or characters.
        Length = "length",
        /// `list`: the items of an iterable as a list.
        List = "list",
        /// `items`: the key-value pairs of a mapping.
        Items = "items",
        /// `safe`: marks the value as safe; the chat environment escapes
        /// nothing, so the value passes unchanged.
        Safe = "safe",
        /// `string`: the value as text.
        String = "string",
        /// `tojson`: the value as JSON, as the publishers' library writes it.
        ToJson = "tojson",
        /// `trim`: the text without leading and trailing whitespace.
        Trim = "trim",
    }
}

name_set! {
    /// The tests the templates use, written `value is name`. None takes an
    /// argument.
    Test {
        /// `defined`: the value is not undefined.
        Defined = "defined",
        /// `undefined`: the value is undefined.
        Undefined = "undefined",
        /// `none`: the value is none.
        None = "none",
        /// `false`: the value is the boolean false.
        False = "false",
        /// `string`: the value is a string.
        String = "string",
        /// `mapping`: the value is a mapping.
        Mapping = "mapping",
        /// `iterable`: the value can be iterated.
        Iterable = "iterable",
        /// `sequence`: the value has a length and items.
        Sequence = "sequence",
    }
}

name_set! {
    /// The string methods the templates call, written `text.name(args)`.
    Method {
        /// `startswith(prefix)`.
        StartsWith = "startswith",
        /// `endswith(suffix)`.
        EndsWith = "endswith",
        /// `split(separator)`.
        Split = "split",
        /// `lstrip(characters)`.
        Lstrip = "lstrip",
        /// `rstrip(characters)`.
        Rstrip = "rstrip",
    }
}

name_set! {
    /// The global functions of the chat environment the templates call.
    Builtin {
        /// `raise_exception(message)`: the template's own error.
        RaiseException = "raise_exception",
        /// `namespace(key=value, ...)`: an object whose attributes `set`
        /// may assign from inside a loop.
        Namespace = "namespace",
        /// `strftime_now(format)`: the current time, formatted. The
        /// interpreter supplies it from the caller's template variables
        /// (plan step 48).
        StrftimeNow = "strftime_now",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn template_name_sets_go_both_ways() {
        for filter in Filter::ALL {
            assert_eq!(Filter::from_name(filter.name()), Some(*filter));
        }
        for test in Test::ALL {
            assert_eq!(Test::from_name(test.name()), Some(*test));
        }
        for method in Method::ALL {
            assert_eq!(Method::from_name(method.name()), Some(*method));
        }
        for builtin in Builtin::ALL {
            assert_eq!(Builtin::from_name(builtin.name()), Some(*builtin));
        }
        assert_eq!(Filter::from_name("upper"), None);
    }
}

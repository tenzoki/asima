//! The chat-template interpreter: a generative model's `chat_template.jinja`
//! read into a syntax tree (plan step 47) and rendered into the prompt the
//! model is given (plan step 48).
//!
//! **The reference** is the environment `transformers==5.22.2` renders chat
//! templates in (`render_jinja_template` of
//! `transformers/utils/chat_template_utils.py`): jinja2 3.1.6
//! (`bench/harness/requirements.lock`) with `trim_blocks` and
//! `lstrip_blocks` set, the filter `tojson` and the globals
//! `raise_exception`, `strftime_now` and `namespace` of `transformers`.
//! [`lexer`] reproduces jinja2's lexer for that environment, whitespace
//! control included, and [`parser`] its grammar and precedence; the
//! records of plan step 11, `bench/reference/<model>/chat.json`, were
//! rendered there.
//!
//! **What is read** is the set of constructs the two published templates
//! (qwen3.5-9b's and ministral-3-14b's) contain, and no more, as the
//! plan's `### Text handling without third-party code` fixes it: `set`
//! (of a variable or of a namespace attribute), `namespace`, macros with
//! default parameters called with keyword arguments, `if` with `elif` and
//! `else`, `for` with one or several targets and the `loop` variables,
//! subscripts and slices, the string methods, filters and tests of
//! [`ast::Method`], [`ast::Filter`] and [`ast::Test`], whitespace control
//! and `raise_exception`. Each template is parsed completely, its tool and
//! image branches included. Anything else is a load error of code
//! [`crate::error::Code::Unsupported`] naming the construct, its line and
//! its column; the parser's module text lists what that refuses.
//!
//! **What is rendered** ([`Template::render`], [`eval`]) is a conversation
//! of [`Message`]s with the caller's template variables, the values of
//! [`value`] behaving as the Python objects jinja2 holds and the filters,
//! tests and functions of `builtins` as the reference implements them.
//! The tool and image branches are reached only by inputs that carry tools
//! or images; the renderer refuses those inputs with the "not in version 1"
//! error before it renders (`eval` says which), because which branch serves
//! tools cannot be told from the tree, but which input reaches it can.

pub mod ast;
mod builtins;
pub mod eval;
pub mod lexer;
pub mod parser;
pub mod value;

use std::path::Path;

pub use ast::Template;
pub use eval::Message;
pub use value::Value;

use crate::error::Error;

impl Template {
    /// The template the source spells, or the error that names the first
    /// construct the interpreter does not read and where it stands.
    pub fn parse(source: &str) -> Result<Template, Error> {
        parser::parse(lexer::tokenize(source)?)
    }

    /// The template in the file at `path`, typically a model's
    /// `chat_template.jinja`; an error names the file.
    pub fn load(path: &Path) -> Result<Template, Error> {
        let source = std::fs::read_to_string(path).map_err(|error| Error::io(error.to_string()).in_file(path))?;
        Template::parse(&source).map_err(|error| error.in_file(path))
    }
}

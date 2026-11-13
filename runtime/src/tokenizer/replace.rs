//! The `Replace` normaliser of the reference (`normalizers/replace.rs` of
//! `tokenizers==0.23.3`): every match of a pattern, a literal string or a
//! regular expression, replaced by a content string. The runtime carries no
//! regular expression engine, so it implements each pattern the model set's
//! files contain as a rule of its own and refuses every other pattern by
//! name; a new file with another pattern is a new variant here.
//!
//! The one pattern the files contain (read 2026-11-13 in every
//! `tokenizer.json` under `models/`) is the regular expression ` {2,}`
//! with the content ` `, inside the normaliser sequence of bge-m3 and
//! bge-m3-zeroshot-v2.0-c: a run of two or more spaces becomes one space,
//! and a single space stays. The reference's engine takes the leftmost
//! match and extends it as far as it can, so a run is one match.

use crate::error::Error;

/// A `pattern` as the file spells it: `{"String": "..."}` or
/// `{"Regex": "..."}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pattern<'a> {
    /// A literal string.
    String(&'a str),
    /// A regular expression.
    Regex(&'a str),
}

/// The replace stage, one variant per pattern and content the files use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Replace {
    /// The regular expression ` {2,}` with the content ` `.
    SpaceRuns,
}

impl Replace {
    /// The stage for `pattern` and `content`; a pair the runtime does not
    /// implement is refused naming both.
    pub fn new(pattern: Pattern<'_>, content: &str) -> Result<Replace, Error> {
        match (pattern, content) {
            (Pattern::Regex(" {2,}"), " ") => Ok(Replace::SpaceRuns),
            (Pattern::Regex(regex), content) => Err(Error::unsupported(format!(
                "normalizer `Replace`: the regex pattern {regex:?} with the content {content:?} is not supported"
            ))),
            (Pattern::String(string), content) => Err(Error::unsupported(format!(
                "normalizer `Replace`: the string pattern {string:?} with the content {content:?} is not supported"
            ))),
        }
    }

    /// The normalised text.
    #[must_use]
    pub fn normalize(&self, text: &str) -> String {
        match self {
            Replace::SpaceRuns => collapse_space_runs(text),
        }
    }
}

/// Every run of two or more spaces replaced by one space.
fn collapse_space_runs(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut run = 0usize;
    for c in text.chars() {
        if c == ' ' {
            run += 1;
            continue;
        }
        if run > 0 {
            out.push(' ');
            run = 0;
        }
        out.push(c);
    }
    if run > 0 {
        out.push(' ');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Code;

    #[test]
    fn space_runs_collapse_to_one_space() {
        let stage = Replace::new(Pattern::Regex(" {2,}"), " ").expect("the known pattern");
        assert_eq!(stage, Replace::SpaceRuns);
        assert_eq!(stage.normalize(""), "");
        assert_eq!(stage.normalize("a b"), "a b");
        assert_eq!(stage.normalize("a  b"), "a b");
        assert_eq!(stage.normalize("  a     b  "), " a b ");
        assert_eq!(stage.normalize("     "), " ");
        // Only the space character: a tab and a no-break space are not spaces to the pattern.
        assert_eq!(stage.normalize("a \t b\u{A0}\u{A0}c"), "a \t b\u{A0}\u{A0}c");
    }

    #[test]
    fn other_patterns_are_refused_by_name() {
        let error = Replace::new(Pattern::Regex(" {2,}"), "_").unwrap_err();
        assert_eq!(error.code(), Code::Unsupported);
        assert_eq!(
            error.reason(),
            "normalizer `Replace`: the regex pattern \" {2,}\" with the content \"_\" is not supported"
        );
        let error = Replace::new(Pattern::Regex(r"\s+"), " ").unwrap_err();
        assert!(error.reason().contains("regex pattern \"\\\\s+\""), "{error}");
        let error = Replace::new(Pattern::String("''"), "\"").unwrap_err();
        assert!(error.reason().contains("string pattern \"''\""), "{error}");
    }
}

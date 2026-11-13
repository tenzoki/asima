//! The `Split` pre-tokeniser of the reference
//! (`tokenizers/src/pre_tokenizers/split.rs` of `tokenizers==0.23.3`) with
//! its regular expression replaced by a hand-written scanner, one per
//! pattern string the model set carries, selected by exact comparison with
//! the string in the file. A pattern no scanner reproduces is a load error
//! naming the pattern (plan step 40, `### Text handling without third-party
//! code`): the runtime holds no regex engine, and a pattern it has not been
//! written for must not be approximated.
//!
//! **What a scanner reproduces.** The reference compiles the pattern with
//! Oniguruma (the crate `onig`, the Python wheel's default engine) and
//! applies it through `find_iter`: at each position the first alternative
//! that matches wins, in the pattern's order, each alternative greedy and
//! backtracking on its own, and the search resumes after the match. A
//! scanner is that procedure written out: [`Scanner::find_matches`] tries
//! the alternatives in order at the current position and takes the first
//! that matches. The character classes come from [`crate::unicode`]:
//! `\p{L}` and `\p{N}` are the general category of the engine's Unicode
//! version, 16.0.0 ([`regex_is_letter`], [`regex_is_number`]), and `\s` is
//! the `White_Space` property ([`is_whitespace`]), which the reference was
//! probed for on 2026-11-13 (`data/ucd/16.0.0/README.md` for the letters;
//! the tests below for the white space and the contractions).
//!
//! **The behaviours.** With `Isolated` every match is a piece of its own
//! and so is every stretch between matches; with `Removed` the matches are
//! dropped and the stretches between them stay. The other three behaviours
//! of the reference, and `invert`, are refused at load: no file of the model
//! set uses them.
//!
//! **A second pattern** (plan step 46: Qwen3.5 and the 14B model) is a
//! second variant of [`Scanner`] with its own `match_at`, selected by its
//! own string in [`Scanner::for_pattern`]; nothing else changes.

use super::Piece;
use crate::unicode::{is_whitespace, regex_is_letter, regex_is_number};

/// The pattern of the Qwen2 family, as `models/Qwen3-Embedding-0.6B/tokenizer.json`
/// carries it: the GPT-2 pattern with the digits taken one at a time and
/// the newline handling of the later patterns of that family.
pub const QWEN2_PATTERN: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// One hand-written scanner, selected by its pattern string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scanner {
    /// [`QWEN2_PATTERN`].
    Qwen2,
}

impl Scanner {
    /// The scanner of `pattern`, by exact comparison; `None` for a pattern
    /// no scanner reproduces.
    #[must_use]
    pub fn for_pattern(pattern: &str) -> Option<Scanner> {
        (pattern == QWEN2_PATTERN).then_some(Scanner::Qwen2)
    }

    /// The pattern string the scanner reproduces.
    #[must_use]
    pub fn pattern(self) -> &'static str {
        match self {
            Scanner::Qwen2 => QWEN2_PATTERN,
        }
    }

    /// Appends the matches of the pattern in `text` to `out` as byte ranges
    /// `(start, end)`, in order, never overlapping, never empty: what the
    /// reference's `find_iter` yields.
    pub fn find_matches(self, text: &str, out: &mut Vec<(usize, usize)>) {
        let match_at = match self {
            Scanner::Qwen2 => qwen2::match_at,
        };
        let mut at = 0;
        while at < text.len() {
            match match_at(text, at) {
                Some(end) => {
                    out.push((at, end));
                    at = end;
                }
                None => at += text[at..].chars().next().map_or(1, char::len_utf8),
            }
        }
    }
}

/// The end of the run of characters satisfying `class` that begins at
/// `from`; `from` itself when the character there does not.
fn run_end(text: &str, from: usize, class: impl Fn(char) -> bool) -> usize {
    from + text[from..].chars().take_while(|&c| class(c)).map(char::len_utf8).sum::<usize>()
}

/// The scanner of [`QWEN2_PATTERN`]. Each function is one alternative and
/// returns the end of its match at `at`, or `None`; [`match_at`] tries them
/// in the pattern's order.
mod qwen2 {
    use super::{is_whitespace, regex_is_letter, regex_is_number, run_end};

    /// The seven alternatives, in order.
    pub(super) fn match_at(text: &str, at: usize) -> Option<usize> {
        let c = text[at..].chars().next()?;
        contraction(text, at, c)
            .or_else(|| letters(text, at, c))
            .or_else(|| number(at, c))
            .or_else(|| other_run(text, at, c))
            .or_else(|| white_space(text, at, c))
    }

    /// `(?i:'s|'t|'re|'ve|'m|'ll|'d)`: an apostrophe and one of the seven
    /// endings, the letters in either case. The reference's case folding
    /// stays within ASCII here: probed on 2026-11-13, `'S` matches and
    /// `'ſ` (U+017F) does not.
    fn contraction(text: &str, at: usize, c: char) -> Option<usize> {
        if c != '\'' {
            return None;
        }
        let rest = text.as_bytes().get(at + 1..)?;
        ["s", "t", "re", "ve", "m", "ll", "d"]
            .into_iter()
            .find(|ending| rest.get(..ending.len()).is_some_and(|head| head.eq_ignore_ascii_case(ending.as_bytes())))
            .map(|ending| at + 1 + ending.len())
    }

    /// `[^\r\n\p{L}\p{N}]?\p{L}+`: one or more letters, with one character
    /// before them that is neither a line break nor a letter nor a number.
    /// The optional character is greedy: the reference takes it when
    /// letters follow, and without it the alternative needs a letter at
    /// `at` itself.
    fn letters(text: &str, at: usize, c: char) -> Option<usize> {
        if regex_is_letter(c) {
            return Some(run_end(text, at, regex_is_letter));
        }
        if matches!(c, '\r' | '\n') || regex_is_number(c) {
            return None;
        }
        let after = at + c.len_utf8();
        let end = run_end(text, after, regex_is_letter);
        (end > after).then_some(end)
    }

    /// `\p{N}`: one number character.
    fn number(at: usize, c: char) -> Option<usize> {
        regex_is_number(c).then_some(at + c.len_utf8())
    }

    /// ` ?[^\s\p{L}\p{N}]+[\r\n]*`: an optional space, a run of characters
    /// that are neither white space nor letters nor numbers, and any line
    /// breaks after it. The space is greedy; without it the run would have
    /// to start at the space, which is white space, so the alternative
    /// fails there.
    fn other_run(text: &str, at: usize, c: char) -> Option<usize> {
        let start = if c == ' ' { at + 1 } else { at };
        let end = run_end(text, start, |c| !is_whitespace(c) && !regex_is_letter(c) && !regex_is_number(c));
        (end > start).then(|| run_end(text, end, |c| matches!(c, '\r' | '\n')))
    }

    /// The three white-space alternatives, in order, over the run of white
    /// space that begins at `at`:
    /// `\s*[\r\n]+` takes the run up to and including its last line break;
    /// `\s+(?!\S)` takes the whole run at the end of the text, and
    /// otherwise the run less its last character, which has to leave at
    /// least one; `\s+` takes the whole run.
    fn white_space(text: &str, at: usize, c: char) -> Option<usize> {
        if !is_whitespace(c) {
            return None;
        }
        let end = run_end(text, at, is_whitespace);
        let run = &text[at..end];
        if let Some(last_break) = run.bytes().rposition(|byte| matches!(byte, b'\r' | b'\n')) {
            return Some(at + last_break + 1);
        }
        if end == text.len() {
            return Some(end);
        }
        let (last_offset, _) = run.char_indices().last()?;
        Some(if last_offset > 0 { at + last_offset } else { end })
    }
}

/// How the `Split` stage treats a match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitBehavior {
    /// A match is a piece of its own.
    Isolated,
    /// A match is removed.
    Removed,
}

/// The stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Split {
    /// The scanner of the file's pattern.
    pub scanner: Scanner,
    /// What becomes of a match.
    pub behavior: SplitBehavior,
}

impl Split {
    /// Appends the pieces of `text` to `out`; `leading` says whether `text`
    /// begins where the input begins ([`Piece::leading`]).
    pub fn split(&self, text: &str, leading: bool, out: &mut Vec<Piece>) {
        let mut matches = Vec::new();
        self.scanner.find_matches(text, &mut matches);
        let mut piece = |start: usize, end: usize| {
            if start < end {
                out.push(Piece { text: text[start..end].to_owned(), leading: leading && start == 0 });
            }
        };
        let mut covered = 0;
        for (start, end) in matches {
            piece(covered, start);
            if self.behavior == SplitBehavior::Isolated {
                piece(start, end);
            }
            covered = end;
        }
        piece(covered, text.len());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matches(text: &str) -> Vec<&str> {
        let mut out = Vec::new();
        Scanner::Qwen2.find_matches(text, &mut out);
        let mut covered = 0;
        for &(start, end) in &out {
            assert_eq!(start, covered, "a gap before {start} in {text:?}");
            assert!(end > start);
            covered = end;
        }
        assert_eq!(covered, text.len(), "{text:?} not covered");
        out.into_iter().map(|(start, end)| &text[start..end]).collect()
    }

    #[test]
    fn the_scanner_is_selected_by_the_exact_pattern() {
        assert_eq!(Scanner::for_pattern(QWEN2_PATTERN), Some(Scanner::Qwen2));
        assert_eq!(Scanner::Qwen2.pattern(), QWEN2_PATTERN);
        assert_eq!(Scanner::for_pattern(&QWEN2_PATTERN[1..]), None);
        assert_eq!(Scanner::for_pattern(&format!("{QWEN2_PATTERN}|x")), None);
        assert_eq!(Scanner::for_pattern(""), None);
    }

    /// The reference's pieces for these texts, read on 2026-11-13 through
    /// `pre_tokenize_str` of the Qwen3-Embedding-0.6B tokenizer in
    /// `bench/.venv` (the byte-level mapping undone).
    #[test]
    fn the_references_pieces() {
        assert_eq!(
            matches("Hello my friend, how is your day going?"),
            ["Hello", " my", " friend", ",", " how", " is", " your", " day", " going", "?"]
        );
        assert_eq!(matches("it's"), ["it", "'s"]);
        assert_eq!(matches("it'S"), ["it", "'S"]);
        assert_eq!(matches("it'Sx"), ["it", "'S", "x"]);
        assert_eq!(matches("it'\u{17F}x"), ["it", "'\u{17F}x"]);
        assert_eq!(matches("it'REx"), ["it", "'RE", "x"]);
        assert_eq!(matches("it'sT"), ["it", "'s", "T"]);
        assert_eq!(matches("it'Re"), ["it", "'Re"]);
        assert_eq!(matches("it'x"), ["it", "'x"]);
        assert_eq!(matches("it'"), ["it", "'"]);
        assert_eq!(matches("x'd'"), ["x", "'d", "'"]);
        assert_eq!(matches("a'll'd"), ["a", "'ll", "'d"]);
        assert_eq!(matches("'l"), ["'l"]);
        assert_eq!(matches("'sx"), ["'s", "x"]);
        assert_eq!(matches("a\u{2019}s"), ["a", "\u{2019}s"]);
        assert_eq!(matches("a  b"), ["a", " ", " b"]);
        assert_eq!(matches("a \u{A0} b"), ["a", " \u{A0}", " b"]);
        assert_eq!(matches("ab12 34"), ["ab", "1", "2", " ", "3", "4"]);
        assert_eq!(matches(" 12"), [" ", "1", "2"]);
        assert_eq!(matches("a\n b"), ["a", "\n", " b"]);
        assert_eq!(matches("a \n\n  b"), ["a", " \n\n", " ", " b"]);
        assert_eq!(matches("a\r\nb"), ["a", "\r\n", "b"]);
        assert_eq!(matches("a \u{2028}b"), ["a", " ", "\u{2028}b"]);
        assert_eq!(matches("\u{301}a"), ["\u{301}a"]);
        assert_eq!(matches("a\u{301}b"), ["a", "\u{301}b"]);
        assert_eq!(matches("\u{1F600}\u{200D}\u{1F600}"), ["\u{1F600}\u{200D}\u{1F600}"]);
        assert_eq!(matches("x \u{301}y"), ["x", " \u{301}", "y"]);
        assert_eq!(matches("!\u{301}y"), ["!\u{301}", "y"]);
        assert_eq!(matches("1\u{301}"), ["1", "\u{301}"]);
        assert_eq!(matches("a ...b"), ["a", " ...", "b"]);
        assert_eq!(matches(" ...\n\n x"), [" ...\n\n", " x"]);
        assert_eq!(matches("Hello there       dear"), ["Hello", " there", "      ", " dear"]);
        assert_eq!(matches("\t"), ["\t"]);
        assert_eq!(matches(" "), [" "]);
        assert_eq!(matches("   "), ["   "]);
        assert_eq!(matches("\n"), ["\n"]);
        assert_eq!(matches("a\t\tb"), ["a", "\t", "\tb"]);
        assert_eq!(matches("a\n\nb"), ["a", "\n\n", "b"]);
        assert_eq!(matches("a\u{1C}\u{1C}b"), ["a", "\u{1C}\u{1C}", "b"]);
        assert_eq!(matches("a\u{85}\u{85}b"), ["a", "\u{85}", "\u{85}b"]);
        assert_eq!(matches("a\u{180E}\u{180E}b"), ["a", "\u{180E}\u{180E}", "b"]);
        assert_eq!(matches("a\u{3000}\u{3000}b"), ["a", "\u{3000}", "\u{3000}b"]);
        assert!(matches("").is_empty());
    }

    #[test]
    fn the_letter_and_number_classes_are_those_of_unicode_16() {
        // Garay (16.0.0) is letters and digits; Sidetic (17.0.0) is neither,
        // so its characters go with the run of other characters.
        assert_eq!(matches("a\u{10D50}b"), ["a\u{10D50}b"]);
        assert_eq!(matches("a\u{10D40}b"), ["a", "\u{10D40}", "b"]);
        assert_eq!(matches("a\u{10940}b"), ["a", "\u{10940}b"]);
        assert_eq!(matches("\u{10940}\u{10940}"), ["\u{10940}\u{10940}"]);
        // Letter numbers and other numbers are `\p{N}` too.
        assert_eq!(matches("x\u{216B}\u{2460}\u{BD}"), ["x", "\u{216B}", "\u{2460}", "\u{BD}"]);
    }

    fn pieces(behavior: SplitBehavior, text: &str) -> Vec<(String, bool)> {
        let mut out = Vec::new();
        Split { scanner: Scanner::Qwen2, behavior }.split(text, true, &mut out);
        out.into_iter().map(|piece| (piece.text, piece.leading)).collect()
    }

    #[test]
    fn the_stage_keeps_or_removes_the_matches() {
        assert_eq!(
            pieces(SplitBehavior::Isolated, "Hey friend!"),
            [("Hey".to_owned(), true), (" friend".to_owned(), false), ("!".to_owned(), false)]
        );
        // Every character starts a match of this pattern, so `Removed` leaves nothing.
        assert!(pieces(SplitBehavior::Removed, "Hey friend!").is_empty());
        assert!(pieces(SplitBehavior::Isolated, "").is_empty());
        let mut out = Vec::new();
        Split { scanner: Scanner::Qwen2, behavior: SplitBehavior::Isolated }.split("a b", false, &mut out);
        assert!(out.iter().all(|piece| !piece.leading));
    }
}

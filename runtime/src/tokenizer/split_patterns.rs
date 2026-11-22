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
//! **The three patterns.** [`QWEN2_PATTERN`] is the Qwen3 embedder's
//! (step 40); [`QWEN35_PATTERN`] (Qwen3.5) and [`TEKKEN_PATTERN`] (the 14B
//! model) are the generative models' (step 46). Each is a variant of
//! [`Scanner`] with its own module and `match_at`, selected by its own
//! string in [`Scanner::for_pattern`]. `\p{M}` and the letter subclasses
//! `\p{Lu}`, `\p{Ll}`, `\p{Lt}`, `\p{Lm}`, `\p{Lo}` the two later
//! patterns use are read from the same 16.0.0 category table
//! ([`regex_general_category`]).

use super::Piece;
use crate::unicode::{GeneralCategory, is_whitespace, regex_general_category, regex_is_letter, regex_is_number};

/// The pattern of the Qwen2 family, as `models/Qwen3-Embedding-0.6B/tokenizer.json`
/// carries it: the GPT-2 pattern with the digits taken one at a time and
/// the newline handling of the later patterns of that family.
pub const QWEN2_PATTERN: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The pattern of `models/qwen3.5-9b/tokenizer.json`: [`QWEN2_PATTERN`]
/// with the marks `\p{M}` taken into the letter runs and left out of the
/// runs of other characters.
pub const QWEN35_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The pattern of `models/ministral-3-14b/tokenizer.json`, Mistral's
/// `tekken`: no contractions; a word is split where lower case turns to
/// upper case, by two letter alternatives over the cased classes; and a run
/// of other characters takes the slashes after it with the line breaks.
pub const TEKKEN_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// One hand-written scanner, selected by its pattern string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scanner {
    /// [`QWEN2_PATTERN`].
    Qwen2,
    /// [`QWEN35_PATTERN`].
    Qwen35,
    /// [`TEKKEN_PATTERN`].
    Tekken,
}

impl Scanner {
    /// Every scanner.
    const ALL: [Scanner; 3] = [Scanner::Qwen2, Scanner::Qwen35, Scanner::Tekken];

    /// The scanner of `pattern`, by exact comparison; `None` for a pattern
    /// no scanner reproduces.
    #[must_use]
    pub fn for_pattern(pattern: &str) -> Option<Scanner> {
        Scanner::ALL.into_iter().find(|scanner| scanner.pattern() == pattern)
    }

    /// The pattern string the scanner reproduces.
    #[must_use]
    pub fn pattern(self) -> &'static str {
        match self {
            Scanner::Qwen2 => QWEN2_PATTERN,
            Scanner::Qwen35 => QWEN35_PATTERN,
            Scanner::Tekken => TEKKEN_PATTERN,
        }
    }

    /// Appends the matches of the pattern in `text` to `out` as byte ranges
    /// `(start, end)`, in order, never overlapping, never empty: what the
    /// reference's `find_iter` yields.
    pub fn find_matches(self, text: &str, out: &mut Vec<(usize, usize)>) {
        let match_at = match self {
            Scanner::Qwen2 => qwen2::match_at,
            Scanner::Qwen35 => qwen35::match_at,
            Scanner::Tekken => tekken::match_at,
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

/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)`, the first alternative of both Qwen
/// patterns: an apostrophe and one of the seven endings, the letters in
/// either case. The reference's case folding stays within ASCII here:
/// probed on 2026-11-13, `'S` matches and `'ſ` (U+017F) does not.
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

/// `\p{N}`: one number character.
fn number(at: usize, c: char) -> Option<usize> {
    regex_is_number(c).then_some(at + c.len_utf8())
}

/// ` ?[^\s…]+` followed by `[…]*`, the run of other characters all three
/// patterns carry: an optional space, a run of characters satisfying
/// `other`, and the characters satisfying `tail` after it. The space is
/// greedy; without it the run would have to start at the space, which is
/// white space and never `other`, so the alternative fails there.
fn other_run(
    text: &str,
    at: usize,
    c: char,
    other: impl Fn(char) -> bool,
    tail: impl Fn(char) -> bool,
) -> Option<usize> {
    let start = if c == ' ' { at + 1 } else { at };
    let end = run_end(text, start, other);
    (end > start).then(|| run_end(text, end, tail))
}

/// A line break, `[\r\n]`.
fn is_line_break(c: char) -> bool {
    matches!(c, '\r' | '\n')
}

/// The three white-space alternatives all three patterns end with, in
/// order, over the run of white space that begins at `at`:
/// `\s*[\r\n]+` takes the run up to and including its last line break;
/// `\s+(?!\S)` takes the whole run at the end of the text, and otherwise
/// the run less its last character, which has to leave at least one; `\s+`
/// takes the whole run.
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

/// `\p{M}`: any mark category of Unicode 16.0.0.
fn is_mark(c: char) -> bool {
    matches!(
        regex_general_category(c),
        GeneralCategory::NonspacingMark | GeneralCategory::SpacingMark | GeneralCategory::EnclosingMark
    )
}

/// `[^\r\n\p{L}\p{N}]`, the optional character before a letter run in all
/// three patterns.
fn is_letter_prefix(c: char) -> bool {
    !is_line_break(c) && !regex_is_letter(c) && !regex_is_number(c)
}

/// The scanner of [`QWEN2_PATTERN`]. Each function is one alternative and
/// returns the end of its match at `at`, or `None`; [`match_at`] tries them
/// in the pattern's order.
mod qwen2 {
    use super::{
        contraction, is_letter_prefix, is_line_break, is_whitespace, number, other_run, regex_is_letter,
        regex_is_number, run_end, white_space,
    };

    /// The seven alternatives, in order.
    pub(super) fn match_at(text: &str, at: usize) -> Option<usize> {
        let c = text[at..].chars().next()?;
        contraction(text, at, c)
            .or_else(|| letters(text, at, c))
            .or_else(|| number(at, c))
            .or_else(|| {
                other_run(
                    text,
                    at,
                    c,
                    |c| !is_whitespace(c) && !regex_is_letter(c) && !regex_is_number(c),
                    is_line_break,
                )
            })
            .or_else(|| white_space(text, at, c))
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
        if !is_letter_prefix(c) {
            return None;
        }
        let after = at + c.len_utf8();
        let end = run_end(text, after, regex_is_letter);
        (end > after).then_some(end)
    }
}

/// The scanner of [`QWEN35_PATTERN`]: [`qwen2`]'s alternatives with the
/// marks moved from the runs of other characters into the letter runs.
mod qwen35 {
    use super::{
        contraction, is_letter_prefix, is_line_break, is_mark, is_whitespace, number, other_run, regex_is_letter,
        regex_is_number, run_end, white_space,
    };

    /// `[\p{L}\p{M}]`.
    fn is_letter_or_mark(c: char) -> bool {
        regex_is_letter(c) || is_mark(c)
    }

    /// The seven alternatives, in order.
    pub(super) fn match_at(text: &str, at: usize) -> Option<usize> {
        let c = text[at..].chars().next()?;
        contraction(text, at, c)
            .or_else(|| letters(text, at, c))
            .or_else(|| number(at, c))
            .or_else(|| {
                other_run(
                    text,
                    at,
                    c,
                    |c| !is_whitespace(c) && !is_letter_or_mark(c) && !regex_is_number(c),
                    is_line_break,
                )
            })
            .or_else(|| white_space(text, at, c))
    }

    /// `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+`. A mark is both a possible prefix
    /// and a member of the run, so whether the engine takes it as the
    /// prefix or as the run's first character the match ends where the run
    /// that begins at `at` ends; another prefix character needs a run after
    /// it.
    fn letters(text: &str, at: usize, c: char) -> Option<usize> {
        if is_letter_or_mark(c) {
            return Some(run_end(text, at, is_letter_or_mark));
        }
        if !is_letter_prefix(c) {
            return None;
        }
        let after = at + c.len_utf8();
        let end = run_end(text, after, is_letter_or_mark);
        (end > after).then_some(end)
    }
}

/// The scanner of [`TEKKEN_PATTERN`]. Its two letter alternatives are over
/// two overlapping classes: the upper class `U` =
/// `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]` and the lower class `W` =
/// `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`, which share the modifier and other letters
/// and the marks, so that a caseless script is a word of either.
mod tekken {
    use super::{
        GeneralCategory, is_letter_prefix, is_line_break, is_mark, is_whitespace, number, other_run,
        regex_general_category, regex_is_letter, regex_is_number, run_end, white_space,
    };

    /// `U`, the class of the first part of a letter alternative.
    fn is_upper(c: char) -> bool {
        matches!(
            regex_general_category(c),
            GeneralCategory::UppercaseLetter
                | GeneralCategory::TitlecaseLetter
                | GeneralCategory::ModifierLetter
                | GeneralCategory::OtherLetter
        ) || is_mark(c)
    }

    /// `W`, the class of the second part.
    fn is_lower(c: char) -> bool {
        matches!(
            regex_general_category(c),
            GeneralCategory::LowercaseLetter | GeneralCategory::ModifierLetter | GeneralCategory::OtherLetter
        ) || is_mark(c)
    }

    /// The six alternatives, in order.
    pub(super) fn match_at(text: &str, at: usize) -> Option<usize> {
        let c = text[at..].chars().next()?;
        with_prefix(text, at, c, upper_then_lower)
            .or_else(|| with_prefix(text, at, c, upper_then_optional_lower))
            .or_else(|| number(at, c))
            .or_else(|| {
                other_run(
                    text,
                    at,
                    c,
                    |c| !is_whitespace(c) && !regex_is_letter(c) && !regex_is_number(c),
                    |c| is_line_break(c) || c == '/',
                )
            })
            .or_else(|| white_space(text, at, c))
    }

    /// A letter alternative `[^\r\n\p{L}\p{N}]?body` at `at`: the engine
    /// first takes the optional character when `c` is one and matches
    /// `body` after it, and if that fails, matches `body` at `at` itself.
    /// The second try can succeed only where `c` is a mark, the one kind of
    /// character that is both a prefix and a member of `U` and `W`.
    fn with_prefix(text: &str, at: usize, c: char, body: fn(&str, usize) -> Option<usize>) -> Option<usize> {
        if is_letter_prefix(c)
            && let Some(end) = body(text, at + c.len_utf8())
        {
            return Some(end);
        }
        body(text, at)
    }

    /// `U*W+` at `from`, with the engine's backtracking written out: `U*`
    /// takes the whole run of `U` first and gives characters back from its
    /// end until `W+` can start. `W+` starts right after the run when the
    /// character there is in `W` (a lower-case letter, the one member of
    /// `W` outside `U`), and then takes the run of `W`; otherwise it starts
    /// at the last character of the run that is in `W` and takes that one
    /// character alone, since what follows it in the run is upper case or
    /// title case and what follows the run is not in `W`. Without a member
    /// of `W` there the alternative fails.
    fn upper_then_lower(text: &str, from: usize) -> Option<usize> {
        let upper_end = run_end(text, from, is_upper);
        let lower_end = run_end(text, upper_end, is_lower);
        if lower_end > upper_end {
            return Some(lower_end);
        }
        text[from..upper_end]
            .char_indices()
            .rev()
            .find(|&(_, c)| is_lower(c))
            .map(|(offset, c)| from + offset + c.len_utf8())
    }

    /// `U+W*` at `from`: both runs greedy, and no backtracking can lengthen
    /// a match that `W*` may end anywhere.
    fn upper_then_optional_lower(text: &str, from: usize) -> Option<usize> {
        let upper_end = run_end(text, from, is_upper);
        (upper_end > from).then(|| run_end(text, upper_end, is_lower))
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
        matches_of(Scanner::Qwen2, text)
    }

    fn matches_of(scanner: Scanner, text: &str) -> Vec<&str> {
        let mut out = Vec::new();
        scanner.find_matches(text, &mut out);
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
        for scanner in Scanner::ALL {
            assert_eq!(Scanner::for_pattern(scanner.pattern()), Some(scanner));
        }
        assert_eq!(Scanner::for_pattern(QWEN35_PATTERN), Some(Scanner::Qwen35));
        assert_eq!(Scanner::for_pattern(TEKKEN_PATTERN), Some(Scanner::Tekken));
        assert_eq!(Scanner::for_pattern(&TEKKEN_PATTERN[..TEKKEN_PATTERN.len() - 1]), None);
    }

    /// The pieces below follow from the pattern by the engine's procedure
    /// (the module header); `make tok-check MODEL=qwen3.5-9b` holds the
    /// scanner to the reference over the check set.
    #[test]
    fn the_qwen35_scanner_takes_the_marks_into_the_letter_runs() {
        let qwen35 = |text| matches_of(Scanner::Qwen35, text);
        // Where the Qwen3 scanner splits a mark off a word, this one keeps it.
        assert_eq!(matches("a\u{301}b"), ["a", "\u{301}b"]);
        assert_eq!(qwen35("a\u{301}b"), ["a\u{301}b"]);
        assert_eq!(qwen35("\u{915}\u{93F}"), ["\u{915}\u{93F}"]);
        assert_eq!(matches("\u{915}\u{93F}"), ["\u{915}", "\u{93F}"]);
        assert_eq!(qwen35("\u{301}a"), ["\u{301}a"]);
        assert_eq!(qwen35("x \u{301}y"), ["x", " \u{301}y"]);
        assert_eq!(qwen35("!\u{301}y"), ["!\u{301}y"]);
        assert_eq!(qwen35("1\u{301}"), ["1", "\u{301}"]);
        // A mark ends a run of other characters instead of joining it.
        assert_eq!(qwen35(" ...\u{301}"), [" ...", "\u{301}"]);
        assert_eq!(matches(" ...\u{301}"), [" ...\u{301}"]);
        // The rest is the Qwen3 scanner's.
        assert_eq!(
            qwen35("Hello my friend, how is your day going?"),
            ["Hello", " my", " friend", ",", " how", " is", " your", " day", " going", "?"]
        );
        assert_eq!(qwen35("it'S"), ["it", "'S"]);
        assert_eq!(qwen35("ab12 34"), ["ab", "1", "2", " ", "3", "4"]);
        assert_eq!(qwen35("a \n\n  b"), ["a", " \n\n", " ", " b"]);
        assert_eq!(qwen35(" ...\n\n x"), [" ...\n\n", " x"]);
        assert!(qwen35("").is_empty());
    }

    /// As for the Qwen3.5 scanner, the pieces follow from the pattern;
    /// `make tok-check MODEL=ministral-3-14b` holds the scanner to the
    /// reference over the check set.
    #[test]
    fn the_tekken_scanner_splits_words_at_the_case_change() {
        let tekken = |text| matches_of(Scanner::Tekken, text);
        assert_eq!(tekken("HelloWorld"), ["Hello", "World"]);
        assert_eq!(tekken("camelCase"), ["camel", "Case"]);
        assert_eq!(tekken("ABCdef"), ["ABCdef"]);
        assert_eq!(tekken("ABC def"), ["ABC", " def"]);
        assert_eq!(tekken(" Hello my friend"), [" Hello", " my", " friend"]);
        // A caseless script is in both classes; a title-case letter opens a word.
        assert_eq!(tekken("\u{4E2D}\u{6587}abc"), ["\u{4E2D}\u{6587}abc"]);
        assert_eq!(tekken("\u{1C5}a"), ["\u{1C5}a"]);
        // No contractions: the apostrophe is the optional character before letters.
        assert_eq!(tekken("it's"), ["it", "'s"]);
        assert_eq!(tekken("it'S"), ["it", "'S"]);
        assert_eq!(tekken("don't"), ["don", "'t"]);
        // `U*` gives back up to its last member of `W`: a mark after an upper-case letter.
        assert_eq!(tekken("A\u{301}BC"), ["A\u{301}", "BC"]);
        // A mark first: as the optional character nothing in `W` follows, so the mark is the match.
        assert_eq!(tekken("\u{301}ABC"), ["\u{301}", "ABC"]);
        // Slashes and line breaks after a run of other characters join it.
        assert_eq!(tekken("a/b"), ["a", "/b"]);
        assert_eq!(tekken("a!/\n/b"), ["a", "!/\n/", "b"]);
        assert_eq!(tekken("x ...\n\n y"), ["x", " ...\n\n", " y"]);
        assert_eq!(tekken("12ab"), ["1", "2", "ab"]);
        assert_eq!(tekken("\nHello"), ["\n", "Hello"]);
        assert_eq!(tekken("x  y"), ["x", " ", " y"]);
        assert_eq!(tekken("a\r\nb"), ["a", "\r\n", "b"]);
        assert!(tekken("").is_empty());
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

//! Stop sequences over streamed text (plan step 53): the generated text
//! arrives piece by piece, and a stop sequence may begin in one piece and end
//! in a later one. [`StopMatcher`] passes the text on as soon as no stop
//! sequence can still begin in it and holds back the end of the text while a
//! stop sequence could still be completed there. Where a stop sequence is
//! found the text before it is passed on and generation ends; the stop
//! sequence itself and anything after it are not part of the output, as the
//! OpenAI-style interfaces and `transformers`' `stop_strings` leave it out of
//! the returned text.

use crate::error::Error;

/// The matcher of one generation.
#[derive(Debug, Clone, Default)]
pub struct StopMatcher {
    stops: Vec<String>,
    held: String,
}

/// What a piece of text gives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Matched {
    /// The text that can be passed on now.
    pub text: String,
    /// Whether a stop sequence was found; the text ends before it.
    pub stopped: bool,
}

impl StopMatcher {
    /// A matcher over `stops`; an empty stop sequence is refused.
    pub fn new(stops: &[String]) -> Result<StopMatcher, Error> {
        if let Some(index) = stops.iter().position(String::is_empty) {
            return Err(Error::argument(format!("stop sequence {index} is empty")));
        }
        Ok(StopMatcher { stops: stops.to_vec(), held: String::new() })
    }

    /// Takes the next piece of text and returns what can be passed on.
    pub fn push(&mut self, piece: &str) -> Matched {
        self.held.push_str(piece);
        if self.stops.is_empty() {
            return Matched { text: std::mem::take(&mut self.held), stopped: false };
        }
        // The earliest stop sequence that occurs ends the text.
        if let Some(at) = self.stops.iter().filter_map(|stop| self.held.find(stop.as_str())).min() {
            let mut text = std::mem::take(&mut self.held);
            text.truncate(at);
            return Matched { text, stopped: true };
        }
        // Hold back the longest end of the text that begins a stop sequence.
        let keep = self.partial_suffix();
        let text = self.held[..self.held.len() - keep].to_owned();
        self.held.drain(..self.held.len() - keep);
        Matched { text, stopped: false }
    }

    /// The text still held back, at the end of generation: no stop
    /// sequence was completed, so it is output.
    #[must_use]
    pub fn finish(self) -> String {
        self.held
    }

    /// Whether text is held back.
    #[must_use]
    pub fn is_holding(&self) -> bool {
        !self.held.is_empty()
    }

    /// The length in bytes of the longest end of `held` that is a proper
    /// beginning of a stop sequence, cut at a character boundary.
    fn partial_suffix(&self) -> usize {
        let longest = self.stops.iter().map(String::len).max().unwrap_or(0);
        let length = self.held.len();
        let start = length.saturating_sub(longest.saturating_sub(1));
        for at in start..length {
            if !self.held.is_char_boundary(at) {
                continue;
            }
            let tail = &self.held[at..];
            if self.stops.iter().any(|stop| stop.len() > tail.len() && stop.starts_with(tail)) {
                return length - at;
            }
        }
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matcher(stops: &[&str]) -> StopMatcher {
        StopMatcher::new(&stops.iter().map(|stop| (*stop).to_owned()).collect::<Vec<_>>()).expect("valid stops")
    }

    #[test]
    fn without_stop_sequences_every_piece_passes_at_once() {
        let mut stop = matcher(&[]);
        assert_eq!(stop.push("Hello"), Matched { text: "Hello".into(), stopped: false });
        assert!(!stop.is_holding());
    }

    #[test]
    fn a_stop_sequence_across_two_pieces_is_held_back_and_ends_the_text_before_it() {
        let mut stop = matcher(&["\n\n"]);
        assert_eq!(stop.push("One line\n"), Matched { text: "One line".into(), stopped: false });
        assert!(stop.is_holding());
        assert_eq!(stop.push("\nNext"), Matched { text: String::new(), stopped: true });
    }

    #[test]
    fn a_partial_match_that_does_not_complete_is_passed_on_with_the_next_piece() {
        let mut stop = matcher(&["END"]);
        assert_eq!(stop.push("the EN"), Matched { text: "the ".into(), stopped: false });
        assert_eq!(stop.push("ding"), Matched { text: "ENding".into(), stopped: false });
        let mut stop = matcher(&["END"]);
        assert_eq!(stop.push("a E"), Matched { text: "a ".into(), stopped: false });
        assert_eq!(stop.finish(), "E");
    }

    #[test]
    fn the_earliest_of_several_stop_sequences_ends_the_text() {
        let mut stop = matcher(&["world", "lo"]);
        assert_eq!(stop.push("hello world"), Matched { text: "hel".into(), stopped: true });
    }

    #[test]
    fn a_stop_sequence_inside_one_piece_cuts_it() {
        let mut stop = matcher(&["</answer>"]);
        assert_eq!(stop.push("42</answer> and more"), Matched { text: "42".into(), stopped: true });
    }

    #[test]
    fn the_held_back_end_is_cut_at_a_character_boundary() {
        let mut stop = matcher(&["äb"]);
        assert_eq!(stop.push("xä"), Matched { text: "x".into(), stopped: false });
        assert_eq!(stop.push("c"), Matched { text: "äc".into(), stopped: false });
    }

    #[test]
    fn an_empty_stop_sequence_is_refused() {
        let error = StopMatcher::new(&["ok".into(), String::new()]).expect_err("empty");
        assert_eq!(error.to_string(), "stop sequence 1 is empty");
    }
}

//! A pattern compiled to a Thompson automaton over characters: the
//! automaton a token mask walks, a set of states standing for every way the
//! text so far can still be read.
//!
//! The syntax is the part of the usual regular expressions that is regular:
//! literals; `.` (any character but a newline); classes `[a-z_]`, `[^"]`;
//! `\d \w \s` and their capitals; `\n \t \r \f \v \0`, `\xHH`, `\x{H..}`,
//! `\uHHHH`, `\u{H..}`; any escaped punctuation as itself; groups `(...)`,
//! `(?:...)`, `(?<name>...)`, `(?P<name>...)`; alternation `|`; the repeats
//! `*`, `+`, `?`, `{n}`, `{n,}`, `{n,m}`, a lazy `?` after one read and
//! ignored (a mask admits every reading, lazy or not); `^` at the start and
//! `$` at the end, which every whole-answer match has anyway. A `{` that
//! begins no repeat is itself. Backreferences, lookaround and word
//! boundaries are refused: no automaton over characters decides them.

use wisent_errors::Fallible as Result;

use crate::failures::{
    refuse,
    runtime::grammar::{GRAMMAR_TOO_LARGE, PATTERN_UNREADABLE},
};

/// The most states a pattern compiles to. A token mask walks every
/// vocabulary entry through the states the text stands in, and spelled-out
/// repeats (`a{100000}`) unroll into one state per character; past this the
/// compile is refused rather than allowed to hold the server.
pub const MAX_STATES: usize = 200_000;

/// A set of characters: ranges, or every character outside them.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Class {
    ranges: Vec<(char, char)>,
    negated: bool,
}

impl Class {
    fn of(ranges: Vec<(char, char)>) -> Self {
        Self { ranges, negated: false }
    }

    fn single(character: char) -> Self {
        Self::of(vec![(character, character)])
    }

    fn contains(&self, character: char) -> bool {
        self.ranges.iter().any(|(low, high)| *low <= character && character <= *high) != self.negated
    }
}

#[derive(Debug, Clone)]
enum Node {
    Empty,
    Class(Class),
    Concat(Vec<Node>),
    Alt(Vec<Node>),
    Repeat(Box<Node>, usize, Option<usize>),
}

/// A state: a character class it reads to go to the next, a fork to two
/// states read without a character, or the end of a whole match.
#[derive(Debug, Clone)]
enum State {
    Char(Class, u32),
    Split(u32, u32),
    Accept,
}

/// A compiled pattern.
#[derive(Debug)]
pub struct Pattern {
    source: String,
    states: Vec<State>,
    /// The states the empty text stands in.
    start: Vec<u32>,
    /// For every character state, the states its next reaches without a
    /// character, so a step is a union of these.
    after: Vec<Vec<u32>>,
}

struct Parser<'a> {
    source: &'a str,
    chars: Vec<char>,
    at: usize,
}

mod parser;

struct Builder<'a> {
    source: &'a str,
    states: Vec<State>,
}

impl Builder<'_> {
    fn push(&mut self, state: State) -> Result<u32> {
        if self.states.len() >= MAX_STATES {
            return Err(refuse(&GRAMMAR_TOO_LARGE, &[("pattern", self.source), ("limit", &MAX_STATES.to_string())]));
        }
        self.states.push(state);
        Ok((self.states.len() - 1) as u32)
    }

    /// The state that reads `node` and then goes on to `next`.
    fn compile(&mut self, node: &Node, next: u32) -> Result<u32> {
        match node {
            Node::Empty => Ok(next),
            Node::Class(class) => self.push(State::Char(class.clone(), next)),
            Node::Concat(items) => {
                let mut at = next;
                for item in items.iter().rev() {
                    at = self.compile(item, at)?;
                }
                Ok(at)
            }
            Node::Alt(options) => {
                let mut starts = Vec::with_capacity(options.len());
                for option in options {
                    starts.push(self.compile(option, next)?);
                }
                let mut at = starts.pop().expect("an alternation has two options or more");
                while let Some(other) = starts.pop() {
                    at = self.push(State::Split(other, at))?;
                }
                Ok(at)
            }
            Node::Repeat(inner, min, max) => {
                if matches!(**inner, Node::Empty) {
                    return Ok(next);
                }
                let mut at = match max {
                    None => {
                        // A loop: the fork either reads the inner once more
                        // and comes back, or leaves.
                        let fork = self.push(State::Split(u32::MAX, next))?;
                        let body = self.compile(inner, fork)?;
                        self.states[fork as usize] = State::Split(body, next);
                        fork
                    }
                    Some(max) => {
                        let mut at = next;
                        for _ in *min..*max {
                            let body = self.compile(inner, at)?;
                            at = self.push(State::Split(body, next))?;
                        }
                        at
                    }
                };
                for _ in 0..*min {
                    at = self.compile(inner, at)?;
                }
                Ok(at)
            }
        }
    }
}

impl Pattern {
    /// `source` compiled, refused when it is not in the syntax above or
    /// unrolls past [`MAX_STATES`].
    pub fn compile(source: &str) -> Result<Self> {
        let mut parser = Parser { source, chars: source.chars().collect(), at: 0 };
        let node = parser.alternation()?;
        if parser.at < parser.chars.len() {
            return Err(parser.refused("a group is closed that was never opened"));
        }
        let mut builder = Builder { source, states: Vec::new() };
        let accept = builder.push(State::Accept)?;
        let start = builder.compile(&node, accept)?;
        let states = builder.states;
        let mut pattern = Self { source: source.to_owned(), states, start: Vec::new(), after: Vec::new() };
        pattern.start = pattern.closure(&[start]);
        pattern.after = (0..pattern.states.len())
            .map(|index| match &pattern.states[index] {
                State::Char(_, next) => pattern.closure(&[*next]),
                _ => Vec::new(),
            })
            .collect();
        Ok(pattern)
    }

    /// The pattern as it was written.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// The character and accepting states `seeds` reach without reading a
    /// character, sorted.
    fn closure(&self, seeds: &[u32]) -> Vec<u32> {
        let mut seen: Vec<u32> = Vec::new();
        let mut stack: Vec<u32> = seeds.to_vec();
        let mut reached = Vec::new();
        while let Some(state) = stack.pop() {
            if seen.contains(&state) {
                continue;
            }
            seen.push(state);
            match &self.states[state as usize] {
                State::Split(left, right) => {
                    stack.push(*right);
                    stack.push(*left);
                }
                _ => reached.push(state),
            }
        }
        reached.sort_unstable();
        reached
    }

    /// The states the empty text stands in.
    pub(super) fn start(&self) -> Vec<u32> {
        self.start.clone()
    }

    /// Whether the text `set` stands for is a whole match.
    pub(super) fn accepts(&self, set: &[u32]) -> bool {
        set.iter().any(|state| matches!(self.states[*state as usize], State::Accept))
    }

    /// The states `set` stands in after reading `text`; `None` once no
    /// reading of the text so far goes on.
    pub(super) fn advance(&self, set: &[u32], text: &str) -> Option<Vec<u32>> {
        let mut current = set.to_vec();
        for character in text.chars() {
            let mut next = Vec::new();
            for state in &current {
                if let State::Char(class, _) = &self.states[*state as usize]
                    && class.contains(character)
                {
                    next.extend_from_slice(&self.after[*state as usize]);
                }
            }
            if next.is_empty() {
                return None;
            }
            next.sort_unstable();
            next.dedup();
            current = next;
        }
        Some(current)
    }
}

/// `text` written so a pattern reads it as itself: every ASCII punctuation
/// character escaped.
pub fn literal(text: &str) -> String {
    let mut written = String::with_capacity(text.len());
    for character in text.chars() {
        if character.is_ascii_punctuation() {
            written.push('\\');
        }
        written.push(character);
    }
    written
}

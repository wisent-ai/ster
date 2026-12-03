//! The pattern read into its tree: alternations of concatenations of
//! repeated atoms, each atom a character class, an escape or a group.

use super::*;

impl Parser<'_> {
    pub(super) fn refused(&self, why: &str) -> wisent_errors::Fault {
        refuse(&PATTERN_UNREADABLE, &[("pattern", self.source), ("why", why), ("at", &(self.at + 1).to_string())])
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.at).copied()
    }

    fn eat(&mut self, character: char) -> bool {
        if self.peek() == Some(character) {
            self.at += 1;
            true
        } else {
            false
        }
    }

    pub(super) fn alternation(&mut self) -> Result<Node> {
        let mut options = vec![self.concatenation()?];
        while self.eat('|') {
            options.push(self.concatenation()?);
        }
        Ok(if options.len() == 1 { options.remove(0) } else { Node::Alt(options) })
    }

    fn concatenation(&mut self) -> Result<Node> {
        let mut items = Vec::new();
        while let Some(character) = self.peek() {
            if character == '|' || character == ')' {
                break;
            }
            items.push(self.repeat()?);
        }
        Ok(match items.len() {
            0 => Node::Empty,
            1 => items.remove(0),
            _ => Node::Concat(items),
        })
    }

    fn repeat(&mut self) -> Result<Node> {
        let mut node = self.atom()?;
        loop {
            let (min, max) = match self.peek() {
                Some('*') => (0, None),
                Some('+') => (1, None),
                Some('?') => (0, Some(1)),
                Some('{') => match self.bounds()? {
                    Some(bounds) => {
                        node = Node::Repeat(Box::new(node), bounds.0, bounds.1);
                        // A lazy marker after a repeat: the same set of texts.
                        self.eat('?');
                        continue;
                    }
                    None => break,
                },
                _ => break,
            };
            self.at += 1;
            // A lazy marker after a repeat: the same set of texts.
            self.eat('?');
            node = Node::Repeat(Box::new(node), min, max);
        }
        Ok(node)
    }

    /// `{n}`, `{n,}` or `{n,m}` at the cursor, consumed; `None`, consuming
    /// nothing, when the brace begins no repeat and is a literal.
    fn bounds(&mut self) -> Result<Option<(usize, Option<usize>)>> {
        let begin = self.at;
        let rest: String = self.chars[begin..].iter().collect();
        let Some(close) = rest.find('}') else { return Ok(None) };
        let inside = &rest[1..close];
        // discarded: a count that is no number is none
        let number = |text: &str| -> Option<usize> { (!text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit())).then(|| text.parse().ok()).flatten() };
        let bounds = match inside.split_once(',') {
            None => number(inside).map(|n| (n, Some(n))),
            Some((low, "")) => number(low).map(|n| (n, None)),
            Some((low, high)) => number(low).zip(number(high)).map(|(n, m)| (n, Some(m))),
        };
        let Some((min, max)) = bounds else { return Ok(None) };
        self.at = begin + inside.chars().count() + 2;
        if max.is_some_and(|max| max < min) {
            return Err(self.refused(&format!("the repeat {{{inside}}} allows at most fewer than it needs at least")));
        }
        if min > MAX_STATES || max.is_some_and(|max| max > MAX_STATES) {
            return Err(refuse(&GRAMMAR_TOO_LARGE, &[("pattern", self.source), ("limit", &MAX_STATES.to_string())]));
        }
        Ok(Some((min, max)))
    }

    fn atom(&mut self) -> Result<Node> {
        let Some(character) = self.peek() else {
            return Err(self.refused("the pattern ends where a character was expected"));
        };
        self.at += 1;
        Ok(match character {
            '(' => {
                if self.eat('?') {
                    if self.eat(':') {
                        // A group that captures nothing reads as any group.
                    } else if self.eat('P') || self.peek() == Some('<') {
                        if !self.eat('<') || matches!(self.peek(), Some('=' | '!')) {
                            return Err(self.refused("lookbehind has no token mask"));
                        }
                        while let Some(next) = self.peek() {
                            self.at += 1;
                            if next == '>' {
                                break;
                            }
                        }
                    } else {
                        return Err(self.refused("lookaround and inline flags have no token mask"));
                    }
                }
                let inner = self.alternation()?;
                if !self.eat(')') {
                    return Err(self.refused("a group is opened and never closed"));
                }
                inner
            }
            ')' => return Err(self.refused("a group is closed that was never opened")),
            '*' | '+' | '?' => return Err(self.refused("a repeat follows nothing to repeat")),
            '[' => Node::Class(self.class()?),
            '.' => Node::Class(Class { ranges: vec![('\n', '\n')], negated: true }),
            '^' if self.at == 1 => Node::Empty,
            '$' if self.at == self.chars.len() => Node::Empty,
            '^' | '$' => return Err(self.refused("an anchor inside the pattern has no token mask")),
            '\\' => Node::Class(self.escape(false)?),
            literal => Node::Class(Class::single(literal)),
        })
    }

    /// The class an escape at the cursor (after its backslash) names;
    /// `inside` a bracketed class, where a negated shorthand is refused.
    fn escape(&mut self, inside: bool) -> Result<Class> {
        let Some(character) = self.peek() else {
            return Err(self.refused("the pattern ends inside an escape"));
        };
        self.at += 1;
        let digits = vec![('0', '9')];
        let word = vec![('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z')];
        let space = vec![('\t', '\r'), (' ', ' ')];
        let shorthand = |ranges: Vec<(char, char)>, negated: bool| Class { ranges, negated };
        let class = match character {
            'd' => shorthand(digits, false),
            'w' => shorthand(word, false),
            's' => shorthand(space, false),
            'D' | 'W' | 'S' if inside => return Err(self.refused("a negated shorthand inside a bracketed class has no single class")),
            'D' => shorthand(digits, true),
            'W' => shorthand(word, true),
            'S' => shorthand(space, true),
            'n' => Class::single('\n'),
            't' => Class::single('\t'),
            'r' => Class::single('\r'),
            'f' => Class::single('\u{c}'),
            'v' => Class::single('\u{b}'),
            '0' => Class::single('\0'),
            'x' | 'u' => Class::single(self.code_point(if character == 'x' { 2 } else { 4 })?),
            other if other.is_ascii_punctuation() || other == ' ' => Class::single(other),
            other => return Err(self.refused(&format!("\\{other} is a backreference, a boundary or an escape this compiler does not read"))),
        };
        Ok(class)
    }

    /// A code point written as `width` hexadecimal digits, or in braces.
    fn code_point(&mut self, width: usize) -> Result<char> {
        let digits: String = if self.eat('{') {
            let mut digits = String::new();
            while let Some(next) = self.peek() {
                self.at += 1;
                if next == '}' {
                    break;
                }
                digits.push(next);
            }
            digits
        } else {
            let end = (self.at + width).min(self.chars.len());
            let digits = self.chars[self.at..end].iter().collect();
            self.at = end;
            digits
        };
        u32::from_str_radix(&digits, 16)
            // discarded: a code point that is no hex is none
            .ok()
            .and_then(char::from_u32)
            .ok_or_else(|| self.refused(&format!("{digits:?} is no code point")))
    }

    /// A bracketed class, its `[` already read.
    fn class(&mut self) -> Result<Class> {
        let negated = self.eat('^');
        let mut ranges = Vec::new();
        let mut first = true;
        loop {
            let Some(character) = self.peek() else {
                return Err(self.refused("a class is opened and never closed"));
            };
            self.at += 1;
            if character == ']' && !first {
                break;
            }
            first = false;
            let low = if character == '\\' {
                let escaped = self.escape(true)?;
                if escaped.ranges.len() != 1 || escaped.ranges[0].0 != escaped.ranges[0].1 {
                    ranges.extend(escaped.ranges);
                    continue;
                }
                escaped.ranges[0].0
            } else {
                character
            };
            if self.peek() == Some('-') && self.chars.get(self.at + 1).is_some_and(|next| *next != ']') {
                self.at += 1;
                let high = match self.peek() {
                    Some('\\') => {
                        self.at += 1;
                        let escaped = self.escape(true)?;
                        if escaped.ranges.len() != 1 || escaped.ranges[0].0 != escaped.ranges[0].1 {
                            return Err(self.refused("a range ends in a shorthand"));
                        }
                        escaped.ranges[0].0
                    }
                    Some(high) => {
                        self.at += 1;
                        high
                    }
                    None => return Err(self.refused("a class is opened and never closed")),
                };
                if high < low {
                    return Err(self.refused(&format!("the range {low}-{high} runs backwards")));
                }
                ranges.push((low, high));
            } else {
                ranges.push((low, low));
            }
        }
        Ok(Class { ranges, negated })
    }
}

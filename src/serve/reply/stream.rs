//! A choice's text sent as it is sampled: after each token, the part of
//! its text that no later token can change.
//!
//! The text is decoded whole after every token, and three things are held
//! back until a later token settles them: whatever the last token changed
//! of the text before it (a tokenizer may join a token to the one before,
//! as one dropping a space before punctuation does); every byte from the
//! first replacement character on, which is a character whose bytes have
//! not all been sampled yet; and a tail that a stop text could begin with,
//! since a stop text is cut from the answer. What was sent is therefore
//! the start of the finished text, and the last chunk sends the rest.

use crate::runtime::Reported;

/// What one choice has sent so far.
#[derive(Debug, Default)]
pub(in crate::serve) struct Streamer {
    /// Every token the choice has drawn.
    pub(in crate::serve) tokens: Vec<u32>,
    /// The log-probabilities of the tokens drawn since the last chunk was
    /// sent, which the next chunk carries, when the request asked for them.
    pub(in crate::serve) pending: Vec<Reported>,
    /// The text bytes the chunks sent so far settled, from which the next
    /// chunk's text offsets count.
    pub(in crate::serve) offset: usize,
    /// The text decoded before the last token.
    previous: String,
    /// The text sent.
    sent: String,
    /// Whether a chunk of this choice was written.
    started: bool,
}

impl Streamer {
    /// Whether the chunk about to be written is the choice's first, which
    /// a chat answer names the assistant's role in.
    pub(in crate::serve) fn first(&mut self) -> bool {
        !std::mem::replace(&mut self.started, true)
    }

    /// The text newly safe to send, `decoded` being the text of every
    /// token drawn so far and `stops` the texts that would end the choice.
    pub(in crate::serve) fn next(&mut self, decoded: String, stops: &[String]) -> String {
        if !decoded.starts_with(&self.sent) {
            self.previous = decoded;
            return String::new();
        }
        let from = self.sent.len();
        let mut settled = common_prefix(&self.previous, &decoded).max(from);
        if let Some(at) = decoded[from..settled].find('\u{FFFD}') {
            settled = from + at;
        }
        for (start, _) in decoded[from..settled].char_indices() {
            let tail = &decoded[from + start..settled];
            if stops.iter().any(|stop| stop.starts_with(tail)) {
                settled = from + start;
                break;
            }
        }
        let delta = decoded[from..settled].to_owned();
        self.sent.push_str(&delta);
        self.previous = decoded;
        delta
    }

    /// The rest of `finished`, the choice's whole text, after what was sent.
    pub(in crate::serve) fn rest(&self, finished: &str) -> String {
        match finished.strip_prefix(self.sent.as_str()) {
            Some(rest) => rest.to_owned(),
            // fallback: a tokenizer that rewrote text already sent leaves
            // no way to take it back; what follows the part the sent and
            // the finished text share is sent.
            None => finished[common_prefix(&self.sent, finished)..].to_owned(),
        }
    }
}

/// The length in bytes of the longest common start of `left` and `right`,
/// at a character boundary of both.
fn common_prefix(left: &str, right: &str) -> usize {
    left.char_indices()
        .zip(right.chars())
        .find(|((_, from_left), from_right)| from_left != from_right)
        // fallback: two texts that agree to the shorter one's end share all of it.
        .map_or(left.len().min(right.len()), |((at, _), _)| at)
}

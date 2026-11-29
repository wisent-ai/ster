//! A chat choice read as the chat format's parts
//! (docs/guide/models/chat-format.md): its text spelled with every special
//! token, cut at the request's stop texts, and parsed into what the turn
//! says, its reasoning and its tool calls — the `content`,
//! `reasoning_content` and `tool_calls` OpenAI's answers carry — whole, or
//! streamed as each part grows.
//!
//! A tool-call block that is not a call stays in the content as the model
//! wrote it (the parser's fault names it), so a malformed call is answered
//! as text rather than as a call nobody can run.

use wisent_errors::Fallible as Result;
use dane::{Value, json};

use crate::chat::{self, ToolCall, format};
use crate::runtime::Runtime;

use super::stream::Streamer;

/// What a chat choice said: its content, its reasoning, and its calls.
#[derive(Debug, Default)]
pub(in crate::serve) struct Spoken {
    pub(in crate::serve) content: String,
    pub(in crate::serve) reasoning: Option<String>,
    pub(in crate::serve) calls: Vec<ToolCall>,
}

/// `text` cut where the earliest of `stops` starts in it.
fn stopped<'a>(text: &'a str, stops: &[String]) -> &'a str {
    stops
        .iter()
        .filter_map(|stop| text.find(stop.as_str()))
        .min()
        // fallback: a text no stop word ends is kept whole.
        .map_or(text, |at| &text[..at])
}

/// The parts of the chat choice of `tokens`, sampled under `stops`. A choice
/// with no reasoning and no call is its text as written, `plain`.
pub(in crate::serve) fn spoken(runtime: &Runtime, tokens: &[u32], stops: &[String], plain: String) -> Result<Spoken> {
    let kept = runtime.spell_turn(tokens)?;
    Ok(match chat::structured(stopped(&kept, stops)) {
        Some(parsed) => Spoken { content: parsed.content, reasoning: parsed.reasoning, calls: parsed.tool_calls },
        None => Spoken { content: plain, ..Spoken::default() },
    })
}

/// A chat choice's reasoning and content as each was sent.
#[derive(Debug, Default)]
pub(in crate::serve) struct TurnStream {
    reasoning: Streamer,
    content: Streamer,
}

impl TurnStream {
    /// The reasoning and the content newly settled in `tokens`, the choice
    /// so far, under `stops`; a tail a marker could begin is held back. The
    /// text is spelled without special tokens, as a plain choice's answer
    /// is, so what streams is the start of what the choice answers; the
    /// format's markers are added tokens no tokenizer marks special.
    pub(in crate::serve) fn next(&mut self, runtime: &Runtime, tokens: &[u32], stops: &[String]) -> Result<(String, String)> {
        let spelled = runtime.spell(tokens)?;
        let (reasoning, content) = format::partial(stopped(&spelled, stops));
        let mut held = stops.to_vec();
        held.extend([format::REASONING_OPEN, format::REASONING_CLOSE, format::CALL_OPEN].map(str::to_owned));
        Ok((self.reasoning.next(reasoning.to_owned(), &held), self.content.next(content.to_owned(), &held)))
    }

    /// What of `spoken`'s reasoning and content was not sent yet.
    pub(in crate::serve) fn rest(&self, spoken: &Spoken) -> (String, String) {
        // fallback: a turn with no reasoning has none left to send.
        (self.reasoning.rest(spoken.reasoning.as_deref().unwrap_or_default()), self.content.rest(&spoken.content))
    }
}

/// `calls` as OpenAI lists them, each under an id of choice `choice` of
/// the answer `answer`.
fn listed(calls: &[ToolCall], answer: &str, choice: usize) -> Value {
    Value::from(
        calls
            .iter()
            .enumerate()
            .map(|(number, call)| call.to_openai(&format!("call-{answer}-{choice}-{number}")))
            .collect::<Vec<_>>(),
    )
}

/// A whole chat choice's message.
pub(in crate::serve) fn message(spoken: &Spoken, answer: &str, choice: usize) -> Value {
    let mut message = json!({"role": "assistant", "content": spoken.content});
    if spoken.content.is_empty() && !spoken.calls.is_empty() {
        message["content"] = Value::Null;
    }
    if let Some(reasoning) = &spoken.reasoning {
        message["reasoning_content"] = Value::from(reasoning.as_str());
    }
    if !spoken.calls.is_empty() {
        message["tool_calls"] = listed(&spoken.calls, answer, choice);
    }
    message
}

/// A streamed chat chunk's delta: new reasoning and content, the role on
/// the first, and the calls on the last.
pub(in crate::serve) fn delta(reasoning: &str, content: &str, calls: &[ToolCall], first: bool, answer: &str, choice: usize) -> Value {
    let mut delta = json!({"content": content});
    if first {
        delta["role"] = Value::from("assistant");
    }
    if !reasoning.is_empty() {
        delta["reasoning_content"] = Value::from(reasoning);
    }
    if !calls.is_empty() {
        // Each call whole, at its index, as OpenAI's first delta of a call.
        let mut listed = listed(calls, answer, choice);
        if let Value::Array(entries) = &mut listed {
            for (index, entry) in entries.iter_mut().enumerate() {
                entry["index"] = Value::from(index);
            }
        }
        delta["tool_calls"] = listed;
    }
    delta
}

/// OpenAI's `finish_reason` of a chat choice: `tool_calls` when it ended
/// by itself having made calls.
pub(in crate::serve) fn finish(spoken: &Spoken, finish: &'static str) -> &'static str {
    if finish == "stop" && !spoken.calls.is_empty() { "tool_calls" } else { finish }
}

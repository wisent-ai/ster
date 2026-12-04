//! Reading a sampled assistant turn back into the format's parts: its
//! reasoning, what it said, and the tool calls it made.
//!
//! The reasoning is the text between a leading `<think>` and the first
//! `</think>`; a completion cut off before `</think>` is reasoning to its
//! end. Each `<tool_call>` … `</tool_call>` block holding one JSON object of
//! a text `name` and an object `arguments` is a call. A block that is not
//! one stays in the content verbatim, and a [`Fault`] names it, so nothing
//! the model wrote is lost and nothing malformed is answered as a call.

use dane::Value;

use super::{CALL_CLOSE, CALL_OPEN, REASONING_CLOSE, REASONING_OPEN, TEXT_END, TURN_END, ToolCall};

/// A tool-call block with no `</tool_call>` after it.
pub const UNCLOSED: &str = "tool-call-unclosed";
/// A tool-call block whose body is not JSON.
pub const NOT_JSON: &str = "tool-call-not-json";
/// A tool-call block of JSON that is not one object of a text `name` and an
/// object `arguments`.
pub const NOT_A_CALL: &str = "tool-call-not-a-call";

/// One tool-call block that is no call, kept in the content as written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fault {
    /// Which block, counting every `<tool_call>` from zero.
    pub call: usize,
    /// [`UNCLOSED`], [`NOT_JSON`] or [`NOT_A_CALL`].
    pub kind: &'static str,
    /// The sentence that names what is wrong with it.
    pub reason: String,
    /// The block, markers included, as the completion holds it.
    pub text: String,
}

/// A completion read as the format's parts.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Parsed {
    /// What the turn says, trimmed, with every faulty block kept in place.
    pub content: String,
    /// The turn's reasoning, trimmed; `None` when it opens with none.
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub faults: Vec<Fault>,
}

/// The parts of `text`, an assistant turn as sampled: the text the
/// tokenizer decodes, with special tokens spelled or not; it ends at the
/// first `<|im_end|>` or `<|endoftext|>`.
pub fn parse_completion(text: &str) -> Parsed {
    let text = ended(text);
    let (reasoning, rest) = match text.trim_start().strip_prefix(REASONING_OPEN) {
        Some(after) => match after.find(REASONING_CLOSE) {
            Some(close) => (Some(after[..close].trim().to_owned()), &after[close + REASONING_CLOSE.len()..]),
            // A completion stopped by its token budget mid-thought.
            None => (Some(after.trim().to_owned()), ""),
        },
        None => (None, text),
    };
    let mut parsed = Parsed { reasoning, ..Parsed::default() };
    let mut content = String::new();
    let mut rest = rest;
    let mut number = 0;
    while let Some(open) = rest.find(CALL_OPEN) {
        content.push_str(&rest[..open]);
        let body_start = open + CALL_OPEN.len();
        let Some(close) = rest[body_start..].find(CALL_CLOSE) else {
            let block = &rest[open..];
            parsed.faults.push(Fault {
                call: number,
                kind: UNCLOSED,
                reason: format!("tool call {number} has no {CALL_CLOSE} after it"),
                text: block.to_owned(),
            });
            content.push_str(block);
            rest = "";
            break;
        };
        let end = body_start + close + CALL_CLOSE.len();
        let block = &rest[open..end];
        match call(rest[body_start..body_start + close].trim(), number) {
            Ok(made) => parsed.tool_calls.push(made),
            Err((kind, reason)) => {
                parsed.faults.push(Fault { call: number, kind, reason, text: block.to_owned() });
                content.push_str(block);
            }
        }
        rest = &rest[end..];
        number += 1;
    }
    content.push_str(rest);
    parsed.content = content.trim().to_owned();
    parsed
}

/// What of `text`, a turn still being sampled, is settled as its
/// reasoning and as its content: the reasoning trimmed, the content before
/// any tool call with its trailing whitespace held back. Each is the start
/// of what [`parse_completion`] reads from the finished turn, so a stream
/// can send them as they grow.
pub fn partial(text: &str) -> (&str, &str) {
    let text = ended(text);
    match text.trim_start().strip_prefix(REASONING_OPEN) {
        Some(after) => match after.find(REASONING_CLOSE) {
            Some(close) => (after[..close].trim(), before_calls(after[close + REASONING_CLOSE.len()..].trim_start())),
            None => (after.trim(), ""),
        },
        None => ("", before_calls(text)),
    }
}

/// `text` up to its first tool call, its trailing whitespace held back.
fn before_calls(text: &str) -> &str {
    // fallback: a text with no tool call is kept whole.
    text[..text.find(CALL_OPEN).unwrap_or(text.len())].trim_end()
}

/// `text` up to the first marker that ends a turn.
fn ended(text: &str) -> &str {
    [TURN_END, TEXT_END]
        .iter()
        .filter_map(|end| text.find(end))
        .min()
        // fallback: a text with no end marker is kept whole.
        .map_or(text, |end| &text[..end])
}

/// The parts of `text` when it has any structure: reasoning or a call.
/// Plain text, and text whose only blocks are faulty, is `None`, so a
/// caller renders it exactly as written.
pub fn structured(text: &str) -> Option<Parsed> {
    let parsed = parse_completion(text);
    (parsed.reasoning.is_some() || !parsed.tool_calls.is_empty()).then_some(parsed)
}

/// What a judge outside the policy reads of an assistant turn `text` — an
/// environment, a reward scorer, a reward model, a simulated user: its
/// final content alone, the reasoning removed so a thought is never paid as
/// the answer, then each tool call on a line of its own as the JSON object
/// `{"name": …, "arguments": …}`. A turn without reasoning or a call is its
/// text as written; a turn cut off mid-thought says nothing.
pub fn judged(text: &str) -> String {
    let Some(parsed) = structured(text) else {
        return text.to_owned();
    };
    let calls = parsed
        .tool_calls
        .iter()
        .map(|call| format!("{{\"name\": {}, \"arguments\": {}}}", Value::from(call.name.as_str()), call.arguments));
    std::iter::once(parsed.content.clone())
        .filter(|content| !content.is_empty())
        .chain(calls)
        .collect::<Vec<String>>()
        .join("\n")
}

/// Block `number`'s body as a call, or its fault.
fn call(body: &str, number: usize) -> Result<ToolCall, (&'static str, String)> {
    let value: Value = dane::from_str(body)
        .map_err(|error| (NOT_JSON, format!("tool call {number} is not JSON: {error}")))?;
    let not_a_call = |why: &str| (NOT_A_CALL, format!("tool call {number} is {value}, {why}"));
    let Value::Object(fields) = &value else {
        return Err(not_a_call("not a JSON object"));
    };
    if let Some(other) = fields.keys().find(|key| !matches!(key.as_str(), "name" | "arguments")) {
        return Err(not_a_call(&format!("which states {other:?} beside name and arguments")));
    }
    let Some(name) = fields.get("name").and_then(Value::as_str).filter(|name| !name.is_empty()) else {
        return Err(not_a_call("whose name is not a text"));
    };
    let Some(arguments) = fields.get("arguments").filter(|arguments| arguments.is_object()) else {
        return Err(not_a_call("whose arguments are not a JSON object"));
    };
    Ok(ToolCall { name: name.to_owned(), arguments: arguments.clone() })
}

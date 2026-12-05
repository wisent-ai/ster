//! Example sets as other trainers publish them, read where `ExampleSet::load`
//! finds a JSON list or JSON Lines instead of `{"examples": [...]}`, or a set
//! whose examples include a conversation. Each row's form is read from the
//! fields its format declares:
//!
//! - OpenAI's fine-tuning JSONL (openai-fine-tuning): `messages`, each with a `role`
//!   (`system`, `user`, `assistant`, `tool`), its `content`, an assistant's
//!   `reasoning_content` and `tool_calls`, and the row's `tools`; the legacy
//!   rows of `prompt` and `completion` are an example as they stand.
//! - ShareGPT (sharegpt): `conversations`, each turn's `from` (`system`, `human`,
//!   `gpt`, `tool`) and its `value`.
//! - Alpaca (alpaca): `instruction`, an optional `input` and `output`; the prompt is
//!   the instruction followed, after a blank line, by the input when the row has
//!   one, since an Alpaca row states both as the request.
//!
//! A conversation of an optional system turn, one user turn and one plain
//! assistant turn is one prompt and its completion, as it always was. Any
//! other conversation — more exchanges, tool turns, reasoning, tool calls —
//! is the example's `messages`, every assistant turn of it a target
//! (docs/guide/models/chat-format.md). A conversation with no assistant
//! turn, a system turn after the first, or a turn the format cannot read is
//! refused by its row's number, as is a row of none of these forms.

use wisent_errors::Fallible as Result;
use dane::Value;

use super::examples::Example;
use crate::chat::OwnedTurn;
use crate::failures::{
    refuse,
    tune::examples::{CONVERSATION_UNFIT, ROW_UNKNOWN},
};

fn text(value: &Value) -> Option<String> {
    value.as_str().map(str::to_owned)
}

/// The example a conversation of `turns` is, its speaker under `role` and
/// its text under `content`, declaring `tools`.
fn conversation(turns: &[Value], role: &str, content: &str, tools: &Value, label: &str, index: usize) -> Result<Example> {
    let shape: Vec<&str> = turns
        .iter()
        // fallback: a turn whose role is no known role is shown as unknown, which the shape check refuses.
        .map(|turn| turn[role].as_str().and_then(crate::chat::format::role).unwrap_or("unknown"))
        .collect();
    let refused = |reason: &str| {
        refuse(
            &CONVERSATION_UNFIT,
            &[("label", label), ("index", &index.to_string()), ("turns", &shape.join(", ")), ("reason", reason)],
        )
    };
    let read: Vec<OwnedTurn> = turns
        .iter()
        .enumerate()
        .map(|(number, turn)| OwnedTurn::read(turn, role, content).map_err(|why| refused(&format!("turn {number}: {why}"))))
        .collect::<Result<_>>()?;
    if let Some(number) = read.iter().skip(1).position(|turn| turn.role == "system") {
        return Err(refused(&format!("turn {} is a system turn, and only the first turn may be", number + 1)));
    }
    if !read.iter().any(|turn| turn.role == "assistant") {
        return Err(refused("it has no assistant turn to learn"));
    }
    let tools = match tools {
        Value::Null => None,
        Value::Array(_) => Some(tools.clone()),
        other => return Err(refused(&format!("its tools are {other}, not a list"))),
    };
    let plain = |turn: &OwnedTurn| turn.reasoning.is_none() && turn.tool_calls.is_empty();
    let (system, rest) = match read.as_slice() {
        [first, rest @ ..] if first.role == "system" => (Some(first.content.clone()), rest),
        rest => (None, rest),
    };
    // One exchange of plain text is one prompt and its completion.
    let exchange = match rest {
        [user, assistant] if tools.is_none() && user.role == "user" && assistant.role == "assistant" && plain(assistant) => {
            Some((user.content.clone(), assistant.content.clone()))
        }
        _ => None,
    };
    Ok(match exchange {
        Some((prompt, completion)) => {
            Example { system, prompt, completion, images: Vec::new(), messages: Vec::new(), tools: None }
        }
        None => Example {
            system: None,
            prompt: String::new(),
            completion: String::new(),
            images: Vec::new(),
            messages: read,
            tools,
        },
    })
}

/// The example row `index` of the set `label` is.
fn example(row: &Value, label: &str, index: usize) -> Result<Example> {
    if let Some(turns) = row["messages"].as_array() {
        return conversation(turns, "role", "content", &row["tools"], label, index);
    }
    if let Some(turns) = row["conversations"].as_array() {
        return conversation(turns, "from", "value", &row["tools"], label, index);
    }
    if let (Some(instruction), Some(output)) = (text(&row["instruction"]), text(&row["output"])) {
        let prompt = match text(&row["input"]).filter(|input| !input.trim().is_empty()) {
            Some(input) => format!("{instruction}\n\n{input}"),
            None => instruction,
        };
        return Ok(Example { system: None, prompt, completion: output, images: Vec::new(), messages: Vec::new(), tools: None });
    }
    // A row of prompt and completion may name images as a list of paths
    // (docs/guide/models/vision.md); one naming them otherwise is no known form.
    if let (Some(prompt), Some(completion), Some(images)) =
        (text(&row["prompt"]), text(&row["completion"]), paths(&row["images"]))
    {
        return Ok(Example { system: text(&row["system"]), prompt, completion, images, messages: Vec::new(), tools: None });
    }
    // fallback: a row that is no object is said as its JSON text
    let fields = row.as_object().map_or_else(|| row.to_string(), |object| object.keys().cloned().collect::<Vec<_>>().join(", "));
    Err(refuse(&ROW_UNKNOWN, &[("label", label), ("index", &index.to_string()), ("fields", &fields)]))
}

/// The image paths `value` lists: none when the row states no `images`,
/// `None` when it states them as anything but a list of strings.
fn paths(value: &Value) -> Option<Vec<std::path::PathBuf>> {
    match value {
        Value::Null => Some(Vec::new()),
        Value::Array(items) => items.iter().map(|item| item.as_str().map(Into::into)).collect(),
        _ => None,
    }
}

/// The rows of JSON Lines (wisent-formats' one reader), read when `bytes` is not
/// one JSON value; none when a line is not JSON either.
pub(super) fn lines(bytes: &[u8]) -> Option<Vec<Value>> {
    // discarded: rows that are no JSON lines are none
    let rows = wisent_formats::jsonl::read(bytes).ok()?;
    (!rows.is_empty()).then(|| rows.into_iter().map(|row| row.value).collect())
}

/// The examples of imported `rows`, every row one example.
pub(super) fn examples(rows: &[Value], label: &str) -> Result<Vec<Example>> {
    rows.iter().enumerate().map(|(index, row)| example(row, label, index)).collect()
}

//! The Wisent conversation format's structured turns
//! (docs/guide/models/chat-format.md): an assistant turn's reasoning and
//! tool calls beside its text, the `tool` turn that answers a call, and the
//! parser that reads a sampled completion back into those parts.
//!
//! A turn is handed to a chat template the way Transformers'
//! `apply_chat_template` hands it: `role`, `content`, `reasoning_content`
//! when the turn reasons, and `tool_calls` in OpenAI's shape with the
//! arguments as an object. A template written for another checkpoint reads
//! the same keys it reads under Transformers.

mod parse;

use dane::FromData;
use dane::{Value, json};

use super::Message;
pub use parse::{Fault, Parsed, judged, parse_completion, partial, structured};

/// Opens an assistant turn's reasoning; an added token, never special, so a
/// sampled completion's text keeps it.
pub const REASONING_OPEN: &str = "<think>";
/// Closes an assistant turn's reasoning.
pub const REASONING_CLOSE: &str = "</think>";
/// Opens one tool call, a JSON object of `name` and `arguments`.
pub const CALL_OPEN: &str = "<tool_call>";
/// Closes one tool call.
pub const CALL_CLOSE: &str = "</tool_call>";
/// Closes a turn; generation stops on it. Special, so a spelled completion
/// drops it; the parser drops it when it is spelled.
pub const TURN_END: &str = "<|im_end|>";
/// Ends a text in pretraining; special.
pub const TEXT_END: &str = "<|endoftext|>";

/// One tool call: the function's name and its arguments, a JSON object.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Value,
}

impl ToolCall {
    /// The call as OpenAI's chat completions answer it, under `id`, with the
    /// arguments as a JSON string.
    pub fn to_openai(&self, id: &str) -> Value {
        json!({
            "id": id,
            "type": "function",
            "function": { "name": self.name, "arguments": self.arguments.to_string() },
        })
    }

    /// The call as a chat template reads it: OpenAI's shape with the
    /// arguments as an object, as Transformers documents for templates.
    pub(crate) fn to_template(&self) -> Value {
        json!({
            "type": "function",
            "function": { "name": self.name, "arguments": self.arguments },
        })
    }

    /// A call in OpenAI's shape (`{"function": {"name", "arguments"}}`,
    /// the arguments a JSON string or an object) or the flat
    /// `{"name", "arguments"}` the format writes; the reason it is no call
    /// otherwise.
    pub fn from_openai(value: &Value) -> Result<Self, String> {
        // fallback: a call not wrapped in `function` is read as the function itself.
        let function = value.get("function").unwrap_or(value);
        let name = function
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
            .ok_or_else(|| format!("{value} names no function: its \"name\" is not a text"))?;
        let arguments = match function.get("arguments") {
            Some(Value::String(text)) => dane::from_str(text)
                .map_err(|error| format!("the arguments of {name} are not JSON: {error}"))?,
            Some(arguments) => arguments.clone(),
            None => return Err(format!("{value} states no \"arguments\"")),
        };
        if !arguments.is_object() {
            return Err(format!("the arguments of {name} are {arguments}, not a JSON object"));
        }
        Ok(Self { name: name.to_owned(), arguments })
    }
}

/// One turn of a conversation with its structure: what the role said, the
/// assistant's reasoning, and the calls it made.
#[derive(Debug, Clone, Copy)]
pub struct Turn<'a> {
    pub role: &'a str,
    pub content: &'a str,
    pub reasoning: Option<&'a str>,
    pub tool_calls: &'a [ToolCall],
}

impl<'a> From<Message<'a>> for Turn<'a> {
    fn from(message: Message<'a>) -> Self {
        Self { role: message.role, content: message.content, reasoning: None, tool_calls: &[] }
    }
}

impl Turn<'_> {
    /// The turn as a chat template's `messages` entry: `reasoning_content`
    /// and `tool_calls` only when the turn has them, so a turn without them
    /// renders as a bare role and content always did.
    pub(crate) fn shown(&self) -> Value {
        let mut shown = dane::Map::new();
        shown.insert("role".to_owned(), Value::from(self.role));
        shown.insert("content".to_owned(), Value::from(self.content));
        if let Some(reasoning) = self.reasoning {
            shown.insert("reasoning_content".to_owned(), Value::from(reasoning));
        }
        if !self.tool_calls.is_empty() {
            let calls = self.tool_calls.iter().map(ToolCall::to_template).collect();
            shown.insert("tool_calls".to_owned(), Value::Array(calls));
        }
        Value::Object(shown)
    }
}

/// The role a conversation names, as the format's four: OpenAI's names,
/// and ShareGPT's `human` and `gpt`.
pub fn role(name: &str) -> Option<&'static str> {
    match name {
        "system" => Some("system"),
        "user" | "human" => Some("user"),
        "assistant" | "gpt" => Some("assistant"),
        "tool" => Some("tool"),
        _ => None,
    }
}

/// A [`Turn`] that owns its text: one entry of an example's `messages`.
#[derive(Debug, Clone, PartialEq, FromData)]
#[data(try_from = "Value")]
pub struct OwnedTurn {
    pub role: &'static str,
    pub content: String,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

impl OwnedTurn {
    pub fn turn(&self) -> Turn<'_> {
        Turn {
            role: self.role,
            content: &self.content,
            reasoning: self.reasoning.as_deref(),
            tool_calls: &self.tool_calls,
        }
    }

    /// An OpenAI chat message, `{"role", "content", "reasoning_content",
    /// "tool_calls"}`, with `role` and `content` read from the keys
    /// `role_key` and `content_key` (ShareGPT's are `from` and `value`); the
    /// reason it is no turn otherwise.
    pub fn read(value: &Value, role_key: &str, content_key: &str) -> Result<Self, String> {
        let named = value.get(role_key).and_then(Value::as_str);
        let role = named
            .and_then(role)
            .ok_or_else(|| format!("its {role_key} is {}, not system, user, assistant or tool", shown(named)))?;
        let content = match value.get(content_key) {
            Some(Value::String(text)) => text.clone(),
            None | Some(Value::Null) => String::new(),
            Some(other) => return Err(format!("its {content_key} is {other}, not a text")),
        };
        let reasoning = match value.get("reasoning_content") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) => Some(text.clone()),
            Some(other) => return Err(format!("its reasoning_content is {other}, not a text")),
        };
        let tool_calls = match value.get("tool_calls") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(calls)) => calls.iter().map(ToolCall::from_openai).collect::<Result<_, _>>()?,
            Some(other) => return Err(format!("its tool_calls is {other}, not a list")),
        };
        if role != "assistant" && (reasoning.is_some() || !tool_calls.is_empty()) {
            return Err(format!("a {role} turn carries reasoning or tool calls, which only an assistant turn makes"));
        }
        Ok(Self { role, content, reasoning, tool_calls })
    }
}

fn shown(named: Option<&str>) -> String {
    // fallback: a name not given is shown as absent.
    named.map_or("absent".to_owned(), |name| format!("{name:?}"))
}

impl TryFrom<Value> for OwnedTurn {
    type Error = String;
    fn try_from(value: Value) -> Result<Self, String> {
        Self::read(&value, "role", "content")
    }
}

/// Whether a supervised run learns an assistant turn's reasoning
/// (`--reasoning-loss`): `keep` makes its tokens targets like the rest of
/// the turn; `mask` reads them as context, the markers around them still
/// targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, FromData)]
#[data(try_from = "String")]
pub enum ReasoningLoss {
    #[default]
    Keep,
    Mask,
}

impl ReasoningLoss {
    pub fn parse(value: &str) -> wisent_errors::Fallible<Self> {
        match value {
            "keep" => Ok(Self::Keep),
            "mask" => Ok(Self::Mask),
            _ => Err(crate::failures::refuse(
                &crate::failures::chat::REASONING_LOSS_UNKNOWN,
                &[("value", &format!("{value:?}"))],
            )),
        }
    }

    /// The word `--reasoning-loss` takes.
    pub fn name(self) -> &'static str {
        match self {
            Self::Keep => "keep",
            Self::Mask => "mask",
        }
    }
}

impl TryFrom<String> for ReasoningLoss {
    type Error = wisent_errors::Fault;
    fn try_from(value: String) -> wisent_errors::Fallible<Self> {
        Self::parse(&value)
    }
}

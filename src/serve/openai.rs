//! The OpenAI-style requests `ster serve` reads: a chat completion
//! request's `messages` — text, images and earlier tool calls — or a text
//! completion request's `prompt`, and the fields both take: sampling,
//! `n`, `stop`, `stream`, `tools`, `logprobs`, and Ster's own `steering`.
//!
//! A field this server cannot honour is refused by name rather than
//! ignored: an answer sampled without what it asked for would look like an
//! answer to the request and not be one.

use std::sync::Arc;

use dane::{Map, Value};

use crate::chat::ToolCall;
use crate::model::Scope;
use crate::runtime::grammar::{self, Pattern};
use crate::runtime::{LogitBias, Shape, Shaping, StrengthSpec, parse_scope};

use crate::failures::{
    refuse,
    runtime::serve::{FIELD_UNSUPPORTED, REQUEST_UNREADABLE},
};

use super::http::Answer;

/// Where a request was sent, which decides its prompt and its answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Route {
    Chat,
    Text,
}

impl Route {
    pub(super) fn path(self) -> &'static str {
        match self {
            Self::Chat => "/v1/chat/completions",
            Self::Text => "/v1/completions",
        }
    }

    fn required(self) -> &'static str {
        match self {
            Self::Chat => "\"messages\": [{\"role\": ..., \"content\": ...}, ...]",
            Self::Text => "\"prompt\": text",
        }
    }
}

/// One message of a conversation: its role and text, an assistant turn's
/// reasoning and the tool calls it made, and the images a turn shows, by
/// address.
#[derive(Debug, Clone)]
pub(super) struct Turn {
    pub(super) role: String,
    pub(super) content: String,
    pub(super) reasoning: Option<String>,
    pub(super) calls: Vec<ToolCall>,
    pub(super) images: Vec<String>,
}

/// What to sample: a conversation, or a text to continue.
#[derive(Debug, Clone)]
pub(super) enum Prompt {
    Chat(Vec<Turn>),
    Text(String),
}

/// One request, read.
#[derive(Debug, Clone)]
pub(super) struct Call {
    pub(super) route: Route,
    pub(super) prompt: Prompt,
    pub(super) max_tokens: Option<usize>,
    pub(super) temperature: Option<f64>,
    pub(super) top_p: Option<f64>,
    pub(super) seed: Option<u64>,
    /// How many completions, `n`, each from its own seed.
    pub(super) choices: Option<usize>,
    /// Texts any of which ends a completion, cut from its text.
    pub(super) stops: Vec<String>,
    /// Whether the answer is streamed as server-sent events, and whether
    /// the stream ends with a usage chunk (`stream_options.include_usage`).
    pub(super) stream: bool,
    pub(super) usage_chunk: bool,
    /// The functions a chat request declares, as OpenAI lists them, unless
    /// `tool_choice` turns them off.
    pub(super) tools: Option<Value>,
    /// How many of the most likely tokens each drawn token reports with
    /// its own log-probability, when the request asks for log-probabilities.
    pub(super) logprobs: Option<usize>,
    /// The steering this request is sampled under, in place of the
    /// server's; `None` takes the server's.
    pub(super) steering: Option<SteeringCall>,
    /// `top_k`, `min_p`, `repetition_penalty`, `frequency_penalty` and
    /// `presence_penalty`: what shapes the logits beside the temperature.
    pub(super) shaping: Shaping,
    /// `logit_bias`: a number added to each named token's logit.
    pub(super) bias: Option<LogitBias>,
    /// Ster's `monitor`: the artifact whose direction at a layer every
    /// answer token is read along, as the model read it.
    pub(super) monitor: Option<(String, usize)>,
    /// What every choice may say: `response_format`'s JSON schema, any JSON
    /// object, or Ster's pattern, or the call a forcing `tool_choice` makes,
    /// compiled.
    pub(super) grammar: Option<Arc<Pattern>>,
    /// `model`: a served adapter's name chooses it; anything else, absent
    /// included, samples the model as loaded, as before adapters were served.
    pub(super) model: Option<String>,
}

/// A request's own steering, as its `steering` object names it: artifacts
/// added each at its strength, artifacts written out, the passes steered,
/// and the condition it applies under.
#[derive(Debug, Clone)]
pub(super) struct SteeringCall {
    pub(super) vectors: Vec<(String, StrengthSpec)>,
    pub(super) ablate: Vec<String>,
    pub(super) ablate_everywhere: Vec<String>,
    pub(super) scope: Scope,
    pub(super) condition: Option<ConditionCall>,
}

/// The condition of a request's steering.
#[derive(Debug, Clone)]
pub(super) struct ConditionCall {
    pub(super) vector: String,
    pub(super) layer: usize,
    pub(super) threshold: f64,
    pub(super) below: bool,
}

/// The most alternatives a chat token and a text token report, as
/// OpenAI bounds `top_logprobs` and `logprobs`.
const CHAT_TOP_LOGPROBS: u64 = 20;
const TEXT_LOGPROBS: u64 = 5;

/// Fields that ask for something this server does not do, and what each
/// asks for.
const UNSUPPORTED: [(&str, &str); 2] = [
    ("echo", "the prompt repeated in the answer"),
    ("suffix", "text inserted before a suffix"),
];

/// Reads a request `body` sent to `route`.
pub(super) fn read(route: Route, body: &[u8]) -> Result<Call, Answer> {
    let unreadable = |error: String| {
        Answer::refused(
            refuse(
                &REQUEST_UNREADABLE,
                &[
                    ("route", route.path()),
                    ("error", &error),
                    ("bytes", &body.len().to_string()),
                    ("required", route.required()),
                ],
            ),
            Answer::BAD_REQUEST,
        )
    };
    let value: Value = dane::from_slice(body).map_err(|error| unreadable(error.to_string()))?;
    let Value::Object(fields) = value else {
        return Err(unreadable(format!("the body is {value}, not an object")));
    };
    for (field, what) in UNSUPPORTED {
        if asks(fields.get(field)) {
            return Err(unsupported(route, field, what, &fields[field]));
        }
    }
    let prompt = match route {
        Route::Chat => Prompt::Chat(messages(route, &fields).map_err(unreadable)?),
        Route::Text => Prompt::Text(text(route, &fields).map_err(unreadable)?),
    };
    let count = |field: &str| -> Result<Option<u64>, Answer> {
        match fields.get(field) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => value
                .as_u64()
                .map(Some)
                .ok_or_else(|| unreadable(format!("{field} is {value}, not a whole number of at least zero"))),
        }
    };
    let number = |field: &str| -> Result<Option<f64>, Answer> {
        match fields.get(field) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => value
                .as_f64()
                .map(Some)
                .ok_or_else(|| unreadable(format!("{field} is {value}, not a number"))),
        }
    };
    // `max_completion_tokens` is the newer name OpenAI gives `max_tokens`.
    let max_tokens = match count("max_completion_tokens")? {
        Some(tokens) => Some(tokens),
        None => count("max_tokens")?,
    };
    let choices = count("n")?.map(|choices| choices as usize);
    if choices.is_some_and(|choices| choices == 0) {
        return Err(unreadable("n is 0, and a request asks for at least one completion".to_owned()));
    }
    let stream = asks(fields.get("stream"));
    let usage_chunk = fields
        .get("stream_options")
        .and_then(|options| options.get("include_usage"))
        .is_some_and(|include| include == &Value::Bool(true));
    // Tool calls are read back by the chat format's own parser
    // (docs/guide/models/chat-format.md); a text completion has no turn to
    // carry them in.
    let (tools, forced) = tools(route, &fields)?;
    if let (Route::Text, Some(tools)) = (route, &tools) {
        return Err(unsupported(route, "tools", "tool calls outside a chat turn", tools));
    }
    let monitor = match fields.get("monitor") {
        None | Some(Value::Null) => None,
        Some(value) if stream => return Err(unsupported(route, "monitor", "a monitor of a streamed answer, which is read once the answer is whole", value)),
        Some(value) => {
            let vector = value.get("vector").and_then(Value::as_str).filter(|vector| !vector.is_empty());
            let layer = value.get("layer").and_then(Value::as_u64);
            match (vector, layer) {
                (Some(vector), Some(layer)) => Some((vector.to_owned(), layer as usize)),
                _ => return Err(unreadable(format!("monitor is {value}, not {{\"vector\": path, \"layer\": n}}"))),
            }
        }
    };
    let shape = match (response_format(&fields).map_err(unreadable)?, forced) {
        (Some(_), Some(_)) => {
            return Err(unreadable("response_format and a forcing tool_choice both say what the answer is, and an answer is one or the other".to_owned()));
        }
        (asked, forced) => asked.or(forced),
    };
    let grammar = shape
        .as_ref()
        .map(Shape::compile)
        .transpose()
        .map_err(|fault| Answer::refused(fault, Answer::BAD_REQUEST))?;
    Ok(Call {
        route,
        prompt,
        max_tokens: max_tokens.map(|tokens| tokens as usize),
        temperature: number("temperature")?,
        top_p: number("top_p")?,
        seed: count("seed")?,
        choices,
        stops: stops(&fields).map_err(unreadable)?,
        stream,
        usage_chunk,
        tools,
        logprobs: logprobs(route, &fields).map_err(unreadable)?,
        steering: steering(&fields).map_err(|why| match why {
            Unread::Text(text) => unreadable(text),
            Unread::Refused(fault) => Answer::refused(fault, Answer::BAD_REQUEST),
        })?,
        shaping: Shaping {
            top_k: count("top_k")?.map(|k| k as usize),
            min_p: number("min_p")?,
            repetition_penalty: number("repetition_penalty")?.map(|penalty| penalty as f32),
            // fallback: an absent frequency or presence penalty is zero, as OpenAI's is.
            frequency_penalty: number("frequency_penalty")?.unwrap_or_default() as f32,
            presence_penalty: number("presence_penalty")?.unwrap_or_default() as f32,
        },
        bias: logit_bias(&fields).map_err(unreadable)?,
        monitor,
        grammar,
        model: fields.get("model").and_then(Value::as_str).map(str::to_owned),
    })
}

mod fields;
mod turns;

use fields::{Unread, asks, logit_bias, logprobs, steering, stops};
use turns::{messages, response_format, text, tools};

fn unsupported(route: Route, field: &str, what: &str, value: &Value) -> Answer {
    Answer::refused(unsupported_refusal(route, field, what, value), Answer::BAD_REQUEST)
}

/// The refusal of `field`, which asks for `what` this server cannot give.
pub(super) fn unsupported_refusal(route: Route, field: &str, what: &str, value: &Value) -> wisent_errors::Fault {
    refuse(
        &FIELD_UNSUPPORTED,
        &[
            ("route", route.path()),
            ("field", field),
            ("what", what),
            ("value", &value.to_string()),
        ],
    )
}

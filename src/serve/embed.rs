//! `/v1/embeddings`: each input text's embedding, as OpenAI shapes the
//! answer — the unit-length mean of the text's states after the final norm,
//! or after the decoder layer Ster's own `layer` field names — answered on
//! the engine's thread between two steps, through the served weights.

use wisent_errors::Fallible as Result;
use dane::{Value, json};

use crate::Runtime;

use super::http::Answer;
use super::rl::fit;

pub(super) const EMBEDDINGS: &str = "/v1/embeddings";

/// An embeddings request: the texts, and the layer read, when not the
/// final norm.
#[derive(Debug, Clone)]
pub(super) struct EmbedCall {
    pub(super) inputs: Vec<String>,
    pub(super) layer: Option<usize>,
}

/// A `/v1/embeddings` body: `input`, one text or a list of texts, none
/// empty, and Ster's `layer`.
pub(super) fn read(body: &[u8]) -> Result<EmbedCall, Answer> {
    let unreadable = |error: String| super::rl::unreadable(EMBEDDINGS, "\"input\": text or [text, ...]", body.len(), error);
    let value: Value = dane::from_slice(body).map_err(|error| unreadable(error.to_string()))?;
    let Value::Object(fields) = value else {
        return Err(unreadable(format!("the body is {value}, not an object")));
    };
    let inputs = match fields.get("input") {
        Some(Value::String(text)) => vec![text.clone()],
        Some(Value::Array(texts)) if !texts.is_empty() => texts
            .iter()
            .map(|text| text.as_str().map(str::to_owned))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| unreadable("input holds an entry that is not a text".to_owned()))?,
        Some(Value::Array(_)) => return Err(unreadable("input is an empty list".to_owned())),
        _ => return Err(unreadable(format!("{EMBEDDINGS} names no input text"))),
    };
    if let Some(index) = inputs.iter().position(String::is_empty) {
        return Err(unreadable(format!("input {index} is an empty text, which has no state to average")));
    }
    let layer = match fields.get("layer") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value
                .as_u64()
                .ok_or_else(|| unreadable(format!("layer is {value}, not a whole number of at least zero")))?
                as usize,
        ),
    };
    Ok(EmbedCall { inputs, layer })
}

/// The answer to `call` under policy `version`: one embedding per input,
/// in order, and the tokens read.
pub(super) fn embedded(runtime: &Runtime, call: &EmbedCall, version: u64) -> Result<Value> {
    let mut data = Vec::with_capacity(call.inputs.len());
    let mut tokens = 0;
    for (index, input) in call.inputs.iter().enumerate() {
        let ids = runtime.encode(input)?;
        fit(runtime, EMBEDDINGS, &format!("input {index}"), &ids)?;
        tokens += ids.len();
        let embedding = runtime.embedding(&ids, call.layer)?;
        data.push(json!({"object": "embedding", "index": index, "embedding": embedding}));
    }
    Ok(json!({
        "object": "list",
        "model": runtime.model_id,
        "policy_version": version,
        "data": data,
        "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
    }))
}

//! The fields of a request that shape its sampling — `logit_bias`,
//! `logprobs`, `stop` — and Ster's own `steering`.

use super::*;

/// The most a `logit_bias` entry adds or takes away, as OpenAI bounds it.
const BIAS_BOUND: f64 = 100.0;

/// `logit_bias`: an object from token ids, written as text as OpenAI writes
/// them, to a number from -100 to 100; absent or null biases nothing.
pub(super) fn logit_bias(fields: &Map<String, Value>) -> Result<Option<LogitBias>, String> {
    let entries = match fields.get("logit_bias") {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Object(entries)) => entries,
        Some(other) => return Err(format!("logit_bias is {other}, not an object from token ids to numbers")),
    };
    let mut bias = std::collections::BTreeMap::new();
    for (token, value) in entries.iter() {
        let id = token
            .parse::<u32>()
            // discarded: the error names the token, all the parse knew
            .map_err(|_| format!("logit_bias names {token:?}, which is not a token id"))?;
        let amount = value
            .as_f64()
            .filter(|amount| amount.is_finite() && amount.abs() <= BIAS_BOUND)
            .ok_or_else(|| format!("logit_bias gives token {id} {value}, not a number from -{BIAS_BOUND} to {BIAS_BOUND}"))?;
        bias.insert(id, amount as f32);
    }
    Ok(Some(std::sync::Arc::new(bias)))
}

/// Why a part of a request could not be read: a sentence of what it
/// holds, or a declared refusal of one of its values.
pub(super) enum Unread {
    Text(String),
    Refused(wisent_errors::Fault),
}

/// How many alternatives each drawn token reports, when the request asks
/// for log-probabilities: a chat request's `logprobs: true` with its
/// `top_logprobs` (none without it), a text request's `logprobs` count.
pub(super) fn logprobs(route: Route, fields: &Map<String, Value>) -> Result<Option<usize>, String> {
    match route {
        Route::Chat => {
            let asked = match fields.get("logprobs") {
                None | Some(Value::Null) | Some(Value::Bool(false)) => false,
                Some(Value::Bool(true)) => true,
                Some(other) => return Err(format!("logprobs is {other}, not true or false")),
            };
            let top = match fields.get("top_logprobs") {
                None | Some(Value::Null) => None,
                Some(value) => match value.as_u64() {
                    Some(top) if top <= CHAT_TOP_LOGPROBS => Some(top as usize),
                    _ => return Err(format!("top_logprobs is {value}, not a whole number from 0 to {CHAT_TOP_LOGPROBS}")),
                },
            };
            match (asked, top) {
                // fallback: logprobs asked with no top_logprobs return 0 alternatives, as OpenAI's API defaults
                (true, top) => Ok(Some(top.unwrap_or_default())),
                (false, None) => Ok(None),
                (false, Some(top)) => Err(format!("top_logprobs is {top}, and it is read only with logprobs: true")),
            }
        }
        Route::Text => match fields.get("logprobs") {
            None | Some(Value::Null) => Ok(None),
            Some(value) => match value.as_u64() {
                Some(top) if top <= TEXT_LOGPROBS => Ok(Some(top as usize)),
                _ => Err(format!("logprobs is {value}, not a whole number from 0 to {TEXT_LOGPROBS}")),
            },
        },
    }
}

/// The request's own steering: `steering` absent or null takes the
/// server's, and an object — `{}` included, which steers nothing — is the
/// request's own.
pub(super) fn steering(fields: &Map<String, Value>) -> Result<Option<SteeringCall>, Unread> {
    let object = match fields.get("steering") {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Object(object)) => object,
        Some(other) => return Err(Unread::Text(format!("steering is {other}, not an object"))),
    };
    let paths = |field: &str| -> Result<Vec<String>, Unread> {
        match object.get(field) {
            None | Some(Value::Null) => Ok(Vec::new()),
            Some(Value::Array(items)) => items
                .iter()
                .map(|item| item.as_str().filter(|path| !path.is_empty()).map(str::to_owned))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| Unread::Text(format!("steering.{field} holds an entry that is not the path of a steering artifact"))),
            Some(other) => Err(Unread::Text(format!("steering.{field} is {other}, not a list of paths"))),
        }
    };
    let vectors = match object.get("vectors") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => items
            .iter()
            .enumerate()
            .map(|(index, item)| vector(index, item))
            .collect::<Result<Vec<_>, _>>()?,
        Some(other) => return Err(Unread::Text(format!("steering.vectors is {other}, not a list"))),
    };
    let scope = match object.get("steer_positions") {
        None | Some(Value::Null) => Scope::All,
        Some(Value::String(given)) => parse_scope(given).map_err(Unread::Refused)?,
        Some(other) => return Err(Unread::Text(format!("steering.steer_positions is {other}, not a text"))),
    };
    let condition = match object.get("condition") {
        None | Some(Value::Null) => None,
        Some(condition) => {
            let unread = || {
                Unread::Text(format!(
                    "steering.condition is {condition}, not {{\"vector\": path, \"layer\": n, \"threshold\": number, \"below\": true or false}}"
                ))
            };
            let below = match condition.get("below") {
                None | Some(Value::Null) | Some(Value::Bool(false)) => false,
                Some(Value::Bool(true)) => true,
                Some(_) => return Err(unread()),
            };
            Some(ConditionCall {
                vector: condition.get("vector").and_then(Value::as_str).ok_or_else(unread)?.to_owned(),
                layer: condition.get("layer").and_then(Value::as_u64).ok_or_else(unread)? as usize,
                threshold: condition.get("threshold").and_then(Value::as_f64).ok_or_else(unread)?,
                below,
            })
        }
    };
    Ok(Some(SteeringCall {
        vectors,
        ablate: paths("ablate")?,
        ablate_everywhere: paths("ablate_everywhere")?,
        scope,
        condition,
    }))
}

/// Entry `index` of `steering.vectors`: an artifact's path with exactly one
/// of `strength`, one number, and `layer_strengths`, a number per layer.
fn vector(index: usize, item: &Value) -> Result<(String, StrengthSpec), Unread> {
    let unread = || {
        Unread::Text(format!(
            "steering.vectors[{index}] is {item}, not {{\"vector\": path, \"strength\": number}} or {{\"vector\": path, \"layer_strengths\": {{\"layer\": number}}}}"
        ))
    };
    let path = item.get("vector").and_then(Value::as_str).filter(|path| !path.is_empty()).ok_or_else(unread)?;
    let strength = match (item.get("strength"), item.get("layer_strengths")) {
        (Some(strength), None) => StrengthSpec::Uniform(strength.as_f64().ok_or_else(unread)?),
        (None, Some(Value::Object(layers))) if !layers.is_empty() => {
            let spelled = layers
                .iter()
                .map(|(layer, strength)| strength.as_f64().map(|strength| format!("{layer}:{strength}")))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(unread)?;
            StrengthSpec::parse(&spelled.join(",")).map_err(Unread::Refused)?
        }
        _ => return Err(unread()),
    };
    Ok((path.to_owned(), strength))
}

/// Whether a field asks for anything: present, and neither null, false
/// nor an empty list.
pub(super) fn asks(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::Array(items)) => !items.is_empty(),
        Some(_) => true,
    }
}

/// `stop`: one text, or a list of texts, none empty.
pub(super) fn stops(fields: &Map<String, Value>) -> Result<Vec<String>, String> {
    let stops = match fields.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(stop)) => vec![stop.clone()],
        Some(Value::Array(stops)) => stops
            .iter()
            .map(|stop| stop.as_str().map(str::to_owned))
            .collect::<Option<Vec<String>>>()
            .ok_or_else(|| format!("stop is {}, not a text or a list of texts", fields["stop"]))?,
        Some(other) => return Err(format!("stop is {other}, not a text or a list of texts")),
    };
    if stops.iter().any(String::is_empty) {
        return Err("stop holds an empty text, which every completion would hold before its first token".to_owned());
    }
    Ok(stops)
}

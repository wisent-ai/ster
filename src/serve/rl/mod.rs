//! The token-level routes distributed RL trains through: `/v1/ster/sample`
//! draws continuations of a prompt of token ids and answers each token's
//! log-probability at the temperature it was drawn at, `/v1/ster/score`
//! answers the log-probabilities of given sequences, and
//! `/v1/ster/weights` replaces the served weights between steps under a
//! new policy version, which every answer reports.
//!
//! The requests are read here, on the connection's thread; their token ids
//! are checked against the model on the engine's ([`fit`]).

mod auth;
mod sample;
mod score;

use dane::{Map, Value};

use crate::failures::{
    refuse,
    runtime::serve::{FIELD_UNSUPPORTED, REQUEST_UNREADABLE},
};

use super::Replacement;
use super::http::Answer;
pub(super) use auth::authorized;
pub(super) use sample::{sampled, submitted};
pub(super) use score::{fit, scored};

pub(super) const SAMPLE: &str = "/v1/ster/sample";
pub(super) const SCORE: &str = "/v1/ster/score";
pub(super) const WEIGHTS: &str = "/v1/ster/weights";

/// A sample request: continuations of `tokens`, each drawn from the whole
/// distribution at its temperature.
#[derive(Debug, Clone)]
pub(in crate::serve) struct SampleCall {
    pub(in crate::serve) tokens: Vec<u32>,
    pub(in crate::serve) choices: usize,
    pub(in crate::serve) max_tokens: Option<usize>,
    pub(in crate::serve) temperature: Option<f64>,
    pub(in crate::serve) seed: Option<u64>,
}

/// One sequence to score from position `from` on.
#[derive(Debug, Clone)]
pub(in crate::serve) struct Sequence {
    pub(in crate::serve) tokens: Vec<u32>,
    pub(in crate::serve) from: usize,
}

/// A score request: sequences, and the temperature their log-probs are
/// read at.
#[derive(Debug, Clone)]
pub(in crate::serve) struct ScoreCall {
    pub(in crate::serve) sequences: Vec<Sequence>,
    pub(in crate::serve) temperature: f64,
}

/// A weights request: what to load, and the policy version it becomes.
#[derive(Debug, Clone)]
pub(in crate::serve) struct WeightsCall {
    pub(in crate::serve) replacement: Replacement,
    pub(in crate::serve) version: u64,
}

/// A request body read as a JSON object, with the route it was sent to
/// for its refusals.
struct Body {
    route: &'static str,
    required: &'static str,
    bytes: usize,
    fields: Map<String, Value>,
}

impl Body {
    fn read(route: &'static str, required: &'static str, body: &[u8]) -> Result<Self, Answer> {
        let mut read = Self { route, required, bytes: body.len(), fields: Map::new() };
        let value: Value = dane::from_slice(body).map_err(|error| read.unreadable(error.to_string()))?;
        let Value::Object(fields) = value else {
            return Err(read.unreadable(format!("the body is {value}, not an object")));
        };
        read.fields = fields;
        Ok(read)
    }

    fn unreadable(&self, error: String) -> Answer {
        Answer::refused(
            refuse(
                &REQUEST_UNREADABLE,
                &[
                    ("route", self.route),
                    ("error", &error),
                    ("bytes", &self.bytes.to_string()),
                    ("required", self.required),
                ],
            ),
            Answer::BAD_REQUEST,
        )
    }

    /// Refuses `field` when the request asks for it — gives it as anything
    /// but null or false: it asks for `what`.
    fn refuse_field(&self, field: &str, what: &str) -> Result<(), Answer> {
        match self.fields.get(field) {
            None | Some(Value::Null) | Some(Value::Bool(false)) => Ok(()),
            Some(value) => Err(Answer::refused(
                refuse(
                    &FIELD_UNSUPPORTED,
                    &[("route", self.route), ("field", field), ("what", what), ("value", &value.to_string())],
                ),
                Answer::BAD_REQUEST,
            )),
        }
    }

    fn count(&self, field: &str) -> Result<Option<u64>, Answer> {
        match self.fields.get(field) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => value
                .as_u64()
                .map(Some)
                .ok_or_else(|| self.unreadable(format!("{field} is {value}, not a whole number of at least zero"))),
        }
    }

    fn number(&self, field: &str) -> Result<Option<f64>, Answer> {
        match self.fields.get(field) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => value
                .as_f64()
                .map(Some)
                .ok_or_else(|| self.unreadable(format!("{field} is {value}, not a number"))),
        }
    }

    fn text(&self, field: &str) -> Result<Option<String>, Answer> {
        match self.fields.get(field) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(text)) => Ok(Some(text.clone())),
            Some(value) => Err(self.unreadable(format!("{field} is {value}, not a text"))),
        }
    }

    /// `value`, named `place`, as a non-empty list of token ids.
    fn tokens(&self, place: &str, value: Option<&Value>) -> Result<Vec<u32>, Answer> {
        let Some(Value::Array(ids)) = value else {
            return Err(self.unreadable(format!("{place} is not a list of token ids")));
        };
        if ids.is_empty() {
            return Err(self.unreadable(format!("{place} is an empty list, and a pass reads at least one token")));
        }
        ids.iter()
            // discarded: an id past u32 is none
            .map(|id| id.as_u64().and_then(|id| u32::try_from(id).ok()))
            .collect::<Option<Vec<u32>>>()
            .ok_or_else(|| self.unreadable(format!("{place} holds an entry that is not a token id")))
    }
}

/// The refusal of a body of `bytes` sent to `route` that is not what the
/// route takes, `required` naming what it does.
pub(super) fn unreadable(route: &str, required: &str, bytes: usize, error: String) -> Answer {
    Answer::refused(
        refuse(
            &REQUEST_UNREADABLE,
            &[("route", route), ("error", &error), ("bytes", &bytes.to_string()), ("required", required)],
        ),
        Answer::BAD_REQUEST,
    )
}

/// A `/v1/ster/sample` body.
pub(super) fn sample(body: &[u8]) -> Result<SampleCall, Answer> {
    let body = Body::read(SAMPLE, "\"tokens\": [token id, ...]", body)?;
    // The log-probs answered are of the whole distribution at the
    // temperature; a nucleus cut or a stop text would answer tokens those
    // log-probs do not describe.
    body.refuse_field("top_p", "a nucleus cut the answered log-probabilities would not describe")?;
    body.refuse_field("stop", "continuations cut at a text, which token-level sampling does not do")?;
    body.refuse_field("stream", "a streamed answer, which a sample request is not: it answers each continuation whole")?;
    let tokens = body.tokens("tokens", body.fields.get("tokens"))?;
    // fallback: a request that names no n asks for one continuation.
    let choices = body.count("n")?.map_or(Ok(1), |choices| match choices {
        0 => Err(body.unreadable("n is 0, and a request asks for at least one continuation".to_owned())),
        choices => Ok(choices as usize),
    })?;
    Ok(SampleCall {
        tokens,
        choices,
        max_tokens: body.count("max_tokens")?.map(|tokens| tokens as usize),
        temperature: body.number("temperature")?,
        seed: body.count("seed")?,
    })
}

/// A `/v1/ster/score` body.
pub(super) fn score(body: &[u8]) -> Result<ScoreCall, Answer> {
    let body = Body::read(SCORE, "\"sequences\": [{\"tokens\": [...], \"from\": n}, ...], \"temperature\": t", body)?;
    let temperature = match body.number("temperature")? {
        Some(temperature) if temperature > 0.0 => temperature,
        Some(temperature) => {
            return Err(body.unreadable(format!(
                "temperature is {temperature}, and a log-probability is read from a distribution divided by a temperature above zero"
            )));
        }
        None => return Err(body.unreadable("temperature is absent; give the temperature the sequences were drawn at".to_owned())),
    };
    let Some(Value::Array(listed)) = body.fields.get("sequences") else {
        return Err(body.unreadable("sequences is not a list".to_owned()));
    };
    if listed.is_empty() {
        return Err(body.unreadable("sequences is an empty list".to_owned()));
    }
    let mut sequences = Vec::with_capacity(listed.len());
    for (index, sequence) in listed.iter().enumerate() {
        let place = format!("sequences[{index}].tokens");
        let tokens = body.tokens(&place, sequence.get("tokens"))?;
        let from = sequence.get("from").and_then(Value::as_u64).map(|from| from as usize);
        let Some(from) = from.filter(|&from| from >= 1 && from < tokens.len()) else {
            return Err(body.unreadable(format!(
                "sequences[{index}].from is {}, and it must be a position from 1 to {}, one before the last token: the first token scored follows at least one",
                // fallback: a sequence with no from is said to give null.
                sequence.get("from").unwrap_or(&Value::Null),
                tokens.len() - 1
            )));
        };
        sequences.push(Sequence { tokens, from });
    }
    Ok(ScoreCall { sequences, temperature })
}

/// A `/v1/ster/weights` body.
pub(super) fn weights(body: &[u8]) -> Result<WeightsCall, Answer> {
    let body = Body::read(WEIGHTS, "\"version\": n, and \"model\" or \"adapter\" paths", body)?;
    let Some(version) = body.count("version")? else {
        return Err(body.unreadable("version is absent; give the policy version the weights become".to_owned()));
    };
    let replacement = Replacement {
        model: body.text("model")?,
        adapter: body.text("adapter")?.map(Into::into),
    };
    if replacement.model.is_none() && replacement.adapter.is_none() {
        return Err(body.unreadable("it names neither a model nor an adapter, so there are no weights to load".to_owned()));
    }
    Ok(WeightsCall { replacement, version })
}

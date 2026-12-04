//! The answers `ster serve` writes, as OpenAI shapes them: a whole
//! completion, a streamed chunk, and the usage that closes a stream —
//! each naming the policy version that sampled it and the steering it was
//! sampled under — the log-probabilities a request asked for, and the
//! answer to a weights swap.

pub(super) mod stream;
pub(super) mod turn;

use wisent_errors::Fallible as Result;
use dane::{Value, json};

use crate::runtime::{Finish, Reported, Runtime};

use super::openai::Route;

/// One sampled choice: its text, why it stopped, and how many tokens it
/// took; a chat choice also as the chat format's parts; and its tokens'
/// log-probabilities when the request asked for them.
pub(super) struct Choice {
    pub(super) text: String,
    pub(super) finish: &'static str,
    pub(super) tokens: usize,
    pub(super) spoken: Option<turn::Spoken>,
    pub(super) logprobs: Option<Value>,
    /// The choice's tokens' scores along the monitored direction, when the
    /// request asked for a monitor.
    pub(super) monitor: Option<Value>,
}

/// What every answer to one request names: its id, when it was made, the
/// model that made it, the policy version of its weights, and the steering
/// it was sampled under, when any was asked of it.
pub(super) struct Header<'a> {
    pub(super) route: Route,
    pub(super) id: usize,
    pub(super) created: u64,
    pub(super) model: &'a str,
    pub(super) version: u64,
    pub(super) steering: Option<&'a Value>,
}

impl Header<'_> {
    /// The answer's id, which its tool calls' ids extend.
    pub(super) fn id(&self) -> String {
        match self.route {
            Route::Chat => format!("chatcmpl-{}", self.id),
            Route::Text => format!("cmpl-{}", self.id),
        }
    }

    fn object(&self, streamed: bool) -> &'static str {
        match (self.route, streamed) {
            (Route::Chat, false) => "chat.completion",
            (Route::Chat, true) => "chat.completion.chunk",
            (Route::Text, _) => "text_completion",
        }
    }

    /// The fields every answer and chunk of the request opens with.
    fn opened(&self, streamed: bool) -> Value {
        let mut opened = json!({
            "id": self.id(),
            "object": self.object(streamed),
            "created": self.created,
            "model": self.model,
            "policy_version": self.version,
        });
        if let Some(steering) = self.steering {
            opened["steering"] = steering.clone();
        }
        opened
    }
}

/// OpenAI's `finish_reason` for why a continuation ended.
pub(super) fn finish_reason(finish: Finish) -> &'static str {
    match finish {
        Finish::End | Finish::Stop => "stop",
        Finish::Length => "length",
    }
}

/// `reported`, the log-probabilities of a run of drawn tokens, as OpenAI
/// answers them on `route`: a chat choice's `{"content": [{token, logprob,
/// bytes, top_logprobs}]}`, a text choice's `tokens`, `token_logprobs`,
/// `top_logprobs` (each alternative's text to its log-probability) and
/// `text_offset`, counted from `offset` bytes into the choice's text — and
/// the offset after the run's last token, where the next run counts from.
pub(super) fn logprobs(runtime: &Runtime, route: Route, reported: &[Reported], offset: usize) -> Result<(Value, usize)> {
    let entry = |id: u32, logprob: f32| -> Result<Value> {
        let piece = runtime.piece(id)?;
        let bytes: Vec<u8> = piece.as_bytes().to_vec();
        Ok(json!({"token": piece, "logprob": logprob, "bytes": bytes}))
    };
    match route {
        Route::Chat => {
            let content = reported
                .iter()
                .map(|report| {
                    let mut drawn = entry(report.token, report.logprob)?;
                    let top = report
                        .top
                        .iter()
                        .map(|(id, logprob)| entry(*id, *logprob))
                        .collect::<Result<Vec<_>>>()?;
                    drawn["top_logprobs"] = Value::from(top);
                    Ok(drawn)
                })
                .collect::<Result<Vec<_>>>()?;
            let end = offset + reported.iter().map(|report| runtime.piece(report.token).map(|piece| piece.len())).sum::<Result<usize>>()?;
            Ok((json!({"content": content}), end))
        }
        Route::Text => {
            let mut tokens = Vec::with_capacity(reported.len());
            let mut token_logprobs = Vec::with_capacity(reported.len());
            let mut top_logprobs = Vec::with_capacity(reported.len());
            let mut text_offset = Vec::with_capacity(reported.len());
            let mut at = offset;
            for report in reported {
                let piece = runtime.piece(report.token)?;
                text_offset.push(at);
                at += piece.len();
                tokens.push(piece);
                token_logprobs.push(report.logprob);
                let mut alternatives = dane::Map::new();
                for (id, logprob) in &report.top {
                    alternatives.insert(runtime.piece(*id)?, Value::from(*logprob));
                }
                top_logprobs.push(Value::Object(alternatives));
            }
            Ok((
                json!({
                    "tokens": tokens,
                    "token_logprobs": token_logprobs,
                    "top_logprobs": top_logprobs,
                    "text_offset": text_offset,
                }),
                at,
            ))
        }
    }
}

/// The token counts of one request's answer.
fn usage(prompt_tokens: usize, completion_tokens: usize) -> Value {
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    })
}

/// The whole answer to a request.
pub(super) fn answered(header: &Header<'_>, prompt_tokens: usize, choices: &[Choice]) -> Value {
    let completion_tokens: usize = choices.iter().map(|choice| choice.tokens).sum();
    let listed: Vec<Value> = choices
        .iter()
        .enumerate()
        .map(|(index, choice)| {
            // fallback: a choice with no logprobs states null, as OpenAI's API answers
            let logprobs = choice.logprobs.clone().unwrap_or(Value::Null);
            let mut listed = match header.route {
                Route::Chat => json!({
                    "index": index,
                    "message": match &choice.spoken {
                        Some(spoken) => turn::message(spoken, &header.id(), index),
                        None => json!({"role": "assistant", "content": choice.text}),
                    },
                    "logprobs": logprobs,
                    "finish_reason": choice.finish,
                }),
                Route::Text => json!({
                    "index": index,
                    "text": choice.text,
                    "logprobs": logprobs,
                    "finish_reason": choice.finish,
                }),
            };
            if let Some(monitor) = &choice.monitor {
                listed["monitor"] = monitor.clone();
            }
            listed
        })
        .collect();
    let mut answer = header.opened(false);
    answer["choices"] = Value::from(listed);
    answer["usage"] = usage(prompt_tokens, completion_tokens);
    answer
}

/// One streamed chat chunk: choice `index`'s `delta`
/// ([`turn::delta`]), the log-probabilities of the tokens it settled when
/// the request asked for them, and why it stopped on its last.
pub(super) fn chat_chunk(
    header: &Header<'_>,
    index: usize,
    delta: Value,
    logprobs: Option<Value>,
    finish: Option<&str>,
) -> Value {
    let mut chunk = header.opened(true);
    let mut choice = json!({"index": index, "delta": delta, "finish_reason": finish});
    if let Some(logprobs) = logprobs {
        choice["logprobs"] = logprobs;
    }
    chunk["choices"] = Value::from(vec![choice]);
    chunk
}

/// One streamed chunk: choice `index`'s new `text`, the role on a chat
/// choice's first chunk, the log-probabilities of the tokens it settled
/// when the request asked for them, and why it stopped on its last.
pub(super) fn chunk(
    header: &Header<'_>,
    index: usize,
    text: &str,
    first: bool,
    logprobs: Option<Value>,
    finish: Option<&str>,
) -> Value {
    let mut choice = match header.route {
        Route::Chat => {
            let mut delta = json!({"content": text});
            if first {
                delta["role"] = Value::from("assistant");
            }
            json!({"index": index, "delta": delta, "finish_reason": finish})
        }
        Route::Text => json!({"index": index, "text": text, "finish_reason": finish}),
    };
    if let Some(logprobs) = logprobs {
        choice["logprobs"] = logprobs;
    }
    let mut chunk = header.opened(true);
    chunk["choices"] = Value::from(vec![choice]);
    chunk
}

/// The chunk that closes a stream asked to include usage: no choice, the
/// token counts.
pub(super) fn usage_chunk(header: &Header<'_>, prompt_tokens: usize, completion_tokens: usize) -> Value {
    let mut chunk = header.opened(true);
    chunk["choices"] = json!([]);
    chunk["usage"] = usage(prompt_tokens, completion_tokens);
    chunk
}

/// The answer to a weights swap: the policy version the served weights
/// were, and the one they are now.
pub(super) fn swapped(model: &str, previous: u64, version: u64) -> Value {
    json!({
        "object": "ster.weights",
        "model": model,
        "previous_version": previous,
        "policy_version": version,
    })
}

/// The model list: the one model served, under the policy version of its
/// weights.
pub(super) fn models<'a>(model: &str, adapters: impl Iterator<Item = &'a str>, version: u64) -> Value {
    let mut data = vec![json!({"id": model, "object": "model", "owned_by": crate::own_id!(), "policy_version": version})];
    // Each served adapter is a model of its own, chosen by its name, over
    // the served weights.
    data.extend(adapters.map(|name| json!({"id": name, "object": "model", "owned_by": crate::own_id!(), "parent": model, "policy_version": version})));
    json!({"object": "list", "data": data})
}

//! A score request answered on the engine's thread, between two steps of
//! the engine, through the served weights; and the check every token id a
//! request sends passes before the model reads it.

use wisent_errors::Fallible as Result;
use dane::{Value, json};

use crate::Runtime;
use crate::failures::{refuse, runtime::serve::TOKENS_UNFIT};

use super::{SCORE, ScoreCall};

/// Refuses `tokens`, named `place` in a request to `route`, when an id is
/// past the model's vocabulary — an embedding row the model does not have
/// — or the sequence is longer than the model's context.
pub(in crate::serve) fn fit(runtime: &Runtime, route: &str, place: &str, tokens: &[u32]) -> Result<()> {
    let vocabulary = runtime.vocab_size();
    let context = runtime.context_length()?;
    let found = if let Some((position, id)) = tokens.iter().enumerate().find(|(_, id)| **id as usize >= vocabulary) {
        format!("holds id {id} at position {position}")
    } else if tokens.len() > context {
        format!("holds {} positions", tokens.len())
    } else {
        return Ok(());
    };
    Err(refuse(
        &TOKENS_UNFIT,
        &[
            ("route", route),
            ("place", place),
            ("found", &found),
            ("last", &(vocabulary - 1).to_string()),
            ("context", &context.to_string()),
        ],
    ))
}

/// The answer to `call`: each sequence's log-probs from its `from` on, at
/// the call's temperature, under policy `version`.
pub(in crate::serve) fn scored(runtime: &Runtime, call: &ScoreCall, version: u64) -> Result<Value> {
    let mut logprobs = Vec::with_capacity(call.sequences.len());
    for (index, sequence) in call.sequences.iter().enumerate() {
        fit(runtime, SCORE, &format!("sequences[{index}].tokens"), &sequence.tokens)?;
        logprobs.push(runtime.token_logprobs(&sequence.tokens, sequence.from, call.temperature)?);
    }
    Ok(json!({
        "object": "ster.score",
        "model": runtime.model_id,
        "policy_version": version,
        "logprobs": logprobs,
    }))
}

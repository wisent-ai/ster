//! A sample request in the engine — one submission per continuation, each
//! drawn from the whole distribution at its temperature — and its answer:
//! each continuation's token ids and the log-probability of each at that
//! temperature, under the policy version the engine sampled with.

use wisent_errors::Fallible as Result;
use dane::{Value, json};

use crate::runtime::{Engine, Finished, GenerationOptions, Runtime, Submission, Ticket};

use super::super::ServeOptions;
use super::super::admit::seed;
use super::super::reply::finish_reason;
use super::{SAMPLE, SampleCall, fit};

/// The prompt's length and a ticket per continuation of `call`.
pub(in crate::serve) fn submitted(
    runtime: &Runtime,
    engine: &mut Engine<'_>,
    call: &SampleCall,
    options: &ServeOptions,
    drawn: &mut u64,
) -> Result<(usize, Vec<Ticket>)> {
    fit(runtime, SAMPLE, "tokens", &call.tokens)?;
    let mut tickets = Vec::with_capacity(call.choices);
    for choice in 0..call.choices as u64 {
        // Never the server's --top-p: the log-probs answered are of the
        // whole distribution, so the draw is from the whole distribution.
        let generation = GenerationOptions {
            // fallback: a request that names no max_tokens or temperature is given the server's.
            max_new_tokens: call.max_tokens.unwrap_or(options.max_new_tokens),
            temperature: call.temperature.unwrap_or(options.temperature),
            top_p: None,
            seed: seed(call.seed, choice, options, drawn),
            // The RL routes score exactly the distribution the policy samples,
            // so nothing reshapes it.
            shaping: crate::runtime::Shaping::NONE,
        };
        tickets.push(engine.submit(Submission::new(call.tokens.clone(), generation))?);
    }
    Ok((call.tokens.len(), tickets))
}

/// The answer to a sample request of `prompt_tokens` whose continuations
/// ended as `choices`, in order, sampled under policy `version`.
pub(in crate::serve) fn sampled(model: &str, version: u64, prompt_tokens: usize, choices: &[Finished]) -> Value {
    let listed: Vec<Value> = choices
        .iter()
        .enumerate()
        .map(|(index, finished)| {
            json!({
                "index": index,
                "tokens": finished.completion.tokens,
                "logprobs": finished.logprobs,
                "finish_reason": finish_reason(finished.finish),
            })
        })
        .collect();
    json!({
        "object": "ster.sample",
        "model": model,
        "policy_version": version,
        "prompt_tokens": prompt_tokens,
        "choices": listed,
    })
}

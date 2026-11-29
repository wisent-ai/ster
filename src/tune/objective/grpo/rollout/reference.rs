//! The frozen reference a policy's KL is measured against: the policy's own
//! base with its adapters skipped, a frozen copy of the base weights for a
//! run that trains them (`--full`), split and sharded across the run's
//! ranks as the policy is, or a reference server (`--reference URL`), a
//! `ster serve` of the frozen base answering `/v1/ster/score`.
//!
//! Every view is read at the sampling temperature, so the KL compares the
//! two distributions at the scale sampling read, and carries no tape: the
//! reference cannot move.

use wisent_errors::Fallible as Result;
use candle_core::Tensor;
use dane::{Value, json};

use super::server::{Server, logprobs};
use crate::distributed::{Group, World};
use crate::failures::{refuse, tune::remote::REMOTE_IMAGES};
use crate::model::Route;
use crate::runtime::{Completion, Runtime};
use crate::tune::preflight::sampled_logprobs;

/// Where the reference's log-probabilities come from.
pub(in super::super) enum Reference {
    /// The policy's base, its adapters skipped.
    Base,
    /// A frozen copy of the base weights.
    Frozen(Runtime),
    /// A reference server, read by the first rank of each tensor-parallel
    /// group and passed on to the others.
    Remote { server: ReferenceServer, world: World },
}

/// A server of the frozen base.
pub(in super::super) struct ReferenceServer {
    server: Server,
}

/// What a score request is named in a refusal and the wait line.
const SCORING: &str = "scoring the reference's log-probabilities on the reference server";

impl ReferenceServer {
    pub(in super::super) fn new(url: &str) -> Self {
        Self { server: Server::new(url) }
    }

    pub(in super::super) fn url(&self) -> &str {
        self.server.url()
    }

    /// The server's answer to scoring `turns` at `temperature`.
    fn ask(&self, turns: &[&Completion], temperature: f64) -> Result<Value> {
        let sequences: Vec<Value> = turns
            .iter()
            .map(|turn| json!({ "tokens": sequence(turn), "from": turn.prompt.len() }))
            .collect();
        let body = json!({ "sequences": sequences, "temperature": temperature });
        self.server.post("/v1/ster/score", SCORING, &body, None)
    }
}

/// Prompt then completion, the exact sequence the sampler produced.
fn sequence(completion: &Completion) -> Vec<u32> {
    let mut ids = Vec::with_capacity(completion.prompt.len() + completion.tokens.len());
    ids.extend_from_slice(&completion.prompt);
    ids.extend_from_slice(&completion.tokens);
    ids
}

impl Reference {
    /// The reference's per-token log-probabilities of each of `turns`,
    /// which the policy `runtime` drew showing `pixels`, at `temperature`.
    pub(in super::super) fn score(
        &self,
        runtime: &Runtime,
        turns: &[&Completion],
        pixels: &[Tensor],
        temperature: f64,
    ) -> Result<Vec<Tensor>> {
        let scorer = match self {
            Self::Base => runtime,
            Self::Frozen(frozen) => frozen,
            Self::Remote { server, world } => return remote(server, world, runtime, turns, pixels, temperature),
        };
        // The reference's view of the prompt's images, encoded once.
        let held: Vec<&Tensor> = pixels.iter().collect();
        let images = match held.as_slice() {
            [] => None,
            held => Some(scorer.reference_image_features(held)?),
        };
        let mut scored = Vec::with_capacity(turns.len());
        for turn in turns {
            let ids = sequence(turn);
            let logits = match &images {
                Some(images) => scorer.forward_scored_image(&ids, Route::Base, images.clone())?,
                None => scorer.forward_scored(&ids, Route::Base)?,
            };
            let logprobs = sampled_logprobs(&logits, &ids, turn.prompt.len(), runtime.device(), temperature)?;
            scored.push(logprobs.detach());
        }
        Ok(scored)
    }
}

/// `turns` scored by the reference server, by the first rank of this
/// rank's tensor-parallel group, whose answer every rank of it reads.
fn remote(
    server: &ReferenceServer,
    world: &World,
    runtime: &Runtime,
    turns: &[&Completion],
    pixels: &[Tensor],
    temperature: f64,
) -> Result<Vec<Tensor>> {
    if !pixels.is_empty() {
        let count = pixels.len().to_string();
        return Err(refuse(&REMOTE_IMAGES, &[("index", "being scored"), ("url", server.url()), ("count", &count)]));
    }
    let answer = if world.group_position(Group::Tensor) == usize::default() {
        server.ask(turns, temperature)?.to_string()
    } else {
        String::new()
    };
    let phase = "passing the reference server's log-probabilities to the tensor-parallel ranks";
    let answer = world.broadcast_text_in(Group::Tensor, answer, phase)?;
    let shape = "{\"logprobs\": [[...], ...]}, one list per sequence, one number per token after from";
    let misshapen = |error: &str| server.server.misshapen(SCORING, shape, error, &answer);
    let parsed: Value = dane::from_str(&answer).map_err(|error| misshapen(&error.to_string()))?;
    let listed = parsed.get("logprobs").and_then(Value::as_array).ok_or_else(|| misshapen("no logprobs list"))?;
    if listed.len() != turns.len() {
        return Err(misshapen("not one list per sequence"));
    }
    let mut scored = Vec::with_capacity(turns.len());
    for (turn, values) in turns.iter().zip(listed) {
        let values = logprobs(Some(values)).filter(|values| values.len() == turn.tokens.len());
        let values = values.ok_or_else(|| misshapen("a list that is not one number per sampled token"))?;
        let length = values.len();
        scored.push(Tensor::from_vec(values, length, runtime.device())?);
    }
    Ok(scored)
}

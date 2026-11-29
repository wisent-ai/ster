//! Where a policy's assistant turns are drawn: by the policy itself through
//! its own engine, or by a rollout server holding the same weights.
//!
//! Either way a turn comes back with the log-probability of each of its
//! tokens at the temperature it was drawn at, whether it ended at its
//! length, and the policy version that drew it, so the loss can weigh it by
//! the ratio of the policy it trains to the one that sampled it.
//!
//! The rollout server samples every turn of a run that shards its
//! parameters (`--shard-parameters`), whose ranks cannot sample locally in
//! step. Before a step's rollouts, rank 0 pushes it the policy's weights
//! when they moved since the last push: every rank puts them together on
//! rank 0, rank 0 writes them as a checkpoint directory the server loads,
//! and the server answers the version it now serves. Tensor-parallel ranks
//! of one group read one draw: the first samples it and passes it on.

use std::path::PathBuf;
use std::sync::{Mutex, PoisonError};

use wisent_errors::Fallible as Result;
use candle_nn::VarMap;
use dane::{Value, json};

use super::server::{RolloutSettings, Server, ids, logprobs};
use crate::distributed::{FullSource, Group, World};
use crate::failures::{refuse, tune::remote::REMOTE_VERSION};
use crate::runtime::{Completion, Finish, PoolSettings, Runtime, Submission};

/// One drawn turn.
pub(in super::super) struct Drawn {
    pub completion: Completion,
    /// Each token's log-probability at the temperature it was drawn at.
    pub logprobs: Vec<f32>,
    /// Whether it ended at `max_new_tokens` or the context rather than at
    /// the end of its sequence.
    pub truncated: bool,
    /// The policy version that drew it.
    pub version: u64,
}

/// Where turns are drawn.
#[derive(Clone, Copy)]
pub(in super::super) enum Sampler<'a> {
    /// The policy itself, which has taken `version` steps.
    Local { version: u64 },
    /// A rollout server.
    Remote(&'a RolloutServer),
}

impl Sampler<'_> {
    /// Draws `requests`, in order, at most `rows` to a pass and their keys
    /// and values in `pool`.
    pub(in super::super) fn draw(
        &self,
        runtime: &Runtime,
        requests: Vec<Submission>,
        rows: usize,
        pool: Option<PoolSettings>,
    ) -> Result<Vec<Drawn>> {
        match self {
            Self::Local { version } => local(runtime, requests, rows, pool, *version),
            Self::Remote(server) => server.draw_all(runtime, &requests, rows),
        }
    }
}

/// `requests` drawn through `runtime`'s own engine.
fn local(runtime: &Runtime, requests: Vec<Submission>, rows: usize, pool: Option<PoolSettings>, version: u64) -> Result<Vec<Drawn>> {
    let Some(pool) = pool else {
        // One conversation (`ster converse`) declares no pool: its turns are
        // drawn as a batch is, and no loss reads what they were drawn with.
        let completions = runtime.sample_batch(requests, rows, None)?;
        return Ok(completions
            .into_iter()
            .map(|completion| Drawn { completion, logprobs: Vec::new(), truncated: false, version })
            .collect());
    };
    let mut engine = runtime.engine(rows, pool)?;
    let mut drawn: Vec<Option<Drawn>> = Vec::with_capacity(requests.len());
    for request in requests {
        engine.submit(request)?;
        drawn.push(None);
    }
    while engine.busy() {
        for ended in engine.step()?.finished {
            let truncated = matches!(ended.finish, Finish::Length);
            drawn[ended.ticket.0] = Some(Drawn { completion: ended.completion, logprobs: ended.logprobs, truncated, version });
        }
    }
    Ok(drawn.into_iter().map(|drawn| drawn.expect("the engine ends every request it was given")).collect())
}

/// The sampler of the rollouts drawn `steps` optimizer steps into the run:
/// the rollout server, pushed the policy first when it moved since the last
/// push, or the policy itself. Every rank calls it.
pub(in super::super) fn sampler_at<'a>(server: Option<&'a RolloutServer>, varmap: &VarMap, steps: usize) -> Result<Sampler<'a>> {
    let version = steps as u64;
    match server {
        Some(server) => {
            server.push(varmap, version)?;
            Ok(Sampler::Remote(server))
        }
        None => Ok(Sampler::Local { version }),
    }
}

/// A rollout server, the source its weights are written as, and the last
/// version pushed to it.
pub(in super::super) struct RolloutServer {
    server: Server,
    bearer: String,
    weights: PathBuf,
    source: FullSource,
    world: World,
    pushed: Mutex<Option<u64>>,
}

/// What a sample request is named in a refusal and the wait line.
const SAMPLING: &str = "sampling a rollout on the rollout server";

/// What a weights request is named.
const PUSHING: &str = "pushing the policy's weights to the rollout server";

impl RolloutServer {
    /// The server `settings` name, for the ranks of `world`.
    pub(in super::super) fn open(settings: &RolloutSettings, world: &World) -> Result<Self> {
        Ok(Self {
            server: Server::new(&settings.url),
            bearer: settings.bearer.clone(),
            weights: settings.weights.clone(),
            source: FullSource::resolve(&settings.model, settings.revision.as_deref())?,
            world: world.clone(),
            pushed: Mutex::new(None),
        })
    }

    /// The server's address.
    pub(in super::super) fn url(&self) -> &str {
        self.server.url()
    }

    /// `requests` drawn on the server, `rows` at a time so the server
    /// batches them; on a tensor-parallel group, drawn by its first rank and
    /// passed to the others.
    fn draw_all(&self, runtime: &Runtime, requests: &[Submission], rows: usize) -> Result<Vec<Drawn>> {
        let first = self.world.group_position(Group::Tensor) == usize::default();
        let mut answers = Vec::with_capacity(requests.len());
        if first {
            for chunk in requests.chunks(rows.max(1)) {
                let answered: Vec<Result<Value>> = std::thread::scope(|scope| {
                    let asked: Vec<_> = chunk.iter().map(|request| scope.spawn(move || self.ask(request))).collect();
                    // fallback: no value stands in here: an asking thread that panicked is resumed as that panic.
                    asked.into_iter().map(|asked| asked.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))).collect()
                });
                answers.extend(answered.into_iter().collect::<Result<Vec<_>>>()?);
            }
        }
        let shared = Value::from(answers).to_string();
        let phase = "passing the rollout server's draws to the tensor-parallel ranks";
        let shared = self.world.broadcast_text_in(Group::Tensor, shared, phase)?;
        let answers: Vec<Value> = dane::from_str(&shared)
            .map_err(|error| self.server.misshapen(SAMPLING, "a list of sample answers", &error.to_string(), &shared))?;
        requests.iter().zip(answers).map(|(request, answer)| self.read(runtime, request, &answer)).collect()
    }

    /// One continuation of `request`, as the server answers it.
    fn ask(&self, request: &Submission) -> Result<Value> {
        let options = request.options;
        let body = json!({
            "tokens": request.tokens,
            "n": 1,
            "max_tokens": options.max_new_tokens,
            "temperature": options.temperature,
            "seed": options.seed,
        });
        self.server.post("/v1/ster/sample", SAMPLING, &body, None)
    }

    /// The draw `answer` holds for `request`.
    fn read(&self, runtime: &Runtime, request: &Submission, answer: &Value) -> Result<Drawn> {
        let shape = "{\"policy_version\": n, \"choices\": [{\"tokens\": [...], \"logprobs\": [...], \"finish_reason\": text}]}";
        let misshapen = |error: &str| self.server.misshapen(SAMPLING, shape, error, &answer.to_string());
        let choice = answer.pointer("/choices/0").ok_or_else(|| misshapen("no choice"))?;
        let tokens = ids(choice.get("tokens")).ok_or_else(|| misshapen("tokens is not a list of token ids"))?;
        let logprobs = logprobs(choice.get("logprobs")).ok_or_else(|| misshapen("logprobs is not a list of numbers"))?;
        if logprobs.len() != tokens.len() {
            return Err(misshapen("logprobs and tokens differ in length"));
        }
        let version = answer.get("policy_version").and_then(Value::as_u64).ok_or_else(|| misshapen("no policy_version"))?;
        let truncated = choice.get("finish_reason").and_then(Value::as_str) == Some("length");
        let text = runtime.spell(&tokens)?;
        let completion = Completion { prompt: request.tokens.clone(), tokens, text };
        Ok(Drawn { completion, logprobs, truncated, version })
    }

    /// Pushes the policy `varmap` trains, `steps` steps in, unless the
    /// server already serves it: the run's start is the server's own
    /// weights, version 0. Every rank calls it.
    pub(in super::super) fn push(&self, varmap: &VarMap, steps: u64) -> Result<()> {
        // fallback: a poisoned lock only says another thread panicked holding it.
        let mut pushed = self.pushed.lock().unwrap_or_else(PoisonError::into_inner);
        if *pushed == Some(steps) || (pushed.is_none() && steps == u64::default()) {
            return Ok(());
        }
        let phase = format!("gathering the weights of step {steps} onto rank 0 for the rollout server");
        let Some(weights) = crate::distributed::whole_weights(&self.world, varmap, &phase)? else {
            *pushed = Some(steps);
            return Ok(());
        };
        let directory = self.weights.join(format!("version-{steps}"));
        crate::distributed::write_whole(&self.source, &weights, &directory)?;
        let body = json!({ "model": directory.display().to_string(), "version": steps });
        let answer = self.server.post("/v1/ster/weights", PUSHING, &body, Some(&self.bearer))?;
        let held = answer.get("policy_version").and_then(Value::as_u64);
        if held != Some(steps) {
            // fallback: an answer that names no policy version is said to hold none.
            let held = held.map_or_else(|| "no version".to_owned(), |held| held.to_string());
            return Err(refuse(&REMOTE_VERSION, &[("step", &steps.to_string()), ("url", self.server.url()), ("held", &held)]));
        }
        if let Some(before) = pushed.replace(steps).filter(|before| *before != u64::default()) {
            // discarded: the server loaded the new version and reads the
            // old one no more; a directory left behind costs disk alone.
            let _ = std::fs::remove_dir_all(self.weights.join(format!("version-{before}")));
        }
        Ok(())
    }
}

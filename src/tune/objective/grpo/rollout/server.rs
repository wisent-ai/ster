//! The servers a policy run reads beside its own weights: a rollout server
//! (`--rollout-server`), a `ster serve` of the policy that samples every
//! rollout and takes every step's weights, and a reference server
//! (`--reference`), a `ster serve` of the frozen base that scores the
//! reference's log-probabilities. Both speak the token-level routes of
//! docs/guide/start/serve.md, "Distributed RL".

use std::fmt;
use std::io::Read;
use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use dane::Value;

use super::super::reward::{GrpoOptions, Reward};
use super::super::group::Play;
use super::{Reference, ReferenceServer, RolloutServer};
use crate::failures::{
    refuse,
    tune::{
        parallel::{PARALLEL_EXTERNAL, SHARDED_SAMPLING},
        remote::{REMOTE_ANSWER, REMOTE_IMAGES, REMOTE_REFUSED, REMOTE_UNFULL, REMOTE_UNREACHABLE},
    },
};
use crate::runtime::{DeviceChoice, Runtime};
use crate::workflow::{self, PromptSet};

impl GrpoOptions {
    /// Refuses servers no run can read: a run that shards its parameters
    /// without a rollout server, whose ranks cannot sample in step, and a
    /// rollout server for a run that trains adapters, whose weights it
    /// would be pushed as a checkpoint no adapter run writes.
    pub(in super::super) fn check_servers(&self) -> Result<()> {
        if self.durable.world.shards_parameters() && self.servers.rollout.is_none() {
            return Err(refuse(&SHARDED_SAMPLING, &[]));
        }
        if self.servers.rollout.is_some() && !self.durable.full {
            return Err(refuse(&REMOTE_UNFULL, &[]));
        }
        Ok(())
    }
}

/// The rollout server and the reference `options` name, opened before the
/// first step: a frozen copy is loaded here, split and sharded across the
/// run's ranks as the policy is. Refused when the run splits its weights
/// across tensor-parallel ranks and `play` asks an outside service, which
/// answers each rank separately, and when a prompt shows images a server
/// would not be sent.
pub(in super::super) fn open(
    options: &GrpoOptions,
    play: &Play<'_>,
    prompts: &PromptSet,
) -> Result<(Option<RolloutServer>, Reference)> {
    let world = &options.durable.world;
    let external = play.environment().is_some() || matches!(play, Play::Scored { reward: Reward::Scorer(_), .. });
    let tensor = world.mesh().tensor;
    if tensor > 1 && external {
        return Err(refuse(&PARALLEL_EXTERNAL, &[("source", play.source()), ("tensor", &tensor.to_string())]));
    }
    let rollout = options.servers.rollout.as_ref().map(|settings| RolloutServer::open(settings, world)).transpose()?;
    let reference = match &options.servers.reference {
        None => Reference::Base,
        Some(ReferenceSource::Url(url)) => Reference::Remote { server: ReferenceServer::new(url), world: world.clone() },
        Some(ReferenceSource::Frozen { model, revision, device }) => {
            workflow::progress(format!("loading a frozen copy of {model} as the reference"));
            Reference::Frozen(Runtime::load_frozen(model, revision.as_deref(), *device, world)?)
        }
    };
    let remote = match (&rollout, &reference) {
        (Some(server), _) => Some(server.url().to_owned()),
        (None, Reference::Remote { server, .. }) => Some(server.url().to_owned()),
        _ => None,
    };
    if let Some(url) = remote
        && let Some((index, shown)) = prompts.images.iter().enumerate().find(|(_, shown)| !shown.is_empty())
    {
        let (index, count) = (index.to_string(), shown.len().to_string());
        return Err(refuse(&REMOTE_IMAGES, &[("index", &index), ("url", &url), ("count", &count)]));
    }
    Ok((rollout, reference))
}

/// Where a run's rollouts are sampled and its reference read, beyond the
/// policy itself.
#[derive(Debug, Clone, Default)]
pub struct Servers {
    /// `--rollout-server`: every rollout is sampled there, and rank 0
    /// pushes it the policy's weights before a step's rollouts.
    pub rollout: Option<RolloutSettings>,
    /// The frozen reference a full-parameter run measures its KL against.
    pub reference: Option<ReferenceSource>,
}

/// A rollout server: its address, the bearer its weights route takes, the
/// directory rank 0 writes the policy's weights into for it to load, and
/// the model whose checkpoint they are written as.
#[derive(Clone)]
pub struct RolloutSettings {
    pub url: String,
    pub bearer: String,
    pub weights: PathBuf,
    pub model: String,
    pub revision: Option<String>,
}

impl fmt::Debug for RolloutSettings {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The bearer is never shown.
        formatter
            .debug_struct("RolloutSettings")
            .field("url", &self.url)
            .field("weights", &self.weights)
            .field("model", &self.model)
            .field("revision", &self.revision)
            .finish_non_exhaustive()
    }
}

/// Where a full-parameter run's frozen reference comes from.
#[derive(Debug, Clone)]
pub enum ReferenceSource {
    /// `--reference URL`: a server of the frozen base.
    Url(String),
    /// A frozen copy of `model`'s base weights, split and sharded across the
    /// run's ranks as the policy is.
    Frozen { model: String, revision: Option<String>, device: DeviceChoice },
}

/// One server, posted JSON documents to.
pub(super) struct Server {
    url: String,
    agent: wolanie2::Agent,
}

impl Server {
    pub(super) fn new(url: &str) -> Self {
        Self { url: url.trim_end_matches('/').to_owned(), agent: wolanie2::AgentBuilder::new().build() }
    }

    pub(super) fn url(&self) -> &str {
        &self.url
    }

    /// Posts `body` to `path`, `what` naming the request in a refusal and
    /// the wait line, with `bearer` when one is given, and answers the JSON
    /// the server answers.
    pub(super) fn post(&self, path: &str, what: &str, body: &Value, bearer: Option<&str>) -> Result<Value> {
        let url = format!("{}{path}", self.url);
        let mut request = self.agent.post(&url).set("content-type", "application/json");
        if let Some(bearer) = bearer {
            request = request.set("Authorization", &format!("Bearer {bearer}"));
        }
        // The wait names the address without its query, which may carry a key.
        let place = match url.split_once('?') {
            Some((address, _query)) => address,
            None => url.as_str(),
        };
        let sent = stado_wait::blocking(stado_wait::Kind::Network, what.to_owned(), place, || {
            request.send_string(&body.to_string())
        });
        let text = |response: wolanie2::Response| -> String {
            let mut bytes = Vec::new();
            // discarded: a body that breaks off is shown as far as it came;
            // what it should have held is refused below by its shape.
            let _ = response.into_reader().read_to_end(&mut bytes);
            String::from_utf8_lossy(&bytes).into_owned()
        };
        let answer = match sent {
            Ok(response) => text(response),
            Err(wolanie2::Error::Status(status, response)) => {
                let body = text(response);
                return Err(refuse(
                    &REMOTE_REFUSED,
                    &[("what", what), ("url", &url), ("status", &status.to_string()), ("body", body.trim()), ("path", path)],
                ));
            }
            Err(wolanie2::Error::Transport(transport)) => {
                return Err(refuse(
                    &REMOTE_UNREACHABLE,
                    &[
                        ("what", what),
                        ("url", &url),
                        ("kind", &format!("{:?}", transport.kind())),
                        ("error", &transport.to_string()),
                    ],
                ));
            }
        };
        dane::from_str(&answer).map_err(|error| self.misshapen(what, "a JSON document", &error.to_string(), &answer))
    }

    /// The refusal of an answer to `what` that is not `shape`.
    pub(super) fn misshapen(&self, what: &str, shape: &str, error: &str, body: &str) -> wisent_errors::Fault {
        refuse(&REMOTE_ANSWER, &[("what", what), ("url", &self.url), ("shape", shape), ("error", error), ("body", body.trim())])
    }
}

/// `value` as a list of token ids.
pub(super) fn ids(value: Option<&Value>) -> Option<Vec<u32>> {
    // discarded: an id past u32 is none
    value?.as_array()?.iter().map(|id| id.as_u64().and_then(|id| u32::try_from(id).ok())).collect()
}

/// `value` as a list of log-probabilities.
pub(super) fn logprobs(value: Option<&Value>) -> Option<Vec<f32>> {
    value?.as_array()?.iter().map(|logprob| logprob.as_f64().map(|logprob| logprob as f32)).collect()
}

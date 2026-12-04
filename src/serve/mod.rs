//! `ster serve`: one model answering OpenAI-style chat and text completion
//! requests over HTTP, every request sampled through one generation engine
//! ([`crate::runtime::Engine`]), and the token-level requests distributed
//! RL trains through ([`rl`]): continuations of token ids with each
//! token's log-probability, the log-probabilities of given sequences, and
//! a swap of the served weights under a new policy version.
//!
//! Connections are read on threads of their own ([`http`]); the model is
//! only ever touched by the thread that runs [`drive::serve`]. That thread
//! waits for a request while nothing is sampling, takes every request
//! already sent before each step, and answers each the moment its last
//! choice ends — or, for a streamed request, sends each choice's text as
//! it is sampled — so a request sent while others are sampling joins them
//! at the next step instead of waiting for them to finish.
//!
//! A request's `max_tokens`, `temperature`, `top_p` and `seed` are its own
//! when it gives them, and the server's declared ones when it does not;
//! without a `seed`, each choice takes the server's `--seed` advanced by
//! one per choice the server has drawn so far, so two requests never share
//! a seed by accident. A `stop` text ends a choice once its text holds one,
//! and is cut from it. A chat request is rendered by the model's chat
//! template and refused without one, its images placed and read as `ster
//! generate --image` reads them; a text request is encoded as raw text.

mod admit;
mod drive;
mod embed;
mod http;
mod openai;
mod reply;
mod rl;

use std::env::VarError;
use std::net::TcpListener;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, mpsc};
use std::time::{SystemTime, UNIX_EPOCH};

use wisent_errors::Fallible as Result;

use crate::artifact::SteeringArtifact;
use crate::lora::Adapters;
use crate::failures::{refuse, runtime::serve::WEIGHTS_TOKEN_UNSET};
use crate::model::{Scope, SteeringPlan};
use crate::runtime::{PoolSettings, Reach, Runtime, Steering, StrengthSpec};

/// What every request is sampled with when it says nothing else, the
/// engine it is sampled through, and the largest body read.
#[derive(Debug, Clone, Copy)]
pub struct ServeOptions {
    pub rows: usize,
    pub pool: PoolSettings,
    pub max_new_tokens: usize,
    pub temperature: f64,
    pub top_p: Option<f64>,
    pub seed: u64,
    pub max_body_bytes: usize,
}

/// The bearer that lets a request replace the served weights, and the
/// environment variable it was read from, which a refusal names. It is
/// never printed: it has no `Debug`.
#[derive(Clone)]
pub struct Guard {
    pub variable: String,
    pub bearer: String,
}

impl Guard {
    /// The bearer `variable` holds; refused when the environment holds
    /// none under it, or an empty one, which every request would match
    /// by sending an empty `Bearer`.
    pub fn from_env(variable: &str) -> Result<Self> {
        let state = match std::env::var(variable) {
            Ok(bearer) if !bearer.is_empty() => {
                return Ok(Self { variable: variable.to_owned(), bearer });
            }
            Ok(_) => "empty",
            Err(VarError::NotPresent) => "unset",
            Err(VarError::NotUnicode(_)) => "not valid UTF-8",
        };
        Err(refuse(&WEIGHTS_TOKEN_UNSET, &[("variable", variable), ("state", state)]))
    }
}

/// What a weights request loads: a model in place of the served one, an
/// adapter attached to it, or both. A replacement without a model keeps
/// the model the server was started with; one without an adapter serves
/// the model bare.
#[derive(Debug, Clone)]
pub struct Replacement {
    pub model: Option<String>,
    pub adapter: Option<PathBuf>,
}

/// Loads the weights a replacement names with every setting the served
/// ones were loaded with: revision, device, precision, chat template and
/// attention memory.
pub type Loader<'a> = dyn Fn(&Replacement) -> Result<Runtime> + 'a;

/// The steering every request is sampled under when it names none of its
/// own (`--vector`/`--strength`, `--ablate`, `--ablate-everywhere`,
/// `--steer-positions`): its artifacts, read once, planned on the served
/// weights and again on every replacement. Beside it, the adapters a
/// request chooses by its `model` (`--lora name=path`), loaded onto the
/// served weights and again onto every replacement.
#[derive(Debug, Clone)]
pub struct Defaults {
    pub vectors: Vec<(SteeringArtifact, StrengthSpec)>,
    pub ablated: Vec<(SteeringArtifact, Reach)>,
    pub scope: Scope,
    pub adapters: Vec<(String, PathBuf)>,
}

/// The served adapter sets, by the name a request's `model` chooses them by.
pub type Served = BTreeMap<String, Arc<Adapters>>;

impl Defaults {
    /// No steering and no served adapter: every request names its own
    /// steering or is sampled unsteered, on the model as loaded.
    pub fn none() -> Self {
        Self {
            vectors: Vec::new(),
            ablated: Vec::new(),
            scope: Scope::All,
            adapters: Vec::new(),
        }
    }

    /// The plan these defaults make on `runtime`, through every check
    /// `ster generate` makes; `None` when they add and write out nothing.
    pub fn plan(&self, runtime: &Runtime) -> Result<Option<Arc<SteeringPlan>>> {
        let plan = runtime.steering_plan_composed(&Steering {
            parts: self.vectors.iter().map(|(artifact, strength)| (artifact, strength.clone())).collect(),
            ablations: self.ablated.iter().map(|(artifact, reach)| (artifact, *reach)).collect(),
            scope: self.scope,
        })?;
        Ok(plan.map(Arc::new))
    }

    /// The served adapters loaded onto `runtime`, each through every check
    /// `--adapter` makes.
    pub fn served(&self, runtime: &Runtime) -> Result<Served> {
        self.adapters
            .iter()
            .map(|(name, path)| Ok((name.clone(), runtime.served_adapters(path)?)))
            .collect()
    }
}

/// Answers every request sent to `listener` with `runtime`, until the
/// engine fails; the failure is returned after every waiting request was
/// answered with it. A weights request is let through only with `guard`'s
/// bearer, and loads its weights through `loader`. A completion that names
/// no steering of its own is steered by `defaults`.
pub fn run(
    runtime: Runtime,
    listener: TcpListener,
    options: &ServeOptions,
    guard: Option<Guard>,
    loader: &Loader<'_>,
    defaults: &Defaults,
) -> Result<()> {
    // The defaults are planned, and the served adapters loaded, on the
    // served weights before a connection is taken, so steering or an
    // adapter they do not fit stops the server at once.
    defaults.plan(&runtime)?;
    defaults.served(&runtime)?;
    let (jobs, inbox) = mpsc::channel();
    let limit = options.max_body_bytes;
    std::thread::spawn(move || http::accept(listener, jobs, limit, guard));
    drive::serve(runtime, &inbox, options, loader, defaults)
}

/// Seconds since the Unix epoch, as OpenAI's `created` counts them.
fn now() -> u64 {
    // fallback: a clock set before 1970 answers zero rather than no answer.
    SystemTime::now().duration_since(UNIX_EPOCH).map(|elapsed| elapsed.as_secs()).unwrap_or_default()
}

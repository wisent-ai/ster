//! The servers `ster tune grpo` reads beside the policy it trains: a
//! rollout server that samples every rollout and takes every step's
//! weights, and a reference server for the KL term of a full-parameter run
//! (docs/guide/tuning/distributed.md, "Policy optimization across ranks").

use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use ster::{
    DeviceChoice,
    failures::{refuse, request::unpaired, tune::remote::WEIGHTS_TOKEN_ABSENT},
    tune::{ReferenceSource, RolloutSettings, Servers},
};

use crate::cli::input;

#[derive(Debug, argumenty::Arguments, dane::FromData)]
#[data(rename_all = "camelCase")]
pub(super) struct ServerArgs {
    /// With --full: the address of a `serve --weights-token-env NAME` of the
    /// same model that samples every rollout. Before each step's rollouts
    /// rank 0 pushes it the policy's weights, and the loss weighs each
    /// token by the trained policy over the version that drew it. A run
    /// with --shard-parameters needs one.
    #[arg(long, requires_all = ["weights_token_env", "rollout_weights"])]
    rollout_server: Option<String>,
    /// Environment variable holding the bearer the rollout server was
    /// started with (its --weights-token-env).
    #[arg(long, requires = "rollout_server")]
    weights_token_env: Option<String>,
    /// Directory rank 0 writes the policy's weights into for the rollout
    /// server to load: one the server reaches at the same path.
    #[arg(long, requires = "rollout_server")]
    rollout_weights: Option<PathBuf>,
    /// The frozen reference the KL term of a --full run with --beta above 0
    /// reads: `local`, a frozen copy of the base split and sharded across
    /// the ranks as the policy is, or the address of a `serve` of the base
    /// whose /v1/ster/score answers it.
    #[arg(long)]
    reference: Option<String>,
}

/// What `--reference` says for a frozen copy of the base.
const LOCAL: &str = "local";

impl ServerArgs {
    /// Refuses a request that names a rollout server without its bearer or
    /// weights directory, or either without the server.
    pub(super) fn check(&self) -> Result<()> {
        let server = self.rollout_server.as_deref();
        if let Some(url) = server {
            input::required_text(url, "tune/grpo rolloutServer")?;
        }
        if let Some(url) = &self.reference {
            input::required_text(url, "tune/grpo reference")?;
        }
        let weights = self.rollout_weights.as_ref().map(|path| path.display().to_string());
        let paired = [("weightsTokenEnv", self.weights_token_env.clone()), ("rolloutWeights", weights)];
        for (field, value) in paired {
            match (server, value) {
                (Some(url), None) => return Err(unpaired("tune/grpo", "rolloutServer", url, field)),
                (None, Some(value)) => return Err(unpaired("tune/grpo", field, &value, "rolloutServer")),
                _ => {}
            }
        }
        Ok(())
    }

    /// The servers these flags name for a run of `model` on `device`.
    pub(super) fn servers(self, model: &str, revision: Option<&str>, device: DeviceChoice) -> Result<Servers> {
        let rollout = match (self.rollout_server, self.weights_token_env, self.rollout_weights) {
            (Some(url), Some(name), Some(weights)) => Some(RolloutSettings {
                url,
                bearer: bearer(&name)?,
                weights,
                model: model.to_owned(),
                revision: revision.map(str::to_owned),
            }),
            _ => None,
        };
        let reference = self.reference.map(|reference| {
            if reference == LOCAL {
                ReferenceSource::Frozen { model: model.to_owned(), revision: revision.map(str::to_owned), device }
            } else {
                ReferenceSource::Url(reference)
            }
        });
        Ok(Servers { rollout, reference })
    }
}

/// The bearer environment variable `name` holds.
fn bearer(name: &str) -> Result<String> {
    let state = match std::env::var(name) {
        Ok(value) if !value.trim().is_empty() => return Ok(value),
        Ok(_) => "empty",
        Err(std::env::VarError::NotPresent) => "not set",
        Err(std::env::VarError::NotUnicode(_)) => "not Unicode text",
    };
    Err(refuse(&WEIGHTS_TOKEN_ABSENT, &[("name", name), ("state", state)]))
}

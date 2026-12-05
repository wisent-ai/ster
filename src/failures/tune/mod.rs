//! How training, scoring and rewriting adapters fails: the settings every
//! trainer and each objective takes, the example sets, the shared run, its
//! checkpoints, the ranks a run is shared across, training every base
//! weight, the reward policy optimization reads, and the operations that
//! read or rewrite a trained adapter.

use wisent_errors::Operation;

/// docs/guide/errors/tune.md, where these functionalities are listed.
const DOCS: &str = page!("tune");

#[path = "edits/ablate.rs"]
pub mod ablate;
#[path = "runs/checkpoint.rs"]
pub mod checkpoint;
#[path = "edits/commands.rs"]
pub mod commands;
#[path = "ranks/distributed.rs"]
pub mod distributed;
#[path = "edits/distill.rs"]
pub mod distill;
#[path = "runs/environment.rs"]
pub mod environment;
#[path = "data/examples.rs"]
pub mod examples;
#[path = "data/import.rs"]
pub mod import;
#[path = "edits/reft.rs"]
pub mod reft;
#[path = "ranks/full.rs"]
pub mod full;
#[path = "policies/objectives.rs"]
pub mod objectives;
#[path = "ranks/parallel.rs"]
pub mod parallel;
#[path = "policies/policy.rs"]
pub mod policy;
#[path = "runs/resume.rs"]
pub mod resume;
#[path = "ranks/remote.rs"]
pub mod remote;
#[path = "edits/rewrite.rs"]
pub mod rewrite;
#[path = "runs/rollout.rs"]
pub mod rollout;
#[path = "runs/run.rs"]
pub mod run;
#[path = "policies/settings.rs"]
pub mod settings;
#[path = "policies/strength.rs"]
pub mod strength;
#[path = "policies/updates.rs"]
pub mod updates;

pub(super) static OPERATIONS: &[&Operation] = &[
    &settings::SETTINGS,
    &objectives::OBJECTIVES,
    &updates::UPDATE,
    &examples::EXAMPLES,
    &run::RUN,
    &checkpoint::LATEST,
    &checkpoint::SAVE,
    &resume::RESUME,
    &distributed::RANKS,
    &full::FULL,
    &parallel::PARALLEL,
    &remote::REMOTE,
    &policy::REWARD,
    &rollout::ROLLOUT,
    &environment::ENVIRONMENT,
    &rollout::CONVERSE,
    &strength::STRENGTH,
    &rewrite::FIT,
    &rewrite::WRITE,
    &rewrite::MERGE,
    &rewrite::EXPORT,
    &import::IMPORT,
    &ablate::ABLATE,
    &commands::SFT,
    &distill::DISTILL,
    &reft::REFT,
    &commands::PREFERENCE,
    &commands::GRPO,
    &commands::DECIDE,
    &commands::EVALUATE,
];

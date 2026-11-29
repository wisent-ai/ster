//! What a run is asked for, and what it reports.

use std::collections::BTreeMap;

use dane::{FromData, ToData};
use dane::Value;

use super::super::super::super::checkpoint::Durable;
use super::super::loss::Objective;
use crate::runtime::GenerationOptions;

#[derive(Debug, Clone)]
pub struct GrpoOptions {
    pub spec: crate::lora::Spec,
    /// Completions drawn per prompt. Two is the smallest group with a baseline
    /// that is not the sample itself.
    pub group: usize,
    /// Assistant turns per conversation. One is a single completion per
    /// prompt; above one, a simulated user or an environment writes the
    /// turns in between.
    pub turns: usize,
    /// Completions sampled in one forward pass (`--rollout-batch`): a
    /// whole group, and several prompts' groups, share a pass up to it. It
    /// changes how many passes sampling takes, not what is drawn, and a
    /// reward model scores the completions it reads this many at a time.
    pub rollout_batch: usize,
    /// The key-value pool rollouts sample through (`--kv-block-tokens`,
    /// `--kv-blocks`): rows of one prompt share its blocks, and a row
    /// waits for blocks rather than outgrowing the pool.
    pub pool: crate::runtime::PoolSettings,
    /// Passes over the prompt set. Each one re-samples, because the point is to
    /// learn from what the *current* policy writes.
    pub iterations: usize,
    /// How hard the frozen reference pulls the policy back.
    pub beta: f64,
    pub learning_rate: f64,
    /// Prompt groups folded into one optimizer step.
    pub accumulation: usize,
    pub warmup_steps: usize,
    /// The largest L2 norm one step's whole gradient keeps
    /// (`--max-grad-norm`); `None` steps every gradient unclipped.
    pub max_grad_norm: Option<f64>,
    pub max_sequence: usize,
    pub generation: GenerationOptions,
    /// Where checkpoints are written and which one the run continues from.
    pub durable: Durable,
    /// What the run was started from, beyond these options: the model and
    /// its revision, the digest of the prompts, the encoding and precision.
    /// A checkpoint of a run with another fingerprint is refused.
    pub identity: BTreeMap<String, Value>,
    /// The per-token objective: updates per rollout batch, the clipped
    /// ratio, aggregation, advantage scaling, dynamic sampling, overlong
    /// shaping and the train/inference correction.
    pub objective: Objective,
    /// Where rollouts are sampled and the frozen reference read when not by
    /// the policy itself: `--rollout-server`, `--reference`, or the frozen
    /// copy a full-parameter run with a KL term loads.
    pub servers: super::super::rollout::Servers,
}

/// What one pass over the prompt set produced.
#[derive(Debug, Clone, ToData, FromData)]
pub struct GrpoIteration {
    pub iteration: usize,
    pub groups: usize,
    pub completions: usize,
    pub mean_reward: f32,
    pub reward_spread: f32,
    pub mean_kl: f32,
    pub policy_loss: f32,
    /// Assistant turns per conversation, averaged: below `turns` when the
    /// simulated user ended conversations early.
    pub mean_turns: f32,
    pub mean_completion_tokens: f32,
    /// Groups whose rewards were all equal and were dropped and drawn again
    /// (`--resample-uniform-groups`); zero without it. A checkpoint written
    /// before the field existed reads as zero.
    #[data(default)]
    pub dropped_groups: usize,
}

#[derive(Debug, Clone, ToData)]
pub struct GrpoReport {
    pub reward: String,
    pub prompts: usize,
    pub trained_prompts: usize,
    pub skipped_long: usize,
    pub group: usize,
    pub turns: usize,
    /// The model that wrote the user's turns, when there were any.
    pub user_model: Option<String>,
    /// The environment that wrote the user's turns and paid each assistant
    /// turn its reward, when there was one.
    pub environment: Option<String>,
    /// The bound each step's whole gradient was clipped to, when one was
    /// declared.
    pub max_grad_norm: Option<f64>,
    pub iterations: usize,
    pub steps: usize,
    pub beta: f64,
    pub trainable_tensors: usize,
    pub trainable_parameters: usize,
    pub first_loss: f32,
    pub final_loss: f32,
    /// One entry per iteration, in order. This is the shape the run is read
    /// in: a single mean over a policy that moved the whole time would hide
    /// exactly the trend the operator is looking for.
    pub history: Vec<GrpoIteration>,
    pub mean_reward: f32,
    pub mean_kl: f32,
    pub policy_loss: f32,
    pub max_new_tokens: usize,
    pub temperature: f64,
    pub top_p: Option<f64>,
    pub seed: u64,
    pub rank: usize,
    pub alpha: f64,
    pub targets: Vec<String>,
    pub layers: Vec<usize>,
    pub learning_rate: f64,
    pub accumulation: usize,
    /// The per-token objective the run trained with.
    pub objective: Objective,
    /// The step the run continued from, when it was resumed.
    pub resumed_from: Option<usize>,
    /// The steps after which a checkpoint was written.
    pub checkpoints: Vec<usize>,
}

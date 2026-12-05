//! `ster tune grpo`: policy optimization against a reward, with a sampled
//! group as its own baseline.

use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use dane::json;
use ster::{
    ChatChoice, GenerationOptions, GrpoOptions, Precision, PromptSet, Reward, UserSimulator,
    tune::{self, Environment, Play},
};

use super::super::super::ModelArgs;
use super::super::durable::DurableArgs;
use super::super::memory::MemoryArgs;
use super::super::{note_optimizer, note_precision};

use crate::cli::input;

mod check;
mod objective;
pub(super) mod run;
mod servers;

use objective::ObjectiveArgs;
use servers::ServerArgs;

/// `ster tune grpo`
#[derive(Debug, argumenty::Arguments, dane::FromData)]
#[data(rename_all = "camelCase")]
pub(crate) struct GrpoArgs {
    #[command(flatten)]
    #[data(flatten)]
    model: ModelArgs,
    #[arg(long, help = concat!("JSON file shaped as {\"prompts\": [\"...\"]}, the shape ", ster::own_program!(), " extract takes"))]
    prompts: PathBuf,
    /// Output LoRA adapter safetensors; the identity sidecar is written beside it.
    /// With --full, the checkpoint directory the trained weights are written to.
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value = input::REWARD, help = concat!("Where a completion's reward comes from: the keyword length, which counts sampled tokens and needs no judge; the path to a reward artifact written by ", ster::own_program!(), " tune reward; or an outside scorer, http(s)://host/path#/json/pointer, sent {\"prompt\": prompt, \"text\": completion} (with ", ster::own_environment_prefix!(), "REWARD_BEARER as the bearer when set) and read at the pointer"))]
    #[data(default = "input::default_reward")]
    reward: String,
    #[arg(long, help = concat!("Completions sampled per prompt. Their mean is the baseline, which is why two is the smallest group that means anything. ", ster::own_name!(), " assumes none"))]
    group: usize,
    /// Assistant turns per sampled conversation. Above one, --user-model
    /// or --environment writes each user turn in between, and a
    /// conversation's reward is the sum of its assistant turns' rewards.
    #[arg(long)]
    turns: usize,
    /// Completions sampled in one forward pass: a whole group, and several
    /// prompts' groups of the same step, share passes up to this many rows.
    /// It changes how many passes sampling takes, not which tokens are
    /// drawn; a reward model scores this many completions per pass too.
    #[arg(long)]
    rollout_batch: usize,
    /// Token slots in one block of the key-value pool rollouts sample
    /// through; the completions of one prompt share its prompt's blocks.
    #[arg(long)]
    kv_block_tokens: usize,
    /// Blocks in that pool. A completion waits for blocks rather than
    /// outgrowing it; one that could never fit is refused.
    #[arg(long)]
    kv_blocks: usize,
    #[arg(long, conflicts_with = "reward", help = concat!("An environment over HTTP that writes the user's turns and pays each assistant turn, in place of --reward and --user-model: after every assistant turn it is posted {\"messages\": [[role, text], ...]}, the conversation so far (with ", ster::own_environment_prefix!(), "REWARD_BEARER as the bearer when set), and answers {\"observation\": text or null, \"done\": bool, \"reward\": number}; the observation is the next user turn until done is true or --turns is reached"))]
    environment: Option<String>,
    /// The model that plays the user when --turns is above one: it
    /// answers the conversation with the roles swapped, at this run's
    /// sampling settings, and an empty reply ends the conversation. It
    /// must publish a chat template.
    #[arg(long)]
    user_model: Option<String>,
    /// Revision of --user-model.
    #[arg(long, requires = "user_model")]
    user_revision: Option<String>,
    /// Passes over the prompt set; each one re-samples from the current policy.
    #[arg(long)]
    iterations: usize,
    /// Weight on the KL penalty pulling the policy back to the frozen base.
    #[arg(long)]
    beta: f64,
    /// Low-rank dimension shared by every adapter.
    #[arg(long, required_unless_present = "full")]
    rank: Option<usize>,
    /// LoRA scaling numerator; each update is scaled by alpha over rank.
    #[arg(long, required_unless_present = "full")]
    alpha: Option<f64>,
    /// Scale each update by alpha over the square root of rank
    /// (rank-stabilized LoRA) rather than over rank.
    #[arg(long, conflicts_with = "full")]
    #[data(default)]
    rank_stabilized: bool,
    /// Train weight-decomposed adapters (DoRA): a per-output magnitude
    /// beside each low-rank update, which the adapted weight's rows are
    /// rescaled to.
    #[arg(long, conflicts_with = "full")]
    #[data(default)]
    dora: bool,
    /// Train every base weight, in f32, rather than adapters (no --rank or
    /// --alpha; the output is a checkpoint directory); takes only --beta 0.
    #[arg(long, conflicts_with_all = ["rank", "alpha"])]
    #[data(default)]
    full: bool,
    /// Also adapt the image path: projector, or projector and tower (docs/guide/models/vision.md).
    #[arg(long, value_enum, conflicts_with = "full")]
    #[data(default)]
    train_vision: Option<ster::lora::VisionTraining>,
    /// Comma-separated projections to adapt: query, key, value, output,
    /// gate, up, or down.
    #[arg(long, default_value = input::TARGETS)]
    #[data(default = "input::default_targets")]
    targets: String,
    /// Comma-separated layers, half-open ranges such as 8..16, or all.
    #[arg(long, default_value = input::LAYERS)]
    #[data(default = "input::default_layers")]
    layers: String,
    #[arg(long)]
    learning_rate: f64,
    /// Prompt groups folded into one optimizer step. One group is already
    /// --group sequences.
    #[arg(long)]
    accumulation: usize,
    /// Steps over which the learning rate ramps up from zero.
    /// Required, including when no warmup is intended.
    #[arg(long)]
    warmup_steps: usize,
    /// Largest L2 norm one optimizer step's whole gradient keeps; a larger
    /// gradient is scaled down onto it before the step. Leave it out to step
    /// every gradient unclipped.
    #[arg(long)]
    max_grad_norm: Option<f64>,
    /// Token budget of one sampled completion.
    #[arg(long)]
    max_new_tokens: usize,
    /// Must exceed zero; argmax sampling would draw one identical
    /// completion per group and leave the baseline with nothing to compare.
    #[arg(long)]
    temperature: f64,
    /// Must be 1: every sampled token is scored under the whole
    /// distribution at --temperature, and a smaller nucleus would draw from
    /// a truncated one those scores do not describe.
    #[arg(long)]
    top_p: f64,
    /// Prompts whose prompt plus its longest completion exceed this many
    /// tokens are skipped rather than truncated.
    #[arg(long)]
    max_sequence: usize,
    /// auto samples every completion from the prompt as the model's own
    /// chat template renders it, when it publishes one; off samples from
    /// raw text.
    #[arg(long, default_value = "auto", value_parser = ChatChoice::parse)]
    #[data(default = "input::default_chat_template")]
    chat_template: ChatChoice,
    /// Dtype the frozen base weights are mapped at: f32, f16, or bf16.
    /// Adapters and every optimizer moment stay in f32. bf16 needs
    /// --device metal or cuda.
    #[arg(long, default_value = "f32", value_parser = Precision::parse)]
    #[data(default = "input::default_precision")]
    precision: Precision,
    #[arg(long)]
    seed: u64,
    #[command(flatten)]
    #[data(flatten)]
    durable: DurableArgs,
    #[command(flatten)]
    #[data(flatten)]
    memory: MemoryArgs,
    /// The per-token objective and how a rollout batch is drawn and
    /// stepped on (docs/guide/tuning/objectives/policy.md).
    #[command(flatten)]
    #[data(flatten)]
    objective: ObjectiveArgs,
    /// The rollout and reference servers the run reads.
    #[command(flatten)]
    #[data(flatten)]
    servers: ServerArgs,
}

/// What a run's rewards come from, resolved before the policy loads.
enum Judge {
    Environment(Environment),
    Reward(Reward),
}

//! `ster tune reward`: a scalar head that ranks the two sides of each pair.

use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use dane::json;
use ster::{ChatChoice, PairSet, Precision, RewardHead, RewardOptions, Runtime, lora, tune};

use super::super::super::{ModelArgs, resolve_pairs};
use super::super::durable::DurableArgs;
use super::super::memory::MemoryArgs;
use super::super::{note_optimizer, note_precision, parse_adapter_layers, parse_targets};

use crate::cli::input::{self, InputCheck};

/// `ster tune reward`
#[derive(Debug, argumenty::Arguments, dane::FromData)]
#[data(rename_all = "camelCase")]
pub(crate) struct RewardArgs {
    #[command(flatten)]
    #[data(flatten)]
    model: ModelArgs,
    /// JSON file with trait_name and contrastive pairs. The positive side
    /// is the response the head learns to score higher.
    /// Pair-set JSON. Omit it to use the active imported set.
    #[arg(long)]
    pairs: Option<PathBuf>,
    /// Output reward artifact safetensors, carrying the adapters and the
    /// head together; the identity sidecar is written beside it.
    #[arg(long)]
    output: PathBuf,
    #[arg(long, help = concat!("Low-rank dimension shared by every adapter; ", ster::own_name!(), " assumes none"))]
    rank: usize,
    /// LoRA scaling numerator; each update is scaled by alpha over rank.
    #[arg(long)]
    alpha: f64,
    /// Scale each update by alpha over the square root of rank
    /// (rank-stabilized LoRA) rather than over rank.
    #[arg(long)]
    #[data(default)]
    rank_stabilized: bool,
    /// Train weight-decomposed adapters (DoRA): a per-output magnitude
    /// beside each low-rank update, which the adapted weight's rows are
    /// rescaled to.
    #[arg(long)]
    #[data(default)]
    dora: bool,
    /// Also train adapters on the image path of a vision-language
    /// checkpoint, at --rank and --alpha, for pairs that name images:
    /// projector adapts multi_modal_projector.linear_1 and linear_2; tower
    /// adds every tower layer's q_proj, k_proj, v_proj, out_proj, mlp.fc1
    /// and mlp.fc2.
    #[arg(long, value_enum)]
    #[data(default)]
    train_vision: Option<lora::VisionTraining>,
    /// Comma-separated projections to adapt: query, key, value, output,
    /// gate, up, or down.
    #[arg(long, default_value = input::TARGETS)]
    #[data(default = "input::default_targets")]
    targets: String,
    /// Comma-separated layers, half-open ranges such as 8..16, or all.
    #[arg(long, default_value = input::LAYERS)]
    #[data(default = "input::default_layers")]
    layers: String,
    /// Passes over the pair set.
    #[arg(long)]
    epochs: usize,
    #[arg(long)]
    learning_rate: f64,
    /// Pairs folded into one optimizer step.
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
    /// Pairs with a side longer than this many tokens are skipped rather
    /// than truncated; a cut response is not the response that was ranked.
    #[arg(long)]
    max_sequence: usize,
    /// auto encodes both sides of every pair as the assistant turn the
    /// model's own chat template renders, when it publishes one; off
    /// encodes raw text.
    #[arg(long, default_value = "auto", value_parser = ChatChoice::parse)]
    #[data(default = "input::default_chat_template")]
    chat_template: ChatChoice,
    /// Pairs folded into one forward pass; a pair is two rows.
    #[arg(long)]
    batch_size: usize,
    /// Dtype the frozen base weights are mapped at: f32, f16, or bf16.
    /// The adapters and the scalar head stay in f32. bf16 needs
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
}

impl InputCheck for RewardArgs {
    fn check(&self) -> wisent_errors::Fallible<()> {
        self.model.check()?;
        if let Some(pairs) = &self.pairs {
            input::required_path(pairs, "tune/reward pairs")?;
        }
        input::required_path(&self.output, "tune/reward output")?;
        self.memory.check()?;
        self.durable.check()
    }
}

pub(in crate::cli::tune) fn reward(args: RewardArgs) -> Result<dane::Value> {
    let RewardArgs {
        model,
        pairs,
        output,
        rank,
        alpha,
        rank_stabilized,
        dora,
        train_vision,
        targets,
        layers,
        epochs,
        learning_rate,
        accumulation,
        warmup_steps,
        max_grad_norm,
        max_sequence,
        chat_template,
        batch_size,
        precision,
        seed,
        durable,
        memory,
    } = args;
    let device = model.device;
    let spec = lora::Spec {
        rank,
        alpha,
        targets: parse_targets(&targets)?,
        layers: parse_adapter_layers(&layers)?,
        seed,
        vision: train_vision,
        rank_stabilized,
        decomposed: dora,
    };
    let mut options = RewardOptions {
        spec,
        epochs,
        learning_rate,
        accumulation,
        batch: batch_size,
        warmup_steps,
        max_grad_norm,
        max_sequence,
        seed,
        // Reward modeling trains adapters and its head; --full is not offered.
        durable: durable.durable(false, "reward modeling")?,
        identity: Default::default(),
    };
    // Every setting is refused before the workspace, the pairs or a weight
    // are read, and the pairs before a weight is mapped.
    options.check()?;
    let pairs = resolve_pairs(pairs)?;
    let pair_set = PairSet::load(&pairs)?;
    options.identity = tune::identity(
        &model.model,
        model.revision.as_deref(),
        &[("pairs", pairs.as_path())],
        json!(format!("{chat_template:?}")),
        json!(format!("{precision:?}")),
    )?;
    let (mut runtime, varmap) = Runtime::load_trainable_at(
        &model.model,
        model.revision.as_deref(),
        device,
        &options.spec,
        precision,
    )?;
    memory.apply(&mut runtime)?;
    let chat = runtime.set_chat_template(chat_template)?;
    // The head joins the same VarMap the adapters live in, so one
    // optimizer steps the pair and the artifact holds both. It is
    // registered at the parameter dtype, never the base dtype: a
    // scalar head is exactly the small trained weight that rounds away
    // in half precision.
    let head = RewardHead::fresh(
        &varmap,
        runtime.hidden_size(),
        runtime.device(),
        runtime.param_dtype(),
    )?;
    let report = tune::reward(&runtime, &varmap, &head, &pair_set, &options)?;
    let mut report = ster::json::value(&report);
    chat.annotate(&mut report)?;
    note_precision(&mut report, precision)?;
    note_optimizer(&mut report, &options.durable);
    let artifact = runtime.reward_artifact(&options.spec, head.weight(), report)?;
    super::finish(artifact, &output, &options.durable)
}

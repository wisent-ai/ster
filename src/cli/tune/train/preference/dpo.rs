//! `ster tune dpo`: preference optimization over a contrastive pair set.

use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use dane::json;
use ster::{ChatChoice, DpoLoss, DpoOptions, PairSet, Precision, tune};
use ster::tune::LossSettings;

use super::super::super::{ModelArgs, resolve_pairs};
use super::super::durable::DurableArgs;
use super::super::memory::MemoryArgs;
use super::super::{note_optimizer, note_precision};

use crate::cli::input::{self, InputCheck};

/// `ster tune dpo`
#[derive(Debug, argumenty::Arguments, dane::FromData)]
#[data(rename_all = "camelCase")]
pub(crate) struct DpoArgs {
    #[command(flatten)]
    #[data(flatten)]
    model: ModelArgs,
    /// JSON file with trait_name and contrastive pairs. The positive side
    /// is the chosen response and the negative side the rejected one, so a
    /// steering pair set trains a preference without being rewritten.
    /// Pair-set JSON. Omit it to use the active imported set.
    #[arg(long)]
    pairs: Option<PathBuf>,
    /// Output LoRA adapter safetensors; the identity sidecar is written beside it.
    /// With --full, the checkpoint directory the trained weights are written to.
    #[arg(long)]
    output: PathBuf,
    #[arg(long, required_unless_present = "full", help = concat!("Low-rank dimension shared by every adapter; ", ster::own_name!(), " assumes none"))]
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
    /// Train every base weight, in f32, rather than adapters: --rank and
    /// --alpha are not taken, and the output is a checkpoint directory. The
    /// reference is scored once, before the first step changes the weights.
    #[arg(long, conflicts_with_all = ["rank", "alpha"])]
    #[data(default)]
    full: bool,
    /// Also train adapters on the image path of a vision-language
    /// checkpoint, at --rank and --alpha, for pairs that name images:
    /// projector adapts multi_modal_projector.linear_1 and linear_2; tower
    /// adds every tower layer's q_proj, k_proj, v_proj, out_proj, mlp.fc1
    /// and mlp.fc2.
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
    /// How hard the frozen reference pulls the policy back.
    #[arg(long)]
    beta: f64,
    /// Preference objective: dpo for the sigmoid loss over log-ratios, ipo
    /// for the squared error against 1/(2*beta) over length-normalized
    /// log-ratios, kto for KTO's loss on each side against a reference
    /// point, orpo for ORPO's likelihood and odds ratio with no reference,
    /// simpo for SimPO's reference-free margin of mean log-probabilities.
    #[arg(long, default_value = input::LOSS)]
    #[data(default = "input::default_loss")]
    loss: String,
    /// SimPO's target margin gamma; required with --loss simpo.
    #[arg(long, allow_hyphen_values = true)]
    #[data(default)]
    gamma: Option<f64>,
    /// ORPO's weight lambda on its odds-ratio term; required with --loss orpo.
    #[arg(long, allow_hyphen_values = true)]
    #[data(default)]
    lambda: Option<f64>,
    /// KTO's weight on the chosen side's loss; required with --loss kto.
    #[arg(long, allow_hyphen_values = true)]
    #[data(default)]
    desirable_weight: Option<f64>,
    /// KTO's weight on the rejected side's loss; required with --loss kto.
    #[arg(long, allow_hyphen_values = true)]
    #[data(default)]
    undesirable_weight: Option<f64>,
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
    /// than truncated; a cut response is not the response that was preferred.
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
    /// Pairs, in the shape of --pairs, scored by the run's own loss every
    /// --eval-every steps and after the last.
    #[arg(long)]
    #[data(default)]
    eval_pairs: Option<PathBuf>,
    #[arg(long, help = concat!("Optimizer steps between two scorings of the held-out pairs; ", ster::own_name!(), " assumes none"))]
    #[data(default)]
    eval_every: Option<std::num::NonZeroUsize>,
    /// last writes the weights the last step left; best those of the step
    /// whose held-out loss was lowest, which needs held-out pairs. last when
    /// left out.
    #[arg(long)]
    #[data(default)]
    keep: Option<String>,
}

impl InputCheck for DpoArgs {
    fn check(&self) -> wisent_errors::Fallible<()> {
        self.model.check()?;
        if let Some(pairs) = &self.pairs {
            input::required_path(pairs, "tune/dpo pairs")?;
        }
        input::required_path(&self.output, "tune/dpo output")?;
        self.memory.check()?;
        self.durable.check()
    }
}

pub(in crate::cli::tune) fn dpo(args: DpoArgs) -> Result<dane::Value> {
    let DpoArgs {
        model,
        pairs,
        output,
        rank,
        alpha,
        rank_stabilized,
        dora,
        full,
        train_vision,
        targets,
        layers,
        beta,
        loss,
        gamma,
        lambda,
        desirable_weight,
        undesirable_weight,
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
        eval_pairs,
        eval_every,
        keep,
    } = args;
    let device = model.device;
    let subject = "direct preference optimization";
    ster::lora::refuse_full(full, train_vision, subject)?;
    let mut spec = super::adapter_spec(subject, full, precision, (rank, alpha, rank_stabilized, dora), (&targets, &layers), seed)?;
    spec.vision = train_vision;
    let mut options = DpoOptions {
        spec,
        loss: DpoLoss::parse(&loss)?,
        settings: LossSettings {
            gamma,
            lambda,
            desirable_weight,
            undesirable_weight,
        },
        beta,
        epochs,
        learning_rate,
        accumulation,
        batch: batch_size,
        warmup_steps,
        max_grad_norm,
        max_sequence,
        seed,
        durable: durable.durable(full, subject)?,
        identity: Default::default(),
        validation: None,
    };
    // Every setting is refused before the workspace, the pairs or a weight
    // are read, and the pairs before a weight is mapped.
    options.check()?;
    let validation = tune::Validation::read(("--eval-pairs", eval_pairs.is_some()), eval_every, keep.as_deref())?;
    options.validation = match (validation, &eval_pairs) {
        (Some(validation), Some(path)) => Some((PairSet::load(path)?, validation)),
        _ => None,
    };
    let pairs = resolve_pairs(pairs)?;
    let pair_set = PairSet::load(&pairs)?;
    options.identity = tune::identity(
        &model.model,
        model.revision.as_deref(),
        &[("pairs", pairs.as_path())],
        json!(format!("{chat_template:?}")),
        json!(format!("{precision:?}")),
    )?;
    // The reference the objective measures against is this same
    // runtime with the adapters skipped, so exactly one model is
    // loaded however many times each sequence is scored; with --full it
    // is scored before the first step changes the weights.
    let (mut runtime, varmap, full_source) = super::trainable(
        &model.model,
        model.revision.as_deref(),
        device,
        &options.spec,
        precision,
        &options.durable,
    )?;
    memory.apply(&mut runtime)?;
    let chat = runtime.set_chat_template(chat_template)?;
    let report = tune::dpo(&runtime, &varmap, &pair_set, &options)?;
    let mut report = ster::json::value(&report);
    chat.annotate(&mut report)?;
    note_precision(&mut report, precision)?;
    note_optimizer(&mut report, &options.durable);
    super::finish_trained(&runtime, &varmap, full_source.as_ref(), &options.spec, report, &output, &options.durable)
}

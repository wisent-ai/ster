//! `ster tune`'s subcommands. Each one's flags live beside its handler.

use argumenty::Verbs;

use super::artifact::{EvaluateArgs, ExportArgs, ImportArgs, InspectArgs, MergeArgs};
use super::reft::ReftArgs;
use super::train::{BipoArgs, DecideArgs, DistillArgs, DpoArgs, GrpoArgs, RewardArgs, SftArgs};
use crate::cli::input::InputCheck;

#[derive(Debug, Verbs, dane::FromData)]
#[data(rename_all = "kebab-case")]
pub(crate) enum TuneCommand {
    /// Train LoRA adapters on prompt and completion examples.
    Sft(SftArgs),
    /// Train LoRA adapters on the answers the model gives while steered, so
    /// the unsteered model with them answers as the steered one did.
    Distill(DistillArgs),
    /// Learn a low-rank edit of one layer's states (DiReFT) from prompt and
    /// completion examples, written as an intervention generate applies.
    Reft(ReftArgs),
    /// Train LoRA adapters to prefer one side of each contrastive pair.
    Dpo(DpoArgs),
    /// Learn one steering vector by bi-directional preference optimization
    /// (BiPO): +v prefers each pair's positive side, -v its negative side.
    Bipo(BipoArgs),
    /// Train a scalar reward head that ranks the two sides of each pair.
    Reward(RewardArgs),
    /// Optimize the policy against a reward, using a sampled group as baseline.
    Grpo(GrpoArgs),
    #[command(about = concat!("Train LoRA adapters to answer typed decisions with calibrated probabilities, from labelled decisions — ", ster::own_name!(), "'s RLCD"))]
    Decide(DecideArgs),
    /// Fold a LoRA adapter into the base weights as a standalone checkpoint.
    Merge(MergeArgs),
    /// Write a LoRA adapter as a PEFT adapter directory (adapter_config.json,
    /// adapter_model.safetensors, the base's tokenizer.json) for vLLM and peft.
    Export(ExportArgs),
    /// Read a PEFT LoRA adapter directory into a Ster adapter of the base it
    /// adapts, so generate, serve, merge and export read it.
    Import(ImportArgs),
    /// Score a checkpoint on held-out examples: loss and perplexity, no training.
    Evaluate(EvaluateArgs),
    #[command(about = concat!("Print and validate a ", ster::own_name!(), " LoRA adapter artifact"))]
    Inspect(InspectArgs),
}

impl InputCheck for TuneCommand {
    fn check(&self) -> wisent_errors::Fallible<()> {
        match self {
            Self::Sft(args) => args.check(),
            Self::Distill(args) => args.check(),
            Self::Reft(args) => args.check(),
            Self::Dpo(args) => args.check(),
            Self::Bipo(args) => args.check(),
            Self::Reward(args) => args.check(),
            Self::Grpo(args) => args.check(),
            Self::Decide(args) => args.check(),
            Self::Merge(args) => args.check(),
            Self::Export(args) => args.check(),
            Self::Import(args) => args.check(),
            Self::Evaluate(args) => args.check(),
            Self::Inspect(args) => args.check(),
        }
    }
}

//! `ster vector sae feature` and `ster vector sae rank`: a sparse
//! autoencoder's features as steering directions.

use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use ster::{
    ChatChoice, PairSet, Precision,
    sae::Autoencoder,
    workflow::{self, parse_layers},
};

use super::super::{ModelArgs, resolve_pairs};

/// Where the autoencoder is read from, shared by both commands.
#[derive(Debug, argumenty::Arguments)]
pub(in crate::cli) struct SaeArgs {
    /// Directory holding SAELens' cfg.json and sae_weights.safetensors or
    /// Gemma Scope's params.npz, or a Hugging Face repository id that does.
    #[arg(long)]
    sae: String,
    /// The folder inside --sae holding this autoencoder's files, for a
    /// release of many (such as layer_12/width_16k/average_l0_71).
    #[arg(long)]
    sae_path: Option<String>,
    /// Revision of a --sae repository; omitted reads its default branch.
    #[arg(long)]
    sae_revision: Option<String>,
}

impl SaeArgs {
    fn read(&self) -> Result<Autoencoder> {
        Autoencoder::read(&self.sae, self.sae_path.as_deref(), self.sae_revision.as_deref())
    }
}

/// `ster vector sae`: a sparse autoencoder's features as steering directions.
#[derive(Debug, argumenty::Verbs)]
pub(in crate::cli) enum SaeCommand {
    /// Write one sparse-autoencoder feature's decoder direction as a
    /// steering artifact.
    Feature(FeatureArgs),
    /// Rank a sparse autoencoder's features by how much more the pairs'
    /// positive sides activate them than their negative sides.
    Rank(RankArgs),
}

pub(in crate::cli) fn run(command: SaeCommand) -> Result<()> {
    match command {
        SaeCommand::Feature(args) => feature(args),
        SaeCommand::Rank(args) => rank(args),
    }
}

/// `ster vector sae feature`
#[derive(Debug, argumenty::Arguments)]
pub(in crate::cli) struct FeatureArgs {
    #[command(flatten)]
    model: ModelArgs,
    #[command(flatten)]
    sae: SaeArgs,
    #[arg(long, help = concat!("The model layer whose residual stream the autoencoder reads, which the direction is added at; ", ster::own_name!(), " assumes none"))]
    layer: usize,
    /// The feature whose decoder direction is written.
    #[arg(long)]
    feature: usize,
    #[arg(long, help = concat!("Output ", ster::own_name!(), " steering artifact"))]
    output: PathBuf,
    /// Dtype the base weights are mapped at: f32, f16, or bf16. bf16 needs
    /// --device metal or cuda.
    #[arg(long, default_value = "f32", value_parser = Precision::parse)]
    precision: Precision,
}

/// `ster vector sae rank`
#[derive(Debug, argumenty::Arguments)]
pub(in crate::cli) struct RankArgs {
    #[command(flatten)]
    model: ModelArgs,
    #[command(flatten)]
    sae: SaeArgs,
    /// Pair-set JSON. Omit it to use the active imported set.
    #[arg(long)]
    pairs: Option<PathBuf>,
    #[arg(long, help = concat!("The model layer whose residual stream the autoencoder reads; ", ster::own_name!(), " assumes none"))]
    layer: usize,
    #[arg(long, help = concat!("How many features to print, the best first; ", ster::own_name!(), " assumes none"))]
    top: usize,
    /// auto reads every pair through the model's own chat template when
    /// it publishes one, off reads it as raw text.
    #[arg(long, default_value = "auto", value_parser = ChatChoice::parse)]
    chat_template: ChatChoice,
    /// Dtype the base weights are mapped at: f32, f16, or bf16. bf16 needs
    /// --device metal or cuda.
    #[arg(long, default_value = "f32", value_parser = Precision::parse)]
    precision: Precision,
}

pub(in crate::cli) fn feature(args: FeatureArgs) -> Result<()> {
    let FeatureArgs {
        model,
        sae,
        layer,
        feature,
        output,
        precision,
    } = args;
    // The autoencoder and its feature read no model, so a wrong file or a
    // feature past it is refused before the checkpoint is paid for.
    let autoencoder = sae.read()?;
    autoencoder.direction(feature)?;
    let runtime = model.load_at(precision)?;
    parse_layers(&layer.to_string(), runtime.layer_count())?;
    let artifact = workflow::sae_feature(&runtime, &autoencoder, layer, feature)?;
    artifact.save(&output)?;
    super::super::answer(&workflow::artifact_summary(&artifact))
}

pub(in crate::cli) fn rank(args: RankArgs) -> Result<()> {
    let RankArgs {
        model,
        sae,
        pairs,
        layer,
        top,
        chat_template,
        precision,
    } = args;
    // The count, the pairs and the autoencoder read no model, so each is
    // refused before the checkpoint is paid for.
    workflow::check_top(top)?;
    let pairs = resolve_pairs(pairs)?;
    let pair_set = PairSet::load(&pairs)?;
    let autoencoder = sae.read()?;
    let mut runtime = model.load_at(precision)?;
    let chat = runtime.set_chat_template(chat_template)?;
    parse_layers(&layer.to_string(), runtime.layer_count())?;
    let ranking = workflow::sae_rank(&runtime, &autoencoder, &pair_set, layer, top)?;
    let mut summary = ster::json::value(&ranking);
    chat.annotate(&mut summary)?;
    super::super::answer(&summary)
}

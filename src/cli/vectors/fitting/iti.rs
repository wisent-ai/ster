//! `ster vector iti`: an inference-time intervention fitted on a pair set
//! and written as a steering artifact.

use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use ster::{
    ChatChoice, PairSet, Precision,
    workflow::{self, parse_layers},
};

use super::super::{ModelArgs, resolve_pairs};

/// `ster vector iti`
#[derive(Debug, argumenty::Arguments)]
pub(in crate::cli) struct ItiArgs {
    #[command(flatten)]
    model: ModelArgs,
    /// Pair-set JSON. Omit it to use the active imported set.
    #[arg(long)]
    pairs: Option<PathBuf>,
    #[arg(long, help = concat!("Output ", ster::own_name!(), " steering artifact"))]
    output: PathBuf,
    /// Comma-separated layers, half-open ranges such as 8..16, or all:
    /// the layers whose heads are probed.
    #[arg(long, default_value = "all")]
    layers: String,
    #[arg(long, help = concat!("How many heads the intervention moves, the best on the holdout; ", ster::own_name!(), " assumes none"))]
    heads: usize,
    #[arg(long, help = concat!("Fraction of the pairs held out to rank the heads on, above zero and below one; ", ster::own_name!(), " assumes none"))]
    holdout: f64,
    /// auto reads every pair through the model's own chat template when
    /// it publishes one, off reads it as raw text.
    #[arg(long, default_value = "auto", value_parser = ChatChoice::parse)]
    chat_template: ChatChoice,
    /// Dtype the base weights are mapped at: f32, f16, or bf16. bf16 needs
    /// --device metal or cuda.
    #[arg(long, default_value = "f32", value_parser = Precision::parse)]
    precision: Precision,
}

pub(in crate::cli) fn iti(args: ItiArgs) -> Result<()> {
    let ItiArgs {
        model,
        pairs,
        output,
        layers,
        heads,
        holdout,
        chat_template,
        precision,
    } = args;
    // The head count, the pair set and the holdout read no model, so each
    // is refused before the checkpoint is paid for.
    workflow::check_heads(heads)?;
    let pairs = resolve_pairs(pairs)?;
    let pair_set = PairSet::load(&pairs)?;
    workflow::split_holdout(&pair_set, holdout)?;
    let mut runtime = model.load_at(precision)?;
    let chat = runtime.set_chat_template(chat_template)?;
    let layers = parse_layers(&layers, runtime.layer_count())?;
    let intervention = workflow::iti(&runtime, &pair_set, &layers, heads, holdout)?;
    intervention.artifact.save(&output)?;
    let mut summary = intervention.summary();
    chat.annotate(&mut summary)?;
    super::super::answer(&summary)
}

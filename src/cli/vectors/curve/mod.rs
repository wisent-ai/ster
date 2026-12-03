//! `ster vector curve`: how many pairs a direction needs, read off one
//! method fitted on growing first parts of a pair set and scored on the same
//! held-out pairs.

use std::num::NonZeroUsize;
use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use ster::{
    ChatChoice, PairSet, Precision, TrainingMethod,
    workflow::{self, parse_layers},
};

use super::super::{ModelArgs, resolve_pairs};
use super::SettingsArgs;

/// `ster vector curve`
#[derive(Debug, argumenty::Arguments)]
pub(in crate::cli) struct CurveArgs {
    #[command(flatten)]
    model: ModelArgs,
    /// Pair-set JSON. Omit it to use the active imported set.
    #[arg(long)]
    pairs: Option<PathBuf>,
    /// Comma-separated layers, half-open ranges such as 8..16, or all.
    #[arg(long, default_value = "all")]
    layers: String,
    /// Direction training method: caa, pca, logistic, median or lda.
    #[arg(long, value_parser = TrainingMethod::parse)]
    method: TrainingMethod,
    #[arg(long, help = concat!("Fraction of the pairs held out to score every size on, above zero and below one; ", ster::own_name!(), " assumes none"))]
    holdout: f64,
    #[arg(long, value_delimiter = ',', required = true, help = concat!("Comma-separated numbers of pairs to fit on, each at most the pairs left after the holdout; ", ster::own_name!(), " assumes none"))]
    sizes: Vec<NonZeroUsize>,
    /// auto reads every pair through the model's own chat template when it
    /// publishes one, off reads it as raw text.
    #[arg(long, default_value = "auto", value_parser = ChatChoice::parse)]
    chat_template: ChatChoice,
    /// Dtype the base weights are mapped at: f32, f16, or bf16. bf16 needs
    /// --device metal or cuda.
    #[arg(long, default_value = "f32", value_parser = Precision::parse)]
    precision: Precision,
    /// The positions each side's read keeps: last, mean or answer-mean.
    #[arg(long, default_value = "last")]
    position: String,
    #[command(flatten)]
    settings: SettingsArgs,
}

pub(in crate::cli) fn curve(args: CurveArgs) -> Result<()> {
    let CurveArgs {
        model,
        pairs,
        layers,
        method,
        holdout,
        sizes,
        chat_template,
        precision,
        position,
        settings,
    } = args;
    let reading = settings.reading(&position)?;
    reading.settings.check(&[method])?;
    let pairs = resolve_pairs(pairs)?;
    let pair_set = PairSet::load(&pairs)?;
    // The holdout, the sizes and the method read no model, so each is
    // refused before the checkpoint is paid for; a curve takes no seed, so
    // `random` is refused here.
    workflow::check_sizes(&pair_set, holdout, &sizes, method)?;
    ster::representation::check_seed(method, None)?;
    let mut runtime = model.load_at(precision)?;
    let chat = runtime.set_chat_template(chat_template)?;
    let layers = parse_layers(&layers, runtime.layer_count())?;
    let report = workflow::curve(&runtime, &pair_set, &layers, method, holdout, &sizes, &reading)?;
    let mut report = ster::json::value(&report);
    chat.annotate(&mut report)?;
    super::super::answer(&report)
}

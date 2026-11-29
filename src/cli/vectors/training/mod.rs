//! `ster vector train` and `ster vector optimize`: a direction fitted from a
//! pair set at the layers asked, or chosen among every layer, method and
//! position on the pairs held out.

use super::*;

/// `ster vector train`
#[derive(Debug, argumenty::Arguments)]
pub(in crate::cli) struct TrainArgs {
    #[command(flatten)]
    model: ModelArgs,
    /// Pair-set JSON. Omit it to use the active imported set.
    #[arg(long)]
    pairs: Option<PathBuf>,
    #[arg(long, help = concat!("Output ", ster::own_name!(), " steering artifact"))]
    output: PathBuf,
    /// Comma-separated layers, half-open ranges such as 8..16, or all.
    #[arg(long, default_value = "all")]
    layers: String,
    /// Direction training method: caa, pca, logistic, or random (a seeded
    /// unit vector per layer, the control a fitted direction is measured
    /// against; it needs --seed). Parsed by clap, so a typo is a usage
    /// error before a checkpoint is loaded.
    #[arg(long, default_value = "caa", value_parser = TrainingMethod::parse)]
    method: TrainingMethod,
    /// The seed --method random draws its directions with; refused with any
    /// other method, which fits its direction from the pairs.
    #[arg(long)]
    seed: Option<u64>,
    /// auto reads every pair through the model's own chat template when
    /// it publishes one, off reads it as raw text. A direction is fitted
    /// in whatever space the pairs were read in and added in whatever
    /// space generation runs in, so a direction fitted off and applied
    /// auto is measured in one space and steers another.
    #[arg(long, default_value = "auto", value_parser = ChatChoice::parse)]
    chat_template: ChatChoice,
    /// Dtype the base weights are mapped at: f32, f16, or bf16. A
    /// direction is fitted in whatever space the prompts were read in, so
    /// two artifacts trained at different precisions are not
    /// interchangeable. bf16 needs --device metal or cuda.
    #[arg(long, default_value = "f32", value_parser = Precision::parse)]
    precision: Precision,
    /// The positions each side's read keeps: last (the last token), mean
    /// (every token) or answer-mean (the tokens of each side's answer after
    /// the pair's prompt). Recorded in the artifact, which evaluate reads
    /// at the same positions.
    #[arg(long, default_value = "last")]
    position: String,
    #[command(flatten)]
    settings: SettingsArgs,
}

/// `ster vector optimize`
#[derive(Debug, argumenty::Arguments)]
pub(in crate::cli) struct OptimizeArgs {
    #[command(flatten)]
    model: ModelArgs,
    /// Pair-set JSON. Omit it to use the active imported set.
    #[arg(long)]
    pairs: Option<PathBuf>,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value = "all")]
    layers: String,
    /// auto reads every pair through the model's own chat template when
    /// it publishes one, off reads it as raw text.
    #[arg(long, default_value = "auto", value_parser = ChatChoice::parse)]
    chat_template: ChatChoice,
    /// Dtype the base weights are mapped at: f32, f16, or bf16. bf16 needs
    /// --device metal or cuda.
    #[arg(long, default_value = "f32", value_parser = Precision::parse)]
    precision: Precision,
    #[arg(long, help = concat!("Fraction of the pairs held out to rank candidates on, above zero and below one; ", ster::own_name!(), " assumes none"))]
    holdout: f64,
    /// The positions ranked beside every layer and method, comma-separated
    /// from last, mean and answer-mean.
    #[arg(long, default_value = "last")]
    positions: String,
    #[command(flatten)]
    settings: SettingsArgs,
    /// With --strengths, the chosen artifact is also measured at each
    /// strength on the held-out pairs, and with --neutral on neutral text.
    #[command(flatten)]
    strength: strength::StrengthArgs,
}

pub(super) fn train(args: TrainArgs) -> Result<()> {
    let TrainArgs {
        model,
        pairs,
        output,
        layers,
        method,
        seed,
        chat_template,
        precision,
        position,
        settings,
    } = args;
    // The seed, the positions and the settings read no model and no pair,
    // so they are refused first.
    ster::representation::check_seed(method, seed)?;
    let reading = settings.reading(&position)?;
    reading.settings.check(&[method])?;
    let pairs = resolve_pairs(pairs)?;
    // The pair set is read before the weights, so a set that cannot be read
    // is refused before the checkpoint is paid for.
    let pair_set = PairSet::load(&pairs)?;
    let mut runtime = model.load_at(precision)?;
    let chat = runtime.set_chat_template(chat_template)?;
    let layers = parse_layers(&layers, runtime.layer_count())?;
    let artifact = workflow::train(&runtime, &pair_set, &layers, method, seed, &reading)?;
    artifact.save(&output)?;
    let mut summary = workflow::artifact_summary(&artifact);
    chat.annotate(&mut summary)?;
    super::super::answer(&summary)?;
    Ok(())
}
pub(super) fn optimize(args: OptimizeArgs) -> Result<()> {
    let OptimizeArgs {
        model,
        pairs,
        output,
        layers,
        chat_template,
        precision,
        holdout,
        positions,
        settings,
        strength,
    } = args;
    let positions = workflow::Position::parse_list(&positions)?;
    let settings = settings.settings();
    settings.check(&TrainingMethod::fitted(&settings))?;
    let strength = strength.options()?;
    let pairs = resolve_pairs(pairs)?;
    // The pair set and the holdout read no model, so both are refused before
    // the checkpoint is paid for.
    let pair_set = PairSet::load(&pairs)?;
    let held = workflow::split_holdout(&pair_set, holdout)?;
    let mut runtime = model.load_at(precision)?;
    let chat = runtime.set_chat_template(chat_template)?;
    let layers = parse_layers(&layers, runtime.layer_count())?;
    let selection = workflow::optimize(&runtime, &pair_set, &layers, holdout, &positions, &settings)?;
    selection.artifact.save(&output)?;
    let mut summary = selection.summary();
    // The chosen direction is measured at each strength on the pairs held
    // out from its ranking, so the strength is not chosen on the pairs the
    // direction was ranked on.
    if let Some(options) = strength {
        let held = PairSet {
            pairs: pair_set.pairs[held.fit_pairs..].to_vec(),
            ..pair_set.clone()
        };
        let measured = tune::strengths(&runtime, &held, &selection.artifact, &options)?;
        summary
            .as_object_mut()
            .expect("a selection summary is an object")
            .insert("strength".to_owned(), ster::json::value(&measured));
    }
    chat.annotate(&mut summary)?;
    super::super::answer(&summary)?;
    Ok(())
}

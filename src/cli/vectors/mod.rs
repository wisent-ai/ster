//! `ster vector` — training a direction, choosing one, scoring one, reading
//! one, and comparing several — beside the commands that use a model the
//! same way: generating with it, exporting representations, parity, and
//! the first-use walkthrough.

use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use ster::{
    ChatChoice, PairSet, Precision, SteeringArtifact, TrainingMethod, tune,
    workflow::{self, parse_layers},
};

use super::onboarding;

mod ablate;
#[path = "generate/certified.rs"]
mod certified;
#[path = "artifacts/combine.rs"]
mod combine;
#[path = "artifacts/compare.rs"]
mod compare;
mod curve;
mod extract;
mod generate;
#[path = "artifacts/interop.rs"]
mod interop;
#[path = "fitting/iti.rs"]
mod iti;
mod parity;
#[path = "artifacts/project.rs"]
mod project;
#[path = "fitting/sae.rs"]
mod sae;
mod settings;
mod strength;
mod sweep;

pub(super) use extract::{ExtractArgs, extract};
pub(super) use generate::GenerateArgs;
pub(super) use generate::flags::SteeringArgs;
pub(super) use generate::run::generate;
pub(super) use parity::{ParityArgs, parity};
pub(in crate::cli) use settings::SettingsArgs;

mod training;
use training::{OptimizeArgs, TrainArgs, optimize, train};

use super::{ModelArgs, resolve_pairs};

/// `ster vector`: every operation on a steering artifact.
#[derive(Debug, argumenty::Verbs)]
pub(super) enum VectorCommand {
    /// Train steering vectors from positive and negative prompts.
    Train(TrainArgs),
    /// Select the best method and layer on a holdout of the pairs.
    Optimize(OptimizeArgs),
    /// Fit one method on growing numbers of pairs and score each on the same
    /// held-out pairs: how many pairs a direction needs.
    Curve(curve::CurveArgs),
    /// Measure pair ordering for a steering artifact.
    Evaluate(EvaluateArgs),
    #[command(about = concat!("Summarize and validate a ", ster::own_name!(), " steering artifact"))]
    Inspect(InspectArgs),
    /// Compare artifacts fitted for different traits on one model: cosine
    /// similarity per layer, what each holds that the others do not span,
    /// and the groups they fall into.
    Compare(compare::CompareArgs),
    /// Show where an artifact moves the model's states at one layer: every
    /// pair side read with and without it, projected onto the principal
    /// components of the unsteered reads.
    Project(project::ProjectArgs),
    /// Score a text token by token along an artifact's direction: every
    /// token's state at one layer projected onto the unit direction there.
    Score(project::ScoreArgs),
    /// Write an artifact's direction out of a checkpoint's weights: the
    /// residual-stream writes at its layers lose that share of it, and the
    /// model carries the change with no artifact beside it.
    Ablate(ablate::AblateArgs),
    /// Fit an inference-time intervention: probe every attention head on
    /// the pairs, keep the heads that separate them best on a holdout, and
    /// write their mass-mean shifts, mapped into the residual stream, as a
    /// steering artifact.
    Iti(iti::ItiArgs),
    /// A sparse autoencoder's features as steering directions: `feature`
    /// writes one, `rank` ranks them by the pairs.
    #[command(subcommand)]
    Sae(sae::SaeCommand),
    /// Write a steering artifact as a llama.cpp control vector.
    Export(interop::ExportArgs),
    /// Read a llama.cpp control vector as a steering artifact.
    Import(interop::ImportArgs),
    /// Answer prompts at every strength and layer of an artifact, and score
    /// each answer along a probe artifact and against the unsteered model.
    Sweep(sweep::SweepArgs),
    /// Write one artifact from several: a weighted sum of their directions,
    /// with directions projected out.
    Combine(combine::CombineArgs),
}

pub(super) fn run(command: VectorCommand) -> Result<()> {
    match command {
        VectorCommand::Train(args) => train(args),
        VectorCommand::Optimize(args) => optimize(args),
        VectorCommand::Curve(args) => curve::curve(args),
        VectorCommand::Evaluate(args) => evaluate(args),
        VectorCommand::Inspect(args) => inspect(args),
        VectorCommand::Compare(args) => compare::compare(args),
        VectorCommand::Project(args) => project::project(args),
        VectorCommand::Score(args) => project::score(args),
        VectorCommand::Ablate(args) => ablate::ablate(args),
        VectorCommand::Iti(args) => iti::iti(args),
        VectorCommand::Sae(command) => sae::run(command),
        VectorCommand::Export(args) => interop::export(args),
        VectorCommand::Import(args) => interop::import(args),
        VectorCommand::Sweep(args) => sweep::sweep(args),
        VectorCommand::Combine(args) => combine::combine(args),
    }
}

/// `ster vector evaluate`
#[derive(Debug, argumenty::Arguments)]
pub(super) struct EvaluateArgs {
    #[command(flatten)]
    model: ModelArgs,
    /// Pair-set JSON. Omit it to use the active imported set.
    #[arg(long)]
    pairs: Option<PathBuf>,
    #[arg(long)]
    vector: PathBuf,
    /// auto reads every pair through the model's own chat template when
    /// it publishes one, off reads it as raw text. It should match the
    /// run that trained the artifact for the same reason --precision
    /// should.
    #[arg(long, default_value = "auto", value_parser = ChatChoice::parse)]
    chat_template: ChatChoice,
    /// Dtype the base weights are mapped at: f32, f16, or bf16. It should
    /// match the run that trained the artifact, or the score measures the
    /// direction in a space it was not fitted in.
    #[arg(long, default_value = "f32", value_parser = Precision::parse)]
    precision: Precision,
    #[command(flatten)]
    strength: strength::StrengthArgs,
}

/// `ster vector inspect`
#[derive(Debug, argumenty::Arguments)]
pub(super) struct InspectArgs {
    #[arg(value_name = "ARTIFACT")]
    artifact: PathBuf,
}

/// `ster onboarding`
#[derive(Debug, argumenty::Arguments)]
pub(super) struct OnboardingArgs {
    /// Discard recorded progress and evidence, then show the walkthrough again.
    #[arg(long)]
    reset: bool,
    /// Existing canonical pair-set JSON to validate, persist, and make active.
    #[arg(long)]
    import_pairs: Option<PathBuf>,
    /// Stable workspace name; defaults to the source file name.
    #[arg(long, requires = "import_pairs")]
    name: Option<String>,
}

pub(super) fn evaluate(args: EvaluateArgs) -> Result<()> {
    let EvaluateArgs {
        model,
        pairs,
        vector,
        chat_template,
        precision,
        strength,
    } = args;
    let strength = strength.options()?;
    let pairs = resolve_pairs(pairs)?;
    let pair_set = PairSet::load(&pairs)?;
    let mut runtime = model.load_at(precision)?;
    let chat = runtime.set_chat_template(chat_template)?;
    let artifact = SteeringArtifact::load(&vector)?;
    // The artifact now records the precision and the format it was
    // fitted in, so the advice `--precision` has always given can
    // finally be checked. Same helper the tune half uses.
    tune::warn_on_provenance(&vector, "direction", &runtime);
    let report = workflow::evaluate(&runtime, &pair_set, &artifact)?;
    let mut report = ster::json::value(&report);
    if let Some(options) = strength {
        let selection = tune::strengths(&runtime, &pair_set, &artifact, &options)?;
        // `json::value(&report)` of `#[derive(Serialize)] pub struct
        // EvaluationReport`, a struct with named fields, is an object.
        report
            .as_object_mut()
            .expect("an evaluation report is a struct with named fields")
            .insert(
                "strength".to_owned(),
                ster::json::value(&selection),
            );
    }
    chat.annotate(&mut report)?;
    super::answer(&report)?;
    Ok(())
}
pub(super) fn inspect(args: InspectArgs) -> Result<()> {
    let InspectArgs { artifact } = args;
    let artifact = SteeringArtifact::load(&artifact)?;
    super::answer(&workflow::artifact_summary(&artifact))?;
    Ok(())
}
pub(super) fn onboarding(args: OnboardingArgs) -> Result<()> {
    let OnboardingArgs {
        reset,
        import_pairs,
        name,
    } = args;
    onboarding::run(reset, import_pairs.as_deref(), name.as_deref())?;
    Ok(())
}

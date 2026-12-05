//! `ster vector export` and `ster vector import`: a steering artifact as a
//! llama.cpp control vector, and a control vector as a steering artifact.

use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use ster::{Precision, SteeringArtifact, failures::file, runtime::Checkpoint, workflow};

use super::super::ModelArgs;

/// The control vector layout; gguf, llama.cpp's, is the one there is.
#[derive(Debug, Clone, Copy, argumenty::Choice)]
pub(in crate::cli) enum ControlFormat {
    Gguf,
}

/// `ster vector export`
#[derive(Debug, argumenty::Arguments)]
pub(in crate::cli) struct ExportArgs {
    /// The model the artifact steers, whose config.json names the
    /// model_type the control vector carries as its model hint.
    #[arg(long)]
    model: String,
    #[arg(long)]
    revision: Option<String>,
    /// The steering artifact to write.
    #[arg(long)]
    vector: PathBuf,
    /// The layout to write; gguf is llama.cpp's control vector.
    #[arg(long, value_enum)]
    format: ControlFormat,
    /// The control vector file to write.
    #[arg(long)]
    output: PathBuf,
}

/// `ster vector import`
#[derive(Debug, argumenty::Arguments)]
pub(in crate::cli) struct ImportArgs {
    #[command(flatten)]
    model: ModelArgs,
    /// The control vector to read.
    #[arg(long)]
    input: PathBuf,
    /// The layout to read; gguf is llama.cpp's control vector.
    #[arg(long, value_enum)]
    format: ControlFormat,
    #[arg(long, help = concat!("The trait the artifact is named for; ", ster::own_name!(), " assumes none"))]
    trait_name: String,
    #[arg(long, help = concat!("Output ", ster::own_name!(), " steering artifact"))]
    output: PathBuf,
    /// Dtype the base weights are mapped at: f32, f16, or bf16, recorded in
    /// the artifact as every artifact records it.
    #[arg(long, default_value = "f32", value_parser = Precision::parse)]
    precision: Precision,
}

pub(in crate::cli) fn export(args: ExportArgs) -> Result<()> {
    let ExportArgs { model, revision, vector, format: ControlFormat::Gguf, output } = args;
    let artifact = SteeringArtifact::load(&vector)?;
    // The model hint is the checkpoint's own model_type, read from its
    // config.json without mapping a weight.
    let checkpoint = Checkpoint::resolve(&model, revision.as_deref())?;
    let text = std::fs::read_to_string(&checkpoint.config)
        .map_err(|error| file::read::refusal("the model's config", &checkpoint.config, &error))?;
    let config: dane::Value = dane::from_str(&text)
        .map_err(|error| file::json::refusal("the model's config", "a JSON object", &checkpoint.config, &error))?;
    // fallback: a config that names no model_type gives the control vector an empty hint, which llama.cpp reads as none.
    let hint = config.get("model_type").and_then(dane::Value::as_str).unwrap_or_default().to_owned();
    let report = workflow::export_control_vector(&artifact, &vector.display().to_string(), &hint, &output)?;
    super::super::answer(&report)
}

pub(in crate::cli) fn import(args: ImportArgs) -> Result<()> {
    let ImportArgs { model, input, format: ControlFormat::Gguf, trait_name, output, precision } = args;
    let runtime = model.load_at(precision)?;
    let artifact = workflow::import_control_vector(&runtime, &input, &trait_name)?;
    artifact.save(&output)?;
    super::super::answer(&workflow::artifact_summary(&artifact))
}

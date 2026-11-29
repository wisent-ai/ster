//! Existing adapter operations return their actual document; CLI and native
//! request frontends own rendering, not a second implementation.

use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use candle_core::Device;
use dane::json;
use ster::{ChatChoice, EvaluateOptions, ExampleSet, Precision, Runtime, lora, tune};

use super::super::ModelArgs;
use super::note_precision;

use crate::cli::input::{self, InputCheck};

/// `ster tune merge`
#[derive(Debug, argumenty::Arguments, dane::FromData)]
#[data(rename_all = "camelCase")]
pub(crate) struct MergeArgs {
    #[command(flatten)]
    #[data(flatten)]
    model: ModelArgs,
    /// The adapter to fold in. It must have been trained for this exact
    /// model, and must be a generation adapter rather than a reward model.
    #[arg(long)]
    adapter: PathBuf,
    /// Directory to write. It receives model.safetensors beside the
    /// source's own config.json and tokenizer.json, plus whichever of
    /// tokenizer_config.json and chat_template.jinja the source
    /// published, which together are what --model accepts. Those last
    /// two are where a chat template lives, so a source that published
    /// one merges to a checkpoint that still reports applied rather
    /// than absent.
    #[arg(long)]
    output: PathBuf,
}

// The declared export format is a native protocol identity, not a classifier.
#[derive(Debug, Clone, Copy, argumenty::Choice, dane::FromData)]
#[data(rename_all = "lowercase")]
enum ExportFormat {
    Peft,
}

/// `ster tune export`
#[derive(Debug, argumenty::Arguments, dane::FromData)]
#[data(rename_all = "camelCase")]
pub(crate) struct ExportArgs {
    #[command(flatten)]
    #[data(flatten)]
    model: ModelArgs,
    /// The adapter to write. It must have been trained for this exact
    /// model, and must be a generation adapter rather than a reward model.
    #[arg(long)]
    adapter: PathBuf,
    /// The layout to write. peft is the one there is: adapter_config.json
    /// and adapter_model.safetensors named after the base checkpoint's own
    /// projections, beside the base's tokenizer.json.
    #[arg(long, value_enum)]
    format: ExportFormat,
    /// Directory to write.
    #[arg(long)]
    output: PathBuf,
}

/// `ster tune import`
#[derive(Debug, argumenty::Arguments, dane::FromData)]
#[data(rename_all = "camelCase")]
pub(crate) struct ImportArgs {
    #[command(flatten)]
    #[data(flatten)]
    model: ModelArgs,
    /// The PEFT LoRA adapter directory to read: adapter_config.json and
    /// adapter_model.safetensors, trained on this exact model.
    #[arg(long)]
    peft: PathBuf,
    /// Output LoRA adapter safetensors; the identity sidecar is written beside it.
    #[arg(long)]
    output: PathBuf,
}

/// `ster tune evaluate`
#[derive(Debug, argumenty::Arguments, dane::FromData)]
#[data(rename_all = "camelCase")]
pub(crate) struct EvaluateArgs {
    #[command(flatten)]
    #[data(flatten)]
    model: ModelArgs,
    /// JSON file shaped as {"examples": [{"prompt": "...", "completion": "..."}]};
    /// an example may add "system": "..." for the system turn it is served under.
    #[arg(long)]
    examples: PathBuf,
    /// Frozen LoRA adapter to attach before scoring. Omit it to score the
    /// bare checkpoint, which is the run the adapter is compared against.
    #[arg(long)]
    adapter: Option<PathBuf>,
    #[arg(long, help = concat!("Examples longer than this many tokens are skipped rather than truncated; a cut completion is not the completion being scored. ", ster::own_name!(), " assumes none; it must match the run being compared against"))]
    max_sequence: usize,
    /// auto scores every example in the shape the model's own chat
    /// template renders, when it publishes one; off scores raw text. It
    /// must match the run that trained the adapter, or the score measures
    /// a format the adapter never saw.
    #[arg(long, default_value = "auto", value_parser = ChatChoice::parse)]
    #[data(default = "input::default_chat_template")]
    chat_template: ChatChoice,
    #[arg(long, help = concat!("Examples folded into one forward pass; ", ster::own_name!(), " assumes none"))]
    batch_size: usize,
    /// Dtype the frozen base weights are mapped at: f32, f16, or bf16.
    /// A score is only comparable with another score taken at the same
    /// precision. bf16 needs --device metal or cuda.
    #[arg(long, default_value = "f32", value_parser = Precision::parse)]
    #[data(default = "input::default_precision")]
    precision: Precision,
}

/// `ster tune inspect`
#[derive(Debug, argumenty::Arguments, dane::FromData)]
#[data(rename_all = "camelCase")]
pub(crate) struct InspectArgs {
    #[arg(value_name = "ARTIFACT")]
    artifact: PathBuf,
}

impl InputCheck for MergeArgs {
    fn check(&self) -> wisent_errors::Fallible<()> {
        self.model.check()?;
        input::required_path(&self.adapter, "tune/merge adapter")?;
        input::required_path(&self.output, "tune/merge output")
    }
}

impl InputCheck for ExportArgs {
    fn check(&self) -> wisent_errors::Fallible<()> {
        self.model.check()?;
        input::required_path(&self.adapter, "tune/export adapter")?;
        input::required_path(&self.output, "tune/export output")
    }
}

impl InputCheck for ImportArgs {
    fn check(&self) -> wisent_errors::Fallible<()> {
        self.model.check()?;
        input::required_path(&self.peft, "tune/import peft")?;
        input::required_path(&self.output, "tune/import output")
    }
}

impl InputCheck for EvaluateArgs {
    fn check(&self) -> wisent_errors::Fallible<()> {
        self.model.check()?;
        input::required_path(&self.examples, "tune/evaluate examples")?;
        if let Some(adapter) = &self.adapter {
            input::required_path(adapter, "tune/evaluate adapter")?;
        }
        Ok(())
    }
}

impl InputCheck for InspectArgs {
    fn check(&self) -> wisent_errors::Fallible<()> {
        input::required_path(&self.artifact, "tune/inspect artifact")
    }
}

pub(super) fn merge(args: MergeArgs) -> Result<dane::Value> {
    let MergeArgs {
        model,
        adapter,
        output,
    } = args;
    // No device and no runtime: merging rewrites tensors and never runs
    // the model, so it resolves the checkpoint's files without mapping
    // them.
    let report = tune::merge(&model.model, model.revision.as_deref(), &adapter, &output)?;
    Ok(json!({ "report": report }))
}

pub(super) fn export(args: ExportArgs) -> Result<dane::Value> {
    let ExportArgs {
        model,
        adapter,
        format,
        output,
    } = args;
    // Like merge, export renames tensors and never runs the model.
    let report = match format {
        ExportFormat::Peft => {
            tune::export_peft(&model.model, model.revision.as_deref(), &adapter, &output)?
        }
    };
    Ok(json!({ "report": report }))
}

pub(super) fn import(args: ImportArgs) -> Result<dane::Value> {
    let ImportArgs { model, peft, output } = args;
    // Like export, import renames tensors and never runs the model.
    let report = tune::import_peft(&model.model, model.revision.as_deref(), &peft, &output)?;
    Ok(json!({ "path": output.display().to_string(), "report": report }))
}

pub(super) fn evaluate(args: EvaluateArgs) -> Result<dane::Value> {
    let EvaluateArgs {
        model,
        examples,
        adapter,
        max_sequence,
        chat_template,
        batch_size,
        precision,
    } = args;
    let options = EvaluateOptions {
        max_sequence,
        batch: batch_size,
    };
    // The settings are refused before the examples or a weight are read,
    // and the examples before a weight is mapped.
    options.check()?;
    let example_set = ExampleSet::load(&examples)?;
    // The adapter is attached while the weights are mapped, exactly as
    // `generate --adapter` attaches one, so the score is the score of
    // the model an operator would actually run.
    let mut runtime = match adapter.as_deref() {
        Some(adapter) => Runtime::load_with_adapter_at(
            &model.model,
            model.revision.as_deref(),
            model.device,
            adapter,
            precision,
        )?,
        None => Runtime::load_at(
            &model.model,
            model.revision.as_deref(),
            model.device,
            precision,
        )?,
    };
    let chat = runtime.set_chat_template(chat_template)?;
    let report = tune::evaluate(&runtime, &example_set, adapter.as_deref(), &options)?;
    let mut report = ster::json::value(&report);
    chat.annotate(&mut report)?;
    note_precision(&mut report, precision)?;
    Ok(report)
}

pub(super) fn inspect(args: InspectArgs) -> Result<dane::Value> {
    let InspectArgs { artifact } = args;
    // Inspection reads the adapter document alone: no model is
    // loaded, so the tensors land on the CPU whatever trained them.
    let loaded = lora::Artifact::load(&artifact, &Device::Cpu)?;
    Ok(tune::inspect(&loaded))
}

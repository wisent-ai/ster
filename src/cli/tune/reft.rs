//! `ster tune reft`: a representation edit of one layer learned from
//! prompt and completion examples, written as an intervention
//! `ster generate --intervention` applies.

use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use ster::{ChatChoice, ExampleSet, Precision, Runtime, tune};

use super::super::ModelArgs;
use super::note_precision;
use crate::cli::input::{self, InputCheck};

/// `ster tune reft`
#[derive(Debug, argumenty::Arguments, dane::FromData)]
#[data(rename_all = "camelCase")]
pub(crate) struct ReftArgs {
    #[command(flatten)]
    #[data(flatten)]
    model: ModelArgs,
    /// JSON file shaped as {"examples": [{"prompt": "...", "completion": "..."}]}.
    #[arg(long)]
    examples: PathBuf,
    /// The layer whose states the edit moves.
    #[arg(long)]
    layer: usize,
    #[arg(long, help = concat!("The edit's rank: how many directions of the state it reads and writes. ", ster::own_name!(), " assumes none"))]
    rank: usize,
    #[arg(long)]
    epochs: usize,
    #[arg(long)]
    learning_rate: f64,
    #[arg(long, help = concat!("Examples longer than this many tokens are left out rather than cut. ", ster::own_name!(), " assumes none"))]
    max_sequence: usize,
    /// Seeds the draw of the edit's reading directions and the order of the
    /// examples each epoch.
    #[arg(long)]
    seed: u64,
    /// auto renders every example through the model's own chat template
    /// when it publishes one; off trains on raw text. Generation must use
    /// the same.
    #[arg(long, default_value = "auto", value_parser = ChatChoice::parse)]
    #[data(default = "input::default_chat_template")]
    chat_template: ChatChoice,
    /// Dtype the frozen base weights are mapped at: f32, f16, bf16, q8 or q4.
    #[arg(long, default_value = "f32", value_parser = Precision::parse)]
    #[data(default = "input::default_precision")]
    precision: Precision,
    #[arg(long, help = concat!("The intervention file to write, which ", ster::own_program!(), " generate --intervention applies"))]
    output: PathBuf,
}

impl InputCheck for ReftArgs {
    fn check(&self) -> Result<()> {
        self.model.check()?;
        input::required_path(&self.examples, "tune/reft examples")?;
        input::required_path(&self.output, "tune/reft output")
    }
}

pub(super) fn reft(args: ReftArgs) -> Result<dane::Value> {
    let ReftArgs { model, examples, layer, rank, epochs, learning_rate, max_sequence, seed, chat_template, precision, output } = args;
    let options = tune::ReftOptions {
        layer,
        rank,
        epochs,
        learning_rate,
        max_sequence,
        seed,
        // Candle's and PyTorch's AdamW defaults, which every Ster trainer
        // steps with unless it is told otherwise.
        adam: tune::AdamSettings::STANDARD,
    };
    // The settings and the examples are refused before a weight is mapped.
    tune::check_reft(&options)?;
    let example_set = ExampleSet::load(&examples)?;
    let mut runtime = Runtime::load_at(&model.model, model.revision.as_deref(), model.device, precision)?;
    let chat = runtime.set_chat_template(chat_template)?;
    let (intervention, report) = tune::reft(&runtime, &example_set, &examples, &options)?;
    intervention.save(&output)?;
    let mut report = ster::json::value(&report);
    chat.annotate(&mut report)?;
    note_precision(&mut report, precision)?;
    report
        .as_object_mut()
        .expect("the reft report is a struct with named fields")
        .insert("path".to_owned(), dane::Value::String(output.display().to_string()));
    Ok(report)
}

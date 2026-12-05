//! One typed tuning operation and execution path for CLI and native requests.
//! Each frontend renders the same actual result in its own transport.

use dane::json;
use ster::{
    Precision,
    failures::{lora::TARGETS_NONE, refuse},
    lora,
    workflow::parse_layers,
};

mod artifact;
mod command;
mod durable;
#[path = "train/memory.rs"]
mod memory;
mod reft;
mod train;

pub(crate) use command::TuneCommand;

pub(super) fn run(command: TuneCommand) -> wisent_errors::Fallible<()> {
    crate::cli::answer_document(&execute(command)?)
}

pub(crate) fn execute(command: TuneCommand) -> wisent_errors::Fallible<dane::Value> {
    match command {
        TuneCommand::Sft(args) => train::sft(args),
        TuneCommand::Distill(args) => train::distill(args),
        TuneCommand::Dpo(args) => train::dpo(args),
        TuneCommand::Reft(args) => reft::reft(args),
        TuneCommand::Bipo(args) => train::bipo(args),
        TuneCommand::Reward(args) => train::reward(args),
        TuneCommand::Grpo(args) => train::grpo(args),
        TuneCommand::Decide(args) => train::decide(args),
        TuneCommand::Merge(args) => artifact::merge(args),
        TuneCommand::Export(args) => artifact::export(args),
        TuneCommand::Import(args) => artifact::import(args),
        TuneCommand::Evaluate(args) => artifact::evaluate(args),
        TuneCommand::Inspect(args) => artifact::inspect(args),
    }
}

/// Records the dtype the base weights were mapped at in a run's own report,
/// beside the chat-template decision and for the same reason.
///
/// Two runs of the same command at different precisions produce different
/// losses, and an adapter that does not say which one made it leaves an
/// operator comparing two numbers that were never comparable.
pub(super) fn note_precision(
    report: &mut dane::Value,
    precision: Precision,
) -> wisent_errors::Fallible<()> {
    // Every caller hands it `json::value(&report)` of a `#[derive(Serialize)]
    // pub struct ...Report` with named fields, which serde_json writes as an
    // object.
    report
        .as_object_mut()
        .expect("every run report is a struct with named fields")
        .insert("precision".to_owned(), json!(precision.name()));
    Ok(())
}

/// Records the AdamW settings a run stepped with in its report, as
/// `optimizer: {weight_decay, beta1, beta2, epsilon}`, the standard ones
/// included, so an adapter says how it was trained whether they were named
/// or not.
pub(super) fn note_optimizer(report: &mut dane::Value, durable: &ster::tune::Durable) {
    report
        .as_object_mut()
        .expect("every run report is a struct with named fields")
        .insert("optimizer".to_owned(), durable.adam.value());
}

/// `--targets` is a comma-separated projection list. Repeats collapse, so
/// `query,query` builds one adapter, and the order follows the flag.
pub(super) fn parse_targets(value: &str) -> wisent_errors::Fallible<Vec<lora::Target>> {
    let mut targets = Vec::new();
    for segment in value
        .split(',')
        .map(str::trim)
        .filter(|segment| !segment.is_empty())
    {
        let target = lora::Target::parse(segment)?;
        if !targets.contains(&target) {
            targets.push(target);
        }
    }
    if targets.is_empty() {
        return Err(refuse(&TARGETS_NONE, &[("targets", &format!("{value:?}"))]));
    }
    Ok(targets)
}

/// `--layers` means here what it means everywhere else in Ster, with one
/// difference: every layer cannot be listed yet. `parse_layers` needs the
/// model's layer count, and the count is only known once the weights are
/// mapped — which happens inside `Runtime::load_trainable`, after the spec
/// exists. An empty layer list is the spec's way of saying every layer, and
/// the loader resolves it against the real count before it builds any
/// adapter. No selection given, or `all`, is every layer.
pub(super) fn parse_adapter_layers(value: Option<&str>) -> wisent_errors::Fallible<Vec<usize>> {
    match value {
        Some(value) if value.trim() != "all" => parse_layers(value, usize::MAX),
        _ => Ok(Vec::new()),
    }
}

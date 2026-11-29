//! Typed training arguments and their shared operation handlers.
//! Handlers return the actual document; CLI and request frontends render it.

#[path = "preference/bipo.rs"]
mod bipo;
mod decide;
mod distill;
#[path = "preference/dpo.rs"]
mod dpo;
mod grpo;
mod reward;
mod sft;

use wisent_errors::Fallible as Result;
use candle_nn::VarMap;
use dane::{Value, json};
use ster::{
    DeviceChoice, Precision, Runtime,
    distributed::{FullSource, probe_full, write_full},
    failures::{refuse, request::FIELD_BLANK, tune::full::FULL_PRECISION},
    lora, tune,
};

use super::{parse_adapter_layers, parse_targets};

pub(super) use bipo::{BipoArgs, bipo};
pub(super) use decide::{DecideArgs, decide};
pub(super) use distill::{DistillArgs, distill};
pub(super) use dpo::{DpoArgs, dpo};
pub(super) use grpo::GrpoArgs;
pub(super) use grpo::run::grpo;
pub(super) use reward::{RewardArgs, reward};
pub(super) use sft::{SftArgs, sft};

/// The document a trainer answers: the artifact `output` names, written by
/// the rank that writes, and the run's report. Every other rank of a run
/// shared by several answers its own report beside the path rank 0 wrote.
fn finish(
    artifact: ster::lora::Artifact,
    output: &std::path::Path,
    durable: &tune::Durable,
) -> Result<Value> {
    let world = &durable.world;
    if world.writes() {
        artifact.save(output)?;
    }
    world.finish();
    let mut document = json!({
        "path": output.display().to_string(),
        "report": artifact.train,
    });
    note_world(&mut document, durable);
    Ok(document)
}

/// Adds which rank of how many answered `document`, on a run shared by
/// several ranks.
fn note_world(document: &mut Value, durable: &tune::Durable) {
    let world = &durable.world;
    if world.is_single() {
        return;
    }
    // Every caller builds `document` as a `json!` object.
    let object = document.as_object_mut().expect("a trainer answers an object");
    object.insert("world_size".to_owned(), json!(world.size()));
    object.insert("world_rank".to_owned(), json!(world.rank()));
}

/// The adapter spec `--rank`, `--alpha`, `--rank-stabilized`, `--dora`,
/// `--targets` and `--layers` name, or with `--full` the spec of no adapter
/// at all, which the run reads nothing of. A full-parameter run is refused
/// at any precision but f32 here, before anything is read.
fn adapter_spec(
    subject: &str,
    full: bool,
    precision: Precision,
    (rank, alpha, rank_stabilized, dora): (Option<usize>, Option<f64>, bool, bool),
    (targets, layers): (&str, &str),
    seed: u64,
) -> Result<lora::Spec> {
    if full {
        if precision != Precision::F32 {
            return Err(refuse(
                &FULL_PRECISION,
                &[("subject", subject), ("precision", precision.name())],
            ));
        }
        // fallback: --full creates no adapter, so its spec names none, and
        // nothing reads the rank or alpha of a spec with no target.
        return Ok(lora::Spec {
            rank: Default::default(),
            alpha: Default::default(),
            targets: Vec::new(),
            layers: Vec::new(),
            seed,
            vision: None,
            rank_stabilized: false,
            decomposed: false,
        });
    }
    let absent = |field: &str, what: &str| {
        refuse(
            &FIELD_BLANK,
            &[
                ("operation", subject),
                ("field", field),
                ("what", what),
                ("flag", &format!("--{field}")),
                ("value", "absent"),
            ],
        )
    };
    let rank = rank.ok_or_else(|| absent("rank", "the adapters' rank, unless full is true"))?;
    let alpha = alpha.ok_or_else(|| absent("alpha", "the adapters' alpha, unless full is true"))?;
    if dora && precision.quantized().is_some() {
        return Err(refuse(&ster::failures::lora::DORA_QUANTIZED, &[("precision", precision.name())]));
    }
    Ok(lora::Spec {
        rank,
        alpha,
        targets: parse_targets(targets)?,
        layers: parse_adapter_layers(layers)?,
        seed,
        vision: None,
        rank_stabilized,
        decomposed: dora,
    })
}

/// What a run trains: fresh adapters on the base mapped at `precision`, or
/// with `--full` every base weight, checked to be one a step reaches and
/// one the source stores, with the source the trained weights are written
/// back beside.
fn trainable(
    model: &str,
    revision: Option<&str>,
    device: DeviceChoice,
    spec: &lora::Spec,
    precision: Precision,
    durable: &tune::Durable,
) -> Result<(Runtime, VarMap, Option<FullSource>)> {
    if !durable.full {
        let (runtime, varmap) = Runtime::load_trainable_at(model, revision, device, spec, precision)?;
        return Ok((runtime, varmap, None));
    }
    let source = FullSource::resolve(model, revision)?;
    let (runtime, varmap) = Runtime::load_full(model, revision, device, &durable.world)?;
    probe_full(&runtime, &varmap, &source)?;
    Ok((runtime, varmap, Some(source)))
}

/// The document of a run [`trainable`] loaded: the adapter artifact of
/// `spec`, or with `--full` a checkpoint of every trained weight beside the
/// source's config and tokenizer, written by the rank that writes.
fn finish_trained(
    runtime: &Runtime,
    varmap: &VarMap,
    source: Option<&FullSource>,
    spec: &lora::Spec,
    mut report: Value,
    output: &std::path::Path,
    durable: &tune::Durable,
) -> Result<Value> {
    let Some(source) = source else {
        let artifact = runtime.adapter_artifact(spec, report)?;
        return finish(artifact, output, durable);
    };
    // Every report is a struct with named fields, written as an object; a
    // full-parameter run trained no adapter, so it reports none.
    let fields = report.as_object_mut().expect("a run report is an object");
    for adapter in ["rank", "alpha", "targets", "layers"] {
        fields.remove(adapter);
    }
    fields.insert("full".to_owned(), json!(true));
    let mut document = write_full(source, varmap, &durable.world, output, report)?;
    durable.world.finish();
    note_world(&mut document, durable);
    Ok(document)
}

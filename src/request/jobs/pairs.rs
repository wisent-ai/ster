//! Running the pair-authoring operations: workspace import, audit, save, and
//! synthesis with either a local runtime or a hosted writer.

use wisent_errors::Fallible as Result;
use dane::{Value, json};

use std::path::Path;

use ster::{
    ContrastivePair, GenerationOptions, PairSet, Runtime,
    failures::{pairs::synthesize, refuse},
    pairs::{self, InspectOptions, SynthesisOptions, quality::dedupe::DedupeOptions},
};

use super::super::job::JobOutcome;
use super::super::requests::{
    PairsImportRequest, PairsInspectRequest, PairsMergeRequest, PairsSaveRequest,
    PairsSynthesizeRequest, WorkspaceImportPairsRequest, WorkspacePairSetRequest,
    WorkspaceShowRequest,
};

/// The same merge as `ster pairs merge`, and the same document.
pub(in crate::request) fn pairs_merge_job(request: PairsMergeRequest) -> Result<Value> {
    let sources: Vec<std::path::PathBuf> = request
        .sources
        .iter()
        .map(std::path::PathBuf::from)
        .collect();
    let (set, report) = pairs::merge(&sources, &request.trait_name)?;
    set.save(Path::new(&request.output))?;
    Ok(json!({"output": request.output, "report": report}))
}

pub(in crate::request) fn workspace_import_pairs_job(
    request: WorkspaceImportPairsRequest,
) -> Result<JobOutcome> {
    let mut report =
        ster::workspace::import_pair_set(Path::new(&request.source), request.name.as_deref())?;
    let refusal = report.take_refusal();
    let document = ster::json::value(&report);
    Ok(match refusal {
        None => JobOutcome::Completed(document),
        Some(refusal) => JobOutcome::Failed { document, refusal },
    })
}

/// The same answer as `ster workspace show`.
pub(in crate::request) fn workspace_show_job(_request: WorkspaceShowRequest) -> Result<Value> {
    Ok(ster::json::value(&ster::workspace::summary()?))
}

/// The same operation as `ster workspace select`.
pub(in crate::request) fn workspace_select_job(request: WorkspacePairSetRequest) -> Result<Value> {
    Ok(ster::json::value(&ster::workspace::select_pair_set(
        &request.id,
    )?))
}

/// The same operation as `ster workspace remove`.
pub(in crate::request) fn workspace_remove_job(request: WorkspacePairSetRequest) -> Result<Value> {
    Ok(ster::json::value(&ster::workspace::remove_pair_set(
        &request.id,
    )?))
}

/// A benchmark export read into a pair set by the same `pairs::benchmark`
/// the `ster pairs import` command runs; `report.skipped` names every row
/// that could not become a pair.
pub(in crate::request) fn pairs_import_job(request: PairsImportRequest) -> Result<Value> {
    let benchmark = pairs::benchmark::Benchmark::parse(&request.benchmark)?;
    let options = pairs::benchmark::ImportOptions {
        benchmark,
        // As `ster pairs import` documents: the set is named for its benchmark
        // unless the caller names its trait.
        trait_name: match request.trait_name {
            Some(name) => name,
            None => request.benchmark.clone(),
        },
        source: request.source.into(),
        examples: request.examples.map(Into::into),
        fields: pairs::benchmark::ChoiceFields::from_parts(
            benchmark,
            "the request pairs/import",
            request.question,
            request.choices,
            request.answer,
            request.answer_form,
            request.labels,
        )?,
        count: request.count,
        seed: request.seed,
    };
    let (set, report) = pairs::benchmark::import(&options)?;
    set.save(Path::new(&request.output))?;
    Ok(json!({"output": request.output, "trait_name": set.trait_name, "report": report}))
}

pub(in crate::request) fn pairs_inspect_job(request: PairsInspectRequest) -> Result<Value> {
    let options = InspectOptions {
        dedupe: DedupeOptions::new(request.dedupe_bits, request.dedupe_bands),
        unbalanced_ratio: request.unbalanced_ratio,
    };
    let pair_set = PairSet::load(Path::new(&request.pairs))?;
    let report = pairs::inspect(&pair_set, &options)?;
    Ok(ster::json::value(&report))
}

/// The editor's write path. `PairSet::save` validates before it writes, so a
/// set the loader would reject never reaches disk and the desktop sees the
/// same refusal sentence the CLI prints.
pub(in crate::request) fn pairs_save_job(request: PairsSaveRequest) -> Result<Value> {
    let pair_set = PairSet {
        trait_name: request.trait_name,
        pairs: request
            .entries
            .into_iter()
            .map(|entry| ContrastivePair {
                prompt: None,
                positive: entry.positive,
                negative: entry.negative,
                images: Vec::new(),
            })
            .collect(),
    };
    pair_set.save(Path::new(&request.path))?;
    Ok(json!({"path": request.path, "pairCount": pair_set.pairs.len()}))
}

pub(in crate::request) fn pairs_synthesize_job(request: PairsSynthesizeRequest) -> Result<Value> {
    let Some(count) = request.count else {
        return Err(refuse(
            &synthesize::COUNT_MISSING,
            &[("trait", &request.trait_description)],
        ));
    };
    let options = SynthesisOptions {
        trait_description: request.trait_description,
        trait_name: Some(request.trait_name),
        opposite: request.opposite,
        count,
        retry_multiplier: request.retry_multiplier,
        dedupe: DedupeOptions::new(request.dedupe_bits, request.dedupe_bands),
        generation: GenerationOptions {
            max_new_tokens: request.max_new_tokens,
            temperature: request.temperature,
            top_p: Some(request.top_p),
            seed: request.seed,
            shaping: ster::Shaping::NONE,
        },
    };
    // Every setting is checked before a model loads or a route is asked.
    options.validate()?;
    // Same two arms as the CLI, calling the same `pairs::synthesize`: a brama
    // request loads no weights, never touches a device, and is answered by
    // Stado's inference alternatives.
    let (pair_set, report) = match request.generator.as_str() {
        "local" => {
            // `Validate` refused a local request without its model, device
            // or precision; a job built any other way is refused the same way.
            let given = [("model", request.model.is_some()), ("device", request.device.is_some()), ("precision", request.precision.is_some())];
            if let Some(refusal) = synthesize::local_unnamed(&options.trait_description, &given) {
                return Err(refusal);
            }
            let (Some(model), Some(device), Some(precision)) = (&request.model, request.device, request.precision) else {
                unreachable!("local_unnamed refused a local request without its model, device or precision");
            };
            let mut runtime = Runtime::load_at(model, request.revision.as_deref(), device, precision)?;
            // Synthesis is the first step of the funnel and everything
            // downstream inherits what it writes. Addressed without its
            // markers, an instruct checkpoint answers a pair request with
            // instructions about answering pair requests.
            runtime.set_chat_template(ster::ChatChoice::or_own(request.chat_template))?;
            pairs::synthesize(pairs::Generator::Local(&runtime), &options)?
        }
        "brama" => {
            // `Validate` refuses a brama request without a route; a job built
            // any other way is refused the same way rather than routed to "".
            let Some(route) = request.generator_model.as_deref() else {
                return Err(refuse(
                    &synthesize::ROUTE_MISSING,
                    &[("trait", &options.trait_description)],
                ));
            };
            let writer = ster::inference::Inference::new(route)?;
            pairs::synthesize(pairs::Generator::Inference(&writer), &options)?
        }
        value => {
            return Err(refuse(
                &synthesize::GENERATOR_UNKNOWN,
                &[("generator", value)],
            ));
        }
    };
    pair_set.save(Path::new(&request.output))?;
    Ok(json!({"path": request.output, "report": report}))
}

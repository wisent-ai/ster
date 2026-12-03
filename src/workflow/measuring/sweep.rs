//! A closed-loop measure of what an artifact does to answers: a prompt set
//! answered at every strength (and, when asked, at each of the artifact's
//! layers alone), every answer read along a probe artifact as the steered
//! model read it, and scored by how likely the unsteered model finds it.
//!
//! The probe score says how far each strength moved the trait the probe
//! measures; the unsteered negative log-likelihood per token says how far
//! it moved the answers from what the model would have said, which is the
//! cost a strength pays for its effect. Strength zero is the unsteered
//! answer and the baseline of both.

use std::sync::Arc;

use wisent_errors::Fallible as Result;
use dane::ToData;

use crate::{
    artifact::SteeringArtifact,
    failures::{
        refuse,
        workflow::sweep::{LAYER_UNSWEPT, STRENGTHS_NONE},
    },
    model::Scope,
    runtime::{GenerationOptions, Runtime, Steering, StrengthSpec, Submission},
};

use super::{monitor, progress};

/// What a sweep answers and how.
pub struct SweepOptions<'a> {
    pub vector: &'a SteeringArtifact,
    pub shown: &'a str,
    pub probe: &'a SteeringArtifact,
    pub probe_layer: usize,
    pub strengths: &'a [f64],
    /// The layers swept one at a time; empty steers every layer the artifact
    /// carries at once.
    pub layers: &'a [usize],
    pub generation: GenerationOptions,
    pub rows: usize,
}

/// One prompt's answer in one cell.
#[derive(Debug, Clone, ToData)]
pub struct SweptAnswer {
    pub prompt: String,
    pub model_output: String,
    /// The mean score of its tokens along the probe; absent for an empty answer.
    pub probe: Option<f64>,
    /// Its negative log-likelihood per token under the unsteered model;
    /// absent for an empty answer.
    pub nll: Option<f64>,
}

/// One strength at one layer (or at every layer, `layer` absent).
#[derive(Debug, Clone, ToData)]
pub struct SweepCell {
    pub layer: Option<usize>,
    pub strength: f64,
    pub mean_probe: Option<f64>,
    pub mean_nll: Option<f64>,
    pub answers: Vec<SweptAnswer>,
}

#[derive(Debug, Clone, ToData)]
pub struct SweepReport {
    pub vector: String,
    pub probe_trait: String,
    pub probe_layer: usize,
    pub prompts: usize,
    pub cells: Vec<SweepCell>,
}

/// Refuses a sweep of no strength or of a layer `vector` does not carry,
/// before any weight is read.
pub fn check_sweep(vector: &SteeringArtifact, shown: &str, strengths: &[f64], layers: &[usize]) -> Result<()> {
    if strengths.is_empty() {
        return Err(refuse(&STRENGTHS_NONE, &[("vector", shown)]));
    }
    let carried: Vec<String> = vector.vectors.iter().map(|vector| vector.layer.to_string()).collect();
    if let Some(layer) = layers.iter().find(|layer| !vector.vectors.iter().any(|carried| carried.layer == **layer)) {
        let listed: Vec<String> = layers.iter().map(usize::to_string).collect();
        return Err(refuse(
            &LAYER_UNSWEPT,
            &[("vector", shown), ("layer", &layer.to_string()), ("layers", &listed.join(",")), ("carried", &carried.join(", "))],
        ));
    }
    Ok(())
}

/// The mean of `values`, absent when there are none.
fn mean(values: impl Iterator<Item = f64>) -> Option<f64> {
    let (sum, count) = values.fold((0.0, 0usize), |(sum, count), value| (sum + value, count + 1));
    (count > 0).then(|| sum / count as f64)
}

/// Answers `prompts` (each already tokenized, beside its text) at every
/// cell of `options` and scores every answer.
pub fn sweep(runtime: &Runtime, prompts: &[(String, Vec<u32>)], options: &SweepOptions<'_>) -> Result<SweepReport> {
    check_sweep(options.vector, options.shown, options.strengths, options.layers)?;
    super::check_direction(runtime, options.probe, options.probe_layer)?;
    let mut targets: Vec<Option<usize>> = options.layers.iter().copied().map(Some).collect();
    if targets.is_empty() {
        targets.push(None);
    }
    let mut cells = Vec::with_capacity(targets.len() * options.strengths.len());
    for layer in targets {
        for &strength in options.strengths {
            progress(format!(
                "answering {} prompts at strength {strength}{}",
                prompts.len(),
                // fallback: no layer named says none
                layer.map(|layer| format!(" at layer {layer}")).unwrap_or_default()
            ));
            // Strength zero steers nothing: its answers are the unsteered ones.
            let plan = if strength == 0.0 {
                None
            } else {
                let spec = match layer {
                    Some(layer) => StrengthSpec::PerLayer(std::collections::BTreeMap::from([(layer, strength)])),
                    None => StrengthSpec::Uniform(strength),
                };
                runtime
                    .steering_plan_composed(&Steering { parts: vec![(options.vector, spec)], ablations: Vec::new(), scope: Scope::All })?
                    .map(Arc::new)
            };
            let submissions = prompts
                .iter()
                .map(|(_, tokens)| Submission { steering: plan.clone(), ..Submission::new(tokens.clone(), options.generation) })
                .collect();
            let completions = runtime.sample_batch(submissions, options.rows, None)?;
            let mut answers = Vec::with_capacity(prompts.len());
            for ((prompt, _), completion) in prompts.iter().zip(completions) {
                let read = monitor(
                    runtime,
                    options.probe,
                    options.probe_layer,
                    (&completion.prompt, &completion.tokens),
                    plan.as_deref(),
                )?;
                let nll = if completion.tokens.is_empty() {
                    None
                } else {
                    let whole: Vec<u32> = completion.prompt.iter().chain(&completion.tokens).copied().collect();
                    let logprobs = runtime.token_logprobs(&whole, completion.prompt.len(), 1.0)?;
                    mean(logprobs.iter().map(|logprob| -f64::from(*logprob)))
                };
                answers.push(SweptAnswer { prompt: prompt.clone(), model_output: completion.text, probe: read.mean, nll });
            }
            cells.push(SweepCell {
                layer,
                strength,
                mean_probe: mean(answers.iter().filter_map(|answer| answer.probe)),
                mean_nll: mean(answers.iter().filter_map(|answer| answer.nll)),
                answers,
            });
        }
    }
    Ok(SweepReport {
        vector: options.shown.to_owned(),
        probe_trait: options.probe.trait_name.clone(),
        probe_layer: options.probe_layer,
        prompts: prompts.len(),
        cells,
    })
}

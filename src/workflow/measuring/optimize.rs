//! Choosing a layer, a method and the positions read on pairs the candidate
//! was not fitted on, and publishing every score the choice was made from.

use wisent_errors::Fallible as Result;
use dane::ToData;

use crate::{
    artifact::{LayerVector, PairSet, SteeringArtifact},
    failures::{refuse, workflow::holdout as causes},
    representation::{Settings, TrainingMethod, evaluate_direction, train_direction},
    runtime::Runtime,
};

use super::{Reading, artifact_summary, position::Position, progress, train::capture_pairs};

/// What `optimize` chose, and the evidence it chose on.
///
/// A chooser that publishes only its choice is asking to be trusted. The
/// scores every candidate earned on the holdout are the whole content of the
/// decision, and they cost nothing to carry: they were computed to make it.
pub struct Selection {
    pub artifact: SteeringArtifact,
    pub holdout: Holdout,
    pub candidates: Vec<Candidate>,
}

impl Selection {
    /// The artifact summary every steering command prints, plus the table.
    pub fn summary(&self) -> dane::Value {
        let mut summary = artifact_summary(&self.artifact);
        summary
            .as_object_mut()
            .expect("artifact_summary builds an object")
            .insert(
                "selection".to_owned(),
                dane::json!({
                    "holdout": self.holdout,
                    "candidates": self.candidates,
                }),
            );
        summary
    }
}

/// One layer, method and position candidate, scored on pairs it was not
/// fitted on.
#[derive(Debug, Clone, ToData)]
pub struct Candidate {
    pub layer: usize,
    pub method: String,
    /// The positions each side's read kept (`last`, `mean`, `answer-mean`).
    pub position: String,
    pub holdout_accuracy: f32,
    pub holdout_margin: f32,
    /// How far apart the held-out positive and negative sides lie along the
    /// direction, in units of their pooled spread (Cohen's d, the spread
    /// pooled over both sides around their own means); none when the
    /// projections do not spread at all. The answer to whether a trait is
    /// linear at a layer, without a threshold nobody stated.
    pub holdout_effect_size: Option<f64>,
    /// True for exactly one row: the candidate this run picked.
    pub selected: bool,
}

/// Cohen's d of the projections of `positive` and `negative` on
/// `direction`, the spread pooled over both sides around their own means.
pub(super) fn effect_size(
    positive: &[Vec<f32>],
    negative: &[Vec<f32>],
    direction: &[f32],
) -> Option<f64> {
    let project = |rows: &[Vec<f32>]| -> Vec<f64> {
        rows.iter()
            .map(|row| {
                row.iter()
                    .zip(direction)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum()
            })
            .collect()
    };
    let (positive, negative) = (project(positive), project(negative));
    let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
    let (positive_mean, negative_mean) = (mean(&positive), mean(&negative));
    let deviations: Vec<f64> = positive
        .iter()
        .map(|value| value - positive_mean)
        .chain(negative.iter().map(|value| value - negative_mean))
        .map(|deviation| deviation * deviation)
        .collect();
    let spread = mean(&deviations).sqrt();
    spread
        .is_normal()
        .then(|| (positive_mean - negative_mean) / spread)
}

/// How the pair set was cut.
///
/// Reported rather than assumed: what an operator needs is the two counts
/// the stated fraction produced. A holdout of one pair is a coin flip
/// dressed as a measurement — a fact about the input, not a defect, so it is
/// stated rather than refused.
#[derive(Debug, Clone, Copy, ToData)]
pub struct Holdout {
    pub fraction: f64,
    pub fit_pairs: usize,
    pub holdout_pairs: usize,
}

/// Fits every candidate — each of `positions`, each of `layers`, each
/// method `settings` lets fit (`lda` only with a shrinkage) — on the first
/// part of `pairs` and ranks it on the held-out `holdout` fraction, rounded
/// to whole pairs. Ster assumes no fraction; one that leaves either side
/// without a pair is refused.
pub fn optimize(
    runtime: &Runtime,
    pairs: &PairSet,
    layers: &[usize],
    holdout: f64,
    positions: &[Position],
    settings: &Settings,
) -> Result<Selection> {
    let holdout = split_holdout(pairs, holdout)?;
    let methods = TrainingMethod::fitted(settings);
    settings.check(&methods)?;
    let split = holdout.fit_pairs;
    progress(format!(
        "fitting each candidate on {} pairs and ranking on a {}-pair holdout",
        holdout.fit_pairs, holdout.holdout_pairs
    ));
    if holdout.holdout_pairs == 1 {
        progress(
            "a one-pair holdout scores every candidate 0 or 1, so this ranking separates almost nothing; add pairs to make the choice mean something".to_owned(),
        );
    }
    let mut candidates = Vec::with_capacity(positions.len() * layers.len() * methods.len());
    let mut best: Option<(f32, f32, usize, TrainingMethod, Position)> = None;
    let mut reads = Vec::with_capacity(positions.len());
    for &position in positions {
        let captured = capture_pairs(runtime, pairs, layers, position)?;
        for &layer_index in layers {
            let layer = captured
                .get(&layer_index)
                .expect("requested layer is captured");
            for &method in &methods {
                let direction = train_direction(
                    &layer.positive[..split],
                    &layer.negative[..split],
                    method,
                    layer_index,
                    // Every candidate is fitted from the pairs; none is drawn.
                    None,
                    settings,
                )?;
                let (accuracy, margin) = evaluate_direction(
                    &layer.positive[split..],
                    &layer.negative[split..],
                    &direction,
                    layer_index,
                )?;
                candidates.push(Candidate {
                    layer: layer_index,
                    method: method.name().to_owned(),
                    position: position.name().to_owned(),
                    holdout_accuracy: accuracy,
                    holdout_margin: margin,
                    holdout_effect_size: effect_size(
                        &layer.positive[split..],
                        &layer.negative[split..],
                        &direction,
                    ),
                    selected: false,
                });
                if best.as_ref().is_none_or(|current| {
                    accuracy > current.0 || (accuracy == current.0 && margin > current.1)
                }) {
                    best = Some((accuracy, margin, layer_index, method, position));
                }
            }
        }
        reads.push((position, captured));
    }
    let (_, _, layer_index, method, position) = best.expect("positions, methods and layers are non-empty");
    // The winner is marked in place rather than moved to the front: the table
    // stays in the order the search walked it, so two runs over the same
    // layers are diffable line for line.
    for candidate in &mut candidates {
        candidate.selected = candidate.layer == layer_index
            && candidate.method == method.name()
            && candidate.position == position.name();
    }
    // The published direction is refitted on every pair, holdout included: the
    // split existed to rank candidates, and once the ranking is done, throwing
    // away a fifth of the evidence would be paying for the measurement twice.
    let selected = reads
        .iter()
        .find(|(read, _)| *read == position)
        .and_then(|(_, captured)| captured.get(&layer_index))
        .expect("selected position and layer are captured");
    let direction = train_direction(
        &selected.positive,
        &selected.negative,
        method,
        layer_index,
        None,
        settings,
    )?;
    let (accuracy, margin) = evaluate_direction(
        &selected.positive,
        &selected.negative,
        &direction,
        layer_index,
    )?;
    let mut artifact = SteeringArtifact::new(
        runtime.model_id.clone(),
        runtime.revision.clone(),
        pairs.trait_name.clone(),
        method.name().to_owned(),
        runtime.hidden_size(),
        vec![LayerVector {
            layer: layer_index,
            values: direction,
            train_margin: margin,
            train_accuracy: accuracy,
        }],
        runtime.precision(),
        runtime.chat_status(),
    );
    artifact.metadata.insert(
        "selection".to_owned(),
        format!(
            "chosen over {} candidates on a {}-pair holdout, then refitted on all {} pairs",
            candidates.len(),
            holdout.holdout_pairs,
            pairs.pairs.len()
        ),
    );
    artifact.metadata.extend(Reading { position, settings: *settings }.metadata(method));
    Ok(Selection {
        artifact,
        holdout,
        candidates,
    })
}

/// The last `holdout` fraction of `pairs` in file order, rounded to whole
/// pairs, held out to rank on and the rest to fit on. Ster assumes no
/// fraction; one that leaves either side without a pair is refused. It
/// reads no model, so a command checks it before loading one.
pub fn split_holdout(pairs: &PairSet, holdout: f64) -> Result<Holdout> {
    let total = pairs.pairs.len();
    let held = (total as f64 * holdout).round() as usize;
    let fit = total.saturating_sub(held);
    let shown = [
        ("holdout", holdout.to_string()),
        ("total", total.to_string()),
        ("trait", pairs.trait_name.clone()),
        ("held", held.to_string()),
        ("fit", fit.to_string()),
        (
            "example",
            if total >= 2 {
                "0.5".to_owned()
            } else {
                "0.5 once the set holds two pairs or more".to_owned()
            },
        ),
    ];
    let values: Vec<(&str, &str)> = shown
        .iter()
        .map(|(name, value)| (*name, value.as_str()))
        .collect();
    if !(holdout > 0.0 && holdout < 1.0) {
        return Err(refuse(&causes::FRACTION_OUTSIDE, &values));
    }
    if held == 0 || held >= total {
        return Err(refuse(&causes::SIDE_EMPTY, &values));
    }
    Ok(Holdout {
        fraction: holdout,
        fit_pairs: fit,
        holdout_pairs: held,
    })
}

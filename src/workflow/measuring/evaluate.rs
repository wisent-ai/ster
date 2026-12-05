//! Scoring a steering artifact against pairs: how well each layer's
//! direction orders the two sides it was meant to separate.

use wisent_errors::Fallible as Result;
use dane::ToData;

use crate::{
    artifact::{PairSet, SteeringArtifact},
    representation::evaluate_direction,
    runtime::Runtime,
};

use super::{position::Position, train::capture_pairs};

/// How each layer's direction of `artifact` orders the two sides of every
/// pair, each side read at the positions the artifact was fitted on (its
/// metadata's `position`; the last token for an artifact that records none).
pub fn evaluate(
    runtime: &Runtime,
    pairs: &PairSet,
    artifact: &SteeringArtifact,
) -> Result<EvaluationReport> {
    // The checks every steering artifact passes before it touches a model:
    // a valid document, fitted for this model, at its width and layers.
    runtime.check_steering(artifact)?;
    let position = Position::of(artifact)?;
    let layers: Vec<usize> = artifact.vectors.iter().map(|vector| vector.layer).collect();
    let captured = capture_pairs(runtime, pairs, &layers, position)?;
    let mut reports = Vec::with_capacity(artifact.vectors.len());
    for vector in &artifact.vectors {
        let layer = captured
            .get(&vector.layer)
            .expect("capture_pairs reads every layer it is given (requested_activations asserts it)");
        let (accuracy, margin) =
            evaluate_direction(&layer.positive, &layer.negative, &vector.values, vector.layer)?;
        reports.push(LayerEvaluation {
            layer: vector.layer,
            accuracy,
            margin,
        });
    }
    Ok(EvaluationReport {
        model: artifact.model.clone(),
        trait_name: artifact.trait_name.clone(),
        method: artifact.method.clone(),
        pair_count: pairs.pairs.len(),
        layers: reports,
    })
}

#[derive(Debug, ToData)]
pub struct EvaluationReport {
    pub model: String,
    pub trait_name: String,
    pub method: String,
    pub pair_count: usize,
    pub layers: Vec<LayerEvaluation>,
}

#[derive(Debug, ToData)]
pub struct LayerEvaluation {
    pub layer: usize,
    pub accuracy: f32,
    pub margin: f32,
}

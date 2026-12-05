//! Reading the two sides of every pair out of the model once, at the
//! positions asked for, and turning what was read into a steering artifact.

use std::collections::BTreeMap;

use wisent_errors::Fallible as Result;

use crate::{
    artifact::{LayerVector, PairSet, SteeringArtifact},
    representation::{Settings, TrainingMethod, check_seed, evaluate_direction, train_direction},
    runtime::Runtime,
};

use super::{position::Position, progress};

/// How a run reads its pairs and fits on them: the positions each side's
/// read keeps, and the settings of the iterative estimators.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Reading {
    pub position: Position,
    pub settings: Settings,
}

impl Reading {
    /// What an artifact fitted by `method` with this reading records of it:
    /// the positions read, and every setting the method used.
    pub fn metadata(&self, method: TrainingMethod) -> BTreeMap<String, String> {
        let mut recorded = self.settings.metadata(method);
        recorded.insert("position".to_owned(), self.position.name().to_owned());
        recorded
    }
}

/// One direction per layer of `layers`, fitted by `method` on both sides of
/// every pair read as `reading` says, or, for `random`, drawn with `seed`
/// and scored on them; a seed, the positions read and every setting used
/// are kept in the artifact's metadata. A seed `method` does not draw with,
/// `random` without one, and a setting no fit runs with are refused before
/// any pair is read.
pub fn train(
    runtime: &Runtime,
    pairs: &PairSet,
    layers: &[usize],
    method: TrainingMethod,
    seed: Option<u64>,
    reading: &Reading,
) -> Result<SteeringArtifact> {
    check_seed(method, seed)?;
    reading.settings.check(&[method])?;
    let captured = capture_pairs(runtime, pairs, layers, reading.position)?;
    let mut artifact = artifact_from_captured(runtime, pairs, &captured, method, layers, seed, &reading.settings)?;
    if let Some(seed) = seed {
        artifact.metadata.insert("seed".to_owned(), seed.to_string());
    }
    artifact.metadata.extend(reading.metadata(method));
    Ok(artifact)
}

#[derive(Debug, Clone)]
pub(super) struct CapturedLayer {
    pub(super) positive: Vec<Vec<f32>>,
    pub(super) negative: Vec<Vec<f32>>,
}

pub(super) type CapturedPairs = BTreeMap<usize, CapturedLayer>;

/// Both sides of every pair read at `layers`, each read keeping `position`.
pub(super) fn capture_pairs(
    runtime: &Runtime,
    pairs: &PairSet,
    layers: &[usize],
    position: Position,
) -> Result<CapturedPairs> {
    // A direction is read from text activations; a pair's images would be
    // read as text, so a set that names any is refused.
    pairs.text_only("read steering activations from")?;
    let mut captured: CapturedPairs = layers
        .iter()
        .map(|layer| {
            (
                *layer,
                CapturedLayer {
                    positive: Vec::with_capacity(pairs.pairs.len()),
                    negative: Vec::with_capacity(pairs.pairs.len()),
                },
            )
        })
        .collect();
    for (index, pair) in pairs.pairs.iter().enumerate() {
        let number = index + 1;
        progress(format!("reading pair {number}/{}", pairs.pairs.len()));
        let positive = position.read_side(runtime, pair, index, &pair.positive, layers)?;
        let negative = position.read_side(runtime, pair, index, &pair.negative, layers)?;
        for (layer, values) in positive {
            captured
                .get_mut(&layer)
                .expect("requested layer is captured")
                .positive
                .push(values);
        }
        for (layer, values) in negative {
            captured
                .get_mut(&layer)
                .expect("requested layer is captured")
                .negative
                .push(values);
        }
    }
    Ok(captured)
}

fn artifact_from_captured(
    runtime: &Runtime,
    pairs: &PairSet,
    captured: &CapturedPairs,
    method: TrainingMethod,
    layers: &[usize],
    seed: Option<u64>,
    settings: &Settings,
) -> Result<SteeringArtifact> {
    let mut vectors = Vec::with_capacity(layers.len());
    for &layer_index in layers {
        let layer = captured
            .get(&layer_index)
            .expect("requested layer is captured");
        let (positive, negative) = (&layer.positive, &layer.negative);
        let direction = train_direction(positive, negative, method, layer_index, seed, settings)?;
        let (accuracy, margin) =
            evaluate_direction(&layer.positive, &layer.negative, &direction, layer_index)?;
        vectors.push(LayerVector {
            layer: layer_index,
            values: direction,
            train_margin: margin,
            train_accuracy: accuracy,
        });
    }
    Ok(SteeringArtifact::new(
        runtime.model_id.clone(),
        runtime.revision.clone(),
        pairs.trait_name.clone(),
        method.name().to_owned(),
        runtime.hidden_size(),
        vectors,
        runtime.precision(),
        runtime.chat_status(),
    ))
}

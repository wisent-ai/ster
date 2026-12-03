//! The condition that gates steering (conditional activation steering, Lee
//! et al., arXiv 2409.05907): the prompt is read once unsteered, its states
//! at one layer averaged over every prompt position, and steering applies to
//! the answer only when that mean's cosine similarity to a condition
//! direction is past a threshold. How each fails is `ster.runtime.steer`
//! (src/failures/runtime/steer.rs).

use wisent_errors::Fallible as Result;
use tensory::{DType, Tensor};

use crate::{
    artifact::SteeringArtifact,
    failures::{
        refuse,
        model::decoder::POSITIONS_UNKEPT,
        runtime::steer::{CONDITION_LAYER_ABSENT, CONDITION_THRESHOLD},
    },
};

use super::super::{Runtime, validate_layers};
use super::compose::carried;

/// A condition on the prompt: `artifact`'s direction at `layer`, and the
/// cosine similarity the prompt's mean state there must be above (or, with
/// `below`, at most) for steering to apply.
#[derive(Debug, Clone, Copy)]
pub struct Condition<'a> {
    pub artifact: &'a SteeringArtifact,
    pub layer: usize,
    pub threshold: f64,
    pub below: bool,
}

/// What reading a condition on one prompt found.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConditionReading {
    pub layer: usize,
    /// The cosine similarity of the prompt's mean state to the direction;
    /// 0 for a mean state of no length, which has no direction.
    pub similarity: f64,
    pub threshold: f64,
    pub below: bool,
    /// Whether steering applies: similarity above the threshold, or at most
    /// it with `below`.
    pub holds: bool,
}

impl Condition<'_> {
    /// Refuses a threshold that is no cosine similarity and a layer the
    /// artifact carries no vector at, before any weight is read.
    pub fn check(&self) -> Result<()> {
        let trait_name = self.artifact.trait_name.as_str();
        if !self.threshold.is_finite() || self.threshold.abs() > 1.0 {
            return Err(refuse(
                &CONDITION_THRESHOLD,
                &[
                    ("trait_name", trait_name),
                    ("layer", &self.layer.to_string()),
                    ("threshold", &self.threshold.to_string()),
                ],
            ));
        }
        if !self.artifact.vectors.iter().any(|vector| vector.layer == self.layer) {
            return Err(refuse(
                &CONDITION_LAYER_ABSENT,
                &[
                    ("trait_name", trait_name),
                    ("layer", &self.layer.to_string()),
                    ("layers", &carried(self.artifact)),
                ],
            ));
        }
        Ok(())
    }
}

impl Runtime {
    /// Reads `condition` on the prompt `tokens`: one unsteered pass keeping
    /// every position's state at the condition's layer, their mean, and its
    /// cosine similarity to the condition's direction there.
    pub fn condition_reading(&self, tokens: &[u32], condition: &Condition) -> Result<ConditionReading> {
        condition.check()?;
        self.check_steering(condition.artifact)?;
        validate_layers(&[condition.layer], self.layer_count())?;
        let model = self
            .model
            .causal(concat!(crate::own_program!(), " generate --condition"))?;
        let input = Tensor::new(tokens, &self.device)?.unsqueeze(0)?;
        let mut cache = self.cache(model, false)?;
        let output = model.forward(&input, 0, &mut cache, None, &[condition.layer])?;
        let kept = output.positions.get(&condition.layer);
        // fallback: a layer not kept has no rows
        let rows = kept.map_or(Ok(0), |states| states.dim(0))?;
        let Some(states) = kept.filter(|_| rows == tokens.len()) else {
            return Err(refuse(
                &POSITIONS_UNKEPT,
                &[
                    ("layer", &condition.layer.to_string()),
                    ("kept", &rows.to_string()),
                    ("tokens", &tokens.len().to_string()),
                ],
            ));
        };
        let mean = states.to_dtype(DType::F32)?.mean(0)?.to_vec1::<f32>()?;
        // `check` found the vector at this layer.
        let direction = condition
            .artifact
            .vectors
            .iter()
            .find(|vector| vector.layer == condition.layer)
            .map(|vector| vector.values.as_slice())
            // fallback: no vector named has no values
            .unwrap_or_default();
        let dot: f64 = mean.iter().zip(direction).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
        let norm = |values: &[f32]| values.iter().map(|value| f64::from(*value).powi(2)).sum::<f64>().sqrt();
        let lengths = norm(&mean) * norm(direction);
        let similarity = if lengths > 0.0 { dot / lengths } else { 0.0 };
        let holds = if condition.below {
            similarity <= condition.threshold
        } else {
            similarity > condition.threshold
        };
        Ok(ConditionReading {
            layer: condition.layer,
            similarity,
            threshold: condition.threshold,
            below: condition.below,
            holds,
        })
    }
}

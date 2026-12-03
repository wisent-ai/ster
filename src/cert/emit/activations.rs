//! The hidden states `ster cert emit` reads: the file `ster extract` writes,
//! the states one model reached on one prompt, and those states widened and
//! checked against the concepts that read them.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use wisent_errors::Fallible as Result;
use dane::FromData;

use super::ConceptEntry;
use crate::failures::cert::{self as causes, ACTIVATIONS_FORM};
use crate::failures::{file, refuse};

/// What an activations file is called in a refusal of its file.
const ACTIVATIONS: &str = "the activations";

/// One prompt's states in the file `ster extract` writes.
#[derive(Debug, Clone, FromData)]
pub struct ActivationRecord {
    pub prompt: String,
    pub layers: BTreeMap<usize, Vec<f32>>,
}

/// The file `ster extract` writes (src/workflow/extract.rs), read back.
#[derive(Debug, Clone, FromData)]
pub struct Activations {
    pub schema_version: u32,
    pub product: String,
    pub model: String,
    #[data(default)]
    pub model_revision: Option<String>,
    pub hidden_size: usize,
    pub records: Vec<ActivationRecord>,
}

impl Activations {
    pub fn read(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).map_err(|error| {
            file::read::refusal_or(&causes::ACTIVATIONS_MISSING, ACTIVATIONS, path, &error)
        })?;
        dane::from_slice(&bytes)
            .map_err(|error| file::json::refusal(ACTIVATIONS, ACTIVATIONS_FORM, path, &error))
    }

    /// The states `model` reached reading `prompt` (the text of the file at
    /// `prompt_path`), as this file at `path` recorded them.
    pub fn states(
        self,
        path: &Path,
        model: &str,
        prompt_path: &Path,
        prompt: &str,
    ) -> Result<BTreeMap<usize, Vec<f32>>> {
        let shown = path.display().to_string();
        if self.model != model {
            return Err(refuse(
                &causes::ACTIVATIONS_MODEL,
                &[("path", &shown), ("recorded", &self.model), ("model", model)],
            ));
        }
        let count = self.records.len();
        self.records
            .into_iter()
            .find(|record| record.prompt == prompt)
            .map(|record| record.layers)
            .ok_or_else(|| {
                refuse(
                    &causes::ACTIVATIONS_PROMPT,
                    &[
                        ("path", &shown),
                        ("prompt", &prompt_path.display().to_string()),
                        ("count", &count.to_string()),
                        ("bytes", &prompt.len().to_string()),
                    ],
                )
            })
    }
}

/// `states` widened to f64 once, each layer a concept reads checked: there,
/// finite, as wide as the concept's vector, and the vector of non-zero
/// length.
pub fn widen(
    states: &BTreeMap<usize, Vec<f32>>,
    concepts: &[ConceptEntry],
) -> Result<BTreeMap<usize, Vec<f64>>> {
    let mut widened = BTreeMap::new();
    for concept in concepts {
        let layer = concept.layer.to_string();
        let Some(state) = states.get(&concept.layer) else {
            let held: Vec<String> = states.keys().map(usize::to_string).collect();
            return Err(refuse(
                &causes::ACTIVATIONS_LAYER,
                &[
                    ("concept", &concept.concept_id),
                    ("layer", &layer),
                    ("layers", &held.join(", ")),
                ],
            ));
        };
        if let Some((position, value)) = state.iter().enumerate().find(|(_, value)| !value.is_finite())
        {
            return Err(refuse(
                &causes::STATE_NOT_FINITE,
                &[
                    ("layer", &layer),
                    ("position", &position.to_string()),
                    ("width", &state.len().to_string()),
                    ("value", &value.to_string()),
                ],
            ));
        }
        if state.len() != concept.vector.len() {
            return Err(refuse(
                &causes::WIDTH_MISMATCH,
                &[
                    ("concept", &concept.concept_id),
                    ("layer", &layer),
                    ("width", &state.len().to_string()),
                    ("vector_width", &concept.vector.len().to_string()),
                ],
            ));
        }
        let vector = wide(&concept.vector);
        let squared_norm = super::super::clamp::dot(&vector, &vector);
        if squared_norm == 0.0 {
            return Err(refuse(
                &causes::VECTOR_ZERO,
                &[
                    ("concept", &concept.concept_id),
                    ("layer", &layer),
                    ("norm", &squared_norm.to_string()),
                ],
            ));
        }
        widened
            .entry(concept.layer)
            .or_insert_with(|| wide(state));
    }
    Ok(widened)
}

/// `values` as the f64 the certificate records.
pub(super) fn wide(values: &[f32]) -> Vec<f64> {
    values.iter().map(|&value| f64::from(value)).collect()
}

//! What `ster cert emit` reads and the receipt it builds: the concept
//! policy and the vectors it names, the hidden states of the prompt, and
//! the prawda proof it is handed.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use wisent_errors::Fallible as Result;
use dane::FromData;

use super::clamp::Concept;
use crate::artifact::SteeringArtifact;
use crate::failures::cert::{self as causes, POLICY_FORM};
use crate::failures::{file, refuse};

mod activations;
mod receipts;

use activations::wide;

pub use activations::{ActivationRecord, Activations, widen};
pub use receipts::{
    KernelInputs, Subject, fresh_id, now_utc, receipt, receipt_of, verdict_refusal, write_receipt,
};

/// What a concept policy is called in a refusal of its file.
const POLICY: &str = "the concept policy";

/// One concept the policy bounds, as its file states it. A relative
/// `vector_path` is read from the policy's own directory.
#[derive(Debug, Clone, PartialEq, FromData)]
#[data(deny_unknown_fields)]
pub struct PolicyConcept {
    pub concept_id: String,
    pub layer: usize,
    pub vector_path: PathBuf,
    pub threshold: f64,
}

/// `{"concepts": [{"concept_id", "layer", "vector_path", "threshold"}…]}`.
/// The order is the order the clamps run in.
#[derive(Debug, Clone, PartialEq, FromData)]
#[data(deny_unknown_fields)]
pub struct Policy {
    pub concepts: Vec<PolicyConcept>,
}

/// One concept with the vector its artifact holds for its layer.
#[derive(Debug, Clone, PartialEq)]
pub struct ConceptEntry {
    pub concept_id: String,
    pub layer: usize,
    pub vector: Vec<f32>,
    pub threshold: f64,
}

impl ConceptEntry {
    /// The concept as the clamp reads it: its vector widened to f64 once.
    pub fn concept(&self) -> Concept {
        Concept {
            layer: self.layer,
            vector: wide(&self.vector),
            threshold: self.threshold,
        }
    }
}

impl Policy {
    /// The policy at `path`, checked.
    pub fn read(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).map_err(|error| {
            file::read::refusal_or(&causes::POLICY_MISSING, POLICY, path, &error)
        })?;
        let policy: Self = dane::from_slice(&bytes)
            .map_err(|error| file::json::refusal(POLICY, POLICY_FORM, path, &error))?;
        policy.validate(path)?;
        Ok(policy)
    }

    /// Refuses a policy of no concept, or of one concept at one layer twice.
    pub fn validate(&self, path: &Path) -> Result<()> {
        let shown = path.display().to_string();
        if self.concepts.is_empty() {
            return Err(refuse(&causes::POLICY_EMPTY, &[("path", &shown)]));
        }
        for (second, concept) in self.concepts.iter().enumerate() {
            let earlier = self.concepts[..second].iter().position(|earlier| {
                earlier.concept_id == concept.concept_id && earlier.layer == concept.layer
            });
            if let Some(first) = earlier {
                return Err(refuse(
                    &causes::POLICY_DUPLICATE,
                    &[
                        ("path", &shown),
                        ("concept", &concept.concept_id),
                        ("layer", &concept.layer.to_string()),
                        ("first", &first.to_string()),
                        ("second", &second.to_string()),
                    ],
                ));
            }
        }
        Ok(())
    }

    /// Every concept with its layer's vector, read from the steering
    /// artifact it names (relative to `policy`'s directory).
    pub fn concepts(&self, policy: &Path) -> Result<Vec<ConceptEntry>> {
        // fallback: a policy path with no parent is relative to the working directory.
        let directory = policy.parent().unwrap_or_else(|| Path::new(""));
        self.concepts
            .iter()
            .map(|concept| {
                let path = directory.join(&concept.vector_path);
                let artifact = SteeringArtifact::load(&path)?;
                let Some(found) = artifact.vectors.iter().find(|vector| vector.layer == concept.layer)
                else {
                    let layers: Vec<String> =
                        artifact.vectors.iter().map(|vector| vector.layer.to_string()).collect();
                    return Err(refuse(
                        &causes::VECTOR_LAYER_ABSENT,
                        &[
                            ("concept", &concept.concept_id),
                            ("path", &path.display().to_string()),
                            ("layer", &concept.layer.to_string()),
                            ("layers", &layers.join(", ")),
                        ],
                    ));
                };
                Ok(ConceptEntry {
                    concept_id: concept.concept_id.clone(),
                    layer: concept.layer,
                    vector: found.values.clone(),
                    threshold: concept.threshold,
                })
            })
            .collect()
    }
}

/// The layers `concepts` are measured at, each once, ascending.
pub fn layers(concepts: &[ConceptEntry]) -> Vec<usize> {
    concepts
        .iter()
        .map(|concept| concept.layer)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

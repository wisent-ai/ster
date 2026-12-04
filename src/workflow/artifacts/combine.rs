//! Steering artifacts combined into one: the weighted sum of their unit
//! directions at every layer any of them carries (a term that does not
//! carry a layer adds nothing there), with each direction named to be
//! projected out written out of the sum by Gram-Schmidt in f64, the result
//! made unit-length like every artifact's, the length each layer's sum had
//! kept in the metadata.
//!
//! "Honest but not verbose" is `--term honest.json:1 --term verbose.json:-0.5`;
//! "honest, whatever it does to verbosity" is `--term honest.json:1
//! --orthogonal-to verbose.json`.

use std::collections::{BTreeMap, BTreeSet};

use wisent_errors::Fallible as Result;

use crate::{
    artifact::{LayerVector, SteeringArtifact},
    failures::{
        refuse,
        workflow::combine::{COMBINED_LENGTHLESS, MODELS_DIFFER, TERMS_NONE},
    },
};

/// One artifact and the weight it is added at.
pub struct Term<'a> {
    pub artifact: &'a SteeringArtifact,
    pub path: String,
    pub weight: f64,
}

/// Refuses no term, and artifacts — terms or directions projected out — of
/// different models or widths, before anything is summed.
pub fn check_terms(terms: &[Term<'_>], orthogonal: &[(&SteeringArtifact, String)]) -> Result<()> {
    let Some(first) = terms.first() else {
        return Err(refuse(&TERMS_NONE, &[]));
    };
    let every = terms.iter().map(|term| (term.artifact, term.path.as_str())).chain(orthogonal.iter().map(|(artifact, path)| (*artifact, path.as_str())));
    for (artifact, path) in every {
        if artifact.model != first.artifact.model || artifact.hidden_size != first.artifact.hidden_size {
            return Err(refuse(
                &MODELS_DIFFER,
                &[
                    ("path", path),
                    ("model", &artifact.model),
                    ("hidden", &artifact.hidden_size.to_string()),
                    ("first", &first.path),
                    ("first_model", &first.artifact.model),
                    ("first_hidden", &first.artifact.hidden_size.to_string()),
                ],
            ));
        }
    }
    Ok(())
}

/// The unit direction `artifact` carries at `layer`, in f64, if any.
fn unit_at(artifact: &SteeringArtifact, layer: usize) -> Option<Vec<f64>> {
    let vector = artifact.vectors.iter().find(|vector| vector.layer == layer)?;
    let values: Vec<f64> = vector.values.iter().map(|value| f64::from(*value)).collect();
    let length = values.iter().map(|value| value * value).sum::<f64>().sqrt();
    (length > 0.0).then(|| values.iter().map(|value| value / length).collect())
}

/// The artifact `terms` combine into, with every direction of `orthogonal`
/// projected out at the layers it carries, named for `trait_name`.
pub fn combine(terms: &[Term<'_>], orthogonal: &[(&SteeringArtifact, String)], trait_name: &str) -> Result<SteeringArtifact> {
    check_terms(terms, orthogonal)?;
    let first = terms[0].artifact;
    let width = first.hidden_size;
    let layers: BTreeSet<usize> = terms.iter().flat_map(|term| term.artifact.vectors.iter().map(|vector| vector.layer)).collect();
    let mut vectors = Vec::with_capacity(layers.len());
    let mut lengths = Vec::with_capacity(layers.len());
    for layer in layers {
        let mut sum = vec![0f64; width];
        for term in terms {
            if let Some(unit) = unit_at(term.artifact, layer) {
                for (total, value) in sum.iter_mut().zip(unit) {
                    *total += term.weight * value;
                }
            }
        }
        // The directions written out, made orthogonal to one another first,
        // so each is removed once whatever order they were named in.
        let mut basis: Vec<Vec<f64>> = Vec::new();
        for (artifact, _) in orthogonal {
            let Some(mut direction) = unit_at(artifact, layer) else { continue };
            for kept in &basis {
                let along: f64 = direction.iter().zip(kept).map(|(d, k)| d * k).sum();
                for (value, k) in direction.iter_mut().zip(kept) {
                    *value -= along * k;
                }
            }
            let length = direction.iter().map(|value| value * value).sum::<f64>().sqrt();
            if length > 1e-12 {
                basis.push(direction.iter().map(|value| value / length).collect());
            }
        }
        for kept in &basis {
            let along: f64 = sum.iter().zip(kept).map(|(s, k)| s * k).sum();
            for (value, k) in sum.iter_mut().zip(kept) {
                *value -= along * k;
            }
        }
        let length = sum.iter().map(|value| value * value).sum::<f64>().sqrt();
        if !(length.is_finite() && length > 1e-12) {
            return Err(refuse(&COMBINED_LENGTHLESS, &[("layer", &layer.to_string()), ("length", &length.to_string())]));
        }
        lengths.push(format!("{layer}:{length}"));
        vectors.push(LayerVector {
            layer,
            values: sum.iter().map(|value| (value / length) as f32).collect(),
            train_margin: Default::default(),
            train_accuracy: Default::default(),
        });
    }
    let mut metadata = BTreeMap::new();
    let listed: Vec<String> = terms.iter().map(|term| format!("{}:{}", term.path, term.weight)).collect();
    metadata.insert("terms".to_owned(), listed.join(","));
    if !orthogonal.is_empty() {
        let named: Vec<&str> = orthogonal.iter().map(|(_, path)| path.as_str()).collect();
        metadata.insert("orthogonal_to".to_owned(), named.join(","));
    }
    metadata.insert("combined_lengths".to_owned(), lengths.join(","));
    Ok(SteeringArtifact {
        schema_version: first.schema_version,
        product: first.product.clone(),
        model: first.model.clone(),
        model_revision: first.model_revision.clone(),
        precision: first.precision.clone(),
        chat_template: first.chat_template.clone(),
        trait_name: trait_name.to_owned(),
        method: "combined".to_owned(),
        hidden_size: width,
        vectors,
        metadata,
    })
}

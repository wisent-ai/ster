//! A sparse autoencoder's features as steering directions: one feature's
//! decoder row written as a steering artifact, and every feature ranked by
//! how much more the pairs' positive sides activate it than their negative
//! sides, which is how a feature worth steering with is found.

use wisent_errors::Fallible as Result;
use dane::ToData;

use crate::{
    artifact::{LayerVector, PairSet, SteeringArtifact},
    failures::{refuse, workflow::sae::TOP_NONE},
    runtime::Runtime,
    sae::Autoencoder,
};

use super::{Position, progress, train::capture_pairs};

/// One feature, measured on the pairs.
#[derive(Debug, Clone, ToData)]
pub struct FeatureRank {
    pub feature: usize,
    /// The feature's mean activation on the pairs' positive sides.
    pub mean_positive: f32,
    /// Its mean activation on their negative sides.
    pub mean_negative: f32,
    /// `mean_positive - mean_negative`, which the ranking orders by.
    pub difference: f32,
    /// How many pairs activate it more on their positive side.
    pub pairs_higher: usize,
}

/// The features that separate the pairs best, and what they were read on.
#[derive(Debug, Clone, ToData)]
pub struct Ranking {
    pub sae: String,
    pub layout: String,
    pub hook: Option<String>,
    pub layer: usize,
    pub pairs: usize,
    pub features: usize,
    pub top: Vec<FeatureRank>,
}

/// Refuses `--top 0` before anything is read.
pub fn check_top(top: usize) -> Result<()> {
    if top == 0 {
        return Err(refuse(&TOP_NONE, &[]));
    }
    Ok(())
}

/// Feature `feature` of `sae`, read at `layer` of `runtime`'s model, as a
/// steering artifact: its decoder row made unit-length, the length it had
/// kept in the metadata beside where it came from.
pub fn sae_feature(runtime: &Runtime, sae: &Autoencoder, layer: usize, feature: usize) -> Result<SteeringArtifact> {
    sae.check_width(&runtime.model_id, layer, runtime.hidden_size())?;
    let (row, length) = sae.direction(feature)?;
    let values = row.iter().map(|value| value / length).collect();
    let mut artifact = SteeringArtifact::new(
        runtime.model_id.clone(),
        runtime.revision.clone(),
        format!("sae feature {feature}"),
        "sae-feature".to_owned(),
        runtime.hidden_size(),
        vec![LayerVector {
            layer,
            values,
            train_margin: Default::default(),
            train_accuracy: Default::default(),
        }],
        runtime.precision(),
        runtime.chat_status(),
    );
    artifact.metadata.insert("sae".to_owned(), sae.source.clone());
    artifact.metadata.insert("sae_layout".to_owned(), sae.layout.name().to_owned());
    artifact.metadata.insert("feature".to_owned(), feature.to_string());
    artifact.metadata.insert("decoder_length".to_owned(), length.to_string());
    if let Some(hook) = &sae.hook {
        artifact.metadata.insert("sae_hook".to_owned(), hook.clone());
    }
    Ok(artifact)
}

/// Every feature of `sae` encoded from both sides of every pair at `layer`
/// (each side read at its last token, as `ster vector train` reads it by
/// default), ranked by how much more the positive sides activate it, the
/// best `top` kept.
pub fn sae_rank(runtime: &Runtime, sae: &Autoencoder, pairs: &PairSet, layer: usize, top: usize) -> Result<Ranking> {
    check_top(top)?;
    sae.check_width(&runtime.model_id, layer, runtime.hidden_size())?;
    let captured = capture_pairs(runtime, pairs, &[layer], Position::Last)?;
    let reads = captured.get(&layer).expect("the one layer asked for is captured");
    progress(format!("encoding {} pairs through {} features", pairs.pairs.len(), sae.features));
    let positive = sae.encode(&reads.positive)?;
    let negative = sae.encode(&reads.negative)?;
    let count = positive.len() as f32;
    let mut ranks: Vec<FeatureRank> = (0..sae.features)
        .map(|feature| {
            let mean_positive = positive.iter().map(|row| row[feature]).sum::<f32>() / count;
            let mean_negative = negative.iter().map(|row| row[feature]).sum::<f32>() / count;
            let pairs_higher = positive
                .iter()
                .zip(&negative)
                .filter(|(positive, negative)| positive[feature] > negative[feature])
                .count();
            FeatureRank {
                feature,
                mean_positive,
                mean_negative,
                difference: mean_positive - mean_negative,
                pairs_higher,
            }
        })
        .collect();
    // A larger difference first; equal differences in feature order, so the
    // ranking is the same on every run.
    ranks.sort_by(|left, right| right.difference.total_cmp(&left.difference).then(left.feature.cmp(&right.feature)));
    ranks.truncate(top);
    Ok(Ranking {
        sae: sae.source.clone(),
        layout: sae.layout.name().to_owned(),
        hook: sae.hook.clone(),
        layer,
        pairs: pairs.pairs.len(),
        features: sae.features,
        top: ranks,
    })
}

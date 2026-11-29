//! Inference-time intervention (Li et al., arXiv 2306.03341): every
//! attention head's output read on both sides of every pair, a logistic
//! probe fitted per head on part of the pairs and scored on the rest, the
//! heads that separate the held-out pairs best kept, and each kept head's
//! mass-mean shift — the difference of its two sides' mean outputs, scaled
//! by the spread of the outputs along it — mapped into the residual stream
//! through its layer's output projection and summed per layer into a
//! steering artifact `ster generate --vector` adds like any other.

use std::collections::BTreeMap;

use wisent_errors::Fallible as Result;
use dane::ToData;
use candle_core::Tensor;

use crate::{
    artifact::{LayerVector, PairSet, SteeringArtifact},
    failures::{
        refuse,
        workflow::iti::{HEADS_NONE, HEADS_TOO_MANY},
    },
    representation::{Settings, TrainingMethod, evaluate_direction, train_direction},
    runtime::{LayerHeads, Runtime},
};

use super::{Holdout, artifact_summary, progress, split_holdout};

/// One head, scored on the held-out pairs.
#[derive(Debug, Clone, ToData)]
pub struct HeadScore {
    pub layer: usize,
    pub head: usize,
    pub holdout_accuracy: f32,
    pub holdout_margin: f32,
    /// Whether this head is one of the `--heads` kept.
    pub selected: bool,
}

/// What `iti` wrote and the evidence it chose its heads on.
pub struct Intervention {
    pub artifact: SteeringArtifact,
    pub holdout: Holdout,
    pub heads: Vec<HeadScore>,
}

impl Intervention {
    /// The artifact summary every steering command prints, with the head
    /// table and the holdout.
    pub fn summary(&self) -> dane::Value {
        let mut summary = artifact_summary(&self.artifact);
        summary
            .as_object_mut()
            .expect("artifact_summary builds an object")
            .insert(
                "intervention".to_owned(),
                dane::json!({ "holdout": self.holdout, "heads": self.heads }),
            );
        summary
    }
}

/// Refuses `--heads 0` before anything is read.
pub fn check_heads(heads: usize) -> Result<()> {
    if heads == 0 {
        return Err(refuse(&HEADS_NONE, &[]));
    }
    Ok(())
}

/// Reads every head at `layers` on both sides of every pair, ranks the
/// heads by a logistic probe fitted on the first part of the pairs and
/// scored on the held-out `holdout` fraction, keeps the best `keep`, and
/// writes their shifts, fitted on every pair, as a steering artifact.
pub fn iti(
    runtime: &Runtime,
    pairs: &PairSet,
    layers: &[usize],
    keep: usize,
    holdout: f64,
) -> Result<Intervention> {
    check_heads(keep)?;
    let holdout = split_holdout(pairs, holdout)?;
    pairs.text_only("read attention heads from")?;
    let split = holdout.fit_pairs;
    // Per layer, per head, every pair's positive and negative output.
    let mut positive: BTreeMap<usize, Vec<Vec<Vec<f32>>>> = BTreeMap::new();
    let mut negative: BTreeMap<usize, Vec<Vec<Vec<f32>>>> = BTreeMap::new();
    let mut projections: BTreeMap<usize, (usize, Tensor)> = BTreeMap::new();
    for (index, pair) in pairs.pairs.iter().enumerate() {
        progress(format!("reading the heads of pair {}/{}", index + 1, pairs.pairs.len()));
        for (side, store) in [(&pair.positive, &mut positive), (&pair.negative, &mut negative)] {
            for (layer, read) in runtime.head_outputs(side, layers)? {
                let LayerHeads { heads, width, outputs, projection } = read;
                let heads_at = store.entry(layer).or_insert_with(|| vec![Vec::new(); heads]);
                for (head, output) in outputs.into_iter().enumerate() {
                    heads_at[head].push(output);
                }
                projections.entry(layer).or_insert((width, projection));
            }
        }
    }
    let available: usize = positive.values().map(Vec::len).sum();
    if keep > available {
        let named: Vec<String> = layers.iter().map(usize::to_string).collect();
        return Err(refuse(
            &HEADS_TOO_MANY,
            &[
                ("heads", &keep.to_string()),
                ("available", &available.to_string()),
                ("layers", &named.join(", ")),
            ],
        ));
    }
    progress(format!(
        "probing {available} heads on {} pairs and ranking them on a {}-pair holdout",
        holdout.fit_pairs, holdout.holdout_pairs
    ));
    let settings = Settings::default();
    let mut scores = Vec::with_capacity(available);
    for (&layer, heads) in &positive {
        let negatives = &negative[&layer];
        for (head, pos) in heads.iter().enumerate() {
            let neg = &negatives[head];
            let probe = train_direction(&pos[..split], &neg[..split], TrainingMethod::Logistic, layer, None, &settings)?;
            let (accuracy, margin) = evaluate_direction(&pos[split..], &neg[split..], &probe, layer)?;
            scores.push(HeadScore {
                layer,
                head,
                holdout_accuracy: accuracy,
                holdout_margin: margin,
                selected: false,
            });
        }
    }
    // The best heads: highest held-out accuracy, the larger margin
    // breaking a tie, then the earlier head, so a run is reproducible.
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&left, &right| {
        let (a, b) = (&scores[left], &scores[right]);
        b.holdout_accuracy
            .total_cmp(&a.holdout_accuracy)
            .then(b.holdout_margin.total_cmp(&a.holdout_margin))
            .then(left.cmp(&right))
    });
    for &chosen in order.iter().take(keep) {
        scores[chosen].selected = true;
    }
    let mut shifts: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    let mut chosen_names = Vec::with_capacity(keep);
    for score in scores.iter().filter(|score| score.selected) {
        let (pos, neg) = (&positive[&score.layer][score.head], &negative[&score.layer][score.head]);
        let shift = head_shift(pos, neg);
        let (width, projection) = &projections[&score.layer];
        let columns = projection.narrow(1, score.head * width, *width)?;
        let head_shift = Tensor::from_vec(shift, (*width, 1), columns.device())?;
        let moved = columns.matmul(&head_shift)?.squeeze(1)?.to_vec1::<f32>()?;
        let sum = shifts.entry(score.layer).or_insert_with(|| vec![0f64; moved.len()]);
        sum.iter_mut().zip(&moved).for_each(|(sum, value)| *sum += f64::from(*value));
        chosen_names.push(format!("{}:{}", score.layer, score.head));
    }
    let mut vectors = Vec::with_capacity(shifts.len());
    let mut scales = Vec::with_capacity(shifts.len());
    for (layer, sum) in shifts {
        let length = sum.iter().map(|value| value * value).sum::<f64>().sqrt();
        let values: Vec<f32> = if length > 0.0 {
            sum.iter().map(|value| (value / length) as f32).collect()
        } else {
            sum.iter().map(|value| *value as f32).collect()
        };
        scales.push(format!("{layer}:{length}"));
        vectors.push(LayerVector {
            layer,
            values,
            train_margin: Default::default(),
            train_accuracy: Default::default(),
        });
    }
    let mut artifact = SteeringArtifact::new(
        runtime.model_id.clone(),
        runtime.revision.clone(),
        pairs.trait_name.clone(),
        "iti".to_owned(),
        runtime.hidden_size(),
        vectors,
        runtime.precision(),
        runtime.chat_status(),
    );
    artifact.metadata.insert("heads".to_owned(), chosen_names.join(","));
    // Every layer's direction is written unit-length like every artifact's;
    // the length each layer's summed shift had before is kept, so the
    // paper's relative strengths between layers can be restored with
    // per-layer --strength.
    artifact.metadata.insert("shift_lengths".to_owned(), scales.join(","));
    artifact.metadata.insert(
        "selection".to_owned(),
        format!(
            "{keep} of {available} heads chosen on a {}-pair holdout, their shifts fitted on all {} pairs",
            holdout.holdout_pairs,
            pairs.pairs.len()
        ),
    );
    Ok(Intervention {
        artifact,
        holdout,
        heads: scores,
    })
}

/// One head's mass-mean shift on every pair: the unit difference of its
/// positive and negative sides' mean outputs, times the standard deviation
/// of every output's projection on it, as ITI scales it.
fn head_shift(positive: &[Vec<f32>], negative: &[Vec<f32>]) -> Vec<f32> {
    let width = positive[0].len();
    let mean = |rows: &[Vec<f32>]| -> Vec<f64> {
        let mut mean = vec![0f64; width];
        for row in rows {
            mean.iter_mut().zip(row).for_each(|(sum, value)| *sum += f64::from(*value));
        }
        mean.iter_mut().for_each(|sum| *sum /= rows.len() as f64);
        mean
    };
    let difference: Vec<f64> = mean(positive).iter().zip(mean(negative)).map(|(pos, neg)| pos - neg).collect();
    let length = difference.iter().map(|value| value * value).sum::<f64>().sqrt();
    if length <= 0.0 {
        return vec![0f32; width];
    }
    let unit: Vec<f64> = difference.iter().map(|value| value / length).collect();
    let projections: Vec<f64> = positive
        .iter()
        .chain(negative)
        .map(|row| row.iter().zip(&unit).map(|(value, unit)| f64::from(*value) * unit).sum())
        .collect();
    let average = projections.iter().sum::<f64>() / projections.len() as f64;
    let spread = (projections.iter().map(|value| (value - average).powi(2)).sum::<f64>() / projections.len() as f64).sqrt();
    unit.iter().map(|value| (value * spread) as f32).collect()
}

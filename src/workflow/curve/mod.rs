//! How many pairs a direction needs: one method fitted on growing first
//! parts of a pair set and scored on the same held-out pairs every time, so
//! the score each size earns can be read off against the others. The port
//! of wisent's optimize-sample-size, with every size the caller's.

use std::num::NonZeroUsize;

use wisent_errors::Fallible as Result;
use dane::ToData;

use crate::{
    artifact::PairSet,
    failures::{refuse, workflow::holdout as causes},
    representation::{TrainingMethod, evaluate_direction, train_direction},
    runtime::Runtime,
};

use super::{
    Holdout, Reading,
    optimize::{effect_size, split_holdout},
    progress,
    train::capture_pairs,
};

/// One size at one layer, scored on the held-out pairs.
#[derive(Debug, Clone, ToData)]
pub struct CurvePoint {
    pub size: usize,
    pub layer: usize,
    pub holdout_accuracy: f32,
    pub holdout_margin: f32,
    /// Cohen's d of the held-out projections, as `vector optimize` reports it.
    pub holdout_effect_size: Option<f64>,
}

/// Per layer, the smallest size that reached the best held-out accuracy any
/// size reached there.
#[derive(Debug, Clone, ToData)]
pub struct Enough {
    pub layer: usize,
    pub best_accuracy: f32,
    pub smallest_size: usize,
}

#[derive(Debug, Clone, ToData)]
pub struct CurveReport {
    pub trait_name: String,
    pub method: String,
    /// The positions each side's read kept.
    pub position: String,
    pub holdout: Holdout,
    pub points: Vec<CurvePoint>,
    pub enough: Vec<Enough>,
}

/// Fit `method` at every layer on the first `size` pairs of the fitting
/// part, for every size in `sizes`, and score each on the held-out last
/// `holdout` fraction of the set, every side read and fitted as `reading`
/// says. Every size must fit inside the fitting part; Ster chooses no size.
pub fn curve(
    runtime: &Runtime,
    pairs: &PairSet,
    layers: &[usize],
    method: TrainingMethod,
    holdout: f64,
    sizes: &[NonZeroUsize],
    reading: &Reading,
) -> Result<CurveReport> {
    let holdout = check_sizes(pairs, holdout, sizes, method)?;
    reading.settings.check(&[method])?;
    let captured = capture_pairs(runtime, pairs, layers, reading.position)?;
    let split = holdout.fit_pairs;
    progress(format!(
        "fitting {} on {} sizes at {} layers and scoring each on a {}-pair holdout",
        method.name(),
        sizes.len(),
        layers.len(),
        holdout.holdout_pairs
    ));
    let mut points = Vec::with_capacity(sizes.len() * layers.len());
    for &layer in layers {
        let read = captured.get(&layer).expect("requested layer is captured");
        for size in sizes {
            let size = size.get();
            let direction = train_direction(
                &read.positive[..size],
                &read.negative[..size],
                method,
                layer,
                // A curve takes no seed, so `random` is refused here as
                // `seed-missing`; it is a control for `vector train`.
                None,
                &reading.settings,
            )?;
            let (accuracy, margin) = evaluate_direction(
                &read.positive[split..],
                &read.negative[split..],
                &direction,
                layer,
            )?;
            points.push(CurvePoint {
                size,
                layer,
                holdout_accuracy: accuracy,
                holdout_margin: margin,
                holdout_effect_size: effect_size(
                    &read.positive[split..],
                    &read.negative[split..],
                    &direction,
                ),
            });
        }
    }
    let enough = layers
        .iter()
        .filter_map(|&layer| {
            let at_layer: Vec<&CurvePoint> =
                points.iter().filter(|point| point.layer == layer).collect();
            let best = at_layer
                .iter()
                .map(|point| point.holdout_accuracy)
                .max_by(f32::total_cmp)?;
            let smallest = at_layer
                .iter()
                .filter(|point| point.holdout_accuracy == best)
                .map(|point| point.size)
                .min()?;
            Some(Enough {
                layer,
                best_accuracy: best,
                smallest_size: smallest,
            })
        })
        .collect();
    Ok(CurveReport {
        trait_name: pairs.trait_name.clone(),
        method: method.name().to_owned(),
        position: reading.position.name().to_owned(),
        holdout,
        points,
        enough,
    })
}

/// The holdout `curve` ranks on, once every size is checked to fit in the
/// part left to fit on. It reads no model, so a command checks it before
/// loading one. `sizes` holds one size or more: clap requires `--sizes`, and
/// a request without one is refused as `ster.request` too-few.
pub fn check_sizes(
    pairs: &PairSet,
    holdout: f64,
    sizes: &[NonZeroUsize],
    method: TrainingMethod,
) -> Result<Holdout> {
    let holdout = split_holdout(pairs, holdout)?;
    let fit = holdout.fit_pairs.to_string();
    let held = holdout.holdout_pairs.to_string();
    let named: Vec<String> = sizes.iter().map(|size| size.to_string()).collect();
    let past: Vec<String> = sizes
        .iter()
        .filter(|size| size.get() > holdout.fit_pairs)
        .map(|size| size.to_string())
        .collect();
    let values = [
        ("method", method.name()),
        ("fit", fit.as_str()),
        ("held", held.as_str()),
        ("trait", pairs.trait_name.as_str()),
    ];
    if let Some(size) = past.first() {
        let total = pairs.pairs.len().to_string();
        let (sizes, past) = (named.join(","), past.join(", "));
        let mut values = values.to_vec();
        values.extend([
            ("size", size.as_str()),
            ("sizes", sizes.as_str()),
            ("past", past.as_str()),
            ("total", total.as_str()),
        ]);
        return Err(refuse(&causes::SIZE_PAST, &values));
    }
    Ok(holdout)
}

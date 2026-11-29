//! strength.rs — choosing how hard to push a steering artifact, on pairs,
//! and measuring what each strength does to text the pairs do not hold.
//!
//! A direction says which way to move the residual stream; how far is a
//! separate question the direction cannot answer, and generation refuses to
//! guess it. Each strength the operator names is measured the way BiPO's
//! objective reads a policy: the steered model's log-probability of each side
//! of a pair minus the unsteered model's. A pair is ordered when steering
//! raised its positive side more than its negative side, and its shift is the
//! difference. A strength that pushes too hard drags both sides down together
//! and orders fewer pairs, which is what this measures and a representation
//! score cannot.
//!
//! With neutral prompts, each strength is also measured on what it costs
//! elsewhere: every prompt is continued greedily by the unsteered model once,
//! and each strength reports the mean divergence of the steered model's
//! next-token distributions from the unsteered one's over that continuation,
//! and how much likelier or less likely the steered model finds it. Ster
//! names no trade-off between the two; the numbers are reported beside the
//! choice.
//!
//! The choice follows the rule `optimize` ranks layers and methods by: the
//! largest share of pairs ordered, the larger mean shift breaking a tie. Every
//! candidate's numbers are reported, because they are the whole decision.
//! Ster names no candidate strength, no batch and no sequence limit.

use wisent_errors::Fallible as Result;
use dane::ToData;
use candle_core::{D, DType, IndexOp, Tensor};
use candle_nn::ops::log_softmax;

use super::super::super::{
    batch,
    encode::{encode_pairs, pair_set_label},
};
use super::scoring::{Scored, log_ratios, reference_scores};
use crate::{
    artifact::{PairSet, SteeringArtifact},
    failures::{
        refuse,
        tune::{
            run::score_failed,
            strength::{NEUTRAL_NOTHING, SETTING_ZERO, STRENGTH_NOT_FINITE, STRENGTHS_NONE},
        },
    },
    model::{Route, SteeringPlan},
    runtime::{GenerationOptions, Runtime},
    workflow,
};

/// Every setting one strength selection takes; Ster assumes none of them.
#[derive(Debug, Clone)]
pub struct StrengthOptions {
    /// The scales to measure, in the order they are reported.
    pub strengths: Vec<f64>,
    pub batch: usize,
    pub max_sequence: usize,
    /// Prompts every strength is also measured on, and how many tokens each
    /// is continued by.
    pub neutral: Option<Neutral>,
}

/// Neutral prompts and the length of the unsteered continuation each is
/// measured over.
#[derive(Debug, Clone)]
pub struct Neutral {
    pub prompts: Vec<String>,
    pub tokens: usize,
}

/// One candidate strength and what it did to the pairs, and to the neutral
/// continuations when there were any.
#[derive(Debug, Clone, ToData)]
pub struct StrengthCandidate {
    pub strength: f64,
    /// Share of scored pairs whose positive side steering raised more than
    /// their negative side.
    pub ordered: f64,
    /// Mean over scored pairs of the positive side's log-ratio minus the
    /// negative side's.
    pub mean_shift: f64,
    /// Mean over every neutral continuation position of KL(steered ‖
    /// unsteered) of the next-token distributions, in nats.
    pub neutral_kl: Option<f64>,
    /// Mean negative log-likelihood of the neutral continuations' tokens
    /// under the steered model minus under the unsteered one, in nats.
    pub neutral_nll_delta: Option<f64>,
    /// True for exactly one row: the strength this run picked.
    pub selected: bool,
}

/// The neutral prompts a selection measured on: how many, the length each
/// was continued by, and how many tokens were measured in all.
#[derive(Debug, Clone, ToData)]
pub struct NeutralReport {
    pub prompts: usize,
    pub tokens: usize,
    pub measured_tokens: usize,
}

/// What a strength selection measured and chose.
#[derive(Debug, Clone, ToData)]
pub struct StrengthReport {
    pub method: String,
    pub layers: Vec<usize>,
    pub pairs: usize,
    pub scored_pairs: usize,
    pub skipped_long: usize,
    pub selected_strength: f64,
    pub neutral: Option<NeutralReport>,
    pub candidates: Vec<StrengthCandidate>,
}

impl StrengthOptions {
    /// Refuses a selection whose settings cannot measure anything, before
    /// any model or pair is read; each refusal names its setting.
    pub fn check(&self) -> Result<()> {
        if self.strengths.is_empty() {
            return Err(refuse(
                &STRENGTHS_NONE,
                &[
                    ("batch", &self.batch.to_string()),
                    ("max_sequence", &self.max_sequence.to_string()),
                ],
            ));
        }
        if let Some(strength) = self.strengths.iter().find(|value| !value.is_finite()) {
            let named: Vec<String> = self.strengths.iter().map(f64::to_string).collect();
            return Err(refuse(
                &STRENGTH_NOT_FINITE,
                &[
                    ("strength", &strength.to_string()),
                    ("strengths", &named.join(",")),
                ],
            ));
        }
        let neutral_tokens = self.neutral.as_ref().map(|neutral| neutral.tokens);
        for (name, flag, value) in [
            ("batch size", "batch-size", Some(self.batch)),
            ("sequence limit", "max-sequence", Some(self.max_sequence)),
            ("neutral continuation length", "neutral-tokens", neutral_tokens),
        ] {
            if value == Some(0) {
                return Err(refuse(&SETTING_ZERO, &[("name", name), ("flag", flag)]));
            }
        }
        Ok(())
    }
}

/// Measures every strength in `options` with `artifact` added to `runtime`'s
/// residual stream over `pairs`, and over the neutral prompts when there are
/// any, and picks one.
pub fn strengths(
    runtime: &Runtime,
    pairs: &PairSet,
    artifact: &SteeringArtifact,
    options: &StrengthOptions,
) -> Result<StrengthReport> {
    options.check()?;
    pairs.validate(&pair_set_label(pairs))?;
    // Past its context the model's positions are untrained, and its batched
    // forward holds no more: the limit is clamped as every trainer's is.
    let limit = options.max_sequence.min(runtime.context_length()?);
    let mut encoded: Vec<Scored> = encode_pairs(runtime, pairs, limit, "measure", false)?
        .into_iter()
        .map(Scored::new)
        .collect();
    let skipped_long = pairs.pairs.len() - encoded.len();
    // `encode_pairs` refused every pair with images, so no pair reads any.
    let no_images = vec![Vec::new(); encoded.len()];
    reference_scores(runtime, &mut encoded, options.batch, &no_images)?;
    let neutral = options
        .neutral
        .as_ref()
        .map(|neutral| continuations(runtime, neutral))
        .transpose()?;

    let mut candidates: Vec<StrengthCandidate> = Vec::with_capacity(options.strengths.len());
    for &strength in &options.strengths {
        let steering = runtime.steering_plan(artifact, strength)?;
        let measured = || -> Result<(Vec<bool>, Vec<f64>)> {
            let mut ordered = Vec::with_capacity(encoded.len());
            let mut shifts = Vec::with_capacity(encoded.len());
            for group in encoded.chunks(options.batch) {
                let mut rows: Vec<&[u32]> = Vec::with_capacity(group.len() + group.len());
                for scored in group {
                    rows.push(&scored.pair.chosen);
                    rows.push(&scored.pair.rejected);
                }
                let sides = rows.len() / group.len();
                let read = batch::read_rows(&rows, options.batch, sides, |pass| {
                    runtime.forward_steered_scored_rows(pass, &steering)
                })?;
                for (scored, logits) in group.iter().zip(read.chunks_exact(sides)) {
                    let [chosen_logits, rejected_logits] = logits else {
                        unreachable!("every pair is read as its two sides");
                    };
                    let (chosen, rejected) =
                        log_ratios(runtime, scored, chosen_logits, rejected_logits)?;
                    ordered.push(chosen > rejected);
                    shifts.push(chosen - rejected);
                }
            }
            Ok((ordered, shifts))
        };
        let (ordered, shifts) = measured()
            .map_err(|error| score_failed(&format!("the pairs at strength {strength}"), error))?;
        let (neutral_kl, neutral_nll_delta) = match &neutral {
            Some(continued) => {
                let (kl, nll) = divergence(runtime, continued, &steering).map_err(|error| {
                    score_failed(&format!("the neutral continuations at strength {strength}"), error)
                })?;
                (Some(kl), Some(nll))
            }
            None => (None, None),
        };
        let count = shifts.len() as f64;
        let candidate = StrengthCandidate {
            strength,
            ordered: ordered.iter().filter(|&&raised| raised).count() as f64 / count,
            mean_shift: shifts.iter().sum::<f64>() / count,
            neutral_kl,
            neutral_nll_delta,
            selected: false,
        };
        workflow::progress(match (candidate.neutral_kl, candidate.neutral_nll_delta) {
            (Some(kl), Some(nll)) => format!(
                "strength {strength}: {:.3} of pairs ordered, mean shift {:.4}, neutral KL {kl:.4}, neutral NLL change {nll:.4}",
                candidate.ordered, candidate.mean_shift
            ),
            _ => format!(
                "strength {strength}: {:.3} of pairs ordered, mean shift {:.4}",
                candidate.ordered, candidate.mean_shift
            ),
        });
        candidates.push(candidate);
    }

    let chosen = candidates
        .iter()
        .enumerate()
        .reduce(|best, current| {
            let (_, leader) = best;
            let (_, challenger) = current;
            if challenger.ordered > leader.ordered
                || (challenger.ordered == leader.ordered
                    && challenger.mean_shift > leader.mean_shift)
            {
                current
            } else {
                best
            }
        })
        .map(|(slot, _)| slot)
        .expect("check refuses an empty strength list");
    candidates[chosen].selected = true;
    Ok(StrengthReport {
        method: artifact.method.clone(),
        layers: artifact.vectors.iter().map(|vector| vector.layer).collect(),
        pairs: pairs.pairs.len(),
        scored_pairs: encoded.len(),
        skipped_long,
        selected_strength: candidates[chosen].strength,
        neutral: match (&options.neutral, &neutral) {
            (Some(asked), Some(continued)) => Some(NeutralReport {
                prompts: asked.prompts.len(),
                tokens: asked.tokens,
                measured_tokens: continued.iter().map(neutral::Continued::continuation_tokens).sum(),
            }),
            _ => None,
        },
        candidates,
    })
}

mod neutral;
use neutral::{continuations, divergence};

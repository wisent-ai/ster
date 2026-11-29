//! What one preference step costs: the frozen reference's opinion of both
//! sides, the policy's log-ratio against it, and the loss that falls out.

use wisent_errors::Fallible as Result;
use candle_core::Tensor;

use crate::{failures::tune::run::score_failed, model::Route, runtime::Runtime, workflow};

use super::super::super::{
    batch,
    encode::EncodedPair,
    preflight::{sequence_logprob, softplus},
};
use super::{DpoLoss, LossSettings};

/// One tokenized pair with the frozen reference's opinion of both sides.
pub(super) struct Scored {
    pub(super) pair: EncodedPair,
    pub(super) chosen_reference: f64,
    pub(super) rejected_reference: f64,
}

impl Scored {
    /// The reference values are filled in by [`reference_scores`] before the
    /// optimizer exists; zero is not a plausible log-probability and would
    /// surface immediately as a first loss that is not `ln 2`.
    pub(super) fn new(pair: EncodedPair) -> Self {
        Self {
            pair,
            chosen_reference: 0.0,
            rejected_reference: 0.0,
        }
    }
}

/// Fills in each pair's frozen-reference log-probabilities; `pixels[slot]`
/// are the preprocessed images of `encoded[slot]`, which the reference reads
/// through the stored tower and projector alone.
///
/// Run once, before the optimizer exists. The reference never changes, so
/// re-deriving these every epoch would be `2 * pairs * (epochs - 1)` forward
/// passes spent recomputing constants.
pub(super) fn reference_scores(
    runtime: &Runtime,
    encoded: &mut [Scored],
    pairs: usize,
    pixels: &[Vec<Tensor>],
) -> Result<()> {
    let total = encoded.len();
    workflow::progress(format!(
        "scoring {total} pairs under the frozen reference model"
    ));
    let device = runtime.device();
    let mut scored: usize = Default::default();
    // Batched on the same knob the training loop uses, in input order: the
    // reference is a constant and nothing here is shuffled, so the only thing
    // a group decides is how many rows share a kernel launch.
    let width = pairs.max(1);
    for (number, group) in encoded.chunks_mut(width).enumerate() {
        let slots: Vec<usize> = (number * width..number * width + group.len()).collect();
        let mut rows: Vec<&[u32]> = Vec::with_capacity(group.len() * 2);
        for pair in group.iter() {
            rows.push(&pair.pair.chosen);
            rows.push(&pair.pair.rejected);
        }
        let scores = || -> Result<Vec<(f64, f64)>> {
            let read = batch::read_rows_at(&rows, pairs, 2, |start, pass| {
                let held = batch::row_images(pixels, &slots, 2, start, pass.len());
                if held.is_empty() {
                    runtime.forward_scored_rows(pass, Route::Base)
                } else {
                    let images = runtime.reference_image_features(&held)?;
                    runtime.forward_scored_image_rows(pass, Route::Base, images)
                }
            })?;
            group
                .iter()
                .enumerate()
                .map(|(position, pair)| {
                    let side = |row: usize, ids: &[u32], start: usize| -> Result<f64> {
                        let total = sequence_logprob(&read[row], ids, start, device)?;
                        Ok(total.to_scalar::<f32>()? as f64)
                    };
                    Ok((
                        side(position * 2, &pair.pair.chosen, pair.pair.chosen_start)?,
                        side(position * 2 + 1, &pair.pair.rejected, pair.pair.rejected_start)?,
                    ))
                })
                .collect()
        };
        let scores = scores()
            .map_err(|error| score_failed("pairs under the frozen reference model", error))?;
        for (pair, (chosen, rejected)) in group.iter_mut().zip(scores) {
            pair.chosen_reference = chosen;
            pair.rejected_reference = rejected;
            scored += 1;
            workflow::progress(format!("reference pair {scored}/{total}"));
        }
    }
    Ok(())
}

/// The loss for one pair, plus the scalars the report is built from.
pub(super) struct Step {
    pub(super) tensor: Tensor,
    pub(super) loss: f64,
    pub(super) chosen_reward: f64,
    pub(super) rejected_reward: f64,
}

/// The preference loss one step takes, its beta and the settings only some
/// losses read. `beta` is signed: BiPO asks the policy with `-v` to prefer
/// the rejected side, which is the same loss with beta negated.
#[derive(Debug, Clone, Copy)]
pub(super) struct Preference {
    pub(super) loss: DpoLoss,
    pub(super) beta: f64,
    pub(super) settings: LossSettings,
}

/// One pair's contribution: two scored rows, one margin, one loss.
///
/// The logits arrive already read out of whatever forward produced them, so
/// this function is identical whether one pair went through the model or
/// eight did. For a reference-free loss the pair's reference is zero, so
/// each side's "log-ratio" is the policy's own log-probability.
pub(super) fn step_loss(
    runtime: &Runtime,
    scored: &Scored,
    chosen_logits: &Tensor,
    rejected_logits: &Tensor,
    options: Preference,
) -> Result<Step> {
    let device = runtime.device();
    let chosen = policy_log_ratio(
        device,
        chosen_logits,
        (scored.pair.chosen.as_slice(), scored.pair.chosen_start),
        scored.chosen_reference,
        options.loss,
    )?;
    let rejected = policy_log_ratio(
        device,
        rejected_logits,
        (scored.pair.rejected.as_slice(), scored.pair.rejected_start),
        scored.rejected_reference,
        options.loss,
    )?;
    let tensor = match options.loss {
        DpoLoss::Kto => kto_loss(&chosen, &rejected, options)?,
        DpoLoss::Orpo => orpo_loss(&chosen, &rejected, options)?,
        DpoLoss::Dpo | DpoLoss::Ipo | DpoLoss::Simpo => {
            preference_loss(&(&chosen - &rejected)?, options)?
        }
    };
    // The implicit reward DPO derives is beta times the log-ratio. Reading it
    // off the same two tensors the loss was built from — rather than
    // recomputing it — is what makes the reported accuracy the accuracy of the
    // step that was actually taken.
    Ok(Step {
        loss: tensor.to_scalar::<f32>()? as f64,
        chosen_reward: options.beta * chosen.to_scalar::<f32>()? as f64,
        rejected_reward: options.beta * rejected.to_scalar::<f32>()? as f64,
        tensor,
    })
}

pub(super) mod held;
mod losses;
use losses::{kto_loss, orpo_loss, preference_loss};

/// How far the model behind the two logits moved each side away from the
/// frozen reference: its log-probability of the chosen side minus the
/// reference's, and the same for the rejected side, summed over tokens.
///
/// This is the log-ratio DPO's reward is built from, without beta and without
/// a loss: strength selection reads it directly, because what it ranks is the
/// movement itself.
pub(super) fn log_ratios(
    runtime: &Runtime,
    scored: &Scored,
    chosen_logits: &Tensor,
    rejected_logits: &Tensor,
) -> Result<(f64, f64)> {
    let device = runtime.device();
    let chosen = policy_log_ratio(
        device,
        chosen_logits,
        (scored.pair.chosen.as_slice(), scored.pair.chosen_start),
        scored.chosen_reference,
        DpoLoss::Dpo,
    )?;
    let rejected = policy_log_ratio(
        device,
        rejected_logits,
        (scored.pair.rejected.as_slice(), scored.pair.rejected_start),
        scored.rejected_reference,
        DpoLoss::Dpo,
    )?;
    Ok((
        f64::from(chosen.to_scalar::<f32>()?),
        f64::from(rejected.to_scalar::<f32>()?),
    ))
}

/// The policy's log-probability of `ids[start..]` — a side's answer, or the
/// whole side after its first token when the pair states no prompt — minus
/// the reference's, normalized for the objective that will consume it.
pub(super) fn policy_log_ratio(
    device: &candle_core::Device,
    logits: &Tensor,
    (ids, start): (&[u32], usize),
    reference: f64,
    loss: DpoLoss,
) -> Result<Tensor> {
    let policy = sequence_logprob(logits, ids, start, device)?;
    let ratio = (policy - reference)?;
    if loss.length_normalized() {
        // The mean is over exactly the tokens summed: the answer's, from
        // `start` on. IPO is refused on pairs without a prompt, so these are
        // never a question written into the side.
        return Ok((ratio / (ids.len() - start) as f64)?);
    }
    Ok(ratio)
}

/// Running totals over one epoch.
#[derive(Debug, Default)]
pub(super) struct Summary {
    pub(super) pairs: usize,
    pub(super) loss: f64,
    pub(super) correct: usize,
    pub(super) chosen_reward: f64,
    pub(super) rejected_reward: f64,
}

impl Summary {
    pub(super) fn record(&mut self, step: &Step) {
        self.pairs += 1;
        self.loss += step.loss;
        self.chosen_reward += step.chosen_reward;
        self.rejected_reward += step.rejected_reward;
        if step.chosen_reward > step.rejected_reward {
            self.correct += 1;
        }
    }

    /// Every mean below divides by the pair count, guarded at one so an epoch
    /// that recorded nothing reports zero rather than a JSON `NaN` no client
    /// can parse.
    fn mean(&self, total: f64) -> f32 {
        (total / self.pairs.max(1) as f64) as f32
    }

    pub(super) fn mean_loss(&self) -> f32 {
        self.mean(self.loss)
    }

    pub(super) fn mean_chosen(&self) -> f32 {
        self.mean(self.chosen_reward)
    }

    pub(super) fn mean_rejected(&self) -> f32 {
        self.mean(self.rejected_reward)
    }

    pub(super) fn mean_margin(&self) -> f32 {
        self.mean(self.chosen_reward - self.rejected_reward)
    }

    pub(super) fn accuracy(&self) -> f32 {
        self.correct as f32 / self.pairs.max(1) as f32
    }
}

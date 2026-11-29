//! What a preference run reports back, and what its checkpoint carries of
//! the loop's running totals.

use super::*;

/// What the loop keeps for its report, and what a checkpoint carries of it:
/// the first and latest step losses, and the totals of the epoch in progress
/// as [`Summary`] keeps them.
#[derive(Debug, Default, ToData, FromData)]
pub(in super::super) struct Running {
    pub first_loss: Option<f32>,
    pub final_loss: Option<f32>,
    /// The mean loss of every step of the epoch in progress, and its totals.
    pub steps: Vec<f32>,
    pub epoch: Totals,
    /// The finished epochs, the last one's totals among them.
    pub finished: Vec<Totals>,
}

/// [`Summary`]'s totals, as a checkpoint writes them.
#[derive(Debug, Default, Clone, ToData, FromData)]
pub(in super::super) struct Totals {
    pairs: usize,
    loss: f64,
    correct: usize,
    chosen_reward: f64,
    rejected_reward: f64,
}

impl From<&Summary> for Totals {
    fn from(summary: &Summary) -> Self {
        Self {
            pairs: summary.pairs,
            loss: summary.loss,
            correct: summary.correct,
            chosen_reward: summary.chosen_reward,
            rejected_reward: summary.rejected_reward,
        }
    }
}

impl From<&Totals> for Summary {
    fn from(totals: &Totals) -> Self {
        Self {
            pairs: totals.pairs,
            loss: totals.loss,
            correct: totals.correct,
            chosen_reward: totals.chosen_reward,
            rejected_reward: totals.rejected_reward,
        }
    }
}

#[derive(Debug, Clone, ToData)]
pub struct DpoReport {
    pub loss: String,
    pub beta: f64,
    /// SimPO's margin, ORPO's odds-ratio weight and KTO's side weights,
    /// each only on a run of the loss that reads it.
    pub gamma: Option<f64>,
    pub lambda: Option<f64>,
    pub desirable_weight: Option<f64>,
    pub undesirable_weight: Option<f64>,
    pub pairs: usize,
    pub trained_pairs: usize,
    pub skipped_long: usize,
    pub epochs: usize,
    pub steps: usize,
    pub trainable_tensors: usize,
    pub trainable_parameters: usize,
    pub first_loss: f32,
    pub final_loss: f32,
    pub mean_final_epoch_loss: f32,
    /// The share of pairs the policy already prefers the chosen side on,
    /// measured over the final epoch — so it describes the adapter that was
    /// written, not an average over a policy that was still moving.
    pub accuracy: f32,
    pub mean_reward_margin: f32,
    pub mean_chosen_reward: f32,
    pub mean_rejected_reward: f32,
    pub rank: usize,
    pub alpha: f64,
    pub targets: Vec<String>,
    pub layers: Vec<usize>,
    pub learning_rate: f64,
    pub accumulation: usize,
    pub batch: usize,
    /// The step the run continued from, when it was resumed.
    pub resumed_from: Option<usize>,
    /// The steps after which a checkpoint was written.
    pub checkpoints: Vec<usize>,
    /// The held-out scores, when the run was given held-out pairs; absent
    /// otherwise, so a report without them reads as it always has.
    #[data(skip_serializing_if = "Option::is_none")]
    pub validation: Option<ValidationReport>,
}

//! The group's baseline: the mean of its conversations' rewards and their
//! spread, and the advantage each conversation carries against them.
//!
//! The spread is the **sample** standard deviation, `sqrt(sum (r - mean)^2 /
//! (n - 1))`, which is the estimator DeepSeekMath's GRPO normalizes by and
//! the one TRL's `GRPOTrainer` computes (`torch.std`, unbiased by default):
//! a group is a sample of the policy's conversations for the prompt, not the
//! whole population of them. `--group` is at least two, so `n - 1` is never
//! zero.
//!
//! `--advantage-scale none` leaves the advantage at `r - mean`: Dr. GRPO
//! (Liu et al., arXiv:2503.20783) shows the division by the spread weights
//! a group whose completions barely disagree as heavily as one whose
//! completions disagree completely.

use super::super::loss::AdvantageScale;

/// A group's mean reward and the sample variance of its rewards.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(in super::super) struct Baseline {
    pub(in super::super) mean: f64,
    pub(in super::super) variance: f64,
}

impl Baseline {
    /// The mean and sample variance of `rewards`, which hold at least two.
    pub(in super::super) fn of(rewards: &[f64]) -> Self {
        let count = rewards.len() as f64;
        let mean = rewards.iter().sum::<f64>() / count;
        let squares = rewards
            .iter()
            .map(|value| {
                let off = value - mean;
                off * off
            })
            .sum::<f64>();
        Self {
            mean,
            variance: squares / (count - 1.0),
        }
    }

    /// Whether both are finite numbers an advantage can be taken from.
    pub(in super::super) fn finite(&self) -> bool {
        self.mean.is_finite() && self.variance.is_finite()
    }

    /// The sample standard deviation.
    pub(in super::super) fn spread(&self) -> f64 {
        self.variance.sqrt()
    }

    /// Each reward's advantage, `(r - mean) / spread`, or `r - mean` under
    /// [`AdvantageScale::Unscaled`].
    ///
    /// No epsilon. A group whose conversations all scored the same has no
    /// preference to express, and its advantages are exactly zero under
    /// either scale, rather than whatever rounding left of `r - mean`;
    /// adding a floor to the denominator would turn that silence into
    /// amplified rounding.
    pub(in super::super) fn advantages(&self, rewards: &[f64], scale: AdvantageScale) -> Vec<f64> {
        let spread = self.spread();
        rewards
            .iter()
            .map(|value| match scale {
                _ if !(spread > 0.0) => 0.0,
                AdvantageScale::Std => (value - self.mean) / spread,
                AdvantageScale::Unscaled => value - self.mean,
            })
            .collect()
    }
}

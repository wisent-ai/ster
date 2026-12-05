//! What the per-token objective is asked for: how many optimizer steps one
//! rollout batch takes, the clip that bounds them, how the loss is
//! aggregated and the advantage scaled, dynamic sampling, overlong shaping
//! and the train/inference correction. Left out, every one is the loop as it
//! was before any of them existed: one step per batch, a ratio of exactly
//! one, a per-sequence mean, the sample standard deviation and the k3 KL.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use wisent_errors::Fallible as Result;
use dane::{FromData, ToData};
use dane::Value;

use super::super::super::super::checkpoint::Position;

/// The count a flag that is left out stands for: one update, one mini-batch.
const ONE: usize = NonZeroUsize::MIN.get();

/// The ratio of a policy that has not moved since it sampled: the centre
/// every clip bound is measured from, `clip(r, 1 - low, 1 + high)` (PPO,
/// arXiv:1707.06347, Eq. 7).
pub(super) const UNMOVED: f64 = 1.0;

/// How the per-token objectives of a mini-batch become one loss
/// (`--aggregate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ToData, FromData, argumenty::Choice)]
#[data(rename_all = "snake_case")]
pub enum Aggregate {
    /// Each turn's mean over its tokens, averaged over its conversation's
    /// turns and its group's conversations, as DeepSeekMath's GRPO does.
    #[default]
    Sequence,
    /// The sum over every token of the mini-batch over how many there are,
    /// so a long completion weighs by its length (DAPO, arXiv:2503.14476).
    Token,
}

/// What the advantage is divided by (`--advantage-scale`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ToData, FromData, argumenty::Choice)]
#[data(rename_all = "snake_case")]
pub enum AdvantageScale {
    /// The group's sample standard deviation.
    #[default]
    Std,
    /// Nothing: the reward minus the group's mean, which Dr. GRPO shows
    /// removes a bias toward groups that barely disagree
    /// (arXiv:2503.20783).
    #[value(name = "none")]
    #[data(rename = "none")]
    Unscaled,
}

/// Which importance ratio the policy term carries (`--ratio`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ToData, FromData, argumenty::Choice)]
#[data(rename_all = "snake_case")]
pub enum Ratio {
    /// One ratio per token, `pi_theta / pi_old` (PPO).
    #[default]
    Token,
    /// One ratio per turn, the geometric mean of its tokens' ratios,
    /// `exp(mean(log pi_theta - log pi_old))`, clipped as a whole (GSPO,
    /// arXiv:2507.18071), which keeps a mixture-of-experts policy whose
    /// routing moves from swinging single tokens' weights.
    Sequence,
}

impl Ratio {
    pub fn name(self) -> &'static str {
        match self {
            Self::Token => "token",
            Self::Sequence => "sequence",
        }
    }
}

/// How far the ratio may move from one below and above it.
#[derive(Debug, Clone, Copy, PartialEq, ToData)]
pub struct Clip {
    pub low: f64,
    pub high: f64,
}

impl Clip {
    /// `(1 - low, 1 + high)`.
    pub(super) fn bounds(self) -> (f64, f64) {
        (UNMOVED - self.low, UNMOVED + self.high)
    }
}

/// Dynamic sampling (`--resample-uniform-groups`): how many groups whose
/// rewards differ a step needs, and how many prompts beyond
/// `--accumulation` it may draw to find them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ToData)]
pub struct Resample {
    pub groups_per_step: usize,
    pub max_extra_draws: usize,
}

/// The per-token objective. [`Objective::default`] is the loop as it was.
#[derive(Debug, Clone, Default, PartialEq, ToData)]
pub struct Objective {
    /// Passes over each rollout batch (`--updates-per-batch`); one when left out.
    pub updates_per_batch: Option<usize>,
    /// Optimizer steps per pass (`--mini-batches`); one when left out.
    pub mini_batches: Option<usize>,
    /// The token ratio's clip (`--clip-low`, `--clip-high`; DAPO's clip-higher
    /// when `high` exceeds `low`).
    pub clip: Option<Clip>,
    /// The sequence ratio's clip (`--sequence-clip-low`, `--sequence-clip-high`).
    pub sequence_clip: Option<Clip>,
    pub aggregate: Aggregate,
    pub advantage_scale: AdvantageScale,
    pub ratio: Ratio,
    pub resample: Option<Resample>,
    /// The last tokens before `--max-new-tokens` over which a completion's
    /// reward is lowered linearly (`--overlong-buffer`, DAPO).
    pub overlong_buffer: Option<usize>,
    /// Whether a turn the budget cut off is left out of the loss
    /// (`--mask-truncated`, DAPO).
    pub mask_truncated: bool,
    /// The truncation of each token's weight between the trainer's and the
    /// sampler's log-probabilities (`--tis-cap`; Yao et al. 2025).
    pub tis_cap: Option<f64>,
}

impl Objective {
    pub fn updates(&self) -> usize {
        // fallback: an objective that names no updates per batch makes one.
        self.updates_per_batch.unwrap_or(ONE)
    }

    pub fn mini_batches(&self) -> usize {
        // fallback: an objective that names no mini-batches runs the batch as one.
        self.mini_batches.unwrap_or(ONE)
    }

    /// Optimizer steps one rollout batch takes.
    pub fn steps_per_batch(&self) -> usize {
        self.updates() * self.mini_batches()
    }

    /// Whether every token is scored at the very weights that sampled it,
    /// so `pi_old` is the policy's own value and needs no forward pass.
    pub(in super::super) fn on_policy(&self) -> bool {
        self.steps_per_batch() == ONE
    }

    /// The clip of the ratio `--ratio` computes, when one was given.
    pub(in super::super) fn active_clip(&self) -> Option<Clip> {
        match self.ratio {
            Ratio::Token => self.clip,
            Ratio::Sequence => self.sequence_clip,
        }
    }

    /// Whether a turn, cut off by the budget or not, enters the loss.
    pub(in super::super) fn keeps(&self, truncated: bool) -> bool {
        !(self.mask_truncated && truncated)
    }

    /// The groups one step holds: `--groups-per-step` under dynamic
    /// sampling, `--accumulation` otherwise.
    pub(in super::super) fn step_groups(&self, accumulation: usize) -> usize {
        // fallback: without dynamic sampling a step holds --accumulation groups, as the doc comment above says.
        self.resample.map_or(accumulation, |resample| resample.groups_per_step)
    }

    /// The optimizer steps of the whole run, for the learning-rate
    /// schedule: every batch draws at least `accumulation` of the `usable`
    /// prompts, so under dynamic sampling this is the most it can take.
    pub(in super::super) fn total_steps(&self, usable: usize, accumulation: usize, iterations: usize) -> usize {
        usable.div_ceil(accumulation) * iterations * self.steps_per_batch()
    }

    /// The prompts of `order` a run resumed at `position` has still to
    /// draw. A fixed batch counts batches of `accumulation`, as the loop
    /// always has; dynamic sampling draws a varying number of prompts, so
    /// its position counts prompts.
    pub(in super::super) fn remaining<'a>(
        &self,
        position: &Position,
        order: &'a [usize],
        accumulation: usize,
        subject: &str,
    ) -> Result<&'a [usize]> {
        if self.resample.is_some() {
            return position.remaining(order, subject);
        }
        let steps: Vec<&[usize]> = order.chunks(accumulation).collect();
        let rest = position.remaining(&steps, subject)?;
        Ok(&order[((steps.len() - rest.len()) * accumulation).min(order.len())..])
    }

    /// What a checkpoint records as the position within the pass once
    /// `consumed` prompts of it were drawn ([`Objective::remaining`]).
    pub(in super::super) fn within(&self, consumed: usize, accumulation: usize) -> usize {
        match self.resample {
            Some(_) => consumed,
            None => consumed.div_ceil(accumulation),
        }
    }

    /// DAPO's soft overlong punishment (arXiv:2503.14476, Eq. 13) for a
    /// turn of `tokens` under a `budget`: nothing up to `budget - buffer`
    /// tokens, then falling linearly to -1 at the budget.
    pub(in super::super) fn overlong_penalty(&self, tokens: usize, budget: usize) -> Option<f64> {
        let buffer = self.overlong_buffer?;
        let over = tokens.saturating_sub(budget.saturating_sub(buffer)).min(buffer);
        Some(-(over as f64) / buffer as f64)
    }

    /// Adds the objective to a checkpoint's `fingerprint` when it is not
    /// the default, so a run with any of these flags resumes only from its
    /// own checkpoints and a run with none resumes from every one written
    /// before they existed.
    pub(in super::super) fn fingerprint(&self, fingerprint: &mut BTreeMap<String, Value>) {
        if *self != Self::default() {
            fingerprint.insert("objective".to_owned(), crate::json::value(self));
        }
    }
}

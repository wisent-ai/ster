//! The flags of `ster tune grpo` that shape its per-token objective and how
//! a rollout batch is drawn and stepped on
//! (docs/guide/tuning/objectives/policy.md). Left out, each is the loop as
//! it was: one step per batch, a ratio of exactly one, a per-sequence mean,
//! the sample standard deviation and the k3 KL.

use ster::tune::{AdvantageScale, Aggregate, Clip, Objective, Ratio, Resample};

#[derive(Debug, argumenty::Arguments, dane::FromData)]
#[data(rename_all = "camelCase")]
pub(super) struct ObjectiveArgs {
    /// Passes over each rollout batch. Above one (or with --mini-batches
    /// above one) every step after the first is off the policy that
    /// sampled the batch, so the ratio against its log-probabilities is
    /// clipped and --clip-low and --clip-high are required. Leave it out
    /// for one pass.
    #[arg(long)]
    updates_per_batch: Option<usize>,
    /// Optimizer steps per pass over a rollout batch, each on its share of
    /// the batch's groups. Leave it out for one.
    #[arg(long)]
    mini_batches: Option<usize>,
    /// How far below one the token ratio may fall before a token with a
    /// negative advantage stops pushing it (PPO's clip; DAPO uses 0.2).
    #[arg(long, requires = "clip_high")]
    clip_low: Option<f64>,
    /// How far above one the token ratio may rise before a token with a
    /// positive advantage stops pushing it; above --clip-low it is DAPO's
    /// clip-higher (0.28).
    #[arg(long, requires = "clip_low")]
    clip_high: Option<f64>,
    /// --ratio sequence's own lower clip (GSPO uses 0.0003).
    #[arg(long, requires = "sequence_clip_high")]
    sequence_clip_low: Option<f64>,
    /// --ratio sequence's own upper clip (GSPO uses 0.0004).
    #[arg(long, requires = "sequence_clip_low")]
    sequence_clip_high: Option<f64>,
    /// sequence averages each turn over its tokens and the turns and
    /// conversations over their count, as GRPO does; token sums every token
    /// of a mini-batch and divides by how many there are, as DAPO does.
    #[arg(long, value_enum, default_value = "sequence")]
    #[data(default)]
    aggregate: Aggregate,
    /// std divides the advantage by the group's sample standard deviation;
    /// none leaves it at the reward minus the group's mean (Dr. GRPO).
    #[arg(long, value_enum, default_value = "std")]
    #[data(default)]
    advantage_scale: AdvantageScale,
    /// token weighs each token by its own ratio; sequence by its turn's
    /// length-normalised ratio, clipped by --sequence-clip-low and
    /// --sequence-clip-high (GSPO), steadier when a mixture of experts
    /// reroutes tokens between steps.
    #[arg(long, value_enum, default_value = "token")]
    #[data(default)]
    ratio: Ratio,
    /// Drop every group whose rewards are all equal and draw more prompts
    /// until a step holds --groups-per-step groups whose rewards differ,
    /// at most --max-extra-draws beyond --accumulation (DAPO).
    #[arg(long, requires_all = ["groups_per_step", "max_extra_draws"])]
    #[data(default)]
    resample_uniform_groups: bool,
    /// Groups whose rewards differ that a step holds under
    /// --resample-uniform-groups.
    #[arg(long, requires = "resample_uniform_groups")]
    groups_per_step: Option<usize>,
    /// Prompts a step may draw beyond --accumulation to find them; the run
    /// is refused when they are spent first.
    #[arg(long, requires = "resample_uniform_groups")]
    max_extra_draws: Option<usize>,
    /// Lower the reward linearly over the last this many tokens before
    /// --max-new-tokens, to -1 at the budget (DAPO's overlong shaping).
    #[arg(long)]
    overlong_buffer: Option<usize>,
    /// Leave every turn the --max-new-tokens budget cut off out of the
    /// loss (DAPO's overlong filtering).
    #[arg(long)]
    #[data(default)]
    mask_truncated: bool,
    /// Weigh each token by min(pi_trainer / pi_sampler, this), the
    /// truncated importance weight between the trainer's log-probabilities
    /// and the ones the sampler recorded (Yao et al. 2025).
    #[arg(long)]
    tis_cap: Option<f64>,
}

impl ObjectiveArgs {
    /// The objective these flags declare.
    pub(super) fn objective(&self) -> Objective {
        let clip = |low: Option<f64>, high: Option<f64>| low.zip(high).map(|(low, high)| Clip { low, high });
        Objective {
            updates_per_batch: self.updates_per_batch,
            mini_batches: self.mini_batches,
            clip: clip(self.clip_low, self.clip_high),
            sequence_clip: clip(self.sequence_clip_low, self.sequence_clip_high),
            aggregate: self.aggregate,
            advantage_scale: self.advantage_scale,
            ratio: self.ratio,
            resample: match (self.resample_uniform_groups, self.groups_per_step, self.max_extra_draws) {
                (true, Some(groups_per_step), Some(max_extra_draws)) => Some(Resample {
                    groups_per_step,
                    max_extra_draws,
                }),
                _ => None,
            },
            overlong_buffer: self.overlong_buffer,
            mask_truncated: self.mask_truncated,
            tis_cap: self.tis_cap,
        }
    }

    /// Refuses a request field given without the one it needs, which the
    /// command line refuses through clap's `requires`.
    pub(super) fn check(&self) -> wisent_errors::Fallible<()> {
        let shown = |value: Option<f64>| value.map(|value| value.to_string());
        let counted = |value: Option<usize>| value.map(|value| value.to_string());
        let resample = self.resample_uniform_groups.then(|| self.resample_uniform_groups.to_string());
        let pairs = [
            ("clipLow", shown(self.clip_low), "clipHigh", self.clip_high.is_some()),
            ("clipHigh", shown(self.clip_high), "clipLow", self.clip_low.is_some()),
            ("sequenceClipLow", shown(self.sequence_clip_low), "sequenceClipHigh", self.sequence_clip_high.is_some()),
            ("sequenceClipHigh", shown(self.sequence_clip_high), "sequenceClipLow", self.sequence_clip_low.is_some()),
            ("groupsPerStep", counted(self.groups_per_step), "resampleUniformGroups", self.resample_uniform_groups),
            ("maxExtraDraws", counted(self.max_extra_draws), "resampleUniformGroups", self.resample_uniform_groups),
            ("resampleUniformGroups", resample.clone(), "groupsPerStep", self.groups_per_step.is_some()),
            ("resampleUniformGroups", resample, "maxExtraDraws", self.max_extra_draws.is_some()),
        ];
        for (field, value, other, paired) in pairs {
            if let Some(value) = value
                && !paired
            {
                return Err(ster::failures::request::unpaired("tune/grpo", field, &value, other));
            }
        }
        Ok(())
    }
}

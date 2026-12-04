//! What the per-token objective refuses before any model is read.

use wisent_errors::Fallible as Result;

use super::super::super::super::checkpoint::{Cadence, Durable};
use super::options::{Objective, Ratio};
use crate::failures::{
    refuse,
    tune::updates::{
        CHECKPOINT_MID_BATCH, CLIP_UNUSABLE, CLIP_UNUSED, MINI_BATCHES_EXCEED_GROUPS, OVERLONG_BUFFER_UNFIT,
        TIS_CAP_UNUSABLE, UPDATE_COUNT_NONE, UPDATES_UNCLIPPED,
    },
};

impl Objective {
    /// Refuses, by name, an objective no run can train with, before any
    /// model is read: `accumulation` and `budget` are the run's
    /// `--accumulation` and `--max-new-tokens`, `durable` its checkpoints.
    pub fn check(&self, accumulation: usize, budget: usize, durable: &Durable) -> Result<()> {
        let counts = [
            ("--updates-per-batch", self.updates_per_batch),
            ("--mini-batches", self.mini_batches),
            ("--groups-per-step", self.resample.map(|resample| resample.groups_per_step)),
        ];
        if let Some(&(flag, _)) = counts.iter().find(|(_, count)| *count == Some(usize::MIN)) {
            return Err(refuse(&UPDATE_COUNT_NONE, &[("flag", flag)]));
        }
        let bounds = [
            ("--clip-low", "--clip-high", self.clip),
            ("--sequence-clip-low", "--sequence-clip-high", self.sequence_clip),
        ];
        for (low, high, clip) in bounds {
            let Some(clip) = clip else { continue };
            // A lower bound of one or more would let the ratio reach zero.
            let (lowest, _) = clip.bounds();
            for (flag, value, usable) in [(low, clip.low, lowest > 0.0), (high, clip.high, true)] {
                if !(value.is_finite() && value > 0.0 && usable) {
                    return Err(refuse(&CLIP_UNUSABLE, &[("flag", flag), ("value", &value.to_string())]));
                }
            }
        }
        let unused = match self.ratio {
            Ratio::Token => self.sequence_clip.map(|clip| ("--sequence-clip-low", clip, Ratio::Sequence)),
            Ratio::Sequence => self.clip.map(|clip| ("--clip-low", clip, Ratio::Token)),
        };
        if let Some((flag, clip, kind)) = unused {
            return Err(refuse(
                &CLIP_UNUSED,
                &[
                    ("flag", flag),
                    ("value", &clip.low.to_string()),
                    ("kind", kind.name()),
                    ("ratio", self.ratio.name()),
                ],
            ));
        }
        let steps = self.steps_per_batch().to_string();
        let (updates, mini) = (self.updates().to_string(), self.mini_batches().to_string());
        if !self.on_policy() && self.active_clip().is_none() {
            let (low, high) = match self.ratio {
                Ratio::Token => ("--clip-low", "--clip-high"),
                Ratio::Sequence => ("--sequence-clip-low", "--sequence-clip-high"),
            };
            return Err(refuse(
                &UPDATES_UNCLIPPED,
                &[
                    ("steps", &steps),
                    ("updates", &updates),
                    ("mini", &mini),
                    ("ratio", self.ratio.name()),
                    ("low", low),
                    ("high", high),
                ],
            ));
        }
        let groups = self.step_groups(accumulation);
        if self.mini_batches() > groups {
            let source = match self.resample {
                Some(_) => "--groups-per-step",
                None => "--accumulation",
            };
            return Err(refuse(
                &MINI_BATCHES_EXCEED_GROUPS,
                &[("mini", &mini), ("source", source), ("groups", &groups.to_string())],
            ));
        }
        if let Some(cap) = self.tis_cap
            && !(cap.is_finite() && cap > 0.0)
        {
            return Err(refuse(&TIS_CAP_UNUSABLE, &[("value", &cap.to_string())]));
        }
        if let Some(buffer) = self.overlong_buffer
            && !(buffer > usize::MIN && buffer <= budget)
        {
            return Err(refuse(
                &OVERLONG_BUFFER_UNFIT,
                &[("buffer", &buffer.to_string()), ("budget", &budget.to_string())],
            ));
        }
        // A checkpoint by working time is asked only after a whole batch
        // (round/mod.rs), so only a count of steps can fall inside one.
        if let Some((_, Cadence::Steps(every))) = &durable.checkpoint
            && !every.get().is_multiple_of(self.steps_per_batch())
        {
            return Err(refuse(
                &CHECKPOINT_MID_BATCH,
                &[("every", &every.to_string()), ("updates", &updates), ("mini", &mini), ("steps", &steps)],
            ));
        }
        Ok(())
    }
}

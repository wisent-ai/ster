//! The four things a run can train toward. Each module owns only its own
//! loss, options and report; everything more than one of them needs lives in
//! the parent.

mod decide;
mod dpo;
mod grpo;
mod reft;
mod reward;
mod sft;

pub use decide::{DecideOptions, DecideReport, decide};
pub use dpo::{
    BipoOptions, BipoReport, DpoLoss, DpoOptions, DpoReport, LossSettings, Neutral, NeutralReport,
    StrengthCandidate, StrengthOptions, StrengthReport, bipo, dpo, strengths,
};
pub use grpo::{
    AdvantageScale, Aggregate, Clip, Environment, GrpoIteration, GrpoOptions, GrpoReport, Objective,
    Partner, Play, Ratio, ReferenceSource, Resample, Reward, RolloutSettings, Rollout, Servers,
    UserSimulator, grpo, rollout,
};
pub use reft::{ReftOptions, ReftReport, check_reft, reft};
pub use reward::{RewardHead, RewardModel, RewardOptions, RewardReport, reward};
pub use sft::{SftOptions, SftReport, sft};

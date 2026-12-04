//! What a policy-optimization run plays its conversations against: a reward
//! scoring each assistant turn after the fact, with a simulated user writing
//! the turns between them when there are several, or an environment that
//! writes those turns and pays each assistant turn as it is played.

use wisent_errors::Fallible as Result;
use dane::Value;

use crate::workflow::PromptSet;

use super::super::reward::{Environment, Reward};
use super::super::rollout::{Partner, UserSimulator};

pub enum Play<'a> {
    /// Each assistant turn scored by `reward`, which `--reward` named as
    /// `requested`; `user` is the simulated user and the model it was loaded
    /// from, when one writes the user's turns.
    Scored {
        reward: &'a Reward,
        requested: &'a str,
        user: Option<(&'a UserSimulator, &'a str)>,
    },
    /// An environment writes the user's turns and pays each assistant turn
    /// the reward it answers.
    Environment(&'a Environment),
}

impl Play<'_> {
    /// Who writes the user's turns in the rollout.
    pub(in super::super) fn partner(&self) -> Partner<'_> {
        match self {
            Self::Scored { user: None, .. } => Partner::Alone,
            Self::Scored {
                user: Some((user, _)),
                ..
            } => Partner::User(*user),
            Self::Environment(environment) => Partner::Environment(*environment),
        }
    }

    /// The model given to write the user's turns, when there is one.
    pub(in super::super) fn user_model(&self) -> Option<&str> {
        match self {
            Self::Scored {
                user: Some((_, model)),
                ..
            } => Some(*model),
            _ => None,
        }
    }

    /// The environment's address, when the run plays one.
    pub(in super::super) fn environment(&self) -> Option<&str> {
        match self {
            Self::Environment(environment) => Some(environment.url()),
            Self::Scored { .. } => None,
        }
    }

    /// What the report names as the reward.
    pub(in super::super) fn label(&self) -> String {
        match self {
            Self::Scored {
                reward, requested, ..
            } => reward.label(requested),
            Self::Environment(environment) => format!("environment:{}", environment.url()),
        }
    }

    /// What a resumed run must share of where its rewards come from.
    pub(in super::super) fn fingerprint(&self) -> Result<Value> {
        match self {
            Self::Scored {
                reward, requested, ..
            } => reward.fingerprint(requested),
            Self::Environment(environment) => Ok(Value::from(environment.url())),
        }
    }

    /// Refuses a reward artifact trained on text for prompts that show
    /// images; an environment, the length reward and an outside scorer are
    /// sent text alone, whatever the prompts show.
    pub(in super::super) fn check_images(&self, prompts: &PromptSet) -> Result<()> {
        match self {
            Self::Scored {
                reward, requested, ..
            } => reward.check_images(requested, prompts),
            Self::Environment(_) => Ok(()),
        }
    }

    /// What a refusal of a reward names as its source.
    pub(in super::super) fn source(&self) -> &'static str {
        match self {
            Self::Scored {
                reward: Reward::Length,
                ..
            } => "the length reward",
            Self::Scored {
                reward: Reward::Model(_),
                ..
            } => "a reward artifact's head",
            Self::Scored {
                reward: Reward::Scorer(_),
                ..
            } => "an outside scorer",
            Self::Environment(_) => "an environment",
        }
    }
}

//! Where a completion's reward comes from, and what a run is asked for.

mod environment;
mod http;
mod options;
mod scorer;

use std::path::{Path, PathBuf};

use wisent_errors::Fallible as Result;
use tensory::Tensor;
use dane::Value;

use crate::{
    failures::{
        refuse,
        tune::policy::{IMAGES_UNSHOWN, SOURCE_BLANK, SOURCE_UNKNOWN},
    },
    model::Images,
    runtime::{Completion, DeviceChoice},
    workflow::{self, PromptSet},
};

use super::super::super::checkpoint::digest;
use super::super::RewardModel;
pub use environment::Environment;
pub use options::{GrpoIteration, GrpoOptions, GrpoReport};
use scorer::Scorer;

/// Where a completion's reward comes from.
///
/// The arms exist for different reasons and none is a placeholder for
/// another. [`Reward::Length`] is a deterministic function of the completion
/// with no model behind it, which is what makes the loop runnable and checkable
/// with no judge, no artifact and no download — if reward does not rise under
/// it, the bug is in the loop. [`Reward::Model`] is a reward Ster trained;
/// [`Reward::Scorer`] is one only an outside service can give.
pub enum Reward {
    Length,
    Model(Box<RewardModel>),
    /// An outside scorer over HTTP ([`Scorer`]): the prompt and the
    /// completion's text, never the prompt's images.
    Scorer(Scorer),
}

impl Reward {
    /// The keyword that selects the offline reward. A file of this name would
    /// be ambiguous; the keyword wins, and the refusal below says so.
    pub const LENGTH: &'static str = "length";

    /// Resolves `--reward`: the keyword, an `http(s)://…#/pointer` scorer,
    /// or a path to a reward artifact.
    pub fn parse(
        value: &str,
        model: &str,
        revision: Option<&str>,
        device: DeviceChoice,
    ) -> Result<Self> {
        let trimmed = value.trim();
        let shown = format!("{value:?}");
        if trimmed.is_empty() {
            return Err(refuse(&SOURCE_BLANK, &[("value", &shown)]));
        }
        if trimmed == Self::LENGTH {
            return Ok(Self::Length);
        }
        if let Some(scorer) = Scorer::parse(trimmed)? {
            return Ok(Self::Scorer(scorer));
        }
        let path = Path::new(trimmed);
        let found = path
            .try_exists()
            .map_err(|error| crate::failures::file::read::refusal("the reward model", path, &error))?;
        if !found {
            return Err(refuse(&SOURCE_UNKNOWN, &[("value", &shown)]));
        }
        workflow::progress(format!("loading the reward model at {trimmed}"));
        Ok(Self::Model(Box::new(RewardModel::load(
            model, revision, device, path,
        )?)))
    }

    /// Names the source in the report, so a reward number is attributable.
    pub fn label(&self, requested: &str) -> String {
        match self {
            Self::Length => Self::LENGTH.to_owned(),
            Self::Model(_) => format!("reward:{requested}"),
            Self::Scorer(_) => format!("scorer:{requested}"),
        }
    }

    /// What a resumed run must share of this source, beside the words
    /// `--reward` said: a reward artifact by the digest of its tensors and of
    /// its sidecar, so an artifact trained again at the same path is not
    /// taken for the one the run started with; a scorer by its address and
    /// pointer; the length reward by its keyword.
    pub(super) fn fingerprint(&self, requested: &str) -> Result<Value> {
        Ok(match self {
            Self::Length => Value::from(Self::LENGTH),
            Self::Scorer(_) => Value::from(requested),
            Self::Model(_) => {
                let path = Path::new(requested.trim());
                let sidecar = crate::lora::Artifact::sidecar_path(path);
                dane::json!({
                    "tensors_digest": digest(path)?,
                    "sidecar_digest": digest(&sidecar)?,
                })
            }
        })
    }

    /// Refuses a reward artifact trained on pairs without images for a
    /// prompt set whose prompts show images ([`unshown`]). The length
    /// reward and an outside scorer read text, whatever the prompts show,
    /// and say so on docs/guide/tuning/objectives/policy.md.
    pub(super) fn check_images(&self, requested: &str, prompts: &PromptSet) -> Result<()> {
        match self {
            Self::Model(model) => unshown(model.reads_images(), requested, &prompts.images),
            Self::Length | Self::Scorer(_) => Ok(()),
        }
    }

    /// What this source reads of a prompt's preprocessed `pixels`: a reward
    /// artifact trained on pairs with images reads their features
    /// ([`RewardModel::images`]); every other source reads text only.
    pub(super) fn images(&self, pixels: &[Tensor]) -> Result<Option<Images>> {
        match self {
            Self::Model(model) => model.images(pixels),
            Self::Length | Self::Scorer(_) => Ok(None),
        }
    }

    /// Scores every `(context, completion, images)` of `turns`, in order:
    /// `completion` is the assistant's answer to `context`, the conversation
    /// before it as `(role, text)`, the prompt first and the user's last
    /// turn last; `images` are what [`Reward::images`] read of its prompt.
    ///
    /// The length reward counts the tokens the policy actually emitted, not
    /// the characters it decoded to: tokens are what the objective can move,
    /// and a character count would reward whichever token happens to be
    /// spelled longest. The model reward renders each completion exactly as
    /// its pairs were rendered when it was trained, after its prompt's
    /// images when they were shown, `rows` to a forward pass
    /// ([`RewardModel::score_turns`]), because a head read in another
    /// rendering is reading a space it was not fitted in. The outside scorer
    /// is asked once per completion and sent the prompt beside it, because a
    /// response is only good or bad relative to what it answers — the whole
    /// conversation as compact JSON when there is more than the prompt
    /// before it — and is sent text alone.
    pub(super) fn score_batch(
        &self,
        turns: &[(&[(&str, String)], &Completion, Option<&Images>)],
        rows: usize,
    ) -> Result<Vec<f64>> {
        match self {
            Self::Length => Ok(turns
                .iter()
                .map(|(_, completion, _)| completion.tokens.len() as f64)
                .collect()),
            // A judge reads the completion's final content alone, its
            // reasoning removed (`chat::judged`), so a thought is never
            // paid as the answer.
            Self::Model(model) => {
                let judged: Vec<String> = turns.iter().map(|(_, completion, _)| crate::chat::judged(&completion.text)).collect();
                let texts: Vec<_> = turns.iter().zip(&judged).map(|(&(context, _, images), text)| (context, text.as_str(), images)).collect();
                model.score_turns(&texts, rows)
            }
            Self::Scorer(scorer) => turns
                .iter()
                .map(|&(context, completion, _)| match (context, crate::chat::judged(&completion.text)) {
                    ([(_, prompt)], text) => scorer.score(prompt, &text),
                    (conversation, text) => scorer.score(&crate::json::compact(conversation), &text),
                })
                .collect(),
        }
    }
}

/// Refuses a judge that `reads` no images, the reward artifact
/// `requested`, for prompts whose first with any shows `images` of them:
/// it would judge answers about images it was never shown, and its scores
/// would look ordinary.
fn unshown(reads: bool, requested: &str, images: &[Vec<PathBuf>]) -> Result<()> {
    match images.iter().position(|shown| !shown.is_empty()) {
        Some(index) if !reads => Err(refuse(
            &IMAGES_UNSHOWN,
            &[
                ("path", requested.trim()),
                ("index", &index.to_string()),
                ("count", &images[index].len().to_string()),
            ],
        )),
        _ => Ok(()),
    }
}

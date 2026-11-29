//! The loaded judge a policy run reaches for: a trained reward artifact,
//! frozen, rendering each completion the way its pairs were rendered when
//! it was trained — through the chat template it recorded, as the answer
//! to its prompt or as one whole utterance, and after the prompt's images
//! when its pairs showed images.

use std::path::Path;

use wisent_errors::Fallible as Result;
use candle_core::{Device, Tensor};

use crate::{
    chat::{self, Message},
    failures::{
        refuse,
        tune::{
            policy::{RENDERING_LOST, RENDERING_UNRECORDED},
            run::unallocatable,
        },
    },
    lora,
    model::Images,
    runtime::{DeviceChoice, Runtime},
    workflow,
};

use super::super::super::{batch::read_rows_at, encode::encode_side};
use super::RewardHead;

/// One completion as the judge reads it: the conversation before it as
/// `(role, text)`, its text, and the features of the prompt's images
/// ([`RewardModel::images`]) when the judge reads them.
pub type JudgedTurn<'a> = (&'a [(&'a str, String)], &'a str, Option<&'a Images>);

/// A trained reward model, loaded and frozen: the base weights with the
/// artifact's adapters attached, and the head that reads them.
///
/// This is a second model in memory beside whatever policy is being trained,
/// and that is not an oversight to optimize away later: a judge is genuinely a
/// different model from the thing it judges. What it is not is a second copy
/// of anything — the adapters are the artifact's own, and the base weights are
/// mapped read-only exactly as every other Ster load maps them.
pub struct RewardModel {
    runtime: Runtime,
    head: RewardHead,
    /// Whether the pairs it was trained on stated prompts, so a completion
    /// is rendered as the answer to the conversation that drew it rather
    /// than as one whole utterance.
    prompted: bool,
    /// Whether any pair it was trained on showed images, so a completion is
    /// read after its prompt's images, as those pairs were.
    images: bool,
}

/// How the reward run rendered its pairs, as its training report records it.
#[derive(Debug, PartialEq, Eq)]
struct Rendering {
    template: chat::Status,
    prompted: bool,
    images: bool,
}

impl RewardModel {
    /// Loads the reward artifact at `path` against `model`.
    ///
    /// The artifact must declare kind `reward`; a generation adapter has no
    /// head, and attaching one here would silently score every sequence with
    /// whatever the caller passed instead.
    pub fn load(
        model: &str,
        revision: Option<&str>,
        device: DeviceChoice,
        path: &Path,
    ) -> Result<Self> {
        let (mut runtime, artifact) =
            Runtime::load_artifact(model, revision, device, path, lora::Kind::Reward)?;
        // `load_artifact(.., lora::Kind::Reward)` refuses another kind as
        // ARTIFACT_KIND; a reward artifact without its head is refused as
        // `Artifact::validate` refuses it.
        let Some(head) = artifact.tensors.get(lora::REWARD_HEAD_TENSOR) else {
            let count = artifact.tensors.len().to_string();
            return Err(crate::failures::refuse(
                &crate::failures::lora::artifact::HEAD_MISSING,
                &[("count", &count)],
            ));
        };
        // The head stays in the dtype it was trained and saved in — f32,
        // whatever the base was mapped at — and `RewardHead::score` lifts the
        // residual stream to it, exactly as during training. Casting the head
        // down to the base's dtype would round the one row the whole judge
        // reads through.
        let weight = head.to_device(runtime.device()).map_err(|error| {
            unallocatable("the reward head", &[1, runtime.hidden_size()], error)
        })?;
        let rendering = recorded_rendering(path, &artifact.train)?;
        workflow::progress(format!(
            "the reward model renders each completion as it was trained: chat template {}, {}, {}",
            rendering.template.label(),
            if rendering.prompted { "as the answer to its prompt" } else { "as one whole utterance" },
            if rendering.images { "after its prompt's images" } else { "text only" }
        ));
        let choice = match rendering.template {
            chat::Status::Applied => chat::Choice::Auto,
            chat::Status::Absent | chat::Status::Off => chat::Choice::Off,
        };
        let now = runtime.set_chat_template(choice)?;
        if rendering.template == chat::Status::Applied && now != chat::Status::Applied {
            return Err(refuse(
                &RENDERING_LOST,
                &[("path", &path.display().to_string()), ("status", now.label())],
            ));
        }
        Ok(Self {
            runtime,
            head: RewardHead { weight },
            prompted: rendering.prompted,
            images: rendering.images,
        })
    }

    /// Whether the pairs it was trained on showed images, as its training
    /// report's `pair_images` records it.
    pub fn reads_images(&self) -> bool {
        self.images
    }

    /// What this judge reads of one prompt's images: the features of
    /// `pixels`, preprocessed by the policy's runtime from the checkpoint
    /// this judge was loaded from too, through this judge's own tower and
    /// the artifact's vision adapters, as its training read them. `None` for
    /// a prompt without images, and for a judge trained on text, which
    /// reads text only. Encoded once and handed to every completion of the
    /// prompt.
    pub fn images(&self, pixels: &[Tensor]) -> Result<Option<Images>> {
        if !self.images || pixels.is_empty() {
            return Ok(None);
        }
        let device = self.runtime.device();
        let moved = pixels
            .iter()
            .map(|pixel| -> Result<Tensor> {
                Ok(if pixel.device().same_device(device) {
                    pixel.clone()
                } else {
                    // Two runtimes on one accelerator hold two handles to
                    // it, and candle copies between two handles of an
                    // accelerator only through the host.
                    pixel.to_device(&Device::Cpu)?.to_device(device)?
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let held: Vec<&Tensor> = moved.iter().collect();
        Ok(Some(self.runtime.image_features(&held)?))
    }

    /// The reward of every completion in `turns`, in order, `rows`
    /// sequences to a forward pass. Each is rendered as the model's pairs
    /// were: with a single user turn, as that prompt's answer
    /// (`Runtime::encode_example`, the reward run's rendering of a prompted
    /// pair); with several, as the closed conversation through the chat
    /// template, which a prompted single-turn rendering extends; for a model
    /// trained on prompt-less pairs, as the answer alone, which is all such
    /// a model has ever been shown; and with its images' tokens in front
    /// when it carries them, as `place_images` put them in front of a pair.
    /// Each head reads its own row's last real position (`batch::row`), so a
    /// batched score is the one-row score to the rounding a padded pass's
    /// kernels differ by.
    pub fn score_turns(&self, turns: &[JudgedTurn<'_>], rows: usize) -> Result<Vec<f64>> {
        let encoded = turns
            .iter()
            .map(|&(context, completion, images)| self.encode_turn(context, completion, images))
            .collect::<Result<Vec<_>>>()?;
        let sequences: Vec<&[u32]> = encoded.iter().map(Vec::as_slice).collect();
        // One sequence per completion.
        let per_completion = 1;
        let read = read_rows_at(&sequences, rows, per_completion, |start, pass| {
            match pass_images(&turns[start..start + pass.len()])? {
                Some(images) => self.runtime.forward_hidden_scored_image_rows(pass, images),
                None => self.runtime.forward_hidden_scored_rows(pass),
            }
        })?;
        read.iter()
            .map(|hidden| -> Result<f64> { Ok(self.head.score(hidden)?.to_scalar::<f32>()? as f64) })
            .collect()
    }

    /// The tokens `score_turns` scores `completion` as, the answer to
    /// `context`, after `images`' tokens when it is shown any.
    fn encode_turn(
        &self,
        context: &[(&str, String)],
        completion: &str,
        images: Option<&Images>,
    ) -> Result<Vec<u32>> {
        let ids = match (self.prompted, context) {
            (false, _) => encode_side(&self.runtime, None, completion)?.0,
            (true, [(_, prompt)]) => {
                encode_side(&self.runtime, Some(prompt.as_str()), completion)?.0
            }
            (true, turns) => {
                let mut messages: Vec<Message<'_>> = turns
                    .iter()
                    .map(|(role, content)| Message {
                        role: *role,
                        content: content.as_str(),
                    })
                    .collect();
                messages.push(Message {
                    role: "assistant",
                    content: completion,
                });
                self.runtime.encode_exchange(&messages)?
            }
        };
        match images {
            Some(images) => self.runtime.place_image_features(ids, images),
            None => Ok(ids),
        }
    }

    /// The reward this model assigns to one tokenized sequence.
    ///
    /// The whole sequence goes in, prompt included: the head reads the last
    /// position, which has attended to everything before it, so a response is
    /// scored in the context it was a response to.
    pub fn score(&self, ids: &[u32]) -> Result<f64> {
        let hidden = self.runtime.forward_hidden_scored(ids)?;
        Ok(self.head.score(&hidden)?.to_scalar::<f32>()? as f64)
    }
}

/// The features one pass over `turns` reads: every shown row's own, in row
/// order, which is the order `Images::splice` fills a batch's image tokens
/// in; `None` when no row of the pass shows an image.
fn pass_images(turns: &[JudgedTurn<'_>]) -> Result<Option<Images>> {
    let shown: Vec<&Images> = turns.iter().filter_map(|&(_, _, images)| images).collect();
    let Some(first) = shown.first() else {
        return Ok(None);
    };
    let features: Vec<&Tensor> = shown.iter().map(|images| images.features()).collect();
    Ok(Some(Images::new(first.token(), Tensor::cat(&features, 0)?)))
}

/// The chat template, the prompt rendering and whether the pairs showed
/// images, as the reward run recorded them in the artifact's training
/// report; refused by name when any is absent.
fn recorded_rendering(path: &Path, train: &dane::Value) -> Result<Rendering> {
    let unrecorded = |field: &str| {
        // fallback: a field the report does not record is said to be absent, as the doc comment above says.
        let value = train.get(field).map_or("absent".to_owned(), ToString::to_string);
        refuse(
            &RENDERING_UNRECORDED,
            &[
                ("path", &path.display().to_string()),
                ("field", field),
                ("value", &value),
            ],
        )
    };
    let template = train
        .get("chat_template")
        .and_then(dane::Value::as_str)
        .and_then(|recorded| {
            [chat::Status::Applied, chat::Status::Absent, chat::Status::Off]
                .into_iter()
                .find(|status| status.label() == recorded)
        })
        .ok_or_else(|| unrecorded("chat_template"))?;
    let flag = |field: &str| {
        train
            .get(field)
            .and_then(dane::Value::as_bool)
            .ok_or_else(|| unrecorded(field))
    };
    Ok(Rendering {
        template,
        prompted: flag("pair_prompts")?,
        images: flag("pair_images")?,
    })
}

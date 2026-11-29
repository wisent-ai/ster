//! One prompt's group: the conversations drawn for it, the advantage each one
//! carries against the group's own mean, and the loss the group produces.

mod advantage;
mod fit;
mod play;
mod sample;

use wisent_errors::Fallible as Result;
use candle_core::Tensor;

use crate::{
    failures::{
        refuse,
        tune::{
            objectives::GROUP_TOO_SMALL,
            policy::{GROUP_SPREAD_NOT_FINITE, REWARD_NOT_FINITE},
        },
    },
    model::Images,
    runtime::{Completion, Runtime},
};

use super::super::super::preflight::sampled_logprobs;
use super::GrpoOptions;
use super::loss::{self, Aggregate, Scored};
use super::rollout::{Reference, Rollout};
use advantage::Baseline;
pub use play::Play;
pub(super) use fit::{fingerprint_images, fitting_prompts, prompt_pixels};
pub(super) use sample::sample_groups;

/// One assistant turn with the frozen reference's view of it.
pub(super) struct Turn {
    pub(super) completion: Completion,
    /// The frozen reference's per-token log-probabilities of this turn.
    /// Constant: the reference cannot move, and it is scored here rather than
    /// inside the loss so the tensor carries no autograd tape.
    pub(super) reference: Tensor,
    /// The engine's per-token log-probabilities of this turn, recorded as it
    /// drew each token at the sampling temperature.
    pub(super) sampled: Tensor,
    /// Whether the token budget cut the turn off.
    pub(super) truncated: bool,
    /// The trainer's per-token log-probabilities at the weights that
    /// sampled the turn, detached, held before the first step of a batch
    /// that takes several ([`hold`]); `None` for a batch of one step, whose
    /// policy is still those weights.
    pub(super) old: Option<Tensor>,
}

/// One sampled conversation with everything the step needs about it.
pub(super) struct Draw {
    pub(super) turns: Vec<Turn>,
    pub(super) advantage: f64,
}

/// A whole group for one prompt, and the prompt's preprocessed images,
/// which every turn of every draw reads at its image tokens.
pub(super) struct Group {
    pub(super) draws: Vec<Draw>,
    pub(super) mean_reward: f64,
    pub(super) spread: f64,
    pub(super) pixels: Vec<Tensor>,
}

/// One prompt's group from its played `conversations` and the reward each
/// of their assistant turns earned (`scores`, one list per conversation):
/// the conversations' totals, their advantages against the group's mean,
/// and the frozen reference's view of every turn.
///
/// A conversation's reward is the sum of its assistant turns' rewards, each
/// turn scored with the conversation before it in front — or, against an
/// environment, paid by the environment as the turn was played. A
/// conversation the simulated user or the environment ends early has fewer
/// turns to earn from, which is how the length of the conversation in turns
/// enters the reward without a separate term anyone has to weigh against the
/// reward head.
///
/// `pixels` are the prompt's preprocessed images; the frozen reference
/// reads them through the stored tower and projector alone. `reference` is
/// where the frozen reference's log-probabilities come from.
fn settle(
    runtime: &Runtime,
    reference: &Reference,
    play: &Play<'_>,
    conversations: Vec<Rollout>,
    scores: Vec<Vec<f64>>,
    pixels: &[Tensor],
    options: &GrpoOptions,
) -> Result<Group> {
    let mut rewards = Vec::with_capacity(conversations.len());
    for (conversation_index, scores) in scores.iter().enumerate() {
        let mut total = 0f64;
        for (turn, &score) in scores.iter().enumerate() {
            total += score;
            // DAPO's overlong shaping lowers the reward of a turn that ran
            // into the last --overlong-buffer tokens of its budget.
            let tokens = conversations[conversation_index].turns.get(turn).map(|completion| completion.tokens.len());
            if let Some(penalty) =
                tokens.and_then(|tokens| options.objective.overlong_penalty(tokens, options.generation.max_new_tokens))
            {
                total += penalty;
            }
            if !total.is_finite() {
                return Err(refuse(
                    &REWARD_NOT_FINITE,
                    &[
                        ("conversation", &(conversation_index + 1).to_string()),
                        ("group", &options.group.to_string()),
                        ("turn", &(turn + 1).to_string()),
                        ("score", &score.to_string()),
                        ("total", &total.to_string()),
                        ("source", play.source()),
                    ],
                ));
            }
        }
        rewards.push(total);
    }

    let baseline = Baseline::of(&rewards);
    if !baseline.finite() {
        let listed: Vec<String> = rewards.iter().map(f64::to_string).collect();
        return Err(refuse(
            &GROUP_SPREAD_NOT_FINITE,
            &[
                ("count", &rewards.len().to_string()),
                ("rewards", &listed.join(", ")),
                ("mean", &baseline.mean.to_string()),
                ("variance", &baseline.variance.to_string()),
                ("source", play.source()),
            ],
        ));
    }
    let advantages = baseline.advantages(&rewards, options.objective.advantage_scale);

    // Every turn of the group read by the frozen reference at once, at the
    // policy's sampling temperature, carrying no tape.
    let references = {
        let all: Vec<&Completion> = conversations.iter().flat_map(|conversation| &conversation.turns).collect();
        reference.score(runtime, &all, pixels, options.generation.temperature)?
    };
    let mut references = references.into_iter();
    let mut draws = Vec::with_capacity(conversations.len());
    for (conversation, &advantage) in conversations.into_iter().zip(&advantages) {
        let Rollout { turns: completions, logprobs, truncated, .. } = conversation;
        assert!(
            logprobs.len() == completions.len() && truncated.len() == completions.len(),
            "a rollout records the log-probabilities and the finish of every turn it plays"
        );
        let mut turns = Vec::with_capacity(completions.len());
        for ((completion, sampled), truncated) in completions.into_iter().zip(logprobs).zip(truncated) {
            let reference = references.next().expect("the reference scores every turn it is given");
            let length = sampled.len();
            turns.push(Turn {
                completion,
                reference,
                sampled: Tensor::from_vec(sampled, length, runtime.device())?,
                truncated,
                old: None,
            });
        }
        draws.push(Draw {
            turns,
            advantage,
        });
    }
    Ok(Group {
        draws,
        mean_reward: baseline.mean,
        spread: baseline.spread(),
        pixels: pixels.to_vec(),
    })
}

/// The loss for one group, plus the scalars the report is built from.
pub(super) struct Loss {
    /// `None` when `--mask-truncated` left out every turn of the group.
    pub(super) tensor: Option<Tensor>,
    pub(super) value: f64,
    pub(super) kl: f64,
}

/// The group's loss. Under `--aggregate sequence`, the mean over its
/// conversations of their turns' token means, negated, as it always was;
/// under `--aggregate token`, the negated sum over every token it keeps,
/// which the round divides by its mini-batch's token count. A turn
/// `--mask-truncated` leaves out adds nothing, and a conversation left with
/// no turn adds nothing to the mean it still counts in.
pub(super) fn group_loss(runtime: &Runtime, group: &Group, options: &GrpoOptions) -> Result<Loss> {
    // The group is the baseline: fewer than two conversations compare
    // nothing, so the check `ster tune grpo` makes of --group is made again
    // of the group actually drawn.
    if group.draws.len() < 2 {
        return Err(refuse(
            &GROUP_TOO_SMALL,
            &[("group", &group.draws.len().to_string())],
        ));
    }
    let objective = &options.objective;
    let mut summed: Option<Tensor> = None;
    let (mut kl_total, mut scored_draws, mut tokens) = (0f64, 0usize, 0usize);
    let images = policy_images(runtime, &group.pixels)?;
    for draw in &group.draws {
        let mut objectives = Vec::with_capacity(draw.turns.len());
        let mut conversation_kl = 0f64;
        for turn in draw.turns.iter().filter(|turn| objective.keeps(turn.truncated)) {
            let policy = policy_logprobs(runtime, turn, images.as_ref(), options)?;
            let scored = Scored {
                policy: &policy,
                old: turn.old.as_ref(),
                sampled: &turn.sampled,
                reference: &turn.reference,
            };
            let terms = loss::turn(&scored, draw.advantage, options.beta, objective)?;
            conversation_kl += terms.kl;
            tokens += policy.elem_count();
            objectives.push(terms.objective);
        }
        // `rollout` refuses a draw whose first assistant turn is empty
        // (`turn-empty`) and `--turns` is at least one (`turns-none`), so a
        // draw keeps no turn only when --mask-truncated left out every one.
        let Some(part) = loss::conversation(&objectives, group.draws.len(), objective.aggregate)? else {
            continue;
        };
        scored_draws += 1;
        kl_total += conversation_kl / objectives.len() as f64;
        summed = Some(match summed {
            Some(total) => (total + part)?,
            None => part,
        });
    }
    let value = match (&summed, objective.aggregate) {
        (None, _) => f64::default(),
        (Some(tensor), Aggregate::Sequence) => tensor.to_scalar::<f32>()? as f64,
        (Some(tensor), Aggregate::Token) => tensor.to_scalar::<f32>()? as f64 / tokens as f64,
    };
    Ok(Loss {
        value,
        kl: kl_total / scored_draws.max(1) as f64,
        tensor: summed,
    })
}

/// Holds `pi_old` on every turn of `group`: the trainer's log-probabilities
/// at the weights about to take a batch's first step, detached, for a
/// batch that takes several steps.
pub(super) fn hold(runtime: &Runtime, group: &mut Group, options: &GrpoOptions) -> Result<()> {
    let images = policy_images(runtime, &group.pixels)?;
    for turn in group.draws.iter_mut().flat_map(|draw| &mut draw.turns) {
        turn.old = Some(policy_logprobs(runtime, turn, images.as_ref(), options)?.detach());
    }
    Ok(())
}

/// The policy's view of the prompt's images, through every vision adapter
/// the run trains, encoded once for the group and on this step's tape.
fn policy_images(runtime: &Runtime, pixels: &[Tensor]) -> Result<Option<Images>> {
    let held: Vec<&Tensor> = pixels.iter().collect();
    Ok(match held.as_slice() {
        [] => None,
        held => Some(runtime.image_features(held)?),
    })
}

/// The policy's per-token log-probabilities of `turn`, on the tape, at the
/// run's temperature, the distribution the turn was drawn from: `--top-p`
/// is refused below 1, so nothing truncated it.
fn policy_logprobs(runtime: &Runtime, turn: &Turn, images: Option<&Images>, options: &GrpoOptions) -> Result<Tensor> {
    let ids = sequence(&turn.completion);
    let logits = match images {
        Some(images) => runtime.forward_train_image(&ids, images.clone())?,
        None => runtime.forward_train(&ids)?,
    };
    sampled_logprobs(&logits, &ids, turn.completion.prompt.len(), runtime.device(), options.generation.temperature)
}

/// Prompt then completion, the exact sequence the sampler produced.
fn sequence(completion: &Completion) -> Vec<u32> {
    let mut ids = Vec::with_capacity(completion.prompt.len() + completion.tokens.len());
    ids.extend_from_slice(&completion.prompt);
    ids.extend_from_slice(&completion.tokens);
    ids
}

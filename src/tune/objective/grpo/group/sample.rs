//! Sampling one optimizer step's groups together: every prompt's `--group`
//! conversations played at once, a turn at a time, `--rollout-batch`
//! completions to a forward pass, and the reward model reading their turns
//! the same number at a time.
//!
//! Each conversation draws its seeds from a block of the run's draw counter
//! of its own, as long as the longest conversation it could play: one draw
//! per assistant turn, and with a simulated user one per reply between two
//! of them. Conversation `c` of the step's `p`-th prompt starts at block
//! `p · group + c`, and the counter moves past every block the step
//! reserved. A single-turn run reserves one draw, so its seeds are the ones
//! it drew when it sampled one completion after another; a conversation
//! that ends early leaves the rest of its block unused, so the seeds of the
//! conversations after it do not depend on how its play went.

use wisent_errors::Fallible as Result;
use candle_core::Tensor;

use super::super::GrpoOptions;
use super::super::rollout::{Partner, Reference, Sampler, rollouts};
use super::{Group, Play, settle};
use crate::{failures::amend, model::Images, runtime::{Completion, Runtime}};

/// Draws `--group` conversations for each of `prompts` — its index in the
/// prompt set and its text — shown `pixels[p]`, the `p`-th prompt's
/// preprocessed images (none for a text prompt), scores them, and
/// normalizes within each prompt's group; the groups come back in the
/// order of `prompts`. Each prompt's images are encoded once and that one
/// encoding handed to all its conversations, so they share one prefill;
/// a reward artifact trained on pairs with images encodes them once more,
/// through its own tower, and reads that encoding for every turn it scores.
/// Every assistant turn is drawn by `sampler`, and every turn's reference
/// log-probabilities read from `reference`.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn sample_groups(
    runtime: &Runtime,
    sampler: Sampler<'_>,
    reference: &Reference,
    play: &Play<'_>,
    prompts: &[(usize, &str)],
    pixels: &[Vec<Tensor>],
    options: &GrpoOptions,
    limit: usize,
    draw: &mut u64,
) -> Result<Vec<Group>> {
    let mut images: Vec<Option<Images>> = Vec::with_capacity(prompts.len() * options.group);
    for shown in pixels {
        let encoded = if shown.is_empty() {
            None
        } else {
            Some(runtime.image_features(&shown.iter().collect::<Vec<_>>())?)
        };
        images.extend(std::iter::repeat_n(encoded, options.group));
    }
    let reserved = reserved_draws(play.partner(), options.turns);
    let conversations: Vec<&str> = prompts
        .iter()
        .flat_map(|&(_, prompt)| std::iter::repeat(prompt).take(options.group))
        .collect();
    let starts: Vec<u64> = (0..conversations.len() as u64)
        .map(|block| draw.wrapping_add(block.wrapping_mul(reserved)))
        .collect();
    let listed: Vec<String> = prompts.iter().map(|(index, _)| index.to_string()).collect();
    let played = rollouts(
        runtime,
        sampler,
        play.partner(),
        &conversations,
        &images,
        &starts,
        options.turns,
        options.generation,
        limit,
        options.rollout_batch,
        Some(options.pool),
    )
    .map_err(|error| {
        amend(error, format!("it was sampling the groups of prompts {}", listed.join(", ")))
    })?;
    *draw = draw.wrapping_add((conversations.len() as u64).wrapping_mul(reserved));
    let scores: Vec<Vec<f64>> = match play {
        Play::Environment(_) => played.iter().map(|conversation| conversation.rewards.clone()).collect(),
        Play::Scored { reward, .. } => {
            // What the reward reads of each prompt's images: features for a
            // reward artifact trained on pairs with images, nothing for
            // every other source, which reads text only.
            let judged = pixels.iter().map(|shown| reward.images(shown)).collect::<Result<Vec<_>>>()?;
            // Conversation `n` is one of prompt `n / group`'s group.
            let turns: Vec<(&[(&str, String)], &Completion, Option<&Images>)> = played
                .iter()
                .enumerate()
                .flat_map(|(number, conversation)| {
                    let images = judged[number / options.group].as_ref();
                    conversation
                        .turns
                        .iter()
                        .zip(&conversation.before)
                        .map(move |(completion, &before)| (&conversation.transcript[..before], completion, images))
                })
                .collect();
            let mut flat = reward
                .score_batch(&turns, options.rollout_batch)
                .map_err(|error| {
                    amend(error, format!("it was scoring the groups of prompts {}", listed.join(", ")))
                })?
                .into_iter();
            played
                .iter()
                .map(|conversation| flat.by_ref().take(conversation.turns.len()).collect())
                .collect()
        }
    };
    let mut played = played.into_iter();
    let mut scores = scores.into_iter();
    let mut groups = Vec::with_capacity(prompts.len());
    for (position, &(index, _)) in prompts.iter().enumerate() {
        let conversations = played.by_ref().take(options.group).collect();
        let scored = scores.by_ref().take(options.group).collect();
        let group = settle(runtime, reference, play, conversations, scored, &pixels[position], options).map_err(|error| {
            amend(error, format!("it was the group of prompt {index}"))
        })?;
        groups.push(group);
    }
    Ok(groups)
}

/// The draws one conversation of `turns` assistant turns may take: one per
/// assistant turn, and with a simulated user one per reply between two of
/// them.
fn reserved_draws(partner: Partner<'_>, turns: usize) -> u64 {
    let replies = match partner {
        Partner::User(_) => turns.saturating_sub(1),
        Partner::Alone | Partner::Environment(_) => Default::default(),
    };
    (turns + replies) as u64
}

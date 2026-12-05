//! Many conversations played at once, a turn at a time: every open
//! conversation's assistant turn is sampled in one batch
//! ([`Runtime::sample_batch`]), then every simulated user's reply in
//! another, or the environment asked of every one at once, `rows` at a time.
//!
//! A conversation draws its seeds from its own counter, starting where its
//! caller placed it and counting up one per sample in the order a single
//! rollout samples — its first assistant turn, the reply to it, its second
//! turn — so a conversation played beside others draws what it would draw
//! alone from the same start. Every refusal a single rollout makes is made
//! here of the same conversation at the same turn; when several
//! conversations would be refused, the earliest turn's first one is.

use wisent_errors::Fallible as Result;

use super::sampler::Sampler;
use super::{Partner, Rollout, Speaker, judged, messages, refuse_empty, transcript};
use crate::{
    failures::{refuse, tune::rollout::CONVERSATION_TOO_LONG},
    model::Images,
    runtime::{Completion, GenerationOptions, PoolSettings, Runtime, Submission},
};

/// One conversation in play.
struct Playing {
    said: Vec<(Speaker, String)>,
    played: Vec<Completion>,
    logprobs: Vec<Vec<f32>>,
    truncated: Vec<bool>,
    version: u64,
    before: Vec<usize>,
    rewards: Vec<f64>,
    /// Where its draws started, and the draw its next sample takes.
    start: u64,
    next: u64,
    open: bool,
}

impl Playing {
    /// The options of this conversation's next sample: the run's, seeded
    /// from its next draw.
    fn draw(&mut self, generation: GenerationOptions) -> GenerationOptions {
        let advanced = GenerationOptions {
            seed: generation.seed.wrapping_add(self.next),
            ..generation
        };
        self.next = self.next.wrapping_add(1);
        advanced
    }
}

/// Plays one conversation from each of `prompts`, the one at `index`
/// shown `images[index]` on every assistant turn and drawing its seeds from
/// `starts[index]` on, every assistant turn drawn by `sampler` with at most
/// `rows` continuations in any one forward pass and their keys and values
/// in `pool`. Simulated users read the text alone. The rollouts come back
/// in the order of `prompts`, each counting the draws it took.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn rollouts(
    runtime: &Runtime,
    sampler: Sampler<'_>,
    partner: Partner<'_>,
    prompts: &[&str],
    images: &[Option<Images>],
    starts: &[u64],
    turns: usize,
    generation: GenerationOptions,
    limit: usize,
    rows: usize,
    pool: Option<PoolSettings>,
) -> Result<Vec<Rollout>> {
    let mut playing: Vec<Playing> = prompts
        .iter()
        .zip(starts)
        .map(|(prompt, &start)| Playing {
            said: vec![(Speaker::User, (*prompt).to_owned())],
            played: Vec::with_capacity(turns),
            logprobs: Vec::with_capacity(turns),
            truncated: Vec::with_capacity(turns),
            version: u64::default(),
            before: Vec::with_capacity(turns),
            rewards: Vec::with_capacity(turns),
            start,
            next: start,
            open: true,
        })
        .collect();
    for turn in 1..=turns {
        let open: Vec<usize> = (0..playing.len()).filter(|&index| playing[index].open).collect();
        if open.is_empty() {
            break;
        }
        let mut requests = Vec::with_capacity(open.len());
        for &index in &open {
            let conversation = &mut playing[index];
            let context = match conversation.said.as_slice() {
                [_] => runtime.encode_prompt(prompts[index])?,
                _ => runtime.encode_conversation(&messages(&conversation.said, false))?,
            };
            // The image tokens go in front, before the length is measured,
            // so they count against the limit as the model reads them.
            let context = match &images[index] {
                Some(shown) => runtime.place_image_features(context, shown)?,
                None => context,
            };
            let longest = context.len() + generation.max_new_tokens;
            if longest > limit {
                return Err(refuse(
                    &CONVERSATION_TOO_LONG,
                    &[
                        ("turn", &turn.to_string()),
                        ("context", &context.len().to_string()),
                        ("sampled", &generation.max_new_tokens.to_string()),
                        ("limit", &limit.to_string()),
                    ],
                ));
            }
            requests.push(Submission {
                images: images[index].clone(),
                ..Submission::new(context, conversation.draw(generation))
            });
        }
        let drawn = sampler.draw(runtime, requests, rows, pool)?;
        for (&index, drawn) in open.iter().zip(drawn) {
            refuse_empty(&drawn.completion, turn)?;
            let conversation = &mut playing[index];
            conversation.before.push(conversation.said.len());
            conversation.said.push((Speaker::Assistant, drawn.completion.text.clone()));
            conversation.played.push(drawn.completion);
            conversation.logprobs.push(drawn.logprobs);
            conversation.truncated.push(drawn.truncated);
            conversation.version = drawn.version;
        }
        match partner {
            Partner::Alone => close(&mut playing),
            Partner::User(_) if turn == turns => close(&mut playing),
            Partner::User(user) => {
                let mut requests = Vec::with_capacity(open.len());
                for &index in &open {
                    let conversation = &mut playing[index];
                    // The simulated user reads the policy's final content,
                    // never its reasoning.
                    let seen = judged(&conversation.said);
                    let context = user.runtime.encode_conversation(&messages(&seen, true))?;
                    requests.push(Submission::new(context, conversation.draw(generation)));
                }
                let replies = user.runtime.sample_batch(requests, rows, pool)?;
                for (&index, reply) in open.iter().zip(replies) {
                    let conversation = &mut playing[index];
                    // An empty reply is the simulated user ending the
                    // conversation.
                    if reply.text.trim().is_empty() {
                        conversation.open = false;
                    } else {
                        conversation.said.push((Speaker::User, reply.text));
                    }
                }
            }
            Partner::Environment(environment) => {
                // Each environment answer may run a program or ask a judge, so
                // `rows` are asked at once; the answers are read in order, so
                // the refusal is still the earliest conversation's.
                let posted: Vec<_> = open.iter().map(|&index| transcript(&playing[index].said)).collect();
                let mut answers = Vec::with_capacity(posted.len());
                for chunk in posted.chunks(rows.max(1)) {
                    let asked: Vec<_> = std::thread::scope(|scope| {
                        let asked: Vec<_> = chunk
                            .iter()
                            .map(|messages| scope.spawn(move || environment.step(messages, turn)))
                            .collect();
                        // fallback: no value stands in here: an asking thread that panicked is resumed as that panic.
                        asked.into_iter().map(|asked| asked.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))).collect()
                    });
                    let refused = asked.iter().any(Result::is_err);
                    answers.extend(asked);
                    if refused {
                        break;
                    }
                }
                for (&index, answer) in open.iter().zip(answers) {
                    let conversation = &mut playing[index];
                    let answer = answer?;
                    conversation.rewards.push(answer.reward);
                    if answer.done || turn == turns {
                        conversation.open = false;
                        continue;
                    }
                    let Some(observation) = answer.observation.clone() else {
                        return Err(environment.observation_absent(&answer, turn, turns));
                    };
                    // An observation after a turn that called tools is
                    // their result, a tool turn; otherwise the user's.
                    let called = conversation
                        .said
                        .last()
                        .is_some_and(|(_, text)| !crate::chat::parse_completion(text).tool_calls.is_empty());
                    let speaker = if called { Speaker::Tool } else { Speaker::User };
                    conversation.said.push((speaker, observation));
                }
            }
        }
    }
    Ok(playing
        .into_iter()
        .map(|conversation| Rollout {
            transcript: transcript(&conversation.said),
            turns: conversation.played,
            logprobs: conversation.logprobs,
            truncated: conversation.truncated,
            policy_version: conversation.version,
            before: conversation.before,
            rewards: conversation.rewards,
            draws: conversation.next.wrapping_sub(conversation.start),
        })
        .collect())
}

/// Ends every conversation still open.
fn close(playing: &mut [Playing]) {
    for conversation in playing {
        conversation.open = false;
    }
}

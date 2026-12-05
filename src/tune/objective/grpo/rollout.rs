//! One rollout: the policy's turns in a conversation that starts from a
//! prompt, with a second model or an environment writing the user's turns
//! in between.
//!
//! A single-turn run is the degenerate rollout — one assistant turn and no
//! partner — and goes through the same function, so the two cannot drift.
//! Every turn is sampled from the context exactly as the policy is served
//! it: the first from the prompt as `Runtime::encode_prompt` renders it, the
//! same encoding `fitting_prompts` admits it by, and every later one from the
//! whole conversation through the chat template.
//!
//! The simulated user is the second model answering the same conversation
//! with the roles swapped: its own "assistant" turn is the user's next
//! message. That is the whole trick, and it needs nothing from the user model
//! but a chat template. A reply that is empty once trimmed is the simulated
//! user ending the conversation; the rollout stops there, and the shorter
//! conversation has fewer assistant turns to earn reward from.
//!
//! An environment is asked after every assistant turn, the last included,
//! with the whole conversation so far ([`Environment::step`]): its reward is
//! the turn's, `done` ends the conversation, and otherwise its observation is
//! the next user turn.
//!
//! Conversations are played a turn at a time across every conversation a
//! caller plays at once ([`rollouts`]): one conversation is the one-row
//! case of the same function.

mod conversations;
mod reference;
mod sampler;
mod server;

use wisent_errors::Fallible as Result;

use super::reward::Environment;
use crate::{
    chat::{self, Message},
    failures::{
        refuse,
        tune::rollout::{TURN_EMPTY, USER_TEMPLATE_ABSENT},
    },
    runtime::{Completion, DeviceChoice, GenerationOptions, Precision, Runtime},
    workflow,
};
pub(super) use conversations::rollouts;
pub(super) use reference::{Reference, ReferenceServer};
pub(super) use sampler::{RolloutServer, Sampler, sampler_at};
pub use server::{ReferenceSource, RolloutSettings, Servers};
pub(super) use server::open as open_servers;

/// Who writes the user's turns after the prompt.
#[derive(Clone, Copy)]
pub enum Partner<'a> {
    /// Nobody: the conversation is the prompt and one assistant turn.
    Alone,
    /// A simulated user, a second model with the roles swapped.
    User(&'a UserSimulator),
    /// An environment, which also pays each assistant turn its reward.
    Environment(&'a Environment),
}

/// One played conversation: the policy's turns with the context each was
/// sampled from, the log-probability of each of their tokens at the
/// sampling temperature and whether each ended at its length, the policy
/// version that drew them, the whole transcript as `(role, text)` in order,
/// how many transcript entries precede each turn, and — with an environment
/// — the reward it paid each turn, one per turn in order (empty otherwise)
/// — and how many draws, assistant turns and simulated replies, it took.
pub struct Rollout {
    pub turns: Vec<Completion>,
    pub logprobs: Vec<Vec<f32>>,
    pub truncated: Vec<bool>,
    pub policy_version: u64,
    pub transcript: Vec<(&'static str, String)>,
    pub before: Vec<usize>,
    pub rewards: Vec<f64>,
    pub draws: u64,
}

/// The model that writes the user's turns. Frozen and generation-only: it is
/// never scored with a gradient and carries no adapter.
pub struct UserSimulator {
    runtime: Runtime,
}

impl UserSimulator {
    /// Loads the user model and requires its chat template, because the
    /// role swap is meaningless without the markers that delimit turns.
    pub fn load(
        model: &str,
        revision: Option<&str>,
        device: DeviceChoice,
        precision: Precision,
    ) -> Result<Self> {
        workflow::progress(format!("loading the simulated user {model}"));
        let mut runtime = Runtime::load_at(model, revision, device, precision)?;
        let status = runtime.set_chat_template(chat::Choice::Auto)?;
        if status != chat::Status::Applied {
            return Err(refuse(
                &USER_TEMPLATE_ABSENT,
                &[("model", model), ("status", &format!("{status:?}"))],
            ));
        }
        Ok(Self { runtime })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Speaker {
    User,
    Assistant,
    /// An environment answering the tool calls of the assistant's turn
    /// before it (docs/guide/models/chat-format.md).
    Tool,
}

impl Speaker {
    fn role(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }

    fn swapped(self) -> Self {
        match self {
            Self::User => Self::Assistant,
            Self::Assistant => Self::User,
            Self::Tool => Self::Tool,
        }
    }
}

/// The policy's turns, in order. Each completion's `prompt` is the whole
/// conversation before that turn, so scoring it scores the turn in context.
/// `ster converse` plays the same conversations as policy optimization
/// ([`rollouts`]) with no gradient anywhere, so a conversation evaluated is
/// a conversation trained on. This one draws its seeds from `draw` on and
/// leaves `draw` past the last one it took.
pub fn rollout(
    runtime: &Runtime,
    partner: Partner<'_>,
    prompt: &str,
    turns: usize,
    generation: GenerationOptions,
    limit: usize,
    draw: &mut u64,
) -> Result<Rollout> {
    let prompts = [prompt];
    let played = rollouts(
        runtime,
        // `ster converse` samples the policy it loaded, which no step moved.
        Sampler::Local { version: u64::default() },
        partner,
        &prompts,
        // `ster converse` shows no image.
        &[None],
        &[*draw],
        turns,
        generation,
        limit,
        prompts.len(),
        // One conversation declares no pool: its sequence is one block.
        None,
    )?
    .pop()
    .expect("one conversation is played from one prompt");
    *draw = draw.wrapping_add(played.draws);
    Ok(played)
}

/// The conversation as `(role, text)`, in order, as it leaves Ster to be
/// judged — posted to an environment, sent to a reward scorer, read by a
/// reward model: the prompt first, the roles `user` and `assistant` (a
/// tool's result is the user's turn), each assistant turn its final
/// content alone with every tool call as its JSON text
/// ([`chat::judged`]), and no system turn.
fn transcript(said: &[(Speaker, String)]) -> Vec<(&'static str, String)> {
    judged(said)
        .into_iter()
        .map(|(speaker, text)| match speaker {
            Speaker::Tool => (Speaker::User.role(), text),
            speaker => (speaker.role(), text),
        })
        .collect()
}

/// `said` with every assistant turn as a judge reads it ([`chat::judged`]):
/// what the simulated user answers and what [`transcript`] posts.
fn judged(said: &[(Speaker, String)]) -> Vec<(Speaker, String)> {
    said.iter()
        .map(|(speaker, text)| match speaker {
            Speaker::Assistant => (*speaker, chat::judged(text)),
            _ => (*speaker, text.clone()),
        })
        .collect()
}

/// The conversation as one side sees it: as written for the policy, or with
/// every role swapped for the simulated user, who is handed it
/// [`judged`].
fn messages(said: &[(Speaker, String)], swap: bool) -> Vec<Message<'_>> {
    said.iter()
        .map(|(speaker, content)| {
            let speaker = if swap { speaker.swapped() } else { *speaker };
            Message {
                role: speaker.role(),
                content,
            }
        })
        .collect()
}

/// An assistant turn whose first token was the end of sequence has nothing to
/// take a gradient through, and dropping it would bias the group's baseline
/// upward by removing its worst member, so the whole group is refused.
fn refuse_empty(completion: &Completion, turn: usize) -> Result<()> {
    if completion.tokens.is_empty() {
        return Err(refuse(&TURN_EMPTY, &[("turn", &turn.to_string())]));
    }
    Ok(())
}

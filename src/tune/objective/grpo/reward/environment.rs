//! An environment over HTTP: the outside program that answers each assistant
//! turn of a conversation with the next user turn and the reward of the turn
//! it just saw.
//!
//! `--environment https://host/step` posts, after every assistant turn,
//! `{"messages": [[role, text], ...]}` — the whole conversation so far, roles
//! `user` and `assistant`, the task prompt first — and reads
//! `{"observation": text or null, "done": bool, "reward": number}`. While
//! `done` is false the observation is the next user turn; `done` true ends
//! the conversation, and so does `--turns`. The reward scores the assistant
//! turn the environment was just shown, and a conversation's reward is the
//! sum of its turns', as with a simulated user. `STER_REWARD_BEARER` is sent
//! as the bearer here too. A reward that is missing or not a number, a
//! `done` that is not a boolean, and a conversation that goes on with no
//! observation are refused by name: none of them is read as zero or as an
//! ending.

use wisent_errors::Fallible as Result;
use dane::{Value, json};

use super::http::{Causes, Service};
use crate::failures::{
    refuse,
    tune::environment::{
        ENVIRONMENT_ANSWER_MALFORMED, ENVIRONMENT_ANSWER_UNREADABLE, ENVIRONMENT_FAILING,
        ENVIRONMENT_LIMITED, ENVIRONMENT_NOT_HTTP, ENVIRONMENT_NOT_JSON, ENVIRONMENT_NOT_TEXT,
        ENVIRONMENT_OBSERVATION_ABSENT, ENVIRONMENT_REFUSED, ENVIRONMENT_REWARD_ABSENT,
        ENVIRONMENT_UNAUTHORIZED, ENVIRONMENT_UNREACHABLE,
    },
};

/// How the environment's exchange is refused.
static CAUSES: Causes = Causes {
    unreachable: &ENVIRONMENT_UNREACHABLE,
    refused: &ENVIRONMENT_REFUSED,
    unauthorized: &ENVIRONMENT_UNAUTHORIZED,
    limited: &ENVIRONMENT_LIMITED,
    failing: &ENVIRONMENT_FAILING,
    unreadable: &ENVIRONMENT_ANSWER_UNREADABLE,
    not_text: &ENVIRONMENT_NOT_TEXT,
    not_json: &ENVIRONMENT_NOT_JSON,
};

pub struct Environment {
    service: Service,
}

/// What the environment answered about one assistant turn.
#[derive(Debug, Clone, PartialEq)]
pub struct Answer {
    /// The next user turn; `None` when the environment answered `null`.
    pub observation: Option<String>,
    pub done: bool,
    /// The reward of the assistant turn the environment was just shown.
    pub reward: f64,
    /// The answer as it came, for a refusal that has to quote it.
    pub body: String,
}

impl Environment {
    /// The environment at `url`, which must be an `http(s)://` address.
    pub fn parse(url: &str) -> Result<Self> {
        let lowered = url.trim().to_ascii_lowercase();
        if !lowered.starts_with("http://") && !lowered.starts_with("https://") {
            return Err(refuse(
                &ENVIRONMENT_NOT_HTTP,
                &[("value", &format!("{url:?}"))],
            ));
        }
        Ok(Self {
            service: Service::new(
                url.trim(),
                "the environment",
                &CAUSES,
                "the environment's answer to one assistant turn",
            )?,
        })
    }

    pub fn url(&self) -> &str {
        &self.service.url
    }

    /// The environment's answer to the conversation `messages`, whose last
    /// entry is assistant turn `turn`.
    pub fn step(&self, messages: &[(&str, String)], turn: usize) -> Result<Answer> {
        let pairs: Vec<[&str; 2]> = messages
            .iter()
            .map(|(role, text)| [*role, text.as_str()])
            .collect();
        let (body, answer) = self.service.post(&json!({ "messages": pairs }))?;
        read_answer(self.url(), turn, body, &answer)
    }

    /// The refusal of an answer that goes on (`done` false) without the
    /// observation the next user turn needs: turn `turn` of at most `turns`.
    pub fn observation_absent(&self, answer: &Answer, turn: usize, turns: usize) -> wisent_errors::Fault {
        refuse(
            &ENVIRONMENT_OBSERVATION_ABSENT,
            &[
                ("url", self.url()),
                ("turn", &turn.to_string()),
                ("turns", &turns.to_string()),
                ("body", answer.body.trim()),
            ],
        )
    }
}

/// Reads `{"observation": text or null, "done": bool, "reward": number}` out
/// of `answer`, refusing by name whatever is missing or of another type.
pub(super) fn read_answer(url: &str, turn: usize, body: String, answer: &Value) -> Result<Answer> {
    let malformed = |field: &str| {
        refuse(
            &ENVIRONMENT_ANSWER_MALFORMED,
            &[
                ("url", url),
                ("turn", &turn.to_string()),
                ("field", field),
                ("body", body.trim()),
            ],
        )
    };
    let done = answer
        .get("done")
        .and_then(Value::as_bool)
        .ok_or_else(|| malformed("a boolean at /done"))?;
    let observation = match answer.get("observation") {
        Some(Value::Null) => None,
        Some(Value::String(text)) => Some(text.clone()),
        _ => return Err(malformed("text or null at /observation")),
    };
    let reward = answer.get("reward").and_then(Value::as_f64).ok_or_else(|| {
        refuse(
            &ENVIRONMENT_REWARD_ABSENT,
            &[("url", url), ("turn", &turn.to_string()), ("body", body.trim())],
        )
    })?;
    Ok(Answer {
        observation,
        done,
        reward,
        body,
    })
}

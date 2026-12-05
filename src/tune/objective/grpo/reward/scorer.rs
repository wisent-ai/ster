//! A reward read from an outside scorer over HTTP, for a quality Ster has no
//! model of (an AI-text detector, a moderation score, a house judge, a game
//! environment that pays a move).
//!
//! `--reward https://host/score#/ai_probability` posts each completion as
//! `{"prompt": "<prompt>", "text": "<completion>"}` to `https://host/score`
//! and reads the reward at the JSON pointer the fragment names
//! (`/ai_probability`); the fragment is never sent. The prompt is the one the
//! group was sampled from: a scorer that judges an answer needs the question.
//! `STER_REWARD_BEARER`, when set, is sent as the bearer. A scorer that
//! refuses, answers something other than JSON, or has no number at the
//! pointer stops the run with what it answered: a reward that is missing is
//! not zero. The exchange itself is [`super::http`]'s, shared with the
//! environment `--environment` names.

use wisent_errors::Fallible as Result;
use dane::{Value, json};

use super::http::{Causes, Service};
use crate::failures::{
    refuse,
    tune::policy::{
        SCORER_ANSWER_UNREADABLE, SCORER_FAILING, SCORER_FIELD_ABSENT, SCORER_LIMITED,
        SCORER_NO_NUMBER, SCORER_NOT_JSON, SCORER_NOT_TEXT, SCORER_POINTER_INVALID,
        SCORER_REFUSED, SCORER_UNAUTHORIZED, SCORER_UNREACHABLE,
    },
};

/// How the scorer's exchange is refused.
static CAUSES: Causes = Causes {
    unreachable: &SCORER_UNREACHABLE,
    refused: &SCORER_REFUSED,
    unauthorized: &SCORER_UNAUTHORIZED,
    limited: &SCORER_LIMITED,
    failing: &SCORER_FAILING,
    unreadable: &SCORER_ANSWER_UNREADABLE,
    not_text: &SCORER_NOT_TEXT,
    not_json: &SCORER_NOT_JSON,
};

pub struct Scorer {
    service: Service,
    pointer: String,
}

impl Scorer {
    /// The scorer `source` names, when it is an `http(s)://` address.
    pub fn parse(source: &str) -> Result<Option<Self>> {
        let lowered = source.to_ascii_lowercase();
        if !lowered.starts_with("http://") && !lowered.starts_with("https://") {
            return Ok(None);
        }
        let shown = format!("{source:?}");
        let Some((url, pointer)) = source.split_once('#') else {
            return Err(refuse(&SCORER_FIELD_ABSENT, &[("value", &shown)]));
        };
        if !pointer.starts_with('/') {
            return Err(refuse(
                &SCORER_POINTER_INVALID,
                &[("value", &shown), ("pointer", &format!("{pointer:?}"))],
            ));
        }
        Ok(Some(Self {
            service: Service::new(
                url,
                "the reward scorer",
                &CAUSES,
                "the reward scorer's score of one completion",
            )?,
            pointer: pointer.to_owned(),
        }))
    }

    /// The scorer's reward for `text`, the answer to `prompt`.
    pub fn score(&self, prompt: &str, text: &str) -> Result<f64> {
        let (body, answer) = self.service.post(&json!({"prompt": prompt, "text": text}))?;
        answer
            .pointer(&self.pointer)
            .and_then(Value::as_f64)
            .ok_or_else(|| {
                refuse(
                    &SCORER_NO_NUMBER,
                    &[
                        ("url", &self.service.url),
                        ("pointer", &self.pointer),
                        ("body", body.trim()),
                    ],
                )
            })
    }
}

//! Posting one JSON document to an outside service over HTTP and reading the
//! JSON document it answers, the exchange the reward scorer and the
//! environment both make. Each names its own failures, so a refusal says
//! which of the two answered; the bearer both send is
//! `STER_REWARD_BEARER`, read once when the service is named.

use std::io::Read;

use wisent_errors::Fallible as Result;
use dane::Value;
use wisent_errors::Cause;

use crate::failures::{
    refuse,
    tune::policy::{BEARER_EMPTY, BEARER_NOT_UNICODE},
};

/// The causes one service's exchange is refused with.
pub(super) struct Causes {
    pub(super) unreachable: &'static Cause,
    pub(super) refused: &'static Cause,
    pub(super) unauthorized: &'static Cause,
    pub(super) limited: &'static Cause,
    pub(super) failing: &'static Cause,
    pub(super) unreadable: &'static Cause,
    pub(super) not_text: &'static Cause,
    pub(super) not_json: &'static Cause,
}

/// One outside service: where it is, the bearer sent to it, and what it is
/// called while the run waits on it and when it fails.
pub(super) struct Service {
    pub(super) url: String,
    bearer: Option<String>,
    agent: wolanie2::Agent,
    causes: &'static Causes,
    /// What the run is waiting for while the request is out, as the wait
    /// line names it.
    waiting: &'static str,
}

impl Service {
    /// The service at `url`; `name` is how a bearer refusal names it.
    pub(super) fn new(
        url: &str,
        name: &str,
        causes: &'static Causes,
        waiting: &'static str,
    ) -> Result<Self> {
        let refused = |cause: &'static Cause, bytes: usize| {
            refuse(
                cause,
                &[("bytes", &bytes.to_string()), ("url", url), ("service", name)],
            )
        };
        let bearer = match std::env::var(concat!(crate::own_environment_prefix!(), "REWARD_BEARER")) {
            Ok(value) if value.trim().is_empty() => return Err(refused(&BEARER_EMPTY, value.len())),
            Ok(value) => Some(value),
            Err(std::env::VarError::NotPresent) => None,
            Err(std::env::VarError::NotUnicode(raw)) => {
                return Err(refused(&BEARER_NOT_UNICODE, raw.len()));
            }
        };
        Ok(Self {
            url: url.to_owned(),
            bearer,
            agent: wolanie2::AgentBuilder::new().build(),
            causes,
            waiting,
        })
    }

    /// Posts `body` and returns the answer's text and the JSON it holds.
    pub(super) fn post(&self, body: &Value) -> Result<(String, Value)> {
        let causes = self.causes;
        let mut request = self.agent.post(&self.url);
        if let Some(bearer) = &self.bearer {
            request = request.set("Authorization", &format!("Bearer {bearer}"));
        }
        // The wait names the address without its query, which may carry a key.
        let place = match self.url.split_once('?') {
            Some((address, _query)) => address,
            None => self.url.as_str(),
        };
        let sent = stado_wait::blocking(stado_wait::Kind::Network, self.waiting, place, || {
            request
                .set("content-type", "application/json")
                .send_string(&body.to_string())
        });
        let url = self.url.as_str();
        // The whole answer, its bytes required to be UTF-8: a read that breaks
        // off is the connection's failure, bytes that are not text are the
        // service's, and `Response::into_string` would replace them instead.
        let answer = |response: wolanie2::Response| -> Result<String> {
            let mut bytes = Vec::new();
            response.into_reader().read_to_end(&mut bytes).map_err(|error| {
                refuse(
                    causes.unreadable,
                    &[
                        ("url", url),
                        ("kind", &crate::failures::file::kind(&error)),
                        ("error", &error.to_string()),
                    ],
                )
            })?;
            String::from_utf8(bytes).map_err(|error| {
                refuse(causes.not_text, &[("url", url), ("error", &error.to_string())])
            })
        };
        let body = match sent {
            Ok(response) => answer(response)?,
            Err(wolanie2::Error::Status(status, response)) => {
                let body = answer(response)?;
                let cause = match status {
                    // https://www.rfc-editor.org/rfc/rfc9110.html#section-15.5
                    401 | 403 => causes.unauthorized,
                    // https://www.rfc-editor.org/rfc/rfc6585.html#section-4
                    429 => causes.limited,
                    // https://www.rfc-editor.org/rfc/rfc9110.html#status.5xx
                    500..=599 => causes.failing,
                    _ => causes.refused,
                };
                let bearer = if self.bearer.is_some() { "set" } else { "unset" };
                return Err(refuse(
                    cause,
                    &[
                        ("url", url),
                        ("status", &status.to_string()),
                        ("bearer", bearer),
                        ("body", body.trim()),
                    ],
                ));
            }
            Err(wolanie2::Error::Transport(transport)) => {
                return Err(refuse(
                    causes.unreachable,
                    &[
                        ("url", url),
                        ("kind", &format!("{:?}", transport.kind())),
                        ("error", &transport.to_string()),
                    ],
                ));
            }
        };
        let answer: Value = dane::from_str(&body).map_err(|error| {
            refuse(
                causes.not_json,
                &[
                    ("url", url),
                    ("error", &error.to_string()),
                    ("size", &body.len().to_string()),
                    ("line", &error.line().to_string()),
                    ("column", &error.column().to_string()),
                    ("body", body.trim()),
                ],
            )
        })?;
        Ok((body, answer))
    }
}

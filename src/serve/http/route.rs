//! Which route a request was sent to: the model list, a completion or one
//! of distributed RL's token-level requests read and handed to the engine
//! — the model list too, since a weights swap may change the model it
//! names — and a weights request let through only with the declared
//! bearer.

use std::sync::mpsc::{self, Receiver, Sender};

use crate::failures::{refuse, runtime::serve::ROUTE_UNKNOWN};

use super::super::Guard;
use super::super::openai::{self, Route};
use super::super::{embed, rl};
use super::{Answer, Event, Job, Request, Work, stopped};

/// What a connection does next: write an answer it has, or relay what the
/// engine sends.
pub(super) enum Outcome {
    Whole(Answer),
    Waiting(Receiver<Event>),
}

/// The work a request asks the engine for, or the refusal of a request
/// this server does not answer.
pub(super) fn route(request: Request, jobs: &Sender<Job>, guard: Option<&Guard>) -> Outcome {
    let read = match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/v1/models") => Ok(Work::Models),
        ("POST", path) if path == Route::Chat.path() => openai::read(Route::Chat, &request.body).map(Work::Complete),
        ("POST", path) if path == Route::Text.path() => openai::read(Route::Text, &request.body).map(Work::Complete),
        ("POST", embed::EMBEDDINGS) => embed::read(&request.body).map(Work::Embed),
        ("POST", rl::SAMPLE) => rl::sample(&request.body).map(Work::Sample),
        ("POST", rl::SCORE) => rl::score(&request.body).map(Work::Score),
        // The bearer is checked before the body is read, so a request
        // without it learns nothing of what the route takes.
        ("POST", rl::WEIGHTS) => rl::authorized(guard, request.authorization.as_deref())
            .and_then(|()| rl::weights(&request.body))
            .map(Work::Weights),
        (method, path) => Err(Answer::refused(
            refuse(&ROUTE_UNKNOWN, &[("method", method), ("path", path)]),
            Answer::NOT_FOUND,
        )),
    };
    let work = match read {
        Ok(work) => work,
        Err(answer) => return Outcome::Whole(answer),
    };
    let (reply, events) = mpsc::channel();
    // The engine loop holds the receiving end for as long as the server
    // runs; a send that fails means it stopped, and why is in the
    // server's own output.
    if jobs.send(Job { work, reply }).is_err() {
        return Outcome::Whole(stopped());
    }
    Outcome::Waiting(events)
}

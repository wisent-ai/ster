//! A request in the engine and its answer: an OpenAI-style completion,
//! whole or streamed choice by choice as it is sampled, with the steering
//! it was sampled under and its tokens' log-probabilities when it asked for
//! them, or a sample request's token ids with the log-probability of each.

use std::collections::HashMap;
use std::sync::mpsc::Sender;

use wisent_errors::Fallible as Result;
use dane::Value;

use crate::runtime::{Finished, Reported, Runtime};

use super::super::http::{Answer, Event};
use super::super::now;
use super::super::admit::Monitored;
use super::super::openai::{Call, Route};
use super::super::reply::{self, Choice, Header, finish_reason, stream::Streamer, turn::{self, TurnStream}};
use super::super::rl;

/// A completion's choices so far, and how its answer is sent.
struct Completing {
    route: Route,
    stops: Vec<String>,
    /// Whether it streams, and whether its stream ends in a usage chunk.
    stream: bool,
    usage_chunk: bool,
    /// Whether its tokens' log-probabilities are answered.
    logprobs: bool,
    choices: Vec<Option<Choice>>,
    streamers: Vec<Streamer>,
    /// A chat choice's reasoning and content as each was streamed.
    turns: Vec<TurnStream>,
    /// What every choice's tokens are monitored along, when the request
    /// asked; never on a streamed request.
    monitor: Option<Monitored>,
}

/// What a request in the engine answers: a completion, or the
/// continuations of a sample request as they ended.
enum Kind {
    Complete(Completing),
    Sample(Vec<Option<Finished>>),
}

/// A request in the engine: where its answer goes, its choices so far, and
/// what its answer says of the steering it was sampled under.
pub(super) struct Answering {
    reply: Sender<Event>,
    created: u64,
    prompt_tokens: usize,
    steering: Option<Value>,
    kind: Kind,
}

impl Answering {
    /// Completion `call` of `prompt_tokens`, its `count` choices entered,
    /// sampled under the steering `steering` describes, its choices'
    /// tokens monitored along `monitor` when it asked.
    pub(super) fn complete(
        reply: Sender<Event>,
        call: Call,
        prompt_tokens: usize,
        count: usize,
        steering: Option<Value>,
        monitor: Option<Monitored>,
    ) -> Self {
        let completing = Completing {
            route: call.route,
            stops: call.stops,
            stream: call.stream,
            usage_chunk: call.usage_chunk,
            logprobs: call.logprobs.is_some(),
            choices: (0..count).map(|_| None).collect(),
            streamers: (0..count).map(|_| Streamer::default()).collect(),
            turns: (0..count).map(|_| TurnStream::default()).collect(),
            monitor,
        };
        Self { reply, created: now(), prompt_tokens, steering, kind: Kind::Complete(completing) }
    }

    /// A sample request of `prompt_tokens`, its `count` continuations
    /// entered.
    pub(super) fn sample(reply: Sender<Event>, prompt_tokens: usize, count: usize) -> Self {
        Self { reply, created: now(), prompt_tokens, steering: None, kind: Kind::Sample(vec![None; count]) }
    }

    /// Answers the request with the engine's failure.
    pub(super) fn fail(self, error: &wisent_errors::Fault) {
        let failed = Answer::refused(wisent_errors::fault!("{error:#}"), Answer::SERVER_ERROR);
        // discarded: a client that hung up has no one left to tell.
        drop(self.reply.send(Event::Whole(failed)));
    }

    /// Sends the text `token`, just drawn for choice `choice` of this
    /// request `request`, settled — when the request streams, and the
    /// choice did not end with it, since its last chunk sends the rest —
    /// with the log-probabilities of the tokens it settled, `report` being
    /// what this token reports when the request asked.
    pub(super) fn drawn(
        &mut self,
        runtime: &Runtime,
        request: usize,
        (choice, token, report): (usize, u32, Option<Reported>),
        ended: bool,
        version: u64,
    ) -> Result<()> {
        let Kind::Complete(completing) = &mut self.kind else {
            return Ok(());
        };
        if !completing.stream {
            return Ok(());
        }
        let streamer = &mut completing.streamers[choice];
        streamer.tokens.push(token);
        streamer.pending.extend(report);
        if ended {
            return Ok(());
        }
        let header = Header {
            route: completing.route,
            id: request,
            created: self.created,
            model: &runtime.model_id,
            version,
            steering: self.steering.as_ref(),
        };
        let settled = match completing.route {
            Route::Text => {
                let delta = streamer.next(runtime.spell(&streamer.tokens)?, &completing.stops);
                (!delta.is_empty()).then_some((Some(delta), None))
            }
            // A chat choice sends its reasoning and content as each grows;
            // its tool calls go whole in its last chunk.
            Route::Chat => {
                let (reasoning, content) = completing.turns[choice].next(runtime, &streamer.tokens, &completing.stops)?;
                (!reasoning.is_empty() || !content.is_empty()).then_some((None, Some((reasoning, content))))
            }
        };
        let Some(settled) = settled else {
            return Ok(());
        };
        let logprobs = pending(runtime, completing.route, completing.logprobs, streamer)?;
        let chunk = match settled {
            (Some(delta), _) => reply::chunk(&header, choice, &delta, streamer.first(), logprobs, None),
            (None, Some((reasoning, content))) => {
                let delta = turn::delta(&reasoning, &content, &[], streamer.first(), &header.id(), choice);
                reply::chat_chunk(&header, choice, delta, logprobs, None)
            }
            (None, None) => return Ok(()),
        };
        // discarded: a client that hung up has no one left to tell.
        drop(self.reply.send(Event::Chunk(chunk)));
        Ok(())
    }
}

/// The log-probabilities of the tokens `streamer` drew since its last
/// chunk, taken from it, when the request asked for them.
fn pending(runtime: &Runtime, route: Route, asked: bool, streamer: &mut Streamer) -> Result<Option<Value>> {
    if !asked {
        return Ok(None);
    }
    let reported = std::mem::take(&mut streamer.pending);
    let (logprobs, end) = reply::logprobs(runtime, route, &reported, streamer.offset)?;
    streamer.offset = end;
    Ok(Some(logprobs))
}

impl Completing {
    /// Records `finished` as choice `choice`, sending its last chunk to
    /// `to` when the request streams; whether every choice has ended. A
    /// chat choice is read as the chat format's parts.
    fn close(&mut self, runtime: &Runtime, to: &Sender<Event>, header: &Header<'_>, choice: usize, finished: Finished) -> bool {
        let tokens = finished.completion.tokens.len();
        // The choice's tokens read again after its prompt under the plan it
        // was sampled with, along the monitored direction. fallback: a read
        // the model cannot complete leaves the choice's monitor null rather
        // than the choice unanswered; the artifact and its layer were
        // checked when the request was entered.
        let monitor = self.monitor.as_ref().and_then(|monitored| {
            crate::lora::served::with(monitored.adapter.as_ref(), || {
                crate::workflow::monitor(
                    runtime,
                    &monitored.artifact,
                    monitored.layer,
                    (&finished.completion.prompt, &finished.completion.tokens),
                    monitored.plan.as_deref(),
                )
            })
            // discarded: a step that cannot be answered is none, and the stream ends
            .ok()
            .map(|report| crate::json::value(&report))
        });
        let mut finish = finish_reason(finished.finish);
        let text = finished.completion.text;
        let spoken = match self.route {
            Route::Text => None,
            // fallback: tokens spelled once without their special tokens
            // spell with them; were that ever refused, the choice is
            // answered as the text already spelled.
            Route::Chat => Some(
                turn::spoken(runtime, &finished.completion.tokens, &self.stops, text.clone())
                    // fallback: a spelling refused is answered as the text already spelled, as the comment above says.
                    .unwrap_or_else(|_| turn::Spoken { content: text.clone(), ..turn::Spoken::default() }),
            ),
        };
        if let Some(spoken) = &spoken {
            finish = turn::finish(spoken, finish);
        }
        // fallback: a token the tokenizer cannot spell alone, which it
        // spelled in the text, leaves the log-probabilities unanswered
        // rather than the choice.
        let logprobs = if self.logprobs && !self.stream {
            // discarded: log-probabilities that cannot be read are left out
            reply::logprobs(runtime, self.route, &finished.reported, 0).ok().map(|(logprobs, _)| logprobs)
        } else {
            None
        };
        if self.stream {
            let streamer = &mut self.streamers[choice];
            let first = streamer.first();
            // fallback: as above, a token unspelled alone leaves the last
            // chunk's log-probabilities unanswered.
            // discarded: a chunk whose log-probabilities cannot be read leaves them unanswered
            let rest = pending(runtime, self.route, self.logprobs, streamer).ok().flatten();
            let last = match &spoken {
                Some(spoken) => {
                    let (reasoning, content) = self.turns[choice].rest(spoken);
                    let delta = turn::delta(&reasoning, &content, &spoken.calls, first, &header.id(), choice);
                    reply::chat_chunk(header, choice, delta, rest, Some(finish))
                }
                None => reply::chunk(header, choice, &self.streamers[choice].rest(&text), first, rest, Some(finish)),
            };
            // discarded: a client that hung up has no one left to tell.
            drop(to.send(Event::Chunk(last)));
        }
        self.choices[choice] = Some(Choice { text, finish, tokens, spoken, logprobs, monitor });
        self.choices.iter().all(Option::is_some)
    }
}

pub(super) mod closing;

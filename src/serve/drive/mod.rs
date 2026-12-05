//! The engine loop of `ster serve`: every request the connections hand on,
//! taken between two steps of one engine, and the served weights swapped
//! between two engines.
//!
//! The served weights carry a policy version, zero for those the server
//! started with, which every answer names. A weights request above the
//! served version stops the loop from taking more: the requests already in
//! the engine are sampled to their end with the weights they started with,
//! the replacement is loaded ([`swap`]), and the requests sent after it are
//! taken by an engine over the new weights. So every answer's tokens were
//! all sampled by the weights its version names. A score request and the
//! model list are answered at once, between two steps, with the served
//! weights.

mod answering;
mod swap;

use std::collections::HashMap;
use std::sync::mpsc::Receiver;

use wisent_errors::Fallible as Result;

use crate::runtime::{Reported, Runtime, Ticket};

use super::http::{Answer, Event, Job, Work};
use super::{Defaults, Loader, ServeOptions, admit, embed, reply, rl};
use answering::Answering;
use swap::Pending;

/// What the server counts across swaps: requests taken, which name their
/// answers, and choices drawn without a seed of their own.
#[derive(Default)]
struct Counts {
    requests: usize,
    drawn: u64,
}

/// Why one engine stopped: no request can arrive any more, or a weights
/// request waits on the engine it drained, with the requests sent after it.
enum Drained {
    Closed,
    Swap(Pending, Vec<Job>),
}

/// Answers every request from `inbox` until every sender is gone, with
/// `runtime` until a weights request has `loader` load a replacement.
pub(super) fn serve(
    runtime: Runtime,
    inbox: &Receiver<Job>,
    options: &ServeOptions,
    loader: &Loader<'_>,
    defaults: &Defaults,
) -> Result<()> {
    let mut served = runtime;
    let mut version: u64 = Default::default();
    let mut counts = Counts::default();
    let mut held = Vec::new();
    loop {
        match drive(&served, inbox, options, defaults, version, &mut counts, std::mem::take(&mut held))? {
            Drained::Closed => return Ok(()),
            Drained::Swap(pending, after) => {
                held = after;
                if let Some((loaded, loaded_version)) = swap::apply(loader, options, defaults, pending, version) {
                    served = loaded;
                    version = loaded_version;
                }
            }
        }
    }
}

/// One engine over `runtime` at policy `version`, the server's `defaults`
/// planned on it: `held` taken first, then every request from `inbox`,
/// until no request can arrive or a weights request waits for the engine
/// to drain. Fails when the engine does, every request it holds answered
/// with the failure.
fn drive(
    runtime: &Runtime,
    inbox: &Receiver<Job>,
    options: &ServeOptions,
    defaults: &Defaults,
    version: u64,
    counts: &mut Counts,
    held: Vec<Job>,
) -> Result<Drained> {
    let plan = defaults.plan(runtime)?;
    let served = defaults.served(runtime)?;
    let mut engine = runtime.engine(options.rows, options.pool)?;
    let mut answering: HashMap<usize, Answering> = HashMap::new();
    let mut tickets: HashMap<Ticket, (usize, usize)> = HashMap::new();
    let mut swapping: Option<(Pending, Vec<Job>)> = None;
    let mut jobs = held;
    loop {
        if swapping.is_none() {
            if jobs.is_empty() && !engine.busy() {
                // Every sender gone: no request can arrive any more.
                let Ok(job) = inbox.recv() else {
                    return Ok(Drained::Closed);
                };
                jobs.push(job);
            }
            jobs.extend(inbox.try_iter());
        }
        let mut taken = std::mem::take(&mut jobs).into_iter();
        while let Some(Job { work, reply: to }) = taken.next() {
            counts.requests += 1;
            let request = counts.requests;
            // discarded below: a client that hung up has no one left to tell.
            let entered = match work {
                Work::Models => {
                    let body = reply::models(&runtime.model_id, served.keys().map(String::as_str), version);
                    drop(to.send(Event::Whole(Answer { status: Answer::OK, body })));
                    continue;
                }
                Work::Embed(call) => {
                    let answer = match embed::embedded(runtime, &call, version) {
                        Ok(body) => Answer { status: Answer::OK, body },
                        Err(error) => Answer::refused(error, Answer::BAD_REQUEST),
                    };
                    drop(to.send(Event::Whole(answer)));
                    continue;
                }
                Work::Score(call) => {
                    let answer = match rl::scored(runtime, &call, version) {
                        Ok(body) => Answer { status: Answer::OK, body },
                        Err(error) => Answer::refused(error, Answer::BAD_REQUEST),
                    };
                    drop(to.send(Event::Whole(answer)));
                    continue;
                }
                Work::Weights(call) if call.version <= version => {
                    drop(to.send(Event::Whole(swap::stale(&call, version))));
                    continue;
                }
                Work::Weights(call) => {
                    swapping = Some((Pending { call, reply: to }, taken.by_ref().collect()));
                    break;
                }
                Work::Complete(call) => {
                    admit::submitted(runtime, &mut engine, &call, options, (plan.as_ref(), &served), request, &mut counts.drawn).map(|entered| {
                        let count = entered.tickets.len();
                        let waiting = Answering::complete(to.clone(), call, entered.prompt_tokens, count, entered.steering, entered.monitor);
                        (waiting, entered.tickets)
                    })
                }
                Work::Sample(call) => rl::submitted(runtime, &mut engine, &call, options, &mut counts.drawn)
                    .map(|(prompt_tokens, entered)| (Answering::sample(to.clone(), prompt_tokens, entered.len()), entered)),
            };
            match entered {
                Ok((waiting, entered)) => {
                    for (choice, ticket) in entered.into_iter().enumerate() {
                        tickets.insert(ticket, (request, choice));
                    }
                    answering.insert(request, waiting);
                }
                Err(error) => drop(to.send(Event::Whole(Answer::refused(error, Answer::BAD_REQUEST)))),
            }
        }
        if !engine.busy() {
            if let Some((pending, after)) = swapping.take() {
                return Ok(Drained::Swap(pending, after));
            }
            continue;
        }
        let stepped = match engine.step() {
            Ok(stepped) => stepped,
            Err(error) => {
                for (_, waiting) in answering.drain() {
                    waiting.fail(&error);
                }
                return Err(error);
            }
        };
        let ended: Vec<Ticket> = stepped.finished.iter().map(|finished| finished.ticket).collect();
        let mut reported: HashMap<Ticket, Reported> = stepped.reported.into_iter().collect();
        for (ticket, token) in stepped.drawn {
            let Some(&(request, choice)) = tickets.get(&ticket) else {
                continue;
            };
            let waiting = answering.get_mut(&request).expect("a request stays entered until its last choice ends");
            let report = reported.remove(&ticket);
            waiting.drawn(runtime, request, (choice, token, report), ended.contains(&ticket), version)?;
        }
        for finished in stepped.finished {
            // discarded: a choice of a request refused after it was
            // submitted has no answer left to join.
            let Some(entry) = tickets.remove(&finished.ticket) else {
                continue;
            };
            answering::closing::close(runtime, &mut answering, entry, finished, version);
        }
    }
}

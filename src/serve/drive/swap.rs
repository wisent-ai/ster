//! A weights request: refused when its version is not above the served
//! one, and otherwise applied once the engine drained. The replacement is
//! loaded beside the served weights and put in their place only once it
//! loaded, an engine can sample it and the server's default steering fits
//! it, so a failed load leaves the served weights and their version as
//! they were; for that moment both sets are held in memory.

use std::sync::mpsc::Sender;

use crate::failures::{refuse, runtime::serve::WEIGHTS_VERSION_STALE};
use crate::runtime::Runtime;
use crate::workflow;

use super::super::http::{Answer, Event};
use super::super::reply;
use super::super::rl::WeightsCall;
use super::super::{Defaults, Loader, ServeOptions};

/// A weights request waiting for the engine to drain, and where its
/// answer goes.
pub(super) struct Pending {
    pub(super) call: WeightsCall,
    pub(super) reply: Sender<Event>,
}

/// The refusal of `call`, whose version is not above `current`, the
/// served one: answered with 409 so the trainer that sent it learns that
/// another pushed a later policy.
pub(super) fn stale(call: &WeightsCall, current: u64) -> Answer {
    Answer::refused(
        refuse(
            &WEIGHTS_VERSION_STALE,
            &[("version", &call.version.to_string()), ("current", &current.to_string())],
        ),
        Answer::CONFLICT,
    )
}

/// The weights `pending` names, loaded through `loader` and checked to be
/// ones an engine of `options` samples and the server's `defaults` steer,
/// with the policy version they become; `None` when they could not be, the
/// request answered either way.
pub(super) fn apply(
    loader: &Loader<'_>,
    options: &ServeOptions,
    defaults: &Defaults,
    pending: Pending,
    current: u64,
) -> Option<(Runtime, u64)> {
    let loaded = loader(&pending.call.replacement).and_then(|loaded| {
        // A model the engine cannot sample (a T5 checkpoint), or one the
        // server's steering or served adapters were not fitted for, is
        // refused here, while the served weights still answer.
        loaded.engine(options.rows, options.pool)?;
        defaults.plan(&loaded)?;
        defaults.served(&loaded)?;
        Ok(loaded)
    });
    let version = pending.call.version;
    // discarded below: a client that hung up has no one left to tell; the
    // swap it asked for stands.
    match loaded {
        Ok(loaded) => {
            workflow::progress(format!("serving {} as policy version {version}", loaded.model_id));
            let body = reply::swapped(&loaded.model_id, current, version);
            drop(pending.reply.send(Event::Whole(Answer { status: Answer::OK, body })));
            Some((loaded, version))
        }
        Err(error) => {
            drop(pending.reply.send(Event::Whole(Answer::refused(error, Answer::BAD_REQUEST))));
            None
        }
    }
}

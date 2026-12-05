//! A finished continuation handed to the answer it belongs to, and that
//! answer sent once every one of its choices has ended.

use super::*;

/// Records choice `choice` of request `request` as ended, and answers the
/// request once its last choice ended, under policy `version`.
pub(in super::super) fn close(
    runtime: &Runtime,
    answering: &mut HashMap<usize, Answering>,
    (request, choice): (usize, usize),
    finished: Finished,
    version: u64,
) {
    let model = runtime.model_id.as_str();
    let waiting = answering.get_mut(&request).expect("a request stays entered until its last choice ends");
    let ended = match &mut waiting.kind {
        Kind::Complete(completing) => {
            let header = Header {
                route: completing.route,
                id: request,
                created: waiting.created,
                model,
                version,
                steering: waiting.steering.as_ref(),
            };
            completing.close(runtime, &waiting.reply, &header, choice, finished)
        }
        Kind::Sample(choices) => {
            choices[choice] = Some(finished);
            choices.iter().all(Option::is_some)
        }
    };
    if !ended {
        return;
    }
    let done = answering.remove(&request).expect("the request was read above");
    // discarded below: a client that hung up has no one left to tell.
    match done.kind {
        Kind::Complete(completing) => {
            let header = Header {
                route: completing.route,
                id: request,
                created: done.created,
                model,
                version,
                steering: done.steering.as_ref(),
            };
            let choices: Vec<Choice> = completing.choices.into_iter().flatten().collect();
            if completing.stream {
                if completing.usage_chunk {
                    let completion_tokens = choices.iter().map(|choice| choice.tokens).sum();
                    drop(done.reply.send(Event::Chunk(reply::usage_chunk(&header, done.prompt_tokens, completion_tokens))));
                }
                drop(done.reply.send(Event::Done));
            } else {
                let body = reply::answered(&header, done.prompt_tokens, &choices);
                drop(done.reply.send(Event::Whole(Answer { status: Answer::OK, body })));
            }
        }
        Kind::Sample(choices) => {
            let finished: Vec<Finished> = choices.into_iter().flatten().collect();
            let body = rl::sampled(model, version, done.prompt_tokens, &finished);
            drop(done.reply.send(Event::Whole(Answer { status: Answer::OK, body })));
        }
    }
}

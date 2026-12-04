//! The HTTP side of `ster serve`: one thread accepting connections and one
//! per connection reading its request, handing it to the engine and writing
//! the answer — whole, or as server-sent events while it is sampled.
//! HTTP/1.1, one request per connection, each answer closing its
//! connection; no thread here touches the model.

mod route;

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{Receiver, Sender};

use dane::{Value, json};

use crate::failures::{
    refuse,
    runtime::serve::{BODY_TOO_LARGE, REQUEST_UNREADABLE},
};

use super::Guard;
use super::embed::EmbedCall;
use super::openai::Call;
use super::rl::{SampleCall, ScoreCall, WeightsCall};
use route::{Outcome, route};

/// A request read, and where its answer goes.
pub(super) struct Job {
    pub(super) work: Work,
    pub(super) reply: Sender<Event>,
}

/// What a request asks the engine for: the model list, which names the
/// weights served now, an OpenAI-style completion or embedding, or one of
/// the token-level requests of distributed RL.
pub(super) enum Work {
    Models,
    Complete(Call),
    Embed(EmbedCall),
    Sample(SampleCall),
    Score(ScoreCall),
    Weights(WeightsCall),
}

/// What the engine sends a connection: a whole answer, or a streamed
/// chunk, then the end of the stream.
pub(super) enum Event {
    Whole(Answer),
    Chunk(Value),
    Done,
}

/// An HTTP status and its JSON body.
pub(super) struct Answer {
    pub(super) status: u16,
    pub(super) body: Value,
}

impl Answer {
    pub(super) const OK: u16 = 200;
    pub(super) const BAD_REQUEST: u16 = 400;
    pub(super) const UNAUTHORIZED: u16 = 401;
    pub(super) const FORBIDDEN: u16 = 403;
    pub(super) const NOT_FOUND: u16 = 404;
    pub(super) const CONFLICT: u16 = 409;
    pub(super) const TOO_LARGE: u16 = 413;
    pub(super) const SERVER_ERROR: u16 = 500;

    /// `error`'s refusal as the body of an answer of `status`, in the shape
    /// OpenAI's clients read an error from.
    pub(super) fn refused(error: wisent_errors::Fault, status: u16) -> Self {
        let kind = match status {
            Self::NOT_FOUND => "not_found_error",
            Self::UNAUTHORIZED => "authentication_error",
            Self::FORBIDDEN => "permission_error",
            Self::CONFLICT => "conflict_error",
            Self::SERVER_ERROR => "server_error",
            _ => "invalid_request_error",
        };
        Self {
            status,
            body: json!({"error": {"message": format!("{error:#}"), "type": kind}}),
        }
    }

    fn reason(&self) -> &'static str {
        match self.status {
            Self::OK => "OK",
            Self::BAD_REQUEST => "Bad Request",
            Self::UNAUTHORIZED => "Unauthorized",
            Self::FORBIDDEN => "Forbidden",
            Self::NOT_FOUND => "Not Found",
            Self::CONFLICT => "Conflict",
            Self::TOO_LARGE => "Payload Too Large",
            _ => "Internal Server Error",
        }
    }
}

/// Accepts every connection to `listener`, each answered on a thread of
/// its own, every request handed to the engine through `jobs`, no body
/// past `max_body` bytes read, and a weights request let through only
/// with `guard`'s bearer.
pub(super) fn accept(listener: TcpListener, jobs: Sender<Job>, max_body: usize, guard: Option<Guard>) {
    for stream in listener.incoming() {
        // discarded: a connection that broke before it was accepted is that
        // client's alone; the next connection is accepted as usual.
        let Ok(stream) = stream else {
            continue;
        };
        let jobs = jobs.clone();
        let guard = guard.clone();
        std::thread::spawn(move || answer(stream, &jobs, max_body, guard.as_ref()));
    }
}

/// Reads the one request on `stream`, answers it, and closes it.
pub(super) fn answer(stream: TcpStream, jobs: &Sender<Job>, max_body: usize, guard: Option<&Guard>) {
    let outcome = match read(&stream, max_body) {
        Ok(request) => route(request, jobs, guard),
        Err(refused) => Outcome::Whole(refused),
    };
    // discarded: a client that hung up before its answer was written has no
    // one left to tell; the server goes on answering the next.
    let _ = match outcome {
        Outcome::Whole(answer) => write(&stream, &answer),
        Outcome::Waiting(events) => relay(&stream, &events),
    };
}

/// A request's method, path, `Authorization` header and body.
struct Request {
    method: String,
    path: String,
    authorization: Option<String>,
    body: Vec<u8>,
}

/// The request on `stream`: its request line, its headers up to the blank
/// line, and as many body bytes as `Content-Length` says — refused with
/// 413 before a byte of a body longer than `max_body` is read.
fn read(stream: &TcpStream, max_body: usize) -> Result<Request, Answer> {
    let unreadable = |path: &str, error: String| {
        Answer::refused(
            refuse(
                &REQUEST_UNREADABLE,
                &[("route", path), ("error", &error), ("bytes", "0"), ("required", "the fields its route takes")],
            ),
            Answer::BAD_REQUEST,
        )
    };
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line).map_err(|error| unreadable("this server", error.to_string()))?;
    let mut words = line.split_whitespace();
    let (Some(method), Some(target)) = (words.next(), words.next()) else {
        return Err(unreadable("this server", format!("the request line {line:?} names no method and path")));
    };
    // fallback: a target with no query is the path itself.
    let (method, path) = (method.to_owned(), target.split('?').next().unwrap_or(target).to_owned());
    let mut length: usize = Default::default();
    let mut authorization = None;
    loop {
        let mut header = String::new();
        let read = reader.read_line(&mut header).map_err(|error| unreadable(&path, error.to_string()))?;
        let header = header.trim_end();
        if read == 0 || header.is_empty() {
            break;
        }
        let Some((name, value)) = header.split_once(':') else {
            continue;
        };
        if name.trim().eq_ignore_ascii_case("content-length") {
            length = value
                .trim()
                .parse::<usize>()
                .map_err(|error| unreadable(&path, format!("Content-Length {value:?} is not a byte count: {error}")))?;
        } else if name.trim().eq_ignore_ascii_case("authorization") {
            authorization = Some(value.trim().to_owned());
        }
    }
    if length > max_body {
        // The body is read and thrown away, never held: a client still
        // writing it when the connection closed would be reset before it
        // read the refusal.
        // discarded: a body that breaks off while it is thrown away changes
        // nothing of the refusal.
        let _ = std::io::copy(&mut (&mut reader).take(length as u64), &mut std::io::sink());
        return Err(Answer::refused(
            refuse(
                &BODY_TOO_LARGE,
                &[("path", &path), ("bytes", &length.to_string()), ("limit", &max_body.to_string())],
            ),
            Answer::TOO_LARGE,
        ));
    }
    let mut body = vec![Default::default(); length];
    reader.read_exact(&mut body).map_err(|error| {
        unreadable(&path, format!("the body ended before the {length} bytes Content-Length promised: {error}"))
    })?;
    Ok(Request { method, path, authorization, body })
}

/// The answer to a request the engine stopped before answering.
fn stopped() -> Answer {
    Answer {
        status: Answer::SERVER_ERROR,
        body: json!({"error": {
            "message": "the generation engine stopped before answering this request; the server's own output says why",
            "type": "server_error",
        }}),
    }
}

/// Writes what the engine sends: a whole answer, or the event stream's
/// head, each chunk as `data:` and `data: [DONE]` at its end. An error
/// after the stream began is written as one more `data:` event.
fn relay(stream: &TcpStream, events: &Receiver<Event>) -> std::io::Result<()> {
    let mut streaming = false;
    loop {
        // fallback: a closed channel is an engine that stopped mid-answer.
        let event = events.recv().unwrap_or_else(|_| Event::Whole(stopped()));
        match (event, streaming) {
            (Event::Whole(answer), false) => return write(stream, &answer),
            (Event::Whole(answer), true) => return send(stream, &answer.body.to_string()),
            (Event::Chunk(chunk), was) => {
                if !was {
                    let mut head = stream;
                    write!(
                        head,
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
                    )?;
                    streaming = true;
                }
                send(stream, &chunk.to_string())?;
            }
            (Event::Done, _) => return send(stream, "[DONE]"),
        }
    }
}

/// One server-sent event holding `data`.
fn send(mut stream: &TcpStream, data: &str) -> std::io::Result<()> {
    write!(stream, "data: {data}\n\n")?;
    stream.flush()
}

/// Writes `answer` to `stream`.
fn write(mut stream: &TcpStream, answer: &Answer) -> std::io::Result<()> {
    let body = answer.body.to_string();
    write!(
        stream,
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        answer.status,
        answer.reason(),
        body.len()
    )?;
    stream.flush()
}

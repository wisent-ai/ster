//! The pieces of the meeting: a connection asked for until a deadline, a
//! listener looked at until one, the hello each rank says, and rank 0
//! telling every rank that joined why it refuses the run.

use std::net::{SocketAddr, TcpListener, TcpStream};
use std::time::{Duration, Instant};

use super::super::wire::{self, Tag};
use super::super::{Broken, stopped};

/// What a rank says in its hello: its rank, its world size, the word its
/// purpose adds (joining rank 0: its tensor-parallel size; linking a ring:
/// the group's index), and its ring port.
pub(super) struct Hello {
    pub rank: usize,
    pub size: usize,
    pub extra: usize,
    pub port: u16,
}

/// A rank that joined rank 0: its connection, where it came from and the
/// port its ring listener took.
pub(super) struct Guest {
    pub stream: TcpStream,
    pub peer: SocketAddr,
    pub port: u16,
}

/// A wait announced on stderr names the error it ended with.
#[derive(Debug)]
pub(super) struct Unmet(pub wisent_errors::Fault);

impl std::fmt::Display for Unmet {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(formatter)
    }
}

impl std::error::Error for Unmet {}

/// Timeouts on both directions of `stream`, and every frame sent at once.
pub(super) fn prepare(stream: &TcpStream, timeout: Duration) -> std::io::Result<()> {
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    stream.set_nodelay(true)
}

/// A connection to `address`, asked again until `deadline`; the last
/// refusal when none was made by then. Each pause before asking again is as
/// long as this rank has already been asking, so a rank that starts soon
/// after is reached soon, and the attempts thin out as the wait grows.
pub(super) fn connect(address: SocketAddr, deadline: Instant) -> std::io::Result<TcpStream> {
    let started = Instant::now();
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                format!("{address} took no connection before the deadline"),
            ));
        }
        let error = match TcpStream::connect_timeout(&address, remaining) {
            Ok(stream) => return Ok(stream),
            Err(error) => error,
        };
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(error);
        }
        // clock: a rank that is not listening yet refuses at once and says nothing when it starts listening, so this rank asks again after as long as it has already asked.
        std::thread::sleep(started.elapsed().min(remaining));
    }
}

/// The next connection `listener` accepts before `deadline`, or `None`.
/// Each look after an empty one waits as long as the looking has lasted.
pub(super) fn accept(
    listener: &TcpListener,
    deadline: Instant,
) -> std::io::Result<Option<(TcpStream, SocketAddr)>> {
    listener.set_nonblocking(true)?;
    let started = Instant::now();
    loop {
        match listener.accept() {
            Ok(accepted) => return Ok(Some(accepted)),
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Ok(None);
                }
                // clock: std's blocking accept takes no deadline and a non-blocking listener says nothing when a rank connects, so it is looked at again after as long as the looking has lasted.
                std::thread::sleep(started.elapsed().min(remaining));
            }
            Err(error) => return Err(error),
        }
    }
}

/// Reads the hello `stream` sends; `from` is the rank expected to send it.
pub(super) fn hello(stream: &TcpStream, from: usize, buffer: &mut Vec<u8>) -> Result<Hello, Broken> {
    let header = wire::header(stream).map_err(|error| Broken::of(from, error))?;
    wire::payload(stream, header.length, buffer).map_err(|error| Broken::of(from, error))?;
    let words = match header.tag {
        Tag::Hello => wire::read_words(buffer, 4).map(|(words, _)| words),
        Tag::Stopped => {
            // fallback: a stop frame too short to name its rank is the
            // sender's own stop, said with no words.
            let (words, said) = wire::read_words(buffer, 1).unwrap_or_default();
            let rank = words.first().map_or(from, |rank| *rank as usize);
            let said = String::from_utf8_lossy(said).into_owned();
            return Err(Broken::Stopped { rank, said });
        }
        Tag::Values | Tag::Table | Tag::Fetch | Tag::Push | Tag::Flush => None,
    };
    match words.as_deref() {
        Some(&[rank, size, extra, port]) => Ok(Hello {
            rank: rank as usize,
            size: size as usize,
            extra: extra as usize,
            port: port as u16,
        }),
        _ => Err(Broken::Closed {
            rank: from,
            error: std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "a peer that does not speak the ring's rendezvous",
            ),
        }),
    }
}

/// The hello a rank says: its rank, its world size and its ring port.
pub(super) fn say_hello(stream: &TcpStream, said: &Hello) -> std::io::Result<()> {
    let words = wire::words(&[said.rank as u64, said.size as u64, said.extra as u64, u64::from(said.port)]);
    wire::write(stream, Tag::Hello, &words)
}

/// Says `refusal` to every guest that joined, then hands it back.
pub(super) fn tell(guests: &[Option<Guest>], refusal: wisent_errors::Fault) -> wisent_errors::Fault {
    let said = stopped(usize::default(), &refusal.to_string());
    for guest in guests.iter().flatten() {
        // discarded: a guest that cannot be told waits out its own timeout
        // and then names rank 0, which is the rank that refused.
        let _ = wire::write(&guest.stream, Tag::Stopped, &said);
    }
    refusal
}

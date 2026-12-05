//! The rings a run's ranks pass values around: every group of ranks (the
//! world, the tensor-parallel ranks of one data coordinate, the
//! data-parallel ranks of one tensor coordinate) is a ring of its own, in
//! which each member holds one TCP connection to the member after it and
//! one from the member before it, and every collective is a sequence of
//! exchanges in which each member sends to its successor while it receives
//! from its predecessor.
//!
//! A rank that cannot finish an exchange fails, and before it does it tells
//! its successor which rank failed and what it saw, so the failure travels
//! around the ring and every rank names the same rank: a closed connection
//! names the rank that closed it, a read that waited out `--rank-timeout`
//! names the rank it waited on, and a rank that ended before the run did
//! says so as it closes.

mod collective;
#[cfg(feature = "nccl")]
pub(super) mod nccl;
mod rendezvous;
pub(super) mod wire;

use std::io;
use std::mem::size_of;
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

use crate::failures::{
    refuse,
    tune::distributed::{RANK_FAILED, RANK_SILENT, RANKS_DIVERGE},
};

pub(crate) use collective::equal_counts;
pub(crate) use rendezvous::{Rendezvous, Rings};
use wire::Tag;

/// One member's two links in a group's ring, and the buffers its frames are
/// written from and read into.
pub(crate) struct Ring {
    /// The group's ranks, in ring order; refusals name these, never
    /// positions.
    members: Vec<usize>,
    /// This rank's place among `members`.
    position: usize,
    timeout: Duration,
    /// The `--rendezvous` address, which every refusal names.
    address: String,
    next: TcpStream,
    previous: TcpStream,
    next_address: SocketAddr,
    previous_address: SocketAddr,
    outgoing: Vec<u8>,
    incoming: Vec<u8>,
    /// Whether this rank has said it stopped, or the run ended: either way
    /// nothing more is told to its successor.
    ended: bool,
}

/// How an exchange with a neighbouring rank broke.
pub(in crate::distributed) enum Broken {
    /// `rank` closed or reset its connection, or writing to it failed.
    Closed { rank: usize, error: io::Error },
    /// Nothing came from, or could be written to, `rank` within the timeout.
    Silent { rank: usize },
    /// A rank said it stopped: `rank` is the one that stopped.
    Stopped { rank: usize, said: String },
    /// `rank` sent `sent` values where this rank holds `held`.
    Diverged { rank: usize, sent: usize, held: usize },
}

impl Broken {
    /// What a failed read from or write to `rank` says about it.
    pub(in crate::distributed) fn of(rank: usize, error: io::Error) -> Self {
        match error.kind() {
            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut => Self::Silent { rank },
            _ => Self::Closed { rank, error },
        }
    }

    /// The rank this says failed.
    pub(in crate::distributed) fn rank(&self) -> usize {
        match self {
            Self::Closed { rank, .. }
            | Self::Silent { rank }
            | Self::Stopped { rank, .. }
            | Self::Diverged { rank, .. } => *rank,
        }
    }
}

/// Who a refusal is said by and where: this rank, the step it was taking,
/// the declared timeout and the rendezvous.
pub(in crate::distributed) struct Speaker<'a> {
    pub rank: usize,
    pub phase: &'a str,
    pub timeout: Duration,
    pub address: &'a str,
}

impl Speaker<'_> {
    /// The refusal of `broken`, which `peer` is the address of.
    pub(in crate::distributed) fn refusal(&self, broken: &Broken, peer: Option<SocketAddr>) -> wisent_errors::Fault {
        let rank = self.rank.to_string();
        let failed = broken.rank().to_string();
        let peer = match peer {
            Some(peer) => peer.to_string(),
            None => self.address.to_owned(),
        };
        match broken {
            Broken::Closed { error, .. } => {
                let observed = format!("rank {failed} at {peer} closed its connection: {error}");
                refuse(
                    &RANK_FAILED,
                    &[("phase", self.phase), ("rank", &rank), ("failed", &failed), ("observed", &observed)],
                )
            }
            Broken::Silent { .. } => refuse(
                &RANK_SILENT,
                &[
                    ("phase", self.phase),
                    ("rank", &rank),
                    ("failed", &failed),
                    ("timeout", &self.timeout.as_secs_f64().to_string()),
                    ("address", &peer),
                ],
            ),
            Broken::Stopped { said, .. } => {
                let observed = format!("rank {failed}: {said}");
                refuse(
                    &RANK_FAILED,
                    &[("phase", self.phase), ("rank", &rank), ("failed", &failed), ("observed", &observed)],
                )
            }
            Broken::Diverged { sent, held, .. } => refuse(
                &RANKS_DIVERGE,
                &[
                    ("phase", self.phase),
                    ("rank", &rank),
                    ("failed", &failed),
                    ("sent", &sent.to_string()),
                    ("held", &held.to_string()),
                ],
            ),
        }
    }
}

/// The payload of a `Stopped` frame: the rank that stopped, then `said`.
pub(in crate::distributed) fn stopped(rank: usize, said: &str) -> Vec<u8> {
    let mut payload = wire::words(&[rank as u64]);
    payload.extend_from_slice(said.as_bytes());
    payload
}

/// Reads the next frame from `stream`, which comes from `from`, into
/// `bytes`: a `Values` frame of exactly `length` bytes, or what broke.
pub(in crate::distributed) fn receive(
    stream: &TcpStream,
    from: usize,
    bytes: &mut Vec<u8>,
    length: usize,
) -> Result<(), Broken> {
    let header = wire::header(stream).map_err(|error| Broken::of(from, error))?;
    match header.tag {
        Tag::Values if header.length == length => {
            wire::payload(stream, length, bytes).map_err(|error| Broken::of(from, error))
        }
        Tag::Values => Err(Broken::Diverged {
            rank: from,
            sent: header.length / size_of::<f32>(),
            held: length / size_of::<f32>(),
        }),
        Tag::Stopped => {
            wire::payload(stream, header.length, bytes).map_err(|error| Broken::of(from, error))?;
            let (words, said) = wire::read_words(bytes, 1).ok_or_else(|| Broken::Closed {
                rank: from,
                error: io::Error::new(io::ErrorKind::InvalidData, "a stop frame without the rank that stopped"),
            })?;
            Err(Broken::Stopped {
                rank: words[0] as usize,
                said: String::from_utf8_lossy(said).into_owned(),
            })
        }
        Tag::Hello | Tag::Table | Tag::Fetch | Tag::Push | Tag::Flush => Err(Broken::Closed {
            rank: from,
            error: io::Error::new(io::ErrorKind::InvalidData, "a frame no collective sends, in the middle of one"),
        }),
    }
}

impl Ring {
    /// This rank, as the run numbers it.
    pub(crate) fn rank(&self) -> usize {
        self.members[self.position]
    }

    /// How many ranks the ring holds.
    pub(crate) fn size(&self) -> usize {
        self.members.len()
    }

    fn next_rank(&self) -> usize {
        self.members[(self.position + 1) % self.size()]
    }

    fn previous_rank(&self) -> usize {
        self.members[(self.position + self.size() - 1) % self.size()]
    }

    /// Marks the run ended on this rank: its successor is told nothing more,
    /// not even that it stopped.
    pub(crate) fn finish(&mut self) {
        self.ended = true;
    }

    /// The refusal of `broken` during `phase`, after telling the successor
    /// which rank failed, unless the successor is that rank. A stop another
    /// rank reported is passed on as that rank said it.
    fn refuse(&mut self, phase: &str, broken: Broken) -> wisent_errors::Fault {
        let peer = if broken.rank() == self.next_rank() {
            Some(self.next_address)
        } else if broken.rank() == self.previous_rank() {
            Some(self.previous_address)
        } else {
            None
        };
        let speaker = Speaker {
            rank: self.rank(),
            phase,
            timeout: self.timeout,
            address: &self.address,
        };
        let error = speaker.refusal(&broken, peer);
        if !self.ended && self.next_rank() != broken.rank() {
            let said = match &broken {
                Broken::Stopped { said, .. } => said.clone(),
                _ => error.to_string(),
            };
            // discarded: telling the successor only lets it name the failed
            // rank sooner; a successor that cannot be told fails on its own
            // read from this rank, which is about to close.
            let _ = wire::write(&self.next, Tag::Stopped, &stopped(broken.rank(), &said));
        }
        self.ended = true;
        error
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        if self.ended {
            return;
        }
        let said = format!(
            "rank {} ended before the run did; its own refusal is on its standard error",
            self.rank()
        );
        // discarded: a successor that cannot be told fails on its own read
        // from this rank's closed connection, naming this rank all the same.
        let _ = wire::write(&self.next, Tag::Stopped, &stopped(self.rank(), &said));
    }
}

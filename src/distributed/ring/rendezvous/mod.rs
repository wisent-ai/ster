//! How a run's ranks find each other. Rank 0 listens at `--rendezvous`; every
//! other rank connects there, says which rank it is, the world size and
//! the tensor-parallel size it was started with and the port its own
//! listener took, and is answered with the address every rank listens at.
//! Rank 0 admits no rank twice and no rank of another world or split, and
//! answers once every rank has joined; then each rank links one ring per
//! group of ranks it exchanges values with ([`close`]). The whole meeting is
//! bounded by `--rank-timeout`.

mod close;
mod link;

use std::net::{SocketAddr, TcpListener, ToSocketAddrs};
use std::time::{Duration, Instant};

use wisent_errors::Fallible as Result;

use super::wire::{self, Tag};
use super::{Broken, Speaker};
use crate::distributed::Ring;
use crate::failures::{
    refuse,
    tune::{
        distributed::{RANK_TWICE, RANKS_MISSING, RENDEZVOUS_UNBOUND, RENDEZVOUS_UNREACHABLE, WORLD_DISAGREES},
        parallel::SPLIT_DISAGREES,
    },
};
use link::{Guest, Hello, Unmet, accept, connect, hello, prepare, say_hello, tell};

/// The phase every refusal of the meeting names.
const JOINING: &str = "joining the run's rings";

/// Where and how a rank meets the others: `tensor` is the run's
/// tensor-parallel size, which divides `size`.
pub(crate) struct Rendezvous<'a> {
    pub address: &'a str,
    pub rank: usize,
    pub size: usize,
    pub tensor: usize,
    pub timeout: Duration,
}

/// What a rank holds once the ranks met: the world's ring, the rings of its
/// tensor-parallel and data-parallel groups when they are neither one rank
/// nor the world, the listener the rings were linked through, and the
/// address every rank's listener took, in rank order.
pub(crate) struct Rings {
    pub world: Ring,
    pub tensor: Option<Ring>,
    pub data: Option<Ring>,
    pub listener: TcpListener,
    pub table: Vec<SocketAddr>,
}

impl Rendezvous<'_> {
    /// The refusal of `broken` while meeting the others, `peer` the address
    /// of the rank it broke with.
    fn broke(&self, broken: Broken, peer: Option<SocketAddr>) -> wisent_errors::Fault {
        let speaker = Speaker {
            rank: self.rank,
            phase: JOINING,
            timeout: self.timeout,
            address: self.address,
        };
        speaker.refusal(&broken, peer)
    }

    /// What this rank says joining rank 0, with the port its listener took.
    fn hello(&self, port: u16) -> Hello {
        Hello { rank: self.rank, size: self.size, extra: self.tensor, port }
    }
}

impl Rings {
    /// Meets the other ranks at `rendezvous` and links every ring, announcing
    /// the wait on stderr as every network wait of this program is; its line
    /// states the operator's `--rank-timeout`, which bounds the meeting.
    pub(crate) fn join(rendezvous: &Rendezvous) -> Result<Self> {
        let what = format!("the {} ranks of this run, as rank {}", rendezvous.size, rendezvous.rank);
        let waiting = stado_wait::begin_within(
            stado_wait::Kind::Network,
            "the ranks of a run",
            what,
            rendezvous.address,
            rendezvous.timeout,
            "--rank-timeout",
        );
        let joined = (|| -> std::result::Result<Self, Unmet> {
            let deadline = Instant::now() + rendezvous.timeout;
            if rendezvous.rank != usize::default() {
                return Self::guest(rendezvous, deadline).map_err(Unmet);
            }
            let listener = TcpListener::bind(rendezvous.address).map_err(|error| {
                Unmet(refuse(&RENDEZVOUS_UNBOUND, &[("address", rendezvous.address), ("error", &error.to_string())]))
            })?;
            Self::host(listener, rendezvous, deadline).map_err(Unmet)
        })();
        waiting.settle(joined).map_err(|Unmet(error)| error)
    }

    /// Rank 0's part: admit every other rank on `listener`, answer each
    /// with the table of addresses, and link the rings.
    pub(super) fn host(listener: TcpListener, rendezvous: &Rendezvous, deadline: Instant) -> Result<Self> {
        let (size, address) = (rendezvous.size, rendezvous.address);
        let last = (size - 1).to_string();
        let world = size.to_string();
        let zero = usize::default();
        let unreadable = |error: std::io::Error| rendezvous.broke(Broken::Closed { rank: zero, error }, None);
        let mut guests: Vec<Option<Guest>> = (0..size).map(|_| None).collect();
        let mut buffer = Vec::new();
        while guests.iter().skip(1).any(Option::is_none) {
            let Some((stream, peer)) = accept(&listener, deadline).map_err(unreadable)? else {
                let listed = |joined: bool| {
                    let ranks: Vec<String> = (0..size)
                        .filter(|rank| (guests[*rank].is_some() || *rank == zero) == joined)
                        .map(|rank| rank.to_string())
                        .collect();
                    ranks.join(", ")
                };
                let refusal = refuse(
                    &RANKS_MISSING,
                    &[
                        ("address", address),
                        ("world", &world),
                        ("timeout", &rendezvous.timeout.as_secs_f64().to_string()),
                        ("joined", &listed(true)),
                        ("missing", &listed(false)),
                        ("last", &last),
                    ],
                );
                return Err(tell(&guests, refusal));
            };
            prepare(&stream, rendezvous.timeout).map_err(unreadable)?;
            // A process that breaks off before its hello has said no rank;
            // the refusal names it by its address, and by the largest rank.
            let said = hello(&stream, usize::MAX, &mut buffer).map_err(|broken| rendezvous.broke(broken, Some(peer)))?;
            let rank = said.rank.to_string();
            let guest = Guest { stream, peer, port: said.port };
            let refusal = if said.size != size {
                let declared = said.size.to_string();
                Some(refuse(&WORLD_DISAGREES, &[("rank", &rank), ("address", address), ("declared", &declared), ("world", &world)]))
            } else if said.extra != rendezvous.tensor {
                let (declared, tensor) = (said.extra.to_string(), rendezvous.tensor.to_string());
                Some(refuse(&SPLIT_DISAGREES, &[("rank", &rank), ("address", address), ("declared", &declared), ("tensor", &tensor)]))
            } else {
                let first = match guests.get(said.rank) {
                    Some(Some(first)) => Some(first.peer.to_string()),
                    _ if said.rank == zero => Some(format!("rank 0 itself at {address}")),
                    _ => None,
                };
                first.map(|first| {
                    let second = peer.to_string();
                    refuse(&RANK_TWICE, &[("rank", &rank), ("address", address), ("first", &first), ("second", &second), ("last", &last)])
                })
            };
            if let Some(refusal) = refusal {
                guests.push(Some(guest));
                return Err(tell(&guests, refusal));
            }
            guests[said.rank] = Some(guest);
        }
        // Port 0: the system picks a free one.
        let ip = listener.local_addr().map_err(unreadable)?.ip();
        let own = TcpListener::bind(SocketAddr::new(ip, Default::default())).map_err(unreadable)?;
        let own_port = own.local_addr().map_err(unreadable)?.port();
        let joined: Vec<&Guest> = guests.iter().flatten().collect();
        let others: Vec<SocketAddr> = joined.iter().map(|guest| SocketAddr::new(guest.peer.ip(), guest.port)).collect();
        for guest in &joined {
            // Rank 0 at the address this guest reached it by.
            let zero_at = SocketAddr::new(guest.stream.local_addr().map_err(unreadable)?.ip(), own_port);
            let lines: Vec<String> = std::iter::once(zero_at).chain(others.iter().copied()).map(|at| at.to_string()).collect();
            wire::write(&guest.stream, Tag::Table, lines.join("\n").as_bytes()).map_err(unreadable)?;
        }
        let table = std::iter::once(SocketAddr::new(ip, own_port)).chain(others).collect();
        Self::link(rendezvous, own, table, deadline)
    }

    /// Every other rank's part: join rank 0, learn every rank's address, and
    /// link the rings.
    pub(super) fn guest(rendezvous: &Rendezvous, deadline: Instant) -> Result<Self> {
        let zero = usize::default();
        let unreachable = |error: String| {
            refuse(
                &RENDEZVOUS_UNREACHABLE,
                &[
                    ("address", rendezvous.address),
                    ("rank", &rendezvous.rank.to_string()),
                    ("timeout", &rendezvous.timeout.as_secs_f64().to_string()),
                    ("error", &error),
                ],
            )
        };
        let target = rendezvous
            .address
            .to_socket_addrs()
            .map_err(|error| unreachable(error.to_string()))?
            .next()
            .ok_or_else(|| unreachable("the address names no host".to_owned()))?;
        let stream = connect(target, deadline).map_err(|error| unreachable(error.to_string()))?;
        let from_zero = |error: std::io::Error| rendezvous.broke(Broken::of(zero, error), Some(target));
        prepare(&stream, rendezvous.timeout).map_err(from_zero)?;
        let ip = stream.local_addr().map_err(from_zero)?.ip();
        let own = TcpListener::bind(SocketAddr::new(ip, Default::default())).map_err(from_zero)?;
        let own_port = own.local_addr().map_err(from_zero)?.port();
        say_hello(&stream, &rendezvous.hello(own_port)).map_err(from_zero)?;
        let header = wire::header(&stream).map_err(from_zero)?;
        let mut buffer = Vec::new();
        wire::payload(&stream, header.length, &mut buffer).map_err(from_zero)?;
        let table = match header.tag {
            Tag::Table => String::from_utf8_lossy(&buffer)
                .lines()
                .map(str::parse::<SocketAddr>)
                .collect::<std::result::Result<Vec<_>, _>>()
                // discarded: a list with an entry that does not read is none
                .ok()
                .filter(|table| table.len() == rendezvous.size),
            Tag::Stopped => {
                // fallback: rank 0 is the only rank that answers a hello, so
                // a stop too short to name its rank is rank 0's, said empty.
                let (_, said) = wire::read_words(&buffer, 1).unwrap_or_default();
                let said = String::from_utf8_lossy(said).into_owned();
                return Err(rendezvous.broke(Broken::Stopped { rank: zero, said }, Some(target)));
            }
            Tag::Values | Tag::Hello | Tag::Fetch | Tag::Push | Tag::Flush => None,
        };
        let table = table.ok_or_else(|| {
            let error = std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "an answer that is not the address of every rank",
            );
            rendezvous.broke(Broken::Closed { rank: zero, error }, Some(target))
        })?;
        Self::link(rendezvous, own, table, deadline)
    }
}

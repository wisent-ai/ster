//! Linking a rank's rings once it knows where every rank listens: for each
//! group it belongs to that is neither one rank nor the world (and for the
//! world), it connects to its successor and says which group the link is
//! for, then accepts its predecessor in each. Every connection is asked
//! for before any is accepted, and a connection completes in the system's
//! backlog before it is accepted, so no two ranks wait on each other.

use std::net::{SocketAddr, TcpListener, TcpStream};
use std::time::Instant;

use wisent_errors::Fallible as Result;

use super::super::{Broken, Ring};
use super::link::{Hello, accept, connect, hello, prepare, say_hello};
use super::{Rendezvous, Rings};
use crate::distributed::mesh::{Group, Mesh};

/// One group's link to its successor, before its predecessor is accepted.
struct Forward {
    group: Group,
    members: Vec<usize>,
    position: usize,
    next: TcpStream,
    next_address: SocketAddr,
}

impl Forward {
    fn previous_rank(&self) -> usize {
        self.members[(self.position + self.members.len() - 1) % self.members.len()]
    }
}

impl Rings {
    /// Links every ring of `rendezvous`'s rank through `listener`, whose
    /// address `table` holds beside every other rank's.
    pub(super) fn link(
        rendezvous: &Rendezvous,
        listener: TcpListener,
        table: Vec<SocketAddr>,
        deadline: Instant,
    ) -> Result<Self> {
        let (rank, size) = (rendezvous.rank, rendezvous.size);
        let mesh = Mesh { data: size / rendezvous.tensor, tensor: rendezvous.tensor };
        let mut forwards = Vec::new();
        for group in Group::ALL.into_iter().filter(|group| mesh.linked(*group)) {
            let members = mesh.members(group, rank);
            let position = members
                .iter()
                .position(|member| *member == rank)
                .expect("a rank is a member of each of its groups");
            let next_rank = members[(position + 1) % members.len()];
            let next_address = table[next_rank];
            let to_next = |error| rendezvous.broke(Broken::of(next_rank, error), Some(next_address));
            let next = connect(next_address, deadline).map_err(to_next)?;
            prepare(&next, rendezvous.timeout).map_err(to_next)?;
            let said = Hello { rank, size, extra: group.index(), port: Default::default() };
            say_hello(&next, &said).map_err(to_next)?;
            forwards.push(Forward { group, members, position, next, next_address });
        }
        let mut previous: Vec<Option<(TcpStream, SocketAddr)>> = forwards.iter().map(|_| None).collect();
        let mut buffer = Vec::new();
        while let Some(waiting) = previous.iter().position(Option::is_none) {
            let expected = forwards[waiting].previous_rank();
            let (stream, address) = accept(&listener, deadline)
                .map_err(|error| rendezvous.broke(Broken::of(expected, error), None))?
                .ok_or_else(|| rendezvous.broke(Broken::Silent { rank: expected }, None))?;
            let from = |broken| rendezvous.broke(broken, Some(address));
            prepare(&stream, rendezvous.timeout).map_err(|error| from(Broken::of(expected, error)))?;
            let said = hello(&stream, expected, &mut buffer).map_err(from)?;
            let slot = forwards
                .iter()
                .position(|forward| forward.group.index() == said.extra)
                .filter(|slot| previous[*slot].is_none() && forwards[*slot].previous_rank() == said.rank);
            let Some(slot) = slot.filter(|_| said.size == size) else {
                let error = std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "rank {} of a world of {} linked group {} where rank {expected} was expected",
                        said.rank, said.size, said.extra
                    ),
                );
                return Err(from(Broken::Closed { rank: expected, error }));
            };
            previous[slot] = Some((stream, address));
        }
        let mut rings = forwards.into_iter().zip(previous).map(|(forward, previous)| {
            let (previous, previous_address) = previous.expect("every predecessor was accepted above");
            let ring = Ring {
                members: forward.members,
                position: forward.position,
                timeout: rendezvous.timeout,
                address: rendezvous.address.to_owned(),
                next: forward.next,
                previous,
                next_address: forward.next_address,
                previous_address,
                outgoing: Vec::new(),
                incoming: Vec::new(),
                ended: false,
            };
            (forward.group, ring)
        });
        // The world's ring is always linked, and first in `Group::ALL`.
        let (_, world) = rings.next().expect("the world's ring is linked");
        let (mut tensor, mut data) = (None, None);
        for (group, ring) in rings {
            match group {
                Group::Tensor => tensor = Some(ring),
                Group::Data => data = Some(ring),
                Group::World => unreachable!("the world's ring is linked once"),
            }
        }
        crate::workflow::progress(format!("joined the rings as rank {rank} of {size}"));
        Ok(Self { world, tensor, data, listener, table })
    }
}

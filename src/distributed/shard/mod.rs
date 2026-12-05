//! The shard service of a run started with `--shard-parameters`: every
//! data-parallel rank stores one shard of each projection's weight, serves
//! it to the others, and takes the gradient of its shard from them.
//!
//! A rank fetches the other ranks' shards when a projection reads its
//! weight, and pushes each rank the part of the weight's gradient that
//! rank stores when the backward pass reaches it. Neither waits for the
//! other ranks to reach the same projection: a rank answers from a thread
//! of its own ([`server`]), so ranks whose shards of a step hold different
//! rows, different numbers of forward passes or different experts' tokens
//! never fall out of step. Once its backward pass ends, a rank flushes
//! every push it sent and meets the others of its data-parallel group;
//! after that every shard holds the sum of every rank's gradient of it, the
//! reduce-scatter of ZeRO stage 3 (Rajbhandari et al., 2020,
//! arXiv:1910.02054).

mod op;
mod server;

use std::mem::size_of;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use wisent_errors::Fallible as Result;
use tensory::{DType, Tensor};

use super::parallel::ShardOf;
use super::ring::wire::{self, Tag};
use super::ring::{Broken, Speaker, receive};
pub(crate) use op::Sharded;
use server::Store;

/// One rank's side of the shard service.
pub(crate) struct Service {
    store: Arc<Store>,
    /// The ranks of this rank's data-parallel group, in data order, where
    /// each listens, and this rank's place among them.
    members: Vec<usize>,
    addresses: Vec<SocketAddr>,
    position: usize,
    connections: Vec<Mutex<Option<TcpStream>>>,
    rank: usize,
    timeout: Duration,
    rendezvous: String,
}

impl Service {
    /// The service of rank `rank`, whose data-parallel group is `members`,
    /// answering on `listener`; `table` is where every rank listens.
    pub(crate) fn start(
        listener: Option<TcpListener>,
        members: &[usize],
        table: &[SocketAddr],
        rank: usize,
        timeout: Duration,
        rendezvous: &str,
    ) -> Self {
        let store = Arc::new(Store::default());
        if let Some(listener) = listener {
            server::serve(listener, Arc::clone(&store), rank);
        }
        Self {
            store,
            members: members.to_vec(),
            addresses: members.iter().map(|member| table[*member]).collect(),
            // fallback: a rank not among the members is placed at position 0.
            position: members.iter().position(|member| *member == rank).unwrap_or_default(),
            connections: members.iter().map(|_| Mutex::new(None)).collect(),
            rank,
            timeout,
            rendezvous: rendezvous.to_owned(),
        }
    }

    /// Keeps `value` as this rank's next shard, and answers its index:
    /// every rank registers its shards in the order its decoder loads them.
    pub(crate) fn register(&self, value: Tensor) -> usize {
        self.store.register(value)
    }

    /// The gradients the other ranks pushed to shard `index` this step.
    pub(crate) fn take_pushed(&self, index: usize) -> Option<Vec<f32>> {
        self.store.take(index)
    }

    /// The refusal of `broken` with the member at `member` during `phase`.
    fn refusal(&self, phase: &str, broken: Broken, member: usize) -> wisent_errors::Fault {
        let speaker = Speaker { rank: self.rank, phase, timeout: self.timeout, address: &self.rendezvous };
        speaker.refusal(&broken, Some(self.addresses[member]))
    }

    /// The connection to the member at `member`, opened at its first use.
    fn connected(&self, member: usize, phase: &str) -> Result<MutexGuard<'_, Option<TcpStream>>> {
        // fallback: a poisoned lock only says another thread panicked holding it; a
        // connection that broke fails its next exchange by itself.
        let mut slot = self.connections[member].lock().unwrap_or_else(PoisonError::into_inner);
        if slot.is_none() {
            // The bound is the operator's `--rank-timeout`, not a number of
            // this program's: the wait states it and ends at it.
            let address = self.addresses[member];
            let waiting = stado_wait::begin_within(
                stado_wait::Kind::Network,
                "a connection to a rank's shard service",
                format!("a connection to rank {}'s shard service", self.members[member]),
                address,
                self.timeout,
                "--rank-timeout, which bounds every exchange between ranks",
            );
            let opened = waiting.settle(TcpStream::connect_timeout(&address, self.timeout).and_then(|stream| {
                stream.set_read_timeout(Some(self.timeout))?;
                stream.set_write_timeout(Some(self.timeout))?;
                stream.set_nodelay(true)?;
                Ok(stream)
            }));
            let stream = opened.map_err(|error| self.refusal(phase, Broken::of(self.members[member], error), member))?;
            *slot = Some(stream);
        }
        Ok(slot)
    }

    /// Sends one frame to the member at `member`.
    fn send(&self, member: usize, tag: Tag, payload: &[u8], phase: &str) -> Result<()> {
        let slot = self.connected(member, phase)?;
        let stream = slot.as_ref().expect("connected opens the connection");
        wire::write(stream, tag, payload)
            .map_err(|error| self.refusal(phase, Broken::of(self.members[member], error), member))
    }

    /// Reads the answer of `values` values the member at `member` sends.
    fn answer(&self, member: usize, values: usize, phase: &str) -> Result<Vec<f32>> {
        let slot = self.connected(member, phase)?;
        let stream = slot.as_ref().expect("connected opens the connection");
        let mut bytes = Vec::new();
        receive(stream, self.members[member], &mut bytes, values * size_of::<f32>())
            .map_err(|broken| self.refusal(phase, broken, member))?;
        let mut decoded = vec![f32::default(); values];
        wire::decode(&bytes, &mut decoded);
        Ok(decoded)
    }

    fn others(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.members.len()).filter(|member| *member != self.position)
    }

    /// The whole flat slice `shard` cuts, F32: `own`, this rank's shard,
    /// between every other rank's, fetched from them.
    pub(crate) fn gather(&self, shard: &ShardOf, own: &Tensor, phase: &str) -> Result<Tensor> {
        let index = wire::words(&[shard.index as u64]);
        // Every request first, so the members answer at once.
        for member in self.others() {
            self.send(member, Tag::Fetch, &index, phase)?;
        }
        let total: usize = shard.counts.iter().sum();
        let mut whole = Vec::with_capacity(total);
        for member in 0..self.members.len() {
            if member == self.position {
                whole.extend(own.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?);
            } else {
                whole.extend(self.answer(member, shard.counts[member], phase)?);
            }
        }
        Ok(Tensor::from_vec(whole, total, own.device())?)
    }

    /// Sends every other rank its part of `whole`, the flat F32 gradient of
    /// the slice `shard` cuts, and answers this rank's own part.
    pub(crate) fn scatter(&self, shard: &ShardOf, whole: Tensor, phase: &str) -> Result<Tensor> {
        let mut payload = Vec::new();
        for member in self.others() {
            let part = whole.narrow(0, shard.start(member), shard.counts[member])?.to_vec1::<f32>()?;
            wire::encode(&part, &mut payload);
            let mut framed = wire::words(&[shard.index as u64]);
            framed.extend_from_slice(&payload);
            self.send(member, Tag::Push, &framed, phase)?;
        }
        Ok(whole.narrow(0, shard.start(self.position), shard.counts[self.position])?)
    }

    /// Waits until every rank this one pushed to took every push.
    pub(crate) fn flush(&self, phase: &str) -> Result<()> {
        for member in self.others() {
            // fallback: a poisoned lock only says another thread panicked holding it.
            let opened = self.connections[member].lock().unwrap_or_else(PoisonError::into_inner).is_some();
            if opened {
                self.send(member, Tag::Flush, &[], phase)?;
                self.answer(member, usize::default(), phase)?;
            }
        }
        Ok(())
    }
}

//! distributed — one training run shared by several processes.
//!
//! Every `ster tune` objective trains data-parallel when it is started as
//! `--world-size N` processes, each with its own `--world-rank` and the same
//! `--rendezvous`: each rank takes a disjoint shard of every step's batch,
//! computes the gradient of its shard, the ranks average their gradients
//! around a ring, and every rank applies the same AdamW step. Rank 0 writes
//! the checkpoints and the artifact.
//!
//! The ranks are laid out as a mesh ([`Mesh`]): `--tensor-parallel T` ranks
//! that split every projection between them (Megatron-LM's column and row
//! splits, Shoeybi et al., 2019, arXiv:1909.08053), times data-parallel
//! groups of them, rank `t + T · d`. Three properties hold:
//!
//! * **A step is the same step on one rank or many.** A step's batch is the
//!   `batch * accumulation` units the epoch's shuffle put there; the ranks
//!   of one data coordinate take the same shard of it ([`World::shard`]),
//!   positions `d, d + D, …`. Each data shard's loss is multiplied by the
//!   number of data-parallel groups `D`, so the mean of their gradients is
//!   the gradient of the whole batch.
//! * **Every replicated tensor ends a step with the same bits on every rank
//!   that holds it.** A ring sums each segment once, on one rank, and copies
//!   it to the others.
//! * **A rank that fails fails the run.** Every collective is bounded by the
//!   declared `--rank-timeout`, and a rank that stops tells the next one.
//!
//! With `--full` the trained tensors are the base weights, and the
//! optimizer's moments are sharded across the data-parallel ranks (ZeRO
//! stage 1, Rajbhandari et al., 2020). With `--shard-parameters` each data
//! rank stores only its shard of every projection's weight as well (ZeRO
//! stage 3): the projection gathers the weight from the other ranks when it
//! reads it, forward and backward, and sends each rank the gradient of its
//! shard ([`shard`]).

mod collective;
mod full;
mod mesh;
mod parallel;
mod ring;
mod shard;
mod step;

use std::collections::BTreeMap;
use std::net::{SocketAddr, TcpListener};
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Duration;

use wisent_errors::Fallible as Result;

use crate::failures::{
    refuse,
    tune::{distributed::RANK_OUTSIDE, parallel::MESH_INDIVISIBLE},
};
pub use full::{FullSource, probe_full, write_full};
pub(crate) use full::write_whole;
pub(crate) use mesh::Group;
pub use mesh::Mesh;
pub(crate) use parallel::{Piece, hooked, parallel_builder, probe_parallel, product, split_reading};
use shard::Service;
pub(crate) use step::{Held, Owned, Whole, assemble, average, owners, settle_shards, share_owned, whole_weights};

use ring::{Rendezvous, Ring, Rings};

/// The processes one run is shared by, as this process sees them: a single
/// process, or its rank of a mesh of ranks.
#[derive(Clone, Default)]
pub struct World {
    joined: Option<Arc<Joined>>,
}

struct Joined {
    rank: usize,
    mesh: Mesh,
    /// Whether each data-parallel rank stores only its shard of every
    /// projection (`--shard-parameters`).
    shards_parameters: bool,
    link: Mutex<Link>,
    /// The listener the rings were linked through, until the shard service
    /// takes it, and where every rank's listens.
    listener: Mutex<Option<TcpListener>>,
    table: Vec<SocketAddr>,
    timeout: Duration,
    address: String,
    service: OnceLock<Service>,
    /// How each trained tensor this rank holds sits in the tensor the
    /// source stores, by name; a tensor absent is held whole.
    pieces: Mutex<BTreeMap<String, Piece>>,
}

/// What a joined rank talks to the others over: its rings, and on CUDA the
/// NCCL communicator over the world opened at the first collective.
struct Link {
    world: Ring,
    tensor: Option<Ring>,
    data: Option<Ring>,
    #[cfg(feature = "nccl")]
    nccl: Option<ring::nccl::Nccl>,
}

impl std::fmt::Debug for World {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("World")
            .field("rank", &self.rank())
            .field("mesh", &self.mesh())
            .field("shards_parameters", &self.shards_parameters())
            .finish()
    }
}

/// How a run splits and shards its weights across its ranks, as its flags
/// declare it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Split {
    /// `--tensor-parallel`: the ranks every projection is split across.
    pub tensor: NonZeroUsize,
    /// `--shard-parameters`.
    pub shard_parameters: bool,
}

impl Split {
    /// Neither split nor sharded.
    pub fn none() -> Self {
        Self { tensor: NonZeroUsize::MIN, shard_parameters: false }
    }
}

impl World {
    /// One process, training alone.
    pub fn single() -> Self {
        Self::default()
    }

    /// This process as rank `rank` of `size`, split as `split` says, met at
    /// `address` within `timeout`; a world of one is a single process.
    pub fn join(address: &str, rank: usize, size: NonZeroUsize, split: Split, timeout: Duration) -> Result<Self> {
        Self::check(rank, size)?;
        let mesh = Self::mesh_of(size, split.tensor)?;
        if size.get() == 1 {
            return Ok(Self::single());
        }
        let rendezvous = Rendezvous { address, rank, size: size.get(), tensor: mesh.tensor, timeout };
        let rings = Rings::join(&rendezvous)?;
        Ok(Self::linked(rings, mesh, split.shard_parameters, address, timeout))
    }

    /// Refuses a rank that is not one of `size`'s.
    pub fn check(rank: usize, size: NonZeroUsize) -> Result<()> {
        if rank < size.get() {
            return Ok(());
        }
        Err(refuse(
            &RANK_OUTSIDE,
            &[("world", &size.to_string()), ("rank", &rank.to_string()), ("last", &(size.get() - 1).to_string())],
        ))
    }

    /// The mesh `size` ranks split `tensor` ways form, refused when the
    /// split does not divide the world.
    pub fn mesh_of(size: NonZeroUsize, tensor: NonZeroUsize) -> Result<Mesh> {
        if size.get().is_multiple_of(tensor.get()) {
            return Ok(Mesh { data: size.get() / tensor.get(), tensor: tensor.get() });
        }
        Err(refuse(&MESH_INDIVISIBLE, &[("world", &size.to_string()), ("tensor", &tensor.to_string())]))
    }

    fn linked(rings: Rings, mesh: Mesh, shards_parameters: bool, address: &str, timeout: Duration) -> Self {
        let Rings { world, tensor, data, listener, table } = rings;
        Self {
            joined: Some(Arc::new(Joined {
                rank: world.rank(),
                mesh,
                shards_parameters,
                link: Mutex::new(Link {
                    world,
                    tensor,
                    data,
                    #[cfg(feature = "nccl")]
                    nccl: None,
                }),
                listener: Mutex::new(Some(listener)),
                table,
                timeout,
                address: address.to_owned(),
                service: OnceLock::new(),
                pieces: Mutex::new(BTreeMap::new()),
            })),
        }
    }

    pub fn rank(&self) -> usize {
        // fallback: a single process is rank 0.
        self.joined.as_ref().map_or_else(usize::default, |joined| joined.rank)
    }

    pub fn size(&self) -> usize {
        self.mesh().world()
    }

    /// How the ranks are laid out: one rank alone on a single process.
    pub fn mesh(&self) -> Mesh {
        // fallback: a single process is one rank alone, as the doc comment says.
        self.joined.as_ref().map_or_else(Mesh::single, |joined| joined.mesh)
    }

    /// This rank's place along each kind of parallelism.
    pub(crate) fn coordinates(&self) -> mesh::Coordinates {
        self.mesh().coordinates(self.rank())
    }

    /// Whether each data-parallel rank stores only its shard of every
    /// projection.
    pub fn shards_parameters(&self) -> bool {
        self.joined.as_ref().is_some_and(|joined| joined.shards_parameters)
    }

    /// Whether this process trains alone.
    pub fn is_single(&self) -> bool {
        self.joined.is_none()
    }

    /// Whether this process writes what the run writes: checkpoints and the
    /// trained artifact are rank 0's.
    pub fn writes(&self) -> bool {
        self.rank() == usize::default()
    }

    /// Marks the run finished on this rank, so closing its links tells no
    /// rank it stopped.
    pub fn finish(&self) {
        if let Some(mut guard) = self.link() {
            let link = &mut *guard;
            link.world.finish();
            for ring in [&mut link.tensor, &mut link.data].into_iter().flatten() {
                ring.finish();
            }
        }
    }

    /// This rank's shard of one step's `slots`: positions `d`, `d + D`, …
    /// of its data coordinate `d` of `D`, so every slot lands on exactly one
    /// data-parallel group, every tensor-parallel rank of a group takes the
    /// same slots, and the shards of a step sorted by length hold rows of
    /// nearly the same lengths.
    pub(crate) fn shard<T: Copy>(&self, slots: &[T]) -> Vec<T> {
        let data = self.mesh().data;
        slots.iter().skip(self.coordinates().data).step_by(data).copied().collect()
    }

    /// The ring, and the NCCL communicator, of a joined rank; `None` alone.
    fn link(&self) -> Option<MutexGuard<'_, Link>> {
        // fallback: a poisoned lock only says another thread panicked holding it; the
        // ring it guards fails its next exchange by itself if it broke.
        self.joined.as_ref().map(|joined| joined.link.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// Records how the trained tensor `name` this rank holds sits in the
    /// tensor the source stores.
    pub(crate) fn place(&self, name: &str, piece: Piece) {
        if let Some(joined) = &self.joined {
            // fallback: a poisoned lock only says another thread panicked holding it.
            joined.pieces.lock().unwrap_or_else(PoisonError::into_inner).insert(name.to_owned(), piece);
        }
    }

    /// How the trained tensor `name` sits in the stored one; `None` when
    /// this rank holds it whole.
    pub(crate) fn piece(&self, name: &str) -> Option<Piece> {
        let joined = self.joined.as_ref()?;
        // fallback: a poisoned lock only says another thread panicked holding it.
        joined.pieces.lock().unwrap_or_else(PoisonError::into_inner).get(name).cloned()
    }

    /// The service every data-parallel rank fetches this rank's shards
    /// from and pushes their gradients to, started at its first use on the
    /// listener the rings were linked through; `None` on a single process.
    pub(crate) fn service(&self) -> Option<&Service> {
        let joined = self.joined.as_ref()?;
        Some(joined.service.get_or_init(|| {
            // fallback: a poisoned lock only says another thread panicked holding it.
            let listener = joined.listener.lock().unwrap_or_else(PoisonError::into_inner).take();
            let members = joined.mesh.members(Group::Data, joined.rank);
            Service::start(listener, &members, &joined.table, joined.rank, joined.timeout, &joined.address)
        }))
    }
}

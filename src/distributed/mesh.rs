//! How a run's ranks are laid out: `data × tensor` ranks, with rank `r` at
//! tensor coordinate `r mod T` and data coordinate `r / T`. Tensor-parallel
//! ranks are adjacent, then data-parallel ones: Megatron-LM's rank order
//! (`initialize_model_parallel`,
//! https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/parallel_state.py)
//! and Zrodlo's (`zrodlo/src/training/distributed/mesh/mod.rs`, whose world
//! is `data × tensor × expert` with `rank = tensor + T · (expert + E · data)`).
//! Ster splits each expert's projections across the tensor ranks rather than
//! placing whole experts on ranks, so its expert axis is always one and the
//! two layouts number every rank alike: a model laid out one way in
//! pretraining is laid out the same way here.
//!
//! Every pair of ranks that exchanges values belongs to a group, and every
//! group is a ring of its own connections: the world, the tensor-parallel
//! ranks of one data coordinate (activations every layer), and the
//! data-parallel ranks of one tensor coordinate (gradients every step).

/// How many ranks each kind of parallelism spans; their product is the
/// world.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mesh {
    pub data: usize,
    pub tensor: usize,
}

/// One rank's place along each kind of parallelism.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Coordinates {
    pub data: usize,
    pub tensor: usize,
}

/// A group of ranks that exchange values with each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Group {
    /// Every rank, in rank order.
    World,
    /// The tensor-parallel ranks of one data coordinate, in tensor order.
    Tensor,
    /// The data-parallel ranks of one tensor coordinate, in data order.
    Data,
}

impl Group {
    /// Every group, in the order a rank links its rings.
    pub(crate) const ALL: [Self; 3] = [Self::World, Self::Tensor, Self::Data];

    /// The group's place in [`Group::ALL`], which a link's hello says.
    pub(crate) fn index(self) -> usize {
        Self::ALL
            .iter()
            .position(|group| *group == self)
            .expect("every group is listed in Group::ALL")
    }
}

impl Mesh {
    /// One process, training alone.
    pub fn single() -> Self {
        Self { data: 1, tensor: 1 }
    }

    pub fn world(&self) -> usize {
        self.data * self.tensor
    }

    pub fn coordinates(&self, rank: usize) -> Coordinates {
        Coordinates {
            tensor: rank % self.tensor,
            data: rank / self.tensor,
        }
    }

    pub fn rank(&self, at: Coordinates) -> usize {
        at.tensor + self.tensor * at.data
    }

    /// How many ranks `group` holds.
    pub(crate) fn size(&self, group: Group) -> usize {
        match group {
            Group::World => self.world(),
            Group::Tensor => self.tensor,
            Group::Data => self.data,
        }
    }

    /// The ranks of `rank`'s `group`, in the group's order.
    pub(crate) fn members(&self, group: Group, rank: usize) -> Vec<usize> {
        let at = self.coordinates(rank);
        match group {
            Group::World => (0..self.world()).collect(),
            Group::Tensor => (0..self.tensor).map(|tensor| self.rank(Coordinates { tensor, ..at })).collect(),
            Group::Data => (0..self.data).map(|data| self.rank(Coordinates { data, ..at })).collect(),
        }
    }

    /// Whether `group` needs a ring of its own: it holds more than one rank
    /// and fewer than the world, whose ring it would otherwise be.
    pub(crate) fn linked(&self, group: Group) -> bool {
        let size = self.size(group);
        group == Group::World || (size > 1 && size < self.world())
    }
}

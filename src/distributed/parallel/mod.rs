//! Splitting a full-parameter run's projections across tensor-parallel
//! ranks and sharding them across data-parallel ranks.
//!
//! Megatron-LM's split (Shoeybi et al., 2019, arXiv:1909.08053, section 3):
//! the query, key, value, gate and up projections are split by their output
//! rows ("column-parallel"), so each tensor-parallel rank computes its own
//! heads and its own slice of the feed-forward's width with no exchange; the
//! attention output and down projections are split by their input columns
//! ("row-parallel"), so each rank's product is a part of the whole and the
//! parts are summed across the ranks. The sum is Megatron's `g`, an
//! all-reduce forward and the identity backward; the input of a
//! column-parallel projection passes Megatron's `f`, the identity forward
//! and an all-reduce of its gradient backward. A Mixtral layer splits every
//! expert the same way. A tensor-parallel rank's config states its own
//! heads and widths, so its attention and feed-forward run on their slices
//! unchanged.
//!
//! With `--shard-parameters` each data-parallel rank stores only its shard
//! of each projection's weight (or of its tensor-parallel slice): the
//! decoder holds a placeholder of the weight's shape that costs one value,
//! and the projection gathers the weight from the other ranks' shards when
//! it reads it (src/distributed/shard).
//!
//! Every projection is reached through one function,
//! `model::attention::project`, which asks [`hooked`] first.

mod builder;
mod hook;
mod plan;
mod probe;

use candle_core::Tensor;

pub(crate) use builder::parallel_builder;
pub(crate) use hook::{as_candle, hooked, product};
pub(crate) use plan::split_reading;
pub(crate) use probe::probe_parallel;

/// A tensor-parallel slice: `length` rows (`dim` 0, column-parallel) or
/// columns (`dim` 1, row-parallel) from `start` on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Cut {
    pub dim: usize,
    pub start: usize,
    pub length: usize,
}

/// How a trained tensor this rank holds sits in the tensor the source
/// stores: its whole shape, the tensor-parallel slice it is cut from, and,
/// when the data-parallel ranks shard it, the flat run of that slice this
/// rank stores.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Piece {
    pub whole: Vec<usize>,
    pub cut: Option<Cut>,
    pub shard: Option<ShardOf>,
}

/// A data-parallel shard: the tensor's index in the shard service, the
/// values every data-parallel rank stores of the slice, in data order, and
/// this rank's place among them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ShardOf {
    pub index: usize,
    pub counts: Vec<usize>,
    pub position: usize,
}

impl ShardOf {
    /// Where data-parallel rank `position`'s values start in the slice.
    pub(crate) fn start(&self, position: usize) -> usize {
        self.counts[..position].iter().sum()
    }
}

impl Piece {
    /// The shape of the tensor-parallel slice: the whole shape when the
    /// tensor is not split.
    pub(crate) fn slice_shape(&self) -> Vec<usize> {
        let mut shape = self.whole.clone();
        if let Some(cut) = self.cut {
            shape[cut.dim] = cut.length;
        }
        shape
    }

    /// How many values data-parallel rank `data` holds of a slice.
    pub(crate) fn held_by(&self, data: usize) -> usize {
        match &self.shard {
            Some(shard) => shard.counts[data],
            None => self.slice_shape().iter().product(),
        }
    }

    /// This rank's piece of `whole`, a tensor of the stored shape.
    pub(crate) fn cut_from(&self, whole: &Tensor) -> candle_core::Result<Tensor> {
        let slice = match self.cut {
            Some(cut) => whole.narrow(cut.dim, cut.start, cut.length)?,
            None => whole.clone(),
        };
        match &self.shard {
            Some(shard) => slice.flatten_all()?.narrow(0, shard.start(shard.position), shard.counts[shard.position]),
            None => slice.contiguous(),
        }
    }
}

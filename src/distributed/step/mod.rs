//! What an optimizer step does across ranks: averaging each step's
//! gradients over the data-parallel ranks, settling the gradients pushed to
//! this rank's shards, sharing the weights each rank updated when the
//! moments are sharded, and assembling the whole tensors on rank 0 for a
//! checkpoint or an export ([`assemble`]).
//!
//! Every function here takes the trained tensors in the optimizer's name
//! order, which every rank shares, so a position in a flat buffer means the
//! same tensor on every rank of a data-parallel group.

mod assemble;
mod zero;

use wisent_errors::Fallible as Result;
use candle_core::{DType, Tensor, Var, backprop::GradStore};

use super::{Group, World};
pub(crate) use assemble::{Held, Whole, assemble, whole_weights};
pub(crate) use zero::owners;

/// One trained tensor as the collectives see it: its name, the variable,
/// the data-parallel rank that owns its moments, the moments when this rank
/// holds them, and its index in the shard service when it is a shard of a
/// projection this rank alone stores.
pub(crate) struct Owned<'a> {
    pub name: &'a str,
    pub var: &'a Var,
    pub owner: usize,
    pub moments: Option<(&'a Var, &'a Var)>,
    pub shard: Option<usize>,
}

/// `flag` as the one or zero a summed flag counts with.
fn counted(flag: bool) -> f32 {
    f32::from(u8::from(flag))
}

/// Replaces each of `vars`' gradients in `grads` by its mean over the
/// data-parallel ranks, and answers whether any of them summed a loss for
/// this step.
///
/// A tensor no rank has a gradient for is left without one, as a single
/// process leaves it, so AdamW skips it on every rank alike; a rank whose
/// shard held no unit adds zeros and says it summed no loss.
pub(crate) fn average(world: &World, grads: &mut GradStore, vars: &[&Var], summed: bool, phase: &str) -> Result<bool> {
    // The optimizer tracks every tensor the run trains, and every decoder
    // trains its norms whole, whatever it shards.
    let device = vars.first().map(|var| var.device().clone()).expect("a step trains at least one whole tensor");
    let mut parts = Vec::with_capacity(vars.len() + 1);
    let mut present = Vec::with_capacity(vars.len() + 1);
    let mut total: usize = Default::default();
    for var in vars {
        let gradient = grads.get(var);
        present.push(counted(gradient.is_some()));
        parts.push(match gradient {
            Some(gradient) => gradient.flatten_all()?.to_dtype(DType::F32)?,
            None => Tensor::zeros(var.elem_count(), DType::F32, &device)?,
        });
        total += var.elem_count();
    }
    present.push(counted(summed));
    let flags = present.len();
    parts.push(Tensor::from_vec(present, flags, &device)?);
    let mean = world.all_reduce_mean(Tensor::cat(&parts, 0)?, Group::Data, phase)?;
    let present = mean.narrow(0, total, flags)?.to_vec1::<f32>()?;
    let mut offset: usize = Default::default();
    for (var, present) in vars.iter().zip(&present) {
        let count = var.elem_count();
        if *present > f32::default() {
            let gradient = mean.narrow(0, offset, count)?.reshape(var.shape())?.to_dtype(var.dtype())?;
            grads.insert(var, gradient);
        } else {
            grads.remove(var);
        }
        offset += count;
    }
    Ok(present[vars.len()] > f32::default())
}

/// Once every rank's backward pass ended, replaces the gradient of each of
/// `shards` — this rank's shards and their indices in the shard service —
/// by the mean over the data-parallel ranks: this rank's own part plus
/// every part the others pushed, over the group's size.
pub(crate) fn settle_shards(world: &World, grads: &mut GradStore, shards: &[(&Var, usize)], phase: &str) -> Result<()> {
    if shards.is_empty() {
        return Ok(());
    }
    let Some(service) = world.service() else {
        return Ok(());
    };
    service.flush(phase)?;
    world.barrier(Group::Data, phase)?;
    let size = world.group_size(Group::Data) as f64;
    for (var, index) in shards {
        let pushed = match service.take_pushed(*index) {
            Some(values) => Some(Tensor::from_vec(values, var.shape(), var.device())?.to_dtype(var.dtype())?),
            None => None,
        };
        let own = grads.get(var).cloned();
        let total = match (own, pushed) {
            (Some(own), Some(pushed)) => (own + pushed)?,
            (Some(own), None) => own,
            (None, Some(pushed)) => pushed,
            (None, None) => {
                grads.remove(var);
                continue;
            }
        };
        grads.insert(var, (total / size)?);
    }
    Ok(())
}

/// The values each data-parallel rank owns of `tensors`, laid end to end
/// per rank in name order.
fn counts(world: &World, tensors: &[&Owned]) -> Vec<usize> {
    let mut counts = vec![usize::default(); world.group_size(Group::Data)];
    for tensor in tensors {
        counts[tensor.owner] += tensor.var.elem_count();
    }
    counts
}

/// Where each rank's segment starts in a buffer laid out by `counts`.
fn starts(counts: &[usize]) -> Vec<usize> {
    counts
        .iter()
        .scan(usize::default(), |offset, count| {
            let start = *offset;
            *offset += count;
            Some(start)
        })
        .collect()
}

/// After a step in which each data-parallel rank updated only the whole
/// tensors it owns, sets every other whole tensor to the value its owner
/// computed; a shard of a projection is its rank's alone and is not shared.
pub(crate) fn share_owned(world: &World, tensors: &[Owned], phase: &str) -> Result<()> {
    let shared: Vec<&Owned> = tensors.iter().filter(|tensor| tensor.shard.is_none()).collect();
    let Some(first) = shared.first() else {
        return Ok(());
    };
    let position = world.group_position(Group::Data);
    let counts = counts(world, &shared);
    let own: Vec<Tensor> = shared
        .iter()
        .filter(|tensor| tensor.owner == position)
        .map(|tensor| tensor.var.as_detached_tensor().flatten_all()?.to_dtype(DType::F32))
        .collect::<candle_core::Result<_>>()?;
    // A rank may own no tensor when the group holds more ranks than the run
    // trains whole tensors; it still takes its part in the gather.
    let own = if own.is_empty() {
        Tensor::zeros(usize::default(), DType::F32, first.var.device())?
    } else {
        Tensor::cat(&own, 0)?
    };
    let all = world.all_gather(own, &counts, Group::Data, phase)?;
    let mut cursors = starts(&counts);
    for tensor in shared {
        let count = tensor.var.elem_count();
        let at = cursors[tensor.owner];
        cursors[tensor.owner] += count;
        if tensor.owner != position {
            let value = all.narrow(0, at, count)?.reshape(tensor.var.shape())?.to_dtype(tensor.var.dtype())?;
            tensor.var.set(&value)?;
        }
    }
    Ok(())
}

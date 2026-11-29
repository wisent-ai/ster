//! Every trained tensor whole on rank 0: each rank's tensor-parallel slices
//! and data-parallel shards gathered and put back together in the shape
//! the source stores, with the AdamW moments of each when a checkpoint
//! asks for them. What a checkpoint written whole, the trained weights a
//! run exports and the weights it pushes to a rollout server are read from.
//!
//! Which ranks send what is a function of the mesh and of each tensor's
//! piece alone, so every rank computes how many values every other sends.
//! A shard is sent by every rank; a tensor-parallel slice every
//! data-parallel rank holds alike is sent by one rank of each tensor
//! coordinate, and a tensor held whole by one rank in all; a moment is sent
//! by the data-parallel rank that owns it.

use std::collections::BTreeMap;
use std::sync::PoisonError;

use wisent_errors::Fallible as Result;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarMap;

use super::super::mesh::Coordinates;
use super::super::{Piece, World};

/// One trained tensor as an assembly reads it: its name, this rank's
/// tensor, its moments when this rank holds them, and the data-parallel
/// rank that owns its moments.
pub(crate) struct Held<'a> {
    pub name: &'a str,
    pub var: &'a Tensor,
    pub moments: Option<(&'a Tensor, &'a Tensor)>,
    pub owner: usize,
}

/// A whole tensor and, when assembled with them, its two moments.
pub(crate) struct Whole {
    pub var: Tensor,
    pub moments: Option<(Tensor, Tensor)>,
}

/// The ranks that send one part of a tensor of `piece`, the values they
/// hold, `owner` the data-parallel rank sending a part one rank of each
/// tensor coordinate sends; tensor coordinate first, then data.
fn senders(world: &World, piece: Option<&Piece>, owner: usize) -> Vec<usize> {
    let mesh = world.mesh();
    let tensors = if piece.is_some_and(|piece| piece.cut.is_some()) { mesh.tensor } else { 1 };
    let sharded = piece.is_some_and(|piece| piece.shard.is_some());
    let mut ranks = Vec::new();
    for tensor in 0..tensors {
        if sharded {
            ranks.extend((0..mesh.data).map(|data| mesh.rank(Coordinates { data, tensor })));
        } else {
            ranks.push(mesh.rank(Coordinates { data: owner, tensor }));
        }
    }
    ranks
}

/// How many values rank `rank` sends of one part of a tensor of `piece`
/// whose whole holds `elements`.
fn sent_by(world: &World, piece: Option<&Piece>, elements: usize, rank: usize) -> usize {
    match piece {
        Some(piece) => piece.held_by(world.mesh().coordinates(rank).data),
        None => elements,
    }
}

/// The parts of one tensor an assembly sends, in order, with the
/// data-parallel rank that sends each: the tensor, then its moments.
fn parts(held: &Held, with_moments: bool) -> Vec<usize> {
    let mut owners = vec![usize::default()];
    if with_moments {
        owners.extend([held.owner, held.owner]);
    }
    owners
}

/// Every tensor of `held` whole on rank 0, with its moments when
/// `with_moments`; `None` on every other rank. Every rank calls it.
pub(crate) fn assemble(
    world: &World,
    held: &[Held],
    with_moments: bool,
    phase: &str,
) -> Result<Option<BTreeMap<String, Whole>>> {
    let pieces: Vec<Option<Piece>> = held.iter().map(|tensor| world.piece(tensor.name)).collect();
    let rank = world.rank();
    let mut counts = vec![usize::default(); world.size()];
    let mut own = Vec::new();
    for (tensor, piece) in held.iter().zip(&pieces) {
        let mut values = vec![tensor.var];
        if with_moments {
            let (first, second) = tensor.moments.unzip();
            values.extend(first.into_iter().chain(second));
        }
        for (part, owner) in parts(tensor, with_moments).into_iter().enumerate() {
            for sender in senders(world, piece.as_ref(), owner) {
                counts[sender] += sent_by(world, piece.as_ref(), tensor.var.elem_count(), sender);
                if sender == rank {
                    // A rank sends a moment only as its owner, which holds it.
                    let value = values.get(part).expect("the owner of a moment holds it");
                    own.extend(value.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?);
                }
            }
        }
    }
    let Some(segments) = world.gather(own, &counts, phase)? else {
        return Ok(None);
    };
    let mut cursors = vec![usize::default(); world.size()];
    let mut assembled = BTreeMap::new();
    for (tensor, piece) in held.iter().zip(&pieces) {
        let mut wholes = Vec::new();
        for owner in parts(tensor, with_moments) {
            let mut slices = Vec::new();
            let sending = senders(world, piece.as_ref(), owner);
            let per_slice = sending.len() / slices_of(world, piece.as_ref());
            for group in sending.chunks(per_slice) {
                let mut values = Vec::new();
                for sender in group {
                    let count = sent_by(world, piece.as_ref(), tensor.var.elem_count(), *sender);
                    let at = cursors[*sender];
                    values.extend_from_slice(&segments[*sender][at..at + count]);
                    cursors[*sender] += count;
                }
                let shape = match piece {
                    Some(piece) => piece.slice_shape(),
                    None => tensor.var.dims().to_vec(),
                };
                slices.push(Tensor::from_vec(values, shape, &Device::Cpu)?);
            }
            let whole = match piece.as_ref().and_then(|piece| piece.cut) {
                Some(cut) => Tensor::cat(&slices, cut.dim)?,
                None => slices.swap_remove(usize::default()),
            };
            wholes.push(whole.to_dtype(tensor.var.dtype())?);
        }
        let mut wholes = wholes.into_iter();
        let var = wholes.next().expect("every tensor sends itself");
        let moments = wholes.next().zip(wholes.next());
        assembled.insert(tensor.name.to_owned(), Whole { var, moments });
    }
    Ok(Some(assembled))
}

/// How many tensor-parallel slices a tensor of `piece` is cut into.
fn slices_of(world: &World, piece: Option<&Piece>) -> usize {
    if piece.is_some_and(|piece| piece.cut.is_some()) { world.mesh().tensor } else { 1 }
}

/// Every trained weight of `varmap` whole on rank 0, as the source stores
/// it; `None` on every other rank. Every rank calls it.
pub(crate) fn whole_weights(world: &World, varmap: &VarMap, phase: &str) -> Result<Option<BTreeMap<String, Tensor>>> {
    let named: Vec<(String, Tensor)> = varmap
        .data()
        .lock()
        // fallback: a poisoned lock only says another thread panicked holding it.
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .map(|(name, var)| (name.clone(), var.as_tensor().clone()))
        .collect();
    let mut named = named;
    named.sort_by(|left, right| left.0.cmp(&right.0));
    let held: Vec<Held> = named
        .iter()
        .map(|(name, var)| Held { name, var, moments: None, owner: usize::default() })
        .collect();
    let assembled = assemble(world, &held, false, phase)?;
    Ok(assembled.map(|wholes| wholes.into_iter().map(|(name, whole)| (name, whole.var)).collect()))
}

//! Which data-parallel rank owns which whole trained tensor's optimizer
//! moments, when `--full` shards them (ZeRO stage 1): every tensor is owned
//! by exactly one rank of each data-parallel group, and each rank owns
//! about as many parameters as every other.
//!
//! Whole tensors are dealt, largest first, each to the rank that owns the
//! fewest parameters so far (Graham's longest-processing-time rule, 1969),
//! so no rank owns more than one tensor's worth of parameters beyond any
//! other. Ownership is a function of the tensors' sizes in name order and
//! the group's size alone, so every rank computes the same table without
//! asking another, and every tensor-parallel rank's group deals its own
//! slices, of equal sizes, alike.

use std::cmp::Reverse;

/// The owning rank of each tensor of `sizes`, the element counts of the
/// trained tensors in name order, among `ranks` ranks.
pub(crate) fn owners(sizes: &[usize], ranks: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by_key(|&tensor| (Reverse(sizes[tensor]), tensor));
    let mut loads = vec![usize::default(); ranks];
    let mut owners = vec![usize::default(); sizes.len()];
    for tensor in order {
        // A group holds at least one rank: a mesh's sizes divide a
        // `NonZeroUsize` world, and a single process is a group of one.
        let rank = (0..ranks).min_by_key(|&rank| (loads[rank], rank)).expect("a group holds at least one rank");
        owners[tensor] = rank;
        loads[rank] += sizes[tensor];
    }
    owners
}

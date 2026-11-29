//! Checking, before the first step of a full-parameter run, that a step
//! reaches everything the decoder computes with.
//!
//! The decoder holds the trained variables and views of them, which a step
//! changes in place; a tensor it computed from a weight once, when it was
//! built — a fused projection, a dequantized copy, a transposed copy made
//! contiguous — holds storage of its own that no step changes, and a run
//! that trained it would step the variable while the decoder kept computing
//! with the copy.
//!
//! Such a tensor is found from the graph of two forward passes. Every
//! tensor a pass computes is new, so a tensor in both graphs was there
//! before either: a variable, a view of one (the same storage), or a copy
//! made when the decoder was built (storage of its own).

use std::collections::{BTreeMap, HashSet};

use wisent_errors::Fallible as Result;
use candle_core::{Storage, Tensor, TensorId};
use candle_nn::VarMap;

use super::FullSource;
use crate::failures::{refuse, tune::full::FULL_STALE};
use crate::runtime::Runtime;

/// The allocation `tensor` reads: equal for a variable and every view of it.
fn storage(tensor: &Tensor) -> usize {
    let (storage, _) = tensor.storage_and_layout();
    std::ptr::from_ref::<Storage>(&storage).addr()
}

/// Refuses a full-parameter run of `runtime`, whose trained weights `varmap`
/// holds, that a step could not train: a trained weight `source` stores
/// under no name, or a tensor the decoder computed from a weight when it was
/// built.
pub fn probe_full(runtime: &Runtime, varmap: &VarMap, source: &FullSource) -> Result<()> {
    source.check_names(varmap)?;
    let vars = varmap.all_vars();
    let held: HashSet<usize> = vars.iter().map(|var| storage(var.as_tensor())).collect();
    // Two tokens: the shortest sequence in which one token predicts another.
    let ids: [u32; 2] = Default::default();
    let row: &[u32] = &ids;
    let first = runtime.forward_train_rows(&[row])?.sum_all()?;
    let earlier: HashSet<TensorId> = first.sorted_nodes().iter().map(|node| node.id()).collect();
    let second = runtime.forward_train_rows(&[row])?.sum_all()?;
    let mut stale: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
    for node in second.sorted_nodes() {
        if earlier.contains(&node.id()) && !held.contains(&storage(node)) {
            *stale.entry(node.dims().to_vec()).or_default() += 1;
        }
    }
    if stale.is_empty() {
        return Ok(());
    }
    let count: usize = stale.values().sum();
    let shapes: Vec<String> = stale
        .iter()
        .map(|(shape, count)| format!("{shape:?} ({count})"))
        .collect();
    Err(refuse(
        &FULL_STALE,
        &[
            ("model", &runtime.model_id),
            ("count", &count.to_string()),
            ("shapes", &shapes.join(", ")),
        ],
    ))
}

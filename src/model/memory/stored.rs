//! The forward of a custom op whose output was computed before the op ran.
//!
//! Tiled attention and a checkpointed layer both compute their output with
//! no tape — that is the memory they save — and then need a node on the
//! tape whose backward is their own. Candle records a custom op as such a
//! node (`Tensor::apply_op*_arc`, candle-core-0.11.1/src/custom_op.rs:184),
//! and its forward runs on the arguments' storage; here that forward copies
//! out the output already computed, which the op holds only until then.

use std::sync::{Mutex, PoisonError};

use candle_core::backend::{BackendDevice, BackendStorage};
use candle_core::{CpuStorage, CudaStorage, MetalStorage, Result, Shape, Storage, Tensor};

/// An output computed off the tape, handed to the op's forward once.
pub(in crate::model) struct Stored(Mutex<Option<Tensor>>);

impl Stored {
    pub(in crate::model) fn new(output: Tensor) -> Self {
        Self(Mutex::new(Some(output)))
    }

    /// The output, given up: the op keeps no second copy past its forward.
    fn take(&self) -> Tensor {
        self.0
            .lock()
            // fallback: a poisoned lock only says another thread panicked holding it; the
            // slot it guards is still whole.
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .expect("Candle runs a custom op's forward once, when the op is applied")
    }
}

/// The stored output as a fresh contiguous storage of the backend `pick`
/// reads it on, laid out as its own shape.
fn copied<S: BackendStorage>(
    stored: &Stored,
    pick: impl FnOnce(&Storage) -> Option<&S>,
) -> Result<(S, Shape)> {
    let output = stored.take();
    let (storage, layout) = output.storage_and_layout();
    let source = pick(&*storage)
        .expect("the output was computed from the op's own arguments, on their device");
    let shape = layout.shape().clone();
    // SAFETY: `copy_strided_src` writes every one of the `shape` elements
    // into `target` from offset zero before anything reads it.
    let mut target = unsafe { source.device().alloc_uninit(&shape, source.dtype())? };
    source.copy_strided_src(&mut target, Default::default(), layout)?;
    Ok((target, shape))
}

pub(in crate::model) fn stored_cpu(stored: &Stored) -> Result<(CpuStorage, Shape)> {
    copied(stored, |storage| match storage {
        Storage::Cpu(storage) => Some(storage),
        _ => None,
    })
}

pub(in crate::model) fn stored_cuda(stored: &Stored) -> Result<(CudaStorage, Shape)> {
    copied(stored, |storage| match storage {
        Storage::Cuda(storage) => Some(storage),
        _ => None,
    })
}

pub(in crate::model) fn stored_metal(stored: &Stored) -> Result<(MetalStorage, Shape)> {
    copied(stored, |storage| match storage {
        Storage::Metal(storage) => Some(storage),
        _ => None,
    })
}

//! The hook every projection asks before it multiplies: a projection whose
//! weight a run split or sharded is computed here, and every other one as
//! it always was.
//!
//! Hooks are found by the identity of the weight tensor the decoder's
//! `Linear` holds, which the builder handed out, in one table for the
//! process; a process whose run splits nothing never registers one, and a
//! projection then pays one relaxed atomic load.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use candle_core::backend::BackendStorage;
use candle_core::{CpuStorage, CudaStorage, CustomOp1, D, DType, Layout, MetalStorage, Shape, Tensor, TensorId};
use candle_nn::Linear;

use super::super::shard::Sharded;
use super::super::{Group, World};
use super::{Cut, ShardOf};
use crate::failures::Declared;

/// Every registered hook, by the weight tensor it is found by.
static HOOKS: LazyLock<Mutex<HashMap<TensorId, Arc<Hook>>>> = LazyLock::new(Default::default);

/// Whether any hook was registered in this process.
static HOOKED: AtomicBool = AtomicBool::new(false);

/// The hooks one load registered, which its probe checks were reached.
pub(crate) type Registered = Arc<Mutex<Vec<Arc<Hook>>>>;

/// One split or sharded projection.
pub(crate) struct Hook {
    pub(crate) name: String,
    world: World,
    cut: Option<Cut>,
    shard: Option<Arc<Sharded>>,
    hits: AtomicUsize,
}

/// `error`, a refusal of a collective, as the Candle error an op answers
/// with, keeping its declared cause where the refusal reads it back.
pub(crate) fn as_candle(error: wisent_errors::Fault) -> candle_core::Error {
    match error.downcast::<Declared>() {
        Ok(declared) => candle_core::Error::WrappedContext {
            context: declared.cause.id.to_owned(),
            wrapped: Box::new(declared),
        },
        Err(error) => candle_core::Error::Msg(format!("{error:#}")),
    }
}

/// `input · weightᵀ` over the last axis of `input`, as `Linear` computes it
/// without its bias.
pub(crate) fn product(input: &Tensor, weight: &Tensor) -> candle_core::Result<Tensor> {
    let inner = input.dim(D::Minus1)?;
    let rows = input.elem_count() / inner;
    let mut shape = input.dims().to_vec();
    let flat = input.reshape((rows, inner))?.matmul(&weight.t()?)?;
    shape.pop();
    shape.push(weight.dim(0)?);
    flat.reshape(shape)
}

/// Registers `hook` for the projection whose `Linear` holds `weight`.
pub(super) fn register(weight: &Tensor, hook: Arc<Hook>, registered: &Registered) {
    // fallback: a poisoned lock only says another thread panicked holding it.
    HOOKS.lock().unwrap_or_else(PoisonError::into_inner).insert(weight.id(), Arc::clone(&hook));
    registered.lock().unwrap_or_else(PoisonError::into_inner).push(hook);
    HOOKED.store(true, Ordering::Release);
}

/// `base` applied to `input` through its hook, when its weight has one.
pub(crate) fn hooked(base: &Linear, input: &Tensor) -> candle_core::Result<Option<Tensor>> {
    if !HOOKED.load(Ordering::Relaxed) {
        return Ok(None);
    }
    // fallback: a poisoned lock only says another thread panicked holding it.
    let hook = HOOKS.lock().unwrap_or_else(PoisonError::into_inner).get(&base.weight().id()).cloned();
    match hook {
        Some(hook) => hook.project(base, input).map(Some),
        None => Ok(None),
    }
}

impl Hook {
    /// A projection split across the tensor-parallel ranks as `cut` says.
    pub(super) fn split(name: &str, world: &World, cut: Option<Cut>) -> Arc<Self> {
        Arc::new(Self { name: name.to_owned(), world: world.clone(), cut, shard: None, hits: AtomicUsize::new(0) })
    }

    /// A projection whose slice of `dims` the data-parallel ranks shard as
    /// `shard` says, this rank's shard `value`, trained or frozen.
    pub(super) fn sharded(
        name: &str,
        world: &World,
        cut: Option<Cut>,
        shard: &ShardOf,
        dims: &[usize],
        value: Tensor,
        trained: bool,
    ) -> Arc<Self> {
        let sharded = Sharded::new(world, shard, dims, value, trained);
        Arc::new(Self { name: name.to_owned(), world: world.clone(), cut, shard: Some(sharded), hits: AtomicUsize::new(0) })
    }

    /// How many times a pass reached this projection.
    pub(crate) fn hits(&self) -> usize {
        self.hits.load(Ordering::Relaxed)
    }

    fn project(&self, base: &Linear, input: &Tensor) -> candle_core::Result<Tensor> {
        self.hits.fetch_add(1, Ordering::Relaxed);
        let split = self.world.group_size(Group::Tensor) > 1;
        let dim = self.cut.map(|cut| cut.dim);
        // Megatron's f: the identity forward, the sum of the gradient over
        // the tensor-parallel ranks backward.
        let input = match dim {
            Some(0) if split => input.apply_op1(ReduceGradient { world: self.world.clone() })?,
            _ => input.clone(),
        };
        let output = match &self.shard {
            Some(sharded) => sharded.project(&input)?,
            None => product(&input, base.weight())?,
        };
        // Megatron's g: the sum over the tensor-parallel ranks forward, the
        // identity backward, written as the sum plus a term that is zero in
        // value and carries the gradient to the rank's own part.
        let output = match dim {
            Some(1) if split => {
                let summed = self
                    .world
                    .all_reduce_sum(output.detach().flatten_all()?.to_dtype(DType::F32)?, Group::Tensor, ROW)
                    .map_err(as_candle)?
                    .reshape(output.shape())?
                    .to_dtype(output.dtype())?;
                ((&output - output.detach())? + summed)?
            }
            _ => output,
        };
        match base.bias() {
            Some(bias) => output.broadcast_add(bias),
            None => Ok(output),
        }
    }
}

/// What a refusal of the row-parallel sum says the rank was doing.
const ROW: &str = "summing a row-parallel projection's parts across the tensor-parallel ranks";

/// What a refusal of the column-parallel gradient's sum says.
const COLUMN: &str = "summing a column-parallel projection's input gradient across the tensor-parallel ranks";

/// Megatron's f: the identity forward, an all-reduce of the gradient over
/// the tensor-parallel ranks backward.
struct ReduceGradient {
    world: World,
}

/// The copy of `storage` laid out by `layout` an identity op answers.
fn copied<S: BackendStorage>(storage: &S, layout: &Layout) -> candle_core::Result<(S, Shape)> {
    Ok((storage.affine(layout, 1.0, 0.0)?, layout.shape().clone()))
}

impl CustomOp1 for ReduceGradient {
    fn name(&self) -> &'static str {
        "tensor-parallel-reduce-gradient"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> candle_core::Result<(CpuStorage, Shape)> {
        copied(storage, layout)
    }

    fn cuda_fwd(&self, storage: &CudaStorage, layout: &Layout) -> candle_core::Result<(CudaStorage, Shape)> {
        copied(storage, layout)
    }

    fn metal_fwd(&self, storage: &MetalStorage, layout: &Layout) -> candle_core::Result<(MetalStorage, Shape)> {
        copied(storage, layout)
    }

    fn bwd(&self, _: &Tensor, _: &Tensor, gradient: &Tensor) -> candle_core::Result<Option<Tensor>> {
        let summed = self
            .world
            .all_reduce_sum(gradient.flatten_all()?.to_dtype(DType::F32)?, Group::Tensor, COLUMN)
            .map_err(as_candle)?;
        Ok(Some(summed.reshape(gradient.shape())?.to_dtype(gradient.dtype())?))
    }
}

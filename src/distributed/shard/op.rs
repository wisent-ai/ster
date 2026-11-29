//! A sharded projection: its weight gathered from every data-parallel
//! rank's shard when the forward pass reads it and again when the backward
//! pass does, and dropped in between, so no rank holds a whole weight but
//! for the one projection it is computing; the gradient of the whole weight
//! is cut into the ranks' shards, this rank's kept and every other one sent
//! to the rank that stores it (ZeRO stage 3, Rajbhandari et al., 2020,
//! arXiv:1910.02054; PyTorch's FSDP gathers per module the same way).
//!
//! The product is computed outside the graph and attached to it by an op
//! whose forward copies it and whose backward computes both gradients, so
//! the graph holds the input and the shard but never the gathered weight.

use std::sync::Arc;

use candle_core::backend::BackendStorage;
use candle_core::{CpuStorage, CudaStorage, CustomOp3, D, DType, Layout, MetalStorage, Shape, Tensor};

use super::super::parallel::{ShardOf, as_candle, product};
use super::super::World;

/// What a refusal of the gather says the rank was doing.
const GATHERING: &str = "gathering a sharded projection's weight from the data-parallel ranks";

/// What a refusal of the gradient's scatter says.
const SCATTERING: &str = "sending a sharded projection's gradient to the data-parallel ranks that store it";

/// One sharded projection as this rank holds it.
pub(crate) struct Sharded {
    world: World,
    shard: ShardOf,
    /// The slice's shape: `[outputs, inputs]`.
    dims: Vec<usize>,
    /// This rank's shard: the trained variable, or a frozen copy's tensor.
    value: Tensor,
    trained: bool,
}

impl Sharded {
    pub(crate) fn new(world: &World, shard: &ShardOf, dims: &[usize], value: Tensor, trained: bool) -> Arc<Self> {
        Arc::new(Self { world: world.clone(), shard: shard.clone(), dims: dims.to_vec(), value, trained })
    }

    /// The whole slice, gathered from every data-parallel rank's shard.
    fn whole(&self) -> candle_core::Result<Tensor> {
        // `World::service` answers on every joined rank, and only a joined
        // rank shards its projections.
        let service = self.world.service().expect("a sharded projection's rank is joined");
        let flat = service.gather(&self.shard, &self.value, GATHERING).map_err(as_candle)?;
        flat.reshape(self.dims.as_slice())?.to_dtype(self.value.dtype())
    }

    /// `input` through the projection, without its bias.
    pub(crate) fn project(self: &Arc<Self>, input: &Tensor) -> candle_core::Result<Tensor> {
        let whole = self.whole()?;
        let computed = product(&input.detach(), &whole)?;
        drop(whole);
        computed.apply_op3(input, &self.value, Gathered { sharded: Arc::clone(self) })
    }
}

/// The op that attaches a sharded projection's product to the graph.
struct Gathered {
    sharded: Arc<Sharded>,
}

/// The copy of `storage` laid out by `layout`.
fn copied<S: BackendStorage>(storage: &S, layout: &Layout) -> candle_core::Result<(S, Shape)> {
    Ok((storage.affine(layout, 1.0, 0.0)?, layout.shape().clone()))
}

impl CustomOp3 for Gathered {
    fn name(&self) -> &'static str {
        "sharded-projection"
    }

    fn cpu_fwd(
        &self,
        computed: &CpuStorage,
        layout: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        copied(computed, layout)
    }

    fn cuda_fwd(
        &self,
        computed: &CudaStorage,
        layout: &Layout,
        _: &CudaStorage,
        _: &Layout,
        _: &CudaStorage,
        _: &Layout,
    ) -> candle_core::Result<(CudaStorage, Shape)> {
        copied(computed, layout)
    }

    fn metal_fwd(
        &self,
        computed: &MetalStorage,
        layout: &Layout,
        _: &MetalStorage,
        _: &Layout,
        _: &MetalStorage,
        _: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        copied(computed, layout)
    }

    fn bwd(
        &self,
        _: &Tensor,
        input: &Tensor,
        _: &Tensor,
        _: &Tensor,
        gradient: &Tensor,
    ) -> candle_core::Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
        let sharded = &self.sharded;
        let whole = sharded.whole()?;
        let inner = input.dim(D::Minus1)?;
        let rows = input.elem_count() / inner;
        let outputs = whole.dim(0)?;
        let gradient = gradient.reshape((rows, outputs))?;
        let input_gradient = gradient.matmul(&whole)?.reshape(input.shape())?;
        drop(whole);
        if !sharded.trained {
            return Ok((None, Some(input_gradient), None));
        }
        let weight_gradient = gradient.t()?.matmul(&input.reshape((rows, inner))?)?;
        let flat = weight_gradient.flatten_all()?.to_dtype(DType::F32)?;
        let service = sharded.world.service().expect("a sharded projection's rank is joined");
        let own = service.scatter(&sharded.shard, flat, SCATTERING).map_err(as_candle)?;
        let own = own.reshape(sharded.value.shape())?.to_dtype(sharded.value.dtype())?;
        Ok((None, Some(input_gradient), Some(own)))
    }
}

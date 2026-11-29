//! Tiled attention's node on the tape: the output its forward computed off
//! the tape, and FlashAttention-2's backward (Dao, 2023, Algorithm 2,
//! https://arxiv.org/abs/2307.08691), which recomputes each tile's weights
//! from the scores and the saved log-sum-exp rather than keeping them.
//!
//! With `P = exp(S - L)` a tile's weights, `dO` the gradient of the output
//! and `Δ = rowsum(dO ∘ O)`: `dV += Pᵀ dO`, `dS = P ∘ (dO Vᵀ - Δ)`, through
//! the softcap's derivative `1 - tanh²(z / cap)` and the divisor, then
//! `dQ += dS K` and `dK += dSᵀ Q`. A sink has no value, so its share of the
//! weights leaves `Δ` unchanged and needs no term of its own; neither the
//! sinks nor ALiBi's slopes are trained, so neither gets a gradient. The
//! keys' and values' gradients are summed over the query heads that share
//! them.

use candle_core::{
    CpuStorage, CudaStorage, CustomOp3, D, DType, Layout, MetalStorage, Shape, Tensor,
};

use super::super::super::memory::{Stored, stored_cpu, stored_cuda, stored_metal};
use super::kernel::Plan;

pub(super) struct Tiled {
    pub stored: Stored,
    /// Each query's log-sum-exp, `[batch, heads, sequence, 1]` in F32.
    pub logsumexp: Tensor,
    pub plan: Plan,
}

type Gradients = (Option<Tensor>, Option<Tensor>, Option<Tensor>);

impl CustomOp3 for Tiled {
    fn name(&self) -> &'static str {
        "tiled-attention"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        stored_cpu(&self.stored)
    }

    fn cuda_fwd(
        &self,
        _: &CudaStorage,
        _: &Layout,
        _: &CudaStorage,
        _: &Layout,
        _: &CudaStorage,
        _: &Layout,
    ) -> candle_core::Result<(CudaStorage, Shape)> {
        stored_cuda(&self.stored)
    }

    fn metal_fwd(
        &self,
        _: &MetalStorage,
        _: &Layout,
        _: &MetalStorage,
        _: &Layout,
        _: &MetalStorage,
        _: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        stored_metal(&self.stored)
    }

    fn bwd(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        output: &Tensor,
        gradient: &Tensor,
    ) -> candle_core::Result<Gradients> {
        // Detached, so the backward's own arithmetic records no tape that
        // the gradients it returns would hold alive.
        let (query, key, value) = (query.detach(), key.detach(), value.detach());
        let gradient = gradient.detach().to_dtype(DType::F32)?;
        let plan = &self.plan;
        let carried = (&gradient * output.detach())?.sum_keepdim(D::Minus1)?;
        let key_spans: Vec<(usize, usize)> = plan.key_spans().collect();
        let mut key_grads: Vec<Option<Tensor>> = vec![None; key_spans.len()];
        let mut value_grads: Vec<Option<Tensor>> = vec![None; key_spans.len()];
        let mut query_grads = Vec::new();
        for (first, count) in plan.query_spans() {
            let rows = |input: &Tensor| input.narrow(2, first, count)?.contiguous();
            let query_tile = rows(&query)?;
            let gradient_tile = rows(&gradient)?;
            let logsumexp = rows(&self.logsumexp)?;
            let carried = rows(&carried)?;
            let mut query_grad = query_tile.zeros_like()?;
            // Each group's query heads as one block against its key-value
            // head: the products below sum the keys' and values' gradients
            // over the heads that share them.
            let grouped_query = plan.grouped(&query_tile)?;
            let grouped_gradient = plan.grouped(&gradient_tile)?;
            for tile in plan.key_tiles(first, count) {
                let (slot, start, width, _) = tile;
                let (key_tile, value_tile) = plan.key_value_tile(&key, &value, start, width)?;
                let (raw, scores) = plan.scores_tile(&query_tile, &key_tile, first, tile)?;
                let weights = plan.grouped(&scores.broadcast_sub(&logsumexp)?.exp()?)?;
                let value_grad = weights.t()?.matmul(&grouped_gradient)?;
                accumulate(&mut value_grads[slot], value_grad)?;
                let reads = grouped_gradient.matmul(&value_tile.t()?)?;
                let reads = plan.headed(&reads, count)?.broadcast_sub(&carried)?;
                let scored = (plan.headed(&weights, count)? * reads)?;
                let scored = match plan.scores.softcap {
                    Some(cap) => (scored * ((&raw / cap)?.tanh()?.sqr()?.neg()? + 1.0)?)?,
                    None => scored,
                };
                let scored = plan.grouped(&(scored / plan.scores.divisor)?)?;
                let queried = plan.headed(&scored.matmul(&key_tile)?, count)?;
                query_grad = (query_grad + queried)?;
                accumulate(&mut key_grads[slot], scored.t()?.matmul(&grouped_query)?)?;
            }
            query_grads.push(query_grad);
        }
        let (_, _, _, head_dim) = query.dims4()?;
        let key_grad = joined(plan, key_grads, &key_spans, head_dim, &query)?;
        let value_grad = joined(plan, value_grads, &key_spans, plan.value_dim, &query)?;
        Ok((
            Some(Tensor::cat(&query_grads, 2)?),
            Some(key_grad),
            Some(value_grad),
        ))
    }
}

/// `slot` plus `term`, or `term` when the slot holds nothing yet.
fn accumulate(slot: &mut Option<Tensor>, term: Tensor) -> candle_core::Result<()> {
    *slot = Some(match slot.take() {
        Some(sum) => (sum + term)?,
        None => term,
    });
    Ok(())
}

/// The key tiles' gradients `[batch, key_value_heads, width, dim]` joined
/// along the keys, zero for a tile no query saw.
fn joined(
    plan: &Plan,
    tiles: Vec<Option<Tensor>>,
    spans: &[(usize, usize)],
    dim: usize,
    like: &Tensor,
) -> candle_core::Result<Tensor> {
    let tiles = tiles
        .into_iter()
        .zip(spans)
        .map(|(tile, &(_, width))| match tile {
            Some(tile) => Ok(tile),
            // fallback: a key tile no query saw has a gradient of zeros.
            None => Tensor::zeros(
                (plan.batch, plan.key_value_heads, width, dim),
                DType::F32,
                like.device(),
            ),
        })
        .collect::<candle_core::Result<Vec<_>>>()?;
    Tensor::cat(&tiles, 2)
}
